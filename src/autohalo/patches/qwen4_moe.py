"""Modular non-invasive post-load patches targeting Qwen4-35B-A3B and Qwen3.6-35B-A3B.

Provides Triton-accelerated CUDA kernels when Triton and a CUDA device are active,
paired with exact custom `torch.autograd.Function` PyTorch reference kernels so
full forward+backward numerical parity runs deterministically on CPU (`$0`) and
compiles Triton on `1x H200` / `1x B200` in Phase `P1`:

  1. `SupervisedChunkedCrossEntropy`: Pre-projection `shift_labels != -100`
     token compaction + `4096`-row chunked `fp32` log-softmax cross-entropy
     (eliminates `32.5 GB` `[32768, 248320]` `fp32` logit allocations and
     gracefully handles `0` supervised tokens).
  2. `FusedHyperConnectionGatedResidual`: Fuses 4-stream `RMSNorm` + `silu`/`sigmoid`
     residual stream mixing without materializing `4x` intermediate `fp32`
     stream tensors on the autograd tape, safely handling non-contiguous views.
  3. `GroupedExpertMoEDispatch` + `FusedInplaceLoraLinear`: Replaces sequential
     Python `for expert_idx in expert_hit:` loops with sorted token-grouped
     expert GEMMs and fused in-place `addmm_` LoRA forward/backward.
  4. `PinnedCpuNgramOffload`: Zero-VRAM pinned-host gather wrapper for frozen
     `_no_placement_params` (`ngram_embedding`), unlocking `Qwen4-35B-A3B` on
     `1x H200 (141 GB)`.
  5. `SelectiveGCPlanner`: Analytical VRAM-budget-aware selective gradient
     checkpointing planner skipping redundant activation recomputation on
     short/medium shapes (`1k..8k`) while keeping full checkpointing at `32k+`.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from autohalo.oracle import PatchToggleHandle

DEFAULT_PRIMARY_MODEL_ID = "Qwen/Qwen4-35B-A3B"
SECONDARY_MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
PLE_NGRAM_EMBEDDING_PATH = "ple.ple_embedding.ngram_embedding"

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU / macOS local dev
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _triton_online_lse_nll_fwd_kernel(
        logits_ptr,
        targets_ptr,
        losses_ptr,
        lse_ptr,
        stride_row,
        n_cols,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_start = logits_ptr + row * stride_row
        m_i = -float("inf")
        d_i = 0.0
        for col_off in range(0, n_cols, BLOCK_V):
            cols = col_off + tl.arange(0, BLOCK_V)
            mask = cols < n_cols
            x = tl.load(row_start + cols, mask=mask, other=-float("inf")).to(tl.float32)
            block_max = tl.max(x, axis=0)
            m_new = tl.maximum(m_i, block_max)
            d_i = d_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
            m_i = m_new
        row_lse = m_i + tl.log(d_i)
        tgt = tl.load(targets_ptr + row)
        picked = tl.load(row_start + tgt).to(tl.float32)
        tl.store(lse_ptr + row, row_lse)
        tl.store(losses_ptr + row, row_lse - picked)

    @triton.jit
    def _triton_ce_bwd_dlogits_inplace_kernel(
        logits_ptr,
        targets_ptr,
        lse_ptr,
        scale_ptr,
        stride_row,
        n_cols,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_start = logits_ptr + row * stride_row
        row_lse = tl.load(lse_ptr + row).to(tl.float32)
        tgt = tl.load(targets_ptr + row)
        scale = tl.load(scale_ptr).to(tl.float32)
        for col_off in range(0, n_cols, BLOCK_V):
            cols = col_off + tl.arange(0, BLOCK_V)
            mask = cols < n_cols
            x = tl.load(row_start + cols, mask=mask, other=-float("inf")).to(tl.float32)
            probs = tl.exp(x - row_lse)
            ind = tl.where(cols == tgt, 1.0, 0.0)
            dval = (probs - ind) * scale
            tl.store(row_start + cols, dval, mask=mask)

    @triton.jit
    def _triton_hyper_rms_inv_kernel(
        x_ptr,
        inv_rms_ptr,
        stride_row,
        hidden_dim,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        base = x_ptr + row * stride_row
        acc = 0.0
        for off in range(0, hidden_dim, BLOCK_H):
            cols = off + tl.arange(0, BLOCK_H)
            mask = cols < hidden_dim
            vals = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(vals * vals, axis=0)
        mean_sq = acc / hidden_dim
        tl.store(inv_rms_ptr + row, 1.0 / tl.sqrt(mean_sq + eps))

    @triton.jit
    def _triton_hyper_4stream_mix_gate_fwd_kernel(
        s_ptr,
        b_ptr,
        nw_ptr,
        mw_ptr,
        gl_ptr,
        inv_rms_ptr,
        out_ptr,
        hidden_dim,
        BLOCK_H: tl.constexpr,
    ):
        tok = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < hidden_dim

        tok_base = tok * 4 * hidden_dim
        s0 = tl.load(s_ptr + tok_base + 0 * hidden_dim + cols, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_ptr + tok_base + 1 * hidden_dim + cols, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_ptr + tok_base + 2 * hidden_dim + cols, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(s_ptr + tok_base + 3 * hidden_dim + cols, mask=mask, other=0.0).to(tl.float32)

        nw = tl.load(nw_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        b_val = tl.load(b_ptr + tok * hidden_dim + cols, mask=mask, other=0.0).to(tl.float32)
        act_b = b_val * tl.sigmoid(b_val)

        r0 = tl.load(inv_rms_ptr + tok * 4 + 0).to(tl.float32)
        r1 = tl.load(inv_rms_ptr + tok * 4 + 1).to(tl.float32)
        r2 = tl.load(inv_rms_ptr + tok * 4 + 2).to(tl.float32)
        r3 = tl.load(inv_rms_ptr + tok * 4 + 3).to(tl.float32)

        n0 = s0 * r0 * nw
        n1 = s1 * r1 * nw
        n2 = s2 * r2 * nw
        n3 = s3 * r3 * nw

        m00 = tl.load(mw_ptr + 0).to(tl.float32)
        m01 = tl.load(mw_ptr + 1).to(tl.float32)
        m02 = tl.load(mw_ptr + 2).to(tl.float32)
        m03 = tl.load(mw_ptr + 3).to(tl.float32)
        m10 = tl.load(mw_ptr + 4).to(tl.float32)
        m11 = tl.load(mw_ptr + 5).to(tl.float32)
        m12 = tl.load(mw_ptr + 6).to(tl.float32)
        m13 = tl.load(mw_ptr + 7).to(tl.float32)
        m20 = tl.load(mw_ptr + 8).to(tl.float32)
        m21 = tl.load(mw_ptr + 9).to(tl.float32)
        m22 = tl.load(mw_ptr + 10).to(tl.float32)
        m23 = tl.load(mw_ptr + 11).to(tl.float32)
        m30 = tl.load(mw_ptr + 12).to(tl.float32)
        m31 = tl.load(mw_ptr + 13).to(tl.float32)
        m32 = tl.load(mw_ptr + 14).to(tl.float32)
        m33 = tl.load(mw_ptr + 15).to(tl.float32)

        g0 = tl.sigmoid(tl.load(gl_ptr + 0).to(tl.float32))
        g1 = tl.sigmoid(tl.load(gl_ptr + 1).to(tl.float32))
        g2 = tl.sigmoid(tl.load(gl_ptr + 2).to(tl.float32))
        g3 = tl.sigmoid(tl.load(gl_ptr + 3).to(tl.float32))

        o0 = s0 + (n0 * m00 + n1 * m10 + n2 * m20 + n3 * m30) + g0 * act_b
        o1 = s1 + (n0 * m01 + n1 * m11 + n2 * m21 + n3 * m31) + g1 * act_b
        o2 = s2 + (n0 * m02 + n1 * m12 + n2 * m22 + n3 * m32) + g2 * act_b
        o3 = s3 + (n0 * m03 + n1 * m13 + n2 * m23 + n3 * m33) + g3 * act_b

        tl.store(out_ptr + tok_base + 0 * hidden_dim + cols, o0, mask=mask)
        tl.store(out_ptr + tok_base + 1 * hidden_dim + cols, o1, mask=mask)
        tl.store(out_ptr + tok_base + 2 * hidden_dim + cols, o2, mask=mask)
        tl.store(out_ptr + tok_base + 3 * hidden_dim + cols, o3, mask=mask)

    @triton.jit
    def _triton_swiglu_fwd_kernel(
        gate_up_ptr,
        out_ptr,
        stride_gu_row,
        stride_out_row,
        inter_dim,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = cols < inter_dim
        gu_base = gate_up_ptr + row * stride_gu_row
        g = tl.load(gu_base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_base + inter_dim + cols, mask=mask, other=0.0).to(tl.float32)
        silu_g = (g * tl.sigmoid(g)).to(gate_up_ptr.dtype.element_ty).to(tl.float32)
        val = silu_g * u
        tl.store(out_ptr + row * stride_out_row + cols, val, mask=mask)

    @triton.jit
    def _triton_swiglu_bwd_kernel(
        dout_ptr,
        gate_up_ptr,
        dgate_up_ptr,
        stride_dout_row,
        stride_gu_row,
        stride_dgu_row,
        inter_dim,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = cols < inter_dim
        elem_ty = gate_up_ptr.dtype.element_ty
        dy = tl.load(dout_ptr + row * stride_dout_row + cols, mask=mask, other=0.0).to(tl.float32)
        gu_base = gate_up_ptr + row * stride_gu_row
        g = tl.load(gu_base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_base + inter_dim + cols, mask=mask, other=0.0).to(tl.float32)
        sig_g = tl.sigmoid(g)
        silu_g = (g * sig_g).to(elem_ty).to(tl.float32)
        du = (dy * silu_g).to(elem_ty)
        dsilu = (dy * u).to(elem_ty).to(tl.float32)
        dg = (dsilu * (sig_g * (1.0 + g * (1.0 - sig_g)))).to(elem_ty)
        dgu_base = dgate_up_ptr + row * stride_dgu_row
        tl.store(dgu_base + cols, dg, mask=mask)
        tl.store(dgu_base + inter_dim + cols, du, mask=mask)

    @triton.jit
    def _triton_qwen4_grouped_rmsnorm_1pw_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        inv_rms_ptr,
        hidden_dim,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        row_stream = tl.program_id(0)
        tok = row_stream // 4
        stream = row_stream % 4
        base_off = row_stream * hidden_dim
        w_base_off = stream * hidden_dim

        acc = 0.0
        for off in range(0, hidden_dim, BLOCK_H):
            cols = off + tl.arange(0, BLOCK_H)
            mask = cols < hidden_dim
            vals = tl.load(x_ptr + base_off + cols, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(vals * vals, axis=0)
        r = 1.0 / tl.sqrt(acc / hidden_dim + eps)
        tl.store(inv_rms_ptr + tok * 4 + stream, r)

        for off in range(0, hidden_dim, BLOCK_H):
            cols = off + tl.arange(0, BLOCK_H)
            mask = cols < hidden_dim
            vals = tl.load(x_ptr + base_off + cols, mask=mask, other=0.0).to(tl.float32)
            w_val = tl.load(w_ptr + w_base_off + cols, mask=mask, other=0.0).to(tl.float32)
            out_val = vals * r * (1.0 + w_val)
            tl.store(y_ptr + base_off + cols, out_val, mask=mask)

    @triton.jit
    def _triton_qwen4_4stream_sig_mean_fwd_kernel(
        up_logits_ptr,
        normed_ptr,
        out_ptr,
        hidden_dim,
        BLOCK_H: tl.constexpr,
    ):
        tok = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < hidden_dim
        elem_ty = normed_ptr.dtype.element_ty
        base = tok * 4 * hidden_dim

        q0 = tl.load(up_logits_ptr + base + 0 * hidden_dim + cols, mask=mask, other=0.0).to(tl.float32)
        q1 = tl.load(up_logits_ptr + base + 1 * hidden_dim + cols, mask=mask, other=0.0).to(tl.float32)
        q2 = tl.load(up_logits_ptr + base + 2 * hidden_dim + cols, mask=mask, other=0.0).to(tl.float32)
        q3 = tl.load(up_logits_ptr + base + 3 * hidden_dim + cols, mask=mask, other=0.0).to(tl.float32)

        y0 = tl.load(normed_ptr + base + 0 * hidden_dim + cols, mask=mask, other=0.0).to(tl.float32)
        y1 = tl.load(normed_ptr + base + 1 * hidden_dim + cols, mask=mask, other=0.0).to(tl.float32)
        y2 = tl.load(normed_ptr + base + 2 * hidden_dim + cols, mask=mask, other=0.0).to(tl.float32)
        y3 = tl.load(normed_ptr + base + 3 * hidden_dim + cols, mask=mask, other=0.0).to(tl.float32)

        m0 = tl.sigmoid(q0).to(elem_ty).to(tl.float32)
        m1 = tl.sigmoid(q1).to(elem_ty).to(tl.float32)
        m2 = tl.sigmoid(q2).to(elem_ty).to(tl.float32)
        m3 = tl.sigmoid(q3).to(elem_ty).to(tl.float32)

        p0 = (m0 * y0).to(elem_ty).to(tl.float32)
        p1 = (m1 * y1).to(elem_ty).to(tl.float32)
        p2 = (m2 * y2).to(elem_ty).to(tl.float32)
        p3 = (m3 * y3).to(elem_ty).to(tl.float32)

        mean_val = 0.25 * (p0 + p1 + p2 + p3)
        tl.store(out_ptr + tok * hidden_dim + cols, mean_val, mask=mask)

    @triton.jit
    def _triton_qwen4_4stream_sig_mean_bwd_kernel(
        dmixed_ptr,
        up_logits_ptr,
        normed_ptr,
        dup_logits_ptr,
        dnormed_mix_ptr,
        hidden_dim,
        BLOCK_H: tl.constexpr,
    ):
        tok = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < hidden_dim
        elem_ty = normed_ptr.dtype.element_ty
        base = tok * 4 * hidden_dim

        g = 0.25 * tl.load(dmixed_ptr + tok * hidden_dim + cols, mask=mask, other=0.0).to(tl.float32)

        for stream in tl.static_range(0, 4):
            off = base + stream * hidden_dim + cols
            q_val = tl.load(up_logits_ptr + off, mask=mask, other=0.0).to(tl.float32)
            y_val = tl.load(normed_ptr + off, mask=mask, other=0.0).to(tl.float32)
            sig_f = tl.sigmoid(q_val)
            sig_dt = sig_f.to(elem_ty).to(tl.float32)
            dy_val = (g * sig_dt).to(elem_ty)
            dm_val = (g * y_val).to(elem_ty).to(tl.float32)
            dq_val = (dm_val * sig_f * (1.0 - sig_f)).to(elem_ty)
            tl.store(dnormed_mix_ptr + off, dy_val, mask=mask)
            tl.store(dup_logits_ptr + off, dq_val, mask=mask)


# ---------------------------------------------------------------------------
# 1. SupervisedChunkedCrossEntropy
# ---------------------------------------------------------------------------


class _SupervisedChunkedCEFn(torch.autograd.Function):
    """Chunked FP32 log-softmax cross-entropy over pre-compacted supervised tokens."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_valid: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets_valid: torch.Tensor,
        chunk_rows: int = 4096,
    ) -> torch.Tensor:
        h_contig = hidden_valid.contiguous()
        w_contig = weight.contiguous()
        b_contig = bias.contiguous() if bias is not None else None
        t_contig = targets_valid.contiguous()

        n_rows = h_contig.shape[0]
        vocab_size = w_contig.shape[0]
        losses = torch.empty(n_rows, device=h_contig.device, dtype=torch.float32)
        lse = torch.empty(n_rows, device=h_contig.device, dtype=torch.float32)

        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            # Execute lm_head chunk GEMM in native Tensor-Core dtype (BF16 on GPU, FP32 on CPU)
            h_chunk = h_contig[start:end]
            logits_chunk = F.linear(h_chunk, w_contig, b_contig)
            t_chunk = t_contig[start:end]

            if HAS_TRITON and logits_chunk.is_cuda:
                c_rows = end - start
                with torch.cuda.device(logits_chunk.device):
                    _triton_online_lse_nll_fwd_kernel[(c_rows,)](
                        logits_chunk,
                        t_chunk,
                        losses[start:end],
                        lse[start:end],
                        logits_chunk.stride(0),
                        vocab_size,
                        BLOCK_V=2048,
                        num_warps=8,
                    )
            else:
                logits_f = logits_chunk.float()
                lse_chunk = torch.logsumexp(logits_f, dim=-1)
                picked = logits_f.gather(1, t_chunk.unsqueeze(1)).squeeze(1)
                losses[start:end] = lse_chunk - picked
                lse[start:end] = lse_chunk

        empty_bias = torch.empty(0, device=h_contig.device, dtype=h_contig.dtype)
        ctx.save_for_backward(
            h_contig,
            w_contig,
            b_contig if b_contig is not None else empty_bias,
            t_contig,
            lse,
        )
        ctx.has_bias = b_contig is not None
        ctx.chunk_rows = int(chunk_rows)
        ctx.weight_requires_grad = bool(weight.requires_grad)
        ctx.bias_requires_grad = bool(bias is not None and bias.requires_grad)
        return losses.mean()

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, None, None]:
        h_contig, w_contig, b_or_empty, t_contig, lse = ctx.saved_tensors
        n_rows = h_contig.shape[0]
        vocab_size = w_contig.shape[0]
        scale = grad_out.float() / float(n_rows)

        b_native = b_or_empty if ctx.has_bias else None

        grad_h = torch.empty_like(h_contig)
        grad_w = (
            torch.zeros_like(w_contig, dtype=torch.float32)
            if ctx.weight_requires_grad
            else None
        )
        grad_b = (
            torch.zeros_like(b_or_empty, dtype=torch.float32)
            if ctx.bias_requires_grad
            else None
        )

        for start in range(0, n_rows, ctx.chunk_rows):
            end = min(start + ctx.chunk_rows, n_rows)
            h_chunk = h_contig[start:end]
            logits_chunk = F.linear(h_chunk, w_contig, b_native)
            t_chunk = t_contig[start:end]

            if HAS_TRITON and logits_chunk.is_cuda:
                c_rows = end - start
                if grad_b is not None:
                    # Preserve FP32 dlogits sum for bias grad before BF16 cast
                    logits_f = logits_chunk.float()
                    probs = torch.exp(logits_f - lse[start:end].unsqueeze(1))
                    neg_one = torch.full(
                        (c_rows, 1),
                        -1.0,
                        device=probs.device,
                        dtype=torch.float32,
                    )
                    probs.scatter_add_(1, t_chunk.unsqueeze(1), neg_one)
                    dlogits_f = probs * scale
                    grad_b.add_(dlogits_f.sum(dim=0))
                    dlogits_native = dlogits_f.to(h_contig.dtype)
                else:
                    with torch.cuda.device(logits_chunk.device):
                        _triton_ce_bwd_dlogits_inplace_kernel[(c_rows,)](
                            logits_chunk,
                            t_chunk,
                            lse[start:end],
                            scale,
                            logits_chunk.stride(0),
                            vocab_size,
                            BLOCK_V=2048,
                            num_warps=8,
                        )
                    dlogits_native = logits_chunk
            else:
                logits_f = logits_chunk.float()
                probs = torch.exp(logits_f - lse[start:end].unsqueeze(1))
                neg_one = torch.full(
                    (end - start, 1),
                    -1.0,
                    device=probs.device,
                    dtype=torch.float32,
                )
                probs.scatter_add_(1, t_chunk.unsqueeze(1), neg_one)
                dlogits_f = probs * scale
                if grad_b is not None:
                    grad_b.add_(dlogits_f.sum(dim=0))
                dlogits_native = dlogits_f.to(h_contig.dtype)

            grad_h[start:end] = dlogits_native.matmul(w_contig)
            if grad_w is not None:
                grad_w.add_(dlogits_native.transpose(0, 1).matmul(h_chunk).float())

        return (
            grad_h,
            grad_w.to(w_contig.dtype) if grad_w is not None else None,
            grad_b.to(b_or_empty.dtype) if grad_b is not None else None,
            None,
            None,
        )


class SupervisedChunkedCrossEntropy(nn.Module):
    """Filters `shift_labels != -100` before `lm_head` and computes chunked FP32 CE."""

    def __init__(self, chunk_rows: int = 4096, ignore_index: int = -100) -> None:
        super().__init__()
        self.chunk_rows = int(chunk_rows)
        self.ignore_index = int(ignore_index)
        self.enabled: bool = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: nn.Linear,
        labels: torch.Tensor,
        *,
        return_logits: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if labels.device != hidden_states.device:
            labels = labels.to(hidden_states.device)
        shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_labels = labels[..., 1:].reshape(-1)
        valid_mask = shift_labels != self.ignore_index
        valid_count = int(valid_mask.sum().item())

        if valid_count == 0:
            zero_loss = (shift_hidden.sum() * 0.0 + lm_head.weight.sum() * 0.0).float()
            if lm_head.bias is not None:
                zero_loss = zero_loss + (lm_head.bias.sum() * 0.0).float()
            empty_logits = (
                shift_hidden.new_empty((0, lm_head.weight.shape[0]), dtype=torch.float32)
                if return_logits
                else None
            )
            return zero_loss, empty_logits

        if not self.enabled:
            full_logits = lm_head(hidden_states)
            shift_logits = full_logits[..., :-1, :].reshape(-1, full_logits.shape[-1]).float()
            loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=self.ignore_index)
            return loss, (full_logits if return_logits else None)

        hidden_valid = shift_hidden[valid_mask]
        targets_valid = shift_labels[valid_mask]
        loss = _SupervisedChunkedCEFn.apply(
            hidden_valid,
            lm_head.weight,
            lm_head.bias,
            targets_valid,
            self.chunk_rows,
        )
        sup_logits: torch.Tensor | None = None
        if return_logits:
            with torch.no_grad():
                sup_chunks: list[torch.Tensor] = []
                for start in range(0, hidden_valid.shape[0], self.chunk_rows):
                    end = min(start + self.chunk_rows, hidden_valid.shape[0])
                    sup_chunks.append(
                        F.linear(
                            hidden_valid[start:end],
                            lm_head.weight,
                            lm_head.bias,
                        ).float()
                    )
                sup_logits = torch.cat(sup_chunks, dim=0)
        return loss, sup_logits


# ---------------------------------------------------------------------------
# 2. FusedHyperConnectionGatedResidual
# ---------------------------------------------------------------------------


class _FusedHyperConnectionFn(torch.autograd.Function):
    """Fused 4-stream RMSNorm + stream mixing + SiLU/Sigmoid residual injection."""

    @staticmethod
    def forward(
        ctx: Any,
        streams: torch.Tensor,
        branch_out: torch.Tensor,
        norm_weight: torch.Tensor,
        mix_weight: torch.Tensor,
        gate_logits: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        # Normalize non-contiguous views (`lda = 2*N` Hopper wgmma safety)
        s_c = streams.contiguous()
        b_c = branch_out.contiguous()
        nw_c = norm_weight.contiguous()
        mw_c = mix_weight.contiguous()
        gl_c = gate_logits.contiguous()

        hidden_dim = s_c.shape[-1]
        num_streams = s_c.shape[-2]

        if HAS_TRITON and s_c.is_cuda:
            flat_s = s_c.view(-1, hidden_dim)
            inv_rms_flat = torch.empty(flat_s.shape[0], device=s_c.device, dtype=torch.float32)
            block_rms = min(1024, max(32, 1 << (hidden_dim - 1).bit_length()))
            with torch.cuda.device(s_c.device):
                _triton_hyper_rms_inv_kernel[(flat_s.shape[0],)](
                    flat_s,
                    inv_rms_flat,
                    flat_s.stride(0),
                    hidden_dim,
                    eps,
                    BLOCK_H=block_rms,
                )
            inv_rms = inv_rms_flat.view(*s_c.shape[:-1], 1)
            if num_streams == 4:
                n_tokens = flat_s.shape[0] // 4
                out_c = torch.empty_like(s_c)
                block_mix = 256 if hidden_dim >= 256 else 64
                grid_h = (hidden_dim + block_mix - 1) // block_mix
                with torch.cuda.device(s_c.device):
                    _triton_hyper_4stream_mix_gate_fwd_kernel[(n_tokens, grid_h)](
                        s_c.view(-1),
                        b_c.view(-1),
                        nw_c,
                        mw_c.contiguous().view(-1),
                        gl_c.view(-1),
                        inv_rms_flat,
                        out_c.view(-1),
                        hidden_dim,
                        BLOCK_H=block_mix,
                    )
                ctx.save_for_backward(s_c, b_c, nw_c, mw_c, gl_c, inv_rms)
                return out_c
            s_f = s_c.float()
        else:
            s_f = s_c.float()
            inv_rms = torch.rsqrt(s_f.pow(2).mean(dim=-1, keepdim=True) + eps)

        s_norm = s_f * inv_rms * nw_c.float()
        mixed = torch.einsum("...mh,mn->...nh", s_norm, mw_c.float())
        act_branch = F.silu(b_c.float())
        gates = torch.sigmoid(gl_c.float())
        gate_shape = (*([1] * (s_f.ndim - 2)), num_streams, 1)
        out_f = s_f + mixed + gates.view(*gate_shape) * act_branch.unsqueeze(-2)

        # Save only compact `inv_rms` ([..., M, 1]) rather than 4x full [..., M, H] FP32 tensors
        ctx.save_for_backward(s_c, b_c, nw_c, mw_c, gl_c, inv_rms)
        return out_f.to(s_c.dtype)

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        s_c, b_c, nw_c, mw_c, gl_c, inv_rms = ctx.saved_tensors
        dy = grad_out.contiguous().float()
        s_f = s_c.float()
        b_f = b_c.float()
        nw_f = nw_c.float()
        mw_f = mw_c.float()
        gl_f = gl_c.float()

        num_streams = s_f.shape[-2]
        hidden_dim = s_f.shape[-1]
        gate_shape = (*([1] * (s_f.ndim - 2)), num_streams, 1)

        gates = torch.sigmoid(gl_f)
        sig_b = torch.sigmoid(b_f)
        act_branch = b_f * sig_b

        reduce_dims = (*range(dy.ndim - 2), dy.ndim - 1)
        dgates = (dy * act_branch.unsqueeze(-2)).sum(dim=reduce_dims)
        dgate_logits = dgates * gates * (1.0 - gates)

        dact_branch = (dy * gates.view(*gate_shape)).sum(dim=-2)
        dbranch_out = dact_branch * (sig_b * (1.0 + b_f * (1.0 - sig_b)))

        u = s_f * inv_rms
        s_norm = u * nw_f
        s_norm_flat = s_norm.reshape(-1, num_streams, hidden_dim)
        dy_flat = dy.reshape(-1, num_streams, hidden_dim)
        dmix_weight = torch.einsum("lmh,lnh->mn", s_norm_flat, dy_flat)

        ds_norm = torch.einsum("...nh,mn->...mh", dy, mw_f)
        dnorm_weight = (ds_norm * u).reshape(-1, hidden_dim).sum(dim=0)

        du = ds_norm * nw_f
        ds_rms = inv_rms * (du - u * (du * u).mean(dim=-1, keepdim=True))
        dstreams = dy + ds_rms

        return (
            dstreams.to(s_c.dtype),
            dbranch_out.to(b_c.dtype),
            dnorm_weight.to(nw_c.dtype),
            dmix_weight.to(mw_c.dtype),
            dgate_logits.to(gl_c.dtype),
            None,
        )


class FusedHyperConnectionGatedResidual(nn.Module):
    """4-stream Hyper-Connection gated residual module with toggleable fusion."""

    def __init__(
        self,
        hidden_size: int,
        num_streams: int = 4,
        eps: float = 1e-6,
        fused: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_streams = int(num_streams)
        self.eps = float(eps)
        self.enabled = bool(fused)

        self.norm_weight = nn.Parameter(torch.ones(self.hidden_size))
        eye_mix = torch.eye(self.num_streams) * 0.25
        self.mix_weight = nn.Parameter(eye_mix)
        self.gate_logits = nn.Parameter(torch.zeros(self.num_streams))

    def forward(self, streams: torch.Tensor, branch_out: torch.Tensor) -> torch.Tensor:
        if self.enabled:
            return _FusedHyperConnectionFn.apply(
                streams,
                branch_out,
                self.norm_weight,
                self.mix_weight,
                self.gate_logits,
                self.eps,
            )

        # Unpatched eager baseline (materializes intermediate FP32 4-stream tensors + contiguous copies)
        s_fp32 = streams.float().contiguous()
        var = s_fp32.pow(2).mean(dim=-1, keepdim=True)
        s_norm = (s_fp32 * torch.rsqrt(var + self.eps) * self.norm_weight.float()).contiguous()
        s_t = s_norm.transpose(-1, -2).contiguous()
        mixed = torch.matmul(s_t, self.mix_weight.float()).transpose(-1, -2).contiguous()
        gates = torch.sigmoid(self.gate_logits.float()).view(
            *([1] * (streams.ndim - 2)),
            self.num_streams,
            1,
        )
        act_b = F.silu(branch_out.float()).unsqueeze(-2)
        out = s_fp32 + mixed + gates * act_b
        return out.to(streams.dtype)


# ---------------------------------------------------------------------------
# 3. FusedInplaceLoraLinear & GroupedExpertMoEDispatch
# ---------------------------------------------------------------------------


class _FusedInplaceLoraFn(torch.autograd.Function):
    """Fuses base linear + scaled low-rank LoRA accumulation in-place via `addmm_`."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        orig_shape = x_c.shape
        in_dim = orig_shape[-1]
        x_2d = x_c.view(-1, in_dim)

        out_2d = F.linear(x_2d, weight, bias)
        if dropout_p > 0.0 and training:
            # Draw identical RNG uniform mask to standard F.dropout(x, p, training=True)
            keep_mask = F.dropout(
                torch.ones_like(x_2d),
                p=dropout_p,
                training=True,
            )
            x_drop = x_2d * keep_mask
        else:
            keep_mask = torch.empty(0, device=x_c.device, dtype=x_c.dtype)
            x_drop = x_2d

        low_rank = x_drop.matmul(lora_a.t())
        lora_delta = low_rank.matmul(lora_b.t())
        lora_delta.mul_(scaling)
        out_2d.add_(lora_delta)

        empty_bias = torch.empty(0, device=x_c.device, dtype=x_c.dtype)
        ctx.save_for_backward(
            x_2d,
            weight,
            bias if bias is not None else empty_bias,
            lora_a,
            lora_b,
            low_rank,
            keep_mask,
        )
        ctx.scaling = float(scaling)
        ctx.has_bias = bias is not None
        ctx.used_dropout = dropout_p > 0.0 and training
        ctx.orig_shape = orig_shape
        ctx.weight_requires_grad = bool(weight.requires_grad)
        ctx.bias_requires_grad = bool(bias is not None and bias.requires_grad)
        return out_2d.view(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        None,
        None,
        None,
    ]:
        x_2d, weight, bias_or_empty, lora_a, lora_b, low_rank, keep_mask = ctx.saved_tensors
        dy_2d = grad_out.contiguous().view(-1, weight.shape[0])
        x_drop = x_2d * keep_mask if ctx.used_dropout else x_2d

        # Execute backward GEMMs in native Tensor-Core dtype (BF16 on GPU, FP32 on CPU)
        d_scaled = dy_2d * ctx.scaling
        grad_lora_b = d_scaled.t().matmul(low_rank)
        d_low_rank = d_scaled.matmul(lora_b)
        grad_lora_a = d_low_rank.t().matmul(x_drop)

        dx_lora = d_low_rank.matmul(lora_a)
        if ctx.used_dropout:
            dx_lora = dx_lora * keep_mask

        dx_base = dy_2d.matmul(weight)
        grad_x = (dx_base + dx_lora).to(x_2d.dtype).view(*ctx.orig_shape)

        grad_weight = dy_2d.t().matmul(x_2d).to(weight.dtype) if ctx.weight_requires_grad else None
        grad_bias = dy_2d.float().sum(dim=0).to(bias_or_empty.dtype) if ctx.bias_requires_grad else None

        return (
            grad_x,
            grad_weight,
            grad_bias,
            grad_lora_a.to(lora_a.dtype),
            grad_lora_b.to(lora_b.dtype),
            None,
            None,
            None,
        )


class FusedInplaceLoraLinear(nn.Module):
    """Linear layer with frozen base weight and toggleable in-place `addmm_` LoRA."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        bias: bool = False,
        fused: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.r = int(r)
        self.scaling = float(lora_alpha) / float(max(r, 1))
        self.dropout_p = float(lora_dropout)
        self.enabled = bool(fused)
        self._autohalo_fused_lora = bool(fused)

        self.weight = nn.Parameter(torch.empty(out_features, in_features), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False) if bias else None
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.empty(out_features, r))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.normal_(self.lora_B, mean=0.0, std=0.02)

    def set_fused(self, flag: bool) -> None:
        self.enabled = bool(flag)
        self._autohalo_fused_lora = bool(flag)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.enabled:
            return _FusedInplaceLoraFn.apply(
                x,
                self.weight,
                self.bias,
                self.lora_A,
                self.lora_B,
                self.scaling,
                self.dropout_p,
                self.training,
            )

        # Unpatched eager baseline (separate base out + dropout + 2 matmuls + mul + out-of-place add)
        base_out = F.linear(x, self.weight, self.bias)
        if self.dropout_p > 0.0 and self.training:
            keep = F.dropout(torch.ones_like(x), p=self.dropout_p, training=True)
            x_d = x * keep
        else:
            x_d = x
        lora_h = F.linear(x_d, self.lora_A)
        lora_out = F.linear(lora_h, self.lora_B) * self.scaling
        return base_out + lora_out


class Qwen4MoeExpertMLP(nn.Module):
    """Single SwiGLU MoE expert with LoRA-equipped projections."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        lora_r: int = 4,
        lora_alpha: float = 8.0,
        lora_dropout: float = 0.0,
        fused_lora: bool = False,
    ) -> None:
        super().__init__()
        self.gate_proj = FusedInplaceLoraLinear(
            hidden_size,
            intermediate_size,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            fused=fused_lora,
        )
        self.up_proj = FusedInplaceLoraLinear(
            hidden_size,
            intermediate_size,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            fused=fused_lora,
        )
        self.down_proj = FusedInplaceLoraLinear(
            intermediate_size,
            hidden_size,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            fused=fused_lora,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _FusedSwiGLUFn(torch.autograd.Function):
    """Fused SwiGLU `silu(gate) * up` over `[..., 2 * inter_dim]` combined projection."""

    @staticmethod
    def forward(ctx: Any, gate_up: torch.Tensor) -> torch.Tensor:
        orig_shape = gate_up.shape
        inter_dim = orig_shape[-1] // 2
        gu_2d = gate_up.reshape(-1, 2 * inter_dim)
        n_rows = gu_2d.shape[0]

        if HAS_TRITON and gu_2d.is_cuda:
            out_2d = torch.empty((n_rows, inter_dim), device=gu_2d.device, dtype=gu_2d.dtype)
            block_i = 256 if inter_dim >= 256 else 64
            grid_i = (inter_dim + block_i - 1) // block_i
            with torch.cuda.device(gu_2d.device):
                _triton_swiglu_fwd_kernel[(n_rows, grid_i)](
                    gu_2d,
                    out_2d,
                    gu_2d.stride(0),
                    out_2d.stride(0),
                    inter_dim,
                    BLOCK_I=block_i,
                )
        else:
            g_part = gu_2d[:, :inter_dim]
            u_part = gu_2d[:, inter_dim:]
            out_2d = F.silu(g_part) * u_part

        ctx.save_for_backward(gu_2d)
        ctx.orig_prefix = orig_shape[:-1]
        ctx.inter_dim = inter_dim
        return out_2d.view(*orig_shape[:-1], inter_dim)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
        (gu_2d,) = ctx.saved_tensors
        inter_dim = ctx.inter_dim
        dy_2d = grad_out.contiguous().view(-1, inter_dim)
        n_rows = dy_2d.shape[0]

        if HAS_TRITON and gu_2d.is_cuda:
            dgu_2d = torch.empty_like(gu_2d)
            block_i = 256 if inter_dim >= 256 else 64
            grid_i = (inter_dim + block_i - 1) // block_i
            with torch.cuda.device(gu_2d.device):
                _triton_swiglu_bwd_kernel[(n_rows, grid_i)](
                    dy_2d,
                    gu_2d,
                    dgu_2d,
                    dy_2d.stride(0),
                    gu_2d.stride(0),
                    dgu_2d.stride(0),
                    inter_dim,
                    BLOCK_I=block_i,
                )
        else:
            g_native = gu_2d[:, :inter_dim]
            u_native = gu_2d[:, inter_dim:]
            silu_native = F.silu(g_native)
            du_native = dy_2d * silu_native
            dsilu_f = (dy_2d * u_native).float()
            g_f = g_native.float()
            sig_g = torch.sigmoid(g_f)
            dg_native = (dsilu_f * (sig_g * (1.0 + g_f * (1.0 - sig_g)))).to(gu_2d.dtype)
            dgu_2d = torch.cat([dg_native, du_native], dim=-1)

        return dgu_2d.view(*ctx.orig_prefix, 2 * inter_dim)


class _BijectiveExpertGatherFn(torch.autograd.Function):
    """Atomic-free bijective token->expert gather and deterministic reverse-order grad reduction."""

    @staticmethod
    def forward(
        ctx: Any,
        chunk_x: torch.Tensor,
        perm: torch.Tensor,
        inv_perm: torch.Tensor,
        top_k: int,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = chunk_x.shape
        expanded = chunk_x.unsqueeze(1).expand(num_tokens, top_k, hidden_dim).reshape(-1, hidden_dim)
        grouped_x = expanded.index_select(0, perm)
        ctx.save_for_backward(inv_perm)
        ctx.num_tokens = num_tokens
        ctx.top_k = top_k
        ctx.hidden_dim = hidden_dim
        return grouped_x

    @staticmethod
    def backward(
        ctx: Any,
        grad_grouped_x: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None]:
        (inv_perm,) = ctx.saved_tensors
        unperm_grad = grad_grouped_x.contiguous().index_select(0, inv_perm).view(
            ctx.num_tokens,
            ctx.top_k,
            ctx.hidden_dim,
        )
        # Deterministic reverse-slot summation matching reverse-autograd accumulation order
        grad_x = unperm_grad[:, ctx.top_k - 1, :]
        for k_idx in range(ctx.top_k - 2, -1, -1):
            grad_x = grad_x + unperm_grad[:, k_idx, :]
        return grad_x, None, None, None


class _BijectiveExpertScatterFn(torch.autograd.Function):
    """Atomic-free bijective expert->token unpermute and deterministic ascending-slot sum."""

    @staticmethod
    def forward(
        ctx: Any,
        weighted_out: torch.Tensor,
        perm: torch.Tensor,
        inv_perm: torch.Tensor,
        num_tokens: int,
        top_k: int,
    ) -> torch.Tensor:
        hidden_dim = weighted_out.shape[-1]
        unperm = weighted_out.index_select(0, inv_perm).view(num_tokens, top_k, hidden_dim)
        accum = unperm[:, 0, :]
        for k_idx in range(1, top_k):
            accum = accum + unperm[:, k_idx, :]
        ctx.save_for_backward(perm)
        ctx.top_k = top_k
        return accum

    @staticmethod
    def backward(
        ctx: Any,
        grad_accum: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None, None]:
        (perm,) = ctx.saved_tensors
        num_tokens, hidden_dim = grad_accum.shape
        expanded_dy = grad_accum.unsqueeze(1).expand(num_tokens, ctx.top_k, hidden_dim).reshape(-1, hidden_dim)
        grad_weighted = expanded_dy.index_select(0, perm)
        return grad_weighted, None, None, None, None


def _detect_tuple_return(fn: Any) -> bool:
    """Detect whether an MoE block `forward` returns `(hidden_states, router_logits)`."""
    try:
        import ast
        import inspect
        import textwrap

        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        for sub in ast.walk(tree):
            if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Tuple) and len(sub.value.elts) == 2:
                return True
    except Exception:
        pass
    return False


def compute_moe_router_topk(
    gate: nn.Module,
    flat_x: torch.Tensor,
    top_k: int,
    *,
    norm_topk_prob: bool = True,
    fp32_router: bool = True,
    tie_consistent_topk: bool = True,
    tie_eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate MoE router probabilities and top-k expert indices without BF16 tie drift.

    Stock Hugging Face `Qwen3MoeSparseMoeBlock` computes `self.gate(hidden_states)` in
    `BF16` (`7`-bit mantissa) *before* upcasting to `FP32` for `softmax`, quantizing
    128 expert logits onto a coarse `BF16` grid (~6-7% exact ties right at the `k=8`
    cutoff) and passing them to CUDA `torch.topk` (whose tie-breaking order across equal
    values is unspecified and batch-shape dependent).

    When `fp32_router=True`, the tiny `[T, H] @ [H, E]` router projection executes
    directly in IEEE `FP32` (`0` persistent HBM overhead), and `tie_consistent_topk=True`
    uses `torch.sort(..., descending=True, stable=True)` to enforce deterministic
    lexicographic `(prob DESC, expert_id ASC)` tie-breaking across CPU and CUDA.
    """
    if fp32_router and hasattr(gate, "weight") and isinstance(gate.weight, torch.Tensor):
        gate_bias = getattr(gate, "bias", None)
        bias_f = gate_bias.float() if isinstance(gate_bias, torch.Tensor) else None
        router_logits_f = F.linear(flat_x.float(), gate.weight.float(), bias_f)
        router_logits_out = router_logits_f.to(flat_x.dtype)
    else:
        raw_out = gate(flat_x)
        router_logits_raw = raw_out[0] if isinstance(raw_out, tuple) else raw_out
        router_logits_f = router_logits_raw.float()
        router_logits_out = router_logits_raw

    if tie_eps > 0.0:
        num_exp = router_logits_f.shape[-1]
        monotone_break = (
            torch.arange(num_exp, device=router_logits_f.device, dtype=torch.float32)
            * (-float(tie_eps) / float(max(num_exp, 1)))
        )
        routing_logits_for_prob = router_logits_f + monotone_break.unsqueeze(0)
    else:
        routing_logits_for_prob = router_logits_f

    routing_probs = F.softmax(routing_logits_for_prob, dim=-1)
    if tie_consistent_topk:
        sorted_probs, sorted_idx = torch.sort(routing_probs, dim=-1, descending=True, stable=True)
        topk_weights = sorted_probs[:, :top_k]
        topk_idx = sorted_idx[:, :top_k]
    else:
        topk_weights, topk_idx = torch.topk(routing_probs, k=top_k, dim=-1)

    if norm_topk_prob:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    return topk_weights, topk_idx, router_logits_out


def audit_moe_router_tie_rates(
    gate: nn.Module,
    hidden_states: torch.Tensor,
    top_k: int,
) -> dict[str, float | int]:
    """Measure exact `top_k` boundary tie rates under native BF16 vs IEEE FP32 gate projection."""
    with torch.no_grad():
        flat_x = hidden_states.detach().reshape(-1, hidden_states.shape[-1])
        n_tokens = int(flat_x.shape[0])
        gate_bias = getattr(gate, "bias", None)
        if hasattr(gate, "weight") and isinstance(gate.weight, torch.Tensor):
            bf16_logits = F.linear(flat_x, gate.weight, gate_bias if isinstance(gate_bias, torch.Tensor) else None)
        else:
            raw_bf = gate(flat_x)
            bf16_logits = raw_bf[0] if isinstance(raw_bf, tuple) else raw_bf
        sorted_bf16, _ = torch.sort(bf16_logits, dim=-1, descending=True, stable=True)
        bf16_boundary_ties = (
            int((sorted_bf16[:, top_k - 1] == sorted_bf16[:, top_k]).sum().item())
            if sorted_bf16.shape[-1] > top_k
            else 0
        )

        gate_bias = getattr(gate, "bias", None)
        bias_f = gate_bias.float() if isinstance(gate_bias, torch.Tensor) else None
        fp32_logits = F.linear(flat_x.float(), gate.weight.float(), bias_f)
        sorted_fp32, _ = torch.sort(fp32_logits, dim=-1, descending=True, stable=True)
        fp32_boundary_ties = (
            int((sorted_fp32[:, top_k - 1] == sorted_fp32[:, top_k]).sum().item())
            if sorted_fp32.shape[-1] > top_k
            else 0
        )
    return {
        "num_tokens": n_tokens,
        "bf16_boundary_tie_tokens": bf16_boundary_ties,
        "bf16_boundary_tie_frac": bf16_boundary_ties / float(max(n_tokens, 1)),
        "fp32_boundary_tie_tokens": fp32_boundary_ties,
        "fp32_boundary_tie_frac": fp32_boundary_ties / float(max(n_tokens, 1)),
    }


def harden_hf_moe_routers_fp32(
    model: nn.Module,
    *,
    tie_eps: float = 0.0,
) -> int:
    """Install `FP32` tie-consistent router evaluation onto eager HF `SparseMoeBlock` modules.

    Useful when comparing eager Python-loop expert dispatch against `GroupedExpertMoEDispatch`
    under identical IEEE `FP32` tie-consistent routing so kernel GEMM accuracy is isolated
    from stock HF `BF16` router-logit quantization ties.
    """
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        return 0
    count = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not hasattr(mlp, "gate") or not isinstance(getattr(mlp, "experts", None), nn.ModuleList):
            continue
        if hasattr(mlp, "_autohalo_pre_harden_forward"):
            continue
        returns_tuple = _detect_tuple_return(
            getattr(mlp, "_autohalo_moe_patch", None)._orig_forward
            if hasattr(mlp, "_autohalo_moe_patch")
            else mlp.forward
        )

        def _make_hardened_eager_forward(block: nn.Module, ret_tuple: bool) -> Any:
            def _eager_fp32_routed_forward(hidden_states: torch.Tensor) -> Any:
                orig_shape = hidden_states.shape
                hidden_dim = orig_shape[-1]
                flat_x = hidden_states.reshape(-1, hidden_dim)
                top_k_val = int(block.top_k)
                norm_topk = bool(getattr(block, "norm_topk_prob", True))
                rw, sel, router_logits = compute_moe_router_topk(
                    block.gate,
                    flat_x,
                    top_k_val,
                    norm_topk_prob=norm_topk,
                    fp32_router=True,
                    tie_consistent_topk=True,
                    tie_eps=tie_eps,
                )
                rw_dt = rw.to(flat_x.dtype)
                final_h = torch.zeros_like(flat_x)
                num_exp = len(block.experts)
                expert_mask = F.one_hot(sel, num_classes=num_exp).permute(2, 1, 0)
                for exp_idx in range(num_exp):
                    slot_idx, tok_idx = torch.where(expert_mask[exp_idx])
                    if tok_idx.numel() == 0:
                        continue
                    cur = flat_x.index_select(0, tok_idx)
                    out_e = block.experts[exp_idx](cur) * rw_dt[tok_idx, slot_idx, None]
                    final_h.index_add_(0, tok_idx, out_e.to(flat_x.dtype))
                shaped = final_h.view(*orig_shape)
                if ret_tuple:
                    return shaped, router_logits
                return shaped

            return _eager_fp32_routed_forward

        hardened_fn = _make_hardened_eager_forward(mlp, returns_tuple)
        patch_obj = getattr(mlp, "_autohalo_moe_patch", None)
        if isinstance(patch_obj, GroupedExpertMoEDispatch):
            mlp._autohalo_pre_harden_forward = patch_obj._orig_forward  # type: ignore[attr-defined]
            patch_obj._orig_forward = hardened_fn
        else:
            mlp._autohalo_pre_harden_forward = mlp.forward  # type: ignore[attr-defined]
            mlp.forward = hardened_fn  # type: ignore[method-assign]
        count += 1
    return count


class GroupedExpertMoEDispatch:
    """Non-invasive sorted token-grouped MoE dispatcher replacing `for expert_idx in expert_hit:`.

    Patches `moe_block.forward` in-place without adding an intermediate `nn.Module`
    wrapper so `state_dict()` and `named_parameters()` keys remain 100% identical.
    Pre-packs frozen expert weights via zero-copy storage aliasing (`0` extra HBM bytes)
    so active experts execute via skew-bounded heavy-hitter + batched Tensor-Core `bmm`
    and Triton `_FusedSwiGLUFn` with `FP32` tie-consistent top-k routing.
    """

    def __init__(
        self,
        moe_block: nn.Module,
        enabled: bool = True,
        *,
        max_tokens_per_dispatch: int = 12288,
        heavy_expert_token_cap: int = 256,
        checkpoint_dispatch_chunks: bool = True,
        fp32_router: bool = True,
        tie_consistent_topk: bool = True,
        router_tie_eps: float = 0.0,
        returns_router_logits: bool | None = None,
    ) -> None:
        self.moe_block = moe_block
        self.enabled = bool(enabled)
        self.max_tokens_per_dispatch = int(max_tokens_per_dispatch)
        self.heavy_expert_token_cap = int(heavy_expert_token_cap)
        self.checkpoint_dispatch_chunks = bool(checkpoint_dispatch_chunks)
        self.fp32_router = bool(fp32_router)
        self.tie_consistent_topk = bool(tie_consistent_topk)
        self.router_tie_eps = float(router_tie_eps)
        self._orig_forward = moe_block.forward
        self._returns_router_logits = (
            _detect_tuple_return(self._orig_forward)
            if returns_router_logits is None
            else bool(returns_router_logits)
        )
        self._packed_gate_up_w: torch.Tensor | None = None
        self._packed_down_w: torch.Tensor | None = None
        self._inter_dim: int = 0

    def _pack_frozen_expert_weights_zero_copy(self) -> None:
        experts: nn.ModuleList = self.moe_block.experts
        if len(experts) == 0:
            return
        e0 = experts[0]
        if not (hasattr(e0, "gate_proj") and hasattr(e0, "up_proj") and hasattr(e0, "down_proj")):
            return
        if any(
            exp.gate_proj.weight.requires_grad
            or exp.up_proj.weight.requires_grad
            or exp.down_proj.weight.requires_grad
            or getattr(exp.gate_proj, "bias", None) is not None
            or getattr(exp.up_proj, "bias", None) is not None
            or getattr(exp.down_proj, "bias", None) is not None
            for exp in experts
        ):
            return

        num_experts = len(experts)
        inter_dim, hidden_dim = e0.gate_proj.weight.shape
        dev = e0.gate_proj.weight.device
        dt = e0.gate_proj.weight.dtype

        packed_gu = torch.empty((num_experts, 2 * inter_dim, hidden_dim), device=dev, dtype=dt)
        packed_dn = torch.empty((num_experts, hidden_dim, inter_dim), device=dev, dtype=dt)
        with torch.no_grad():
            for idx, exp in enumerate(experts):
                gu_slice_g = packed_gu[idx, :inter_dim, :]
                gu_slice_u = packed_gu[idx, inter_dim:, :]
                dn_slice = packed_dn[idx, :, :]
                gu_slice_g.copy_(exp.gate_proj.weight.detach())
                gu_slice_u.copy_(exp.up_proj.weight.detach())
                dn_slice.copy_(exp.down_proj.weight.detach())
                # Alias per-expert Parameter storage into the contiguous bank (0 extra HBM bytes)
                exp.gate_proj.weight.data = gu_slice_g
                exp.up_proj.weight.data = gu_slice_u
                exp.down_proj.weight.data = dn_slice

        self._packed_gate_up_w = packed_gu
        self._packed_down_w = packed_dn
        self._inter_dim = inter_dim

    def install(self) -> GroupedExpertMoEDispatch:
        self._pack_frozen_expert_weights_zero_copy()
        self.moe_block._autohalo_grouped_moe = self.enabled  # type: ignore[attr-defined]
        self.moe_block.forward = self.__call__  # type: ignore[method-assign]
        return self

    def _ensure_packed_device_dtype(self, ref_w: torch.Tensor) -> bool:
        if self._packed_gate_up_w is None or self._packed_down_w is None:
            return False
        if (
            self._packed_gate_up_w.device != ref_w.device
            or self._packed_gate_up_w.dtype != ref_w.dtype
            or self._packed_gate_up_w.data_ptr() != ref_w.data_ptr()
        ):
            # Model `.to(...)` or `load_state_dict(...)` reallocated or moved weights: re-sync
            self._pack_frozen_expert_weights_zero_copy()
        return self._packed_gate_up_w is not None and self._packed_down_w is not None

    def _dispatch_chunk(
        self,
        chunk_x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_idx: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = chunk_x.shape
        top_k = int(self.moe_block.top_k)
        experts: nn.ModuleList = self.moe_block.experts
        num_experts = len(experts)

        slot_order = torch.argsort(topk_idx, dim=-1)
        topk_idx_asc = torch.gather(topk_idx, 1, slot_order)
        topk_weights_asc = torch.gather(topk_weights, 1, slot_order)

        flat_expert_ids = topk_idx_asc.reshape(-1)
        flat_weights = topk_weights_asc.reshape(-1).to(chunk_x.dtype)
        sorted_expert_ids, perm = torch.sort(flat_expert_ids, stable=True)
        inv_perm = torch.empty_like(perm)
        inv_perm.scatter_(0, perm, torch.arange(perm.numel(), device=perm.device))
        grouped_x = _BijectiveExpertGatherFn.apply(chunk_x, perm, inv_perm, top_k)
        grouped_w = flat_weights.index_select(0, perm).unsqueeze(-1)

        e0 = experts[0]
        has_lora = hasattr(e0.gate_proj, "lora_A")
        lora_dropout_active = bool(
            has_lora
            and self.moe_block.training
            and getattr(e0.gate_proj, "dropout_p", 0.0) > 0.0
        )
        can_use_batched_bmm = (
            not lora_dropout_active
            and self._ensure_packed_device_dtype(e0.gate_proj.weight)
        )

        if can_use_batched_bmm and self._packed_gate_up_w is not None and self._packed_down_w is not None:
            counts = torch.bincount(sorted_expert_ids, minlength=num_experts)
            active_ids = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1)
            if active_ids.numel() == 0:
                return torch.zeros_like(chunk_x)
            max_cnt = int(counts.max().item())
            n_active = int(active_ids.numel())
            offsets = torch.cumsum(counts, dim=0) - counts
            inter_dim = self._inter_dim

            heavy_cap = max(32, self.heavy_expert_token_cap)
            use_heavy_split = (not has_lora) and (max_cnt > heavy_cap) and (n_active > 1)

            if use_heavy_split:
                # Hybrid dispatch: heavy generalist experts (> heavy_cap tokens) run zero-copy dense GEMMs
                # with 0 padding waste; tail experts (<= heavy_cap) run a single compact full-bank bmm.
                heavy_ids = torch.nonzero(counts > heavy_cap, as_tuple=False).squeeze(-1)
                tail_expert_mask = (counts > 0) & (counts <= heavy_cap)
                grouped_out = grouped_x.new_zeros((grouped_x.shape[0], hidden_dim))

                for eid in heavy_ids.tolist():
                    cnt_e = int(counts[eid].item())
                    start_e = int(offsets[eid].item())
                    end_e = start_e + cnt_e
                    x_e = grouped_x[start_e:end_e]
                    gu_e = F.linear(x_e, self._packed_gate_up_w[eid])
                    inter_e = _FusedSwiGLUFn.apply(gu_e)
                    out_e = F.linear(inter_e, self._packed_down_w[eid])
                    idx_e = torch.arange(start_e, end_e, device=chunk_x.device)
                    grouped_out = grouped_out.index_copy(0, idx_e, out_e)

                if bool(tail_expert_mask.any().item()):
                    is_tail_tok = tail_expert_mask.index_select(0, sorted_expert_ids)
                    tail_pos = torch.nonzero(is_tail_tok, as_tuple=False).squeeze(-1)
                    tail_eids = sorted_expert_ids.index_select(0, tail_pos)
                    tail_x = grouped_x.index_select(0, tail_pos)
                    tail_counts = torch.where(tail_expert_mask, counts, torch.zeros_like(counts))
                    tail_max_cnt = int(tail_counts.max().item())
                    tail_active = torch.nonzero(tail_expert_mask, as_tuple=False).squeeze(-1)
                    n_tail_active = int(tail_active.numel())
                    within_tail = (
                        tail_pos - offsets.index_select(0, tail_eids)
                    )
                    use_full_tail = n_tail_active == num_experts or n_tail_active * 2 >= num_experts
                    if use_full_tail:
                        n_slots_t = num_experts
                        padded_slot_t = tail_eids * tail_max_cnt + within_tail
                        gu_w_t = self._packed_gate_up_w
                        dn_w_t = self._packed_down_w
                    else:
                        n_slots_t = n_tail_active
                        cmap = torch.zeros(num_experts, device=chunk_x.device, dtype=torch.long)
                        cmap.scatter_(0, tail_active, torch.arange(n_tail_active, device=chunk_x.device))
                        padded_slot_t = cmap.index_select(0, tail_eids) * tail_max_cnt + within_tail
                        gu_w_t = self._packed_gate_up_w.index_select(0, tail_active)
                        dn_w_t = self._packed_down_w.index_select(0, tail_active)

                    padded_tail_x = tail_x.new_zeros((n_slots_t * tail_max_cnt, hidden_dim))
                    padded_tail_x = padded_tail_x.index_copy(0, padded_slot_t, tail_x).view(
                        n_slots_t, tail_max_cnt, hidden_dim
                    )
                    gu_t = torch.bmm(padded_tail_x, gu_w_t.transpose(1, 2))
                    inter_t = _FusedSwiGLUFn.apply(gu_t)
                    dn_t = torch.bmm(inter_t, dn_w_t.transpose(1, 2))
                    tail_out = dn_t.view(n_slots_t * tail_max_cnt, hidden_dim).index_select(0, padded_slot_t)
                    grouped_out = grouped_out.index_copy(0, tail_pos, tail_out)
            else:
                within_pos = (
                    torch.arange(grouped_x.shape[0], device=chunk_x.device)
                    - offsets.index_select(0, sorted_expert_ids)
                )

                # Use packed weight banks directly without `index_select` copy when experts have no LoRA
                use_full_bank = (not has_lora) and (n_active == num_experts or n_active * 2 >= num_experts)
                if use_full_bank:
                    n_slots = num_experts
                    padded_slot = sorted_expert_ids * max_cnt + within_pos
                else:
                    n_slots = n_active
                    compact_map = torch.zeros(num_experts, device=chunk_x.device, dtype=torch.long)
                    compact_map.scatter_(0, active_ids, torch.arange(n_active, device=chunk_x.device))
                    compact_eid = compact_map.index_select(0, sorted_expert_ids)
                    padded_slot = compact_eid * max_cnt + within_pos

                padded_x = grouped_x.new_zeros((n_slots * max_cnt, hidden_dim))
                padded_x = padded_x.index_copy(0, padded_slot, grouped_x).view(n_slots, max_cnt, hidden_dim)

                if has_lora:
                    dn_w = self._packed_down_w.index_select(0, active_ids)
                    g_w = self._packed_gate_up_w[:, :inter_dim, :].index_select(0, active_ids)
                    u_w = self._packed_gate_up_w[:, inter_dim:, :].index_select(0, active_ids)
                    act_list = active_ids.tolist()
                    gate_out = torch.bmm(padded_x, g_w.transpose(1, 2))
                    la_g = torch.stack([experts[i].gate_proj.lora_A for i in act_list], dim=0)
                    lb_g = torch.stack([experts[i].gate_proj.lora_B for i in act_list], dim=0)
                    gate_out = (
                        gate_out
                        + torch.bmm(torch.bmm(padded_x, la_g.transpose(1, 2)), lb_g.transpose(1, 2))
                        * e0.gate_proj.scaling
                    )

                    up_out = torch.bmm(padded_x, u_w.transpose(1, 2))
                    la_u = torch.stack([experts[i].up_proj.lora_A for i in act_list], dim=0)
                    lb_u = torch.stack([experts[i].up_proj.lora_B for i in act_list], dim=0)
                    up_out = (
                        up_out
                        + torch.bmm(torch.bmm(padded_x, la_u.transpose(1, 2)), lb_u.transpose(1, 2))
                        * e0.up_proj.scaling
                    )
                    gate_up = torch.cat([gate_out, up_out], dim=-1)
                    inter = _FusedSwiGLUFn.apply(gate_up)
                    down_out = torch.bmm(inter, dn_w.transpose(1, 2))
                    la_d = torch.stack([experts[i].down_proj.lora_A for i in act_list], dim=0)
                    lb_d = torch.stack([experts[i].down_proj.lora_B for i in act_list], dim=0)
                    down_out = (
                        down_out
                        + torch.bmm(torch.bmm(inter, la_d.transpose(1, 2)), lb_d.transpose(1, 2))
                        * e0.down_proj.scaling
                    )
                else:
                    # Zero-allocation weight bank BMM when `use_full_bank` is active (0 bytes copied!)
                    gu_w = self._packed_gate_up_w if use_full_bank else self._packed_gate_up_w.index_select(0, active_ids)
                    dn_w = self._packed_down_w if use_full_bank else self._packed_down_w.index_select(0, active_ids)
                    gate_up = torch.bmm(padded_x, gu_w.transpose(1, 2))
                    inter = _FusedSwiGLUFn.apply(gate_up)
                    down_out = torch.bmm(inter, dn_w.transpose(1, 2))

                grouped_out = down_out.view(n_slots * max_cnt, hidden_dim).index_select(0, padded_slot)
        else:
            counts_list = torch.bincount(sorted_expert_ids, minlength=num_experts).tolist()
            grouped_out = torch.empty_like(grouped_x)
            offset = 0
            for exp_id, cnt in enumerate(counts_list):
                if cnt == 0:
                    continue
                next_offset = offset + cnt
                grouped_out[offset:next_offset] = experts[exp_id](grouped_x[offset:next_offset])
                offset = next_offset

        weighted_out = grouped_out * grouped_w
        return _BijectiveExpertScatterFn.apply(
            weighted_out,
            perm,
            inv_perm,
            num_tokens,
            top_k,
        )

    def __call__(self, hidden_states: torch.Tensor) -> Any:
        if not self.enabled:
            return self._orig_forward(hidden_states)

        orig_shape = hidden_states.shape
        hidden_dim = orig_shape[-1]
        flat_x = hidden_states.reshape(-1, hidden_dim)
        num_tokens = flat_x.shape[0]
        top_k = int(self.moe_block.top_k)
        norm_topk = bool(getattr(self.moe_block, "norm_topk_prob", True))

        topk_weights, topk_idx, router_logits = compute_moe_router_topk(
            self.moe_block.gate,
            flat_x,
            top_k,
            norm_topk_prob=norm_topk,
            fp32_router=self.fp32_router,
            tie_consistent_topk=self.tie_consistent_topk,
            tie_eps=self.router_tie_eps,
        )

        if num_tokens <= self.max_tokens_per_dispatch:
            out_flat = self._dispatch_chunk(flat_x, topk_weights, topk_idx)
        else:
            use_sub_ckpt = (
                self.checkpoint_dispatch_chunks
                and self.moe_block.training
                and flat_x.requires_grad
            )
            out_chunks: list[torch.Tensor] = []
            for start in range(0, num_tokens, self.max_tokens_per_dispatch):
                end = min(start + self.max_tokens_per_dispatch, num_tokens)
                if use_sub_ckpt:
                    out_chunks.append(
                        checkpoint(
                            self._dispatch_chunk,
                            flat_x[start:end],
                            topk_weights[start:end],
                            topk_idx[start:end],
                            use_reentrant=False,
                            preserve_rng_state=True,
                        )
                    )
                else:
                    out_chunks.append(
                        self._dispatch_chunk(
                            flat_x[start:end],
                            topk_weights[start:end],
                            topk_idx[start:end],
                        )
                    )
            out_flat = torch.cat(out_chunks, dim=0)

        out_shaped = out_flat.view(*orig_shape)
        if self._returns_router_logits:
            return out_shaped, router_logits
        return out_shaped


# ---------------------------------------------------------------------------
# 4. PinnedCpuNgramOffload
# ---------------------------------------------------------------------------


class PinnedCpuNgramOffload(nn.Module):
    """Zero-VRAM pinned-host gather wrapper for frozen `_no_placement_params` (`ngram_embedding`)."""

    def __init__(self, embedding: nn.Embedding, enabled: bool = True) -> None:
        super().__init__()
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim
        self.padding_idx = embedding.padding_idx
        self.enabled = bool(enabled)

        base_w = embedding.weight.detach()
        self._orig_device = base_w.device
        cpu_w = base_w.cpu().contiguous()
        if torch.cuda.is_available():
            try:
                cpu_w = cpu_w.pin_memory()
            except RuntimeError:
                pass
        # Keep as non-trainable parameter on CPU when enabled so HBM footprint is 0 bytes
        self.weight = nn.Parameter(cpu_w, requires_grad=False)

    @property
    def offloaded_hbm_bytes(self) -> int:
        if not self.enabled:
            return 0
        return int(self.weight.numel() * self.weight.element_size())

    def set_enabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        target_device = ngram_ids.device
        if not self.enabled and target_device != self.weight.device:
            dev_w = self.weight.to(target_device)
            return F.embedding(ngram_ids, dev_w, padding_idx=self.padding_idx)

        cpu_ids = ngram_ids.to("cpu") if ngram_ids.device.type != "cpu" else ngram_ids
        gathered = F.embedding(cpu_ids, self.weight, padding_idx=self.padding_idx)
        if target_device.type != "cpu":
            return gathered.to(target_device, non_blocking=True)
        return gathered


# ---------------------------------------------------------------------------
# 5. SelectiveGCPlanner
# ---------------------------------------------------------------------------


@dataclass
class SelectiveGCPlan:
    """Analytical checkpointing schedule computed for a specific `(batch_size, seq_len)`."""

    batch_size: int
    seq_len: int
    num_layers: int
    checkpointed_layer_indices: tuple[int, ...]
    estimated_total_bytes: int
    vram_budget_bytes: int

    @property
    def num_checkpointed_layers(self) -> int:
        return len(self.checkpointed_layer_indices)

    @property
    def mode(self) -> str:
        if self.num_checkpointed_layers == 0:
            return "none"
        if self.num_checkpointed_layers >= self.num_layers:
            return "full"
        return "selective"


class SelectiveGCPlanner:
    """Analytical VRAM-budget-aware selective gradient checkpointing planner.

    Computes the minimum integer number of transformer layers requiring activation
    checkpointing to keep peak HBM below `vram_budget_bytes * utilization_cap`
    without hardcoded sequence-length branches:
      - Short/medium sequences (`1k..8k` on H200/B200): `0` layers checkpointed
        (eliminates 100% of redundant forward recomputation).
      - Transitional sequences (`16k`): partial strided layer checkpointing.
      - Long sequences (`32k+`): full layer checkpointing.
    """

    def __init__(
        self,
        *,
        vram_budget_bytes: int = 141 * (1024**3),
        static_resident_bytes: int = 70 * (1024**3),
        ce_workspace_bytes: int = 4 * (1024**3),
        num_layers: int = 64,
        hidden_size: int = 3584,
        num_streams: int = 4,
        dtype_bytes: int = 2,
        activation_multiplier: float = 9.0,
        checkpointed_multiplier: float = 2.0,
        transient_bwd_multiplier: float = 104.0,
        utilization_cap: float = 0.90,
        min_planning_seq_len: int = 2048,
        respect_explicit_full_gc: bool = True,
    ) -> None:
        self.vram_budget_bytes = int(vram_budget_bytes)
        self.static_resident_bytes = int(static_resident_bytes)
        self.ce_workspace_bytes = int(ce_workspace_bytes)
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.num_streams = int(num_streams)
        self.dtype_bytes = int(dtype_bytes)
        self.activation_multiplier = float(activation_multiplier)
        self.checkpointed_multiplier = float(checkpointed_multiplier)
        self.transient_bwd_multiplier = float(transient_bwd_multiplier)
        self.utilization_cap = float(utilization_cap)
        self.min_planning_seq_len = max(0, int(min_planning_seq_len))
        self.respect_explicit_full_gc = bool(respect_explicit_full_gc)
        self.enabled = True

    def plan(self, *, batch_size: int, seq_len: int) -> SelectiveGCPlan:
        usable_budget = int(self.vram_budget_bytes * self.utilization_cap)
        tokens = max(1, int(batch_size) * int(seq_len))
        base_token_bytes = tokens * self.hidden_size * self.dtype_bytes

        # Peak HBM = static_resident + chunked_ce_workspace + transient_1layer_bwd + sum(saved_layer)
        unckpt_per_layer = int(base_token_bytes * (self.activation_multiplier + self.num_streams))
        ckpt_per_layer = int(base_token_bytes * self.checkpointed_multiplier)
        transient_bwd_bytes = int(base_token_bytes * self.transient_bwd_multiplier)
        fixed_overhead = self.static_resident_bytes + self.ce_workspace_bytes + transient_bwd_bytes
        saved_per_ckpt_layer = max(1, unckpt_per_layer - ckpt_per_layer)

        if not self.enabled:
            # Baseline unpatched trainer keeps full GC unconditionally ON across all shapes
            full_est = fixed_overhead + self.num_layers * ckpt_per_layer
            return SelectiveGCPlan(
                batch_size=batch_size,
                seq_len=seq_len,
                num_layers=self.num_layers,
                checkpointed_layer_indices=tuple(range(self.num_layers)),
                estimated_total_bytes=full_est,
                vram_budget_bytes=usable_budget,
            )

        unckpt_total = fixed_overhead + self.num_layers * unckpt_per_layer
        if unckpt_total <= usable_budget:
            k_needed = 0
        else:
            overflow = unckpt_total - usable_budget
            k_needed = min(self.num_layers, math.ceil(overflow / saved_per_ckpt_layer))

        if k_needed <= 0:
            indices: tuple[int, ...] = ()
        elif k_needed >= self.num_layers:
            indices = tuple(range(self.num_layers))
        else:
            # Uniformly strided layer selection across depth
            indices = tuple(
                sorted({min(self.num_layers - 1, int(i * self.num_layers / k_needed)) for i in range(k_needed)})
            )
            # Top up if rounding collided
            if len(indices) < k_needed:
                chosen = set(indices)
                for idx in range(self.num_layers):
                    if idx not in chosen:
                        chosen.add(idx)
                        if len(chosen) == k_needed:
                            break
                indices = tuple(sorted(chosen))

        est_bytes = (
            fixed_overhead
            + len(indices) * ckpt_per_layer
            + (self.num_layers - len(indices)) * unckpt_per_layer
        )
        return SelectiveGCPlan(
            batch_size=batch_size,
            seq_len=seq_len,
            num_layers=self.num_layers,
            checkpointed_layer_indices=indices,
            estimated_total_bytes=est_bytes,
            vram_budget_bytes=usable_budget,
        )

    def apply_to_layers(
        self,
        layers: nn.ModuleList | list[nn.Module],
        *,
        batch_size: int,
        seq_len: int,
    ) -> SelectiveGCPlan:
        n_actual = len(layers)
        all_explicitly_on = n_actual > 0 and all(
            bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers
        )
        if self.respect_explicit_full_gc and all_explicitly_on:
            usable_budget = int(self.vram_budget_bytes * self.utilization_cap)
            tokens = max(1, int(batch_size) * int(seq_len))
            base_token_bytes = tokens * self.hidden_size * self.dtype_bytes
            ckpt_per_layer = int(base_token_bytes * self.checkpointed_multiplier)
            transient_bwd_bytes = int(base_token_bytes * self.transient_bwd_multiplier)
            full_est = (
                self.static_resident_bytes
                + self.ce_workspace_bytes
                + transient_bwd_bytes
                + n_actual * ckpt_per_layer
            )
            for layer in layers:
                layer.gradient_checkpointing = True
            return SelectiveGCPlan(
                batch_size=batch_size,
                seq_len=seq_len,
                num_layers=n_actual,
                checkpointed_layer_indices=tuple(range(n_actual)),
                estimated_total_bytes=full_est,
                vram_budget_bytes=usable_budget,
            )

        effective_seq = max(int(seq_len), self.min_planning_seq_len) if self.min_planning_seq_len > 0 else int(seq_len)
        plan = self.plan(batch_size=batch_size, seq_len=effective_seq)
        ckpt_set = set(plan.checkpointed_layer_indices)
        # Never disable an already-checkpointed layer during a short warm-up tensor (`seq_len < min_planning_seq_len`).
        preserve_existing = self.min_planning_seq_len > 0 and int(seq_len) < self.min_planning_seq_len
        for idx, layer in enumerate(layers):
            if preserve_existing and bool(getattr(layer, "gradient_checkpointing", False)):
                layer.gradient_checkpointing = True
            else:
                layer.gradient_checkpointing = idx in ckpt_set
        return plan


# ---------------------------------------------------------------------------
# Miniature Reference Qwen4-MoE Architecture & Unified Patch Installer
# ---------------------------------------------------------------------------


@dataclass
class Qwen4MoeConfig:
    """Configuration for miniature CPU parity tests and P1 synthetic sizing."""

    vocab_size: int = 2048
    ngram_vocab_size: int = 4096
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_experts: int = 4
    top_k: int = 2
    num_hyper_streams: int = 4
    lora_r: int = 4
    lora_alpha: float = 8.0
    lora_dropout: float = 0.05
    rms_norm_eps: float = 1e-6
    gradient_checkpointing_default: bool = True


class Qwen4RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms * self.weight.float()).to(x.dtype)


class Qwen4CausalSelfAttention(nn.Module):
    def __init__(self, config: Qwen4MoeConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.q_proj = FusedInplaceLoraLinear(
            config.hidden_size,
            config.hidden_size,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            fused=False,
        )
        self.k_proj = FusedInplaceLoraLinear(
            config.hidden_size,
            config.hidden_size,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            fused=False,
        )
        self.v_proj = FusedInplaceLoraLinear(
            config.hidden_size,
            config.hidden_size,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            fused=False,
        )
        self.o_proj = FusedInplaceLoraLinear(
            config.hidden_size,
            config.hidden_size,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            fused=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.o_proj(merged)


class Qwen4SparseMoeBlock(nn.Module):
    """Baseline sparse MoE block featuring sequential Python `for expert_idx in expert_hit:` loop."""

    def __init__(self, config: Qwen4MoeConfig) -> None:
        super().__init__()
        self.top_k = config.top_k
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.gate.weight.requires_grad_(False)
        self.experts = nn.ModuleList(
            [
                Qwen4MoeExpertMLP(
                    config.hidden_size,
                    config.intermediate_size,
                    lora_r=config.lora_r,
                    lora_alpha=config.lora_alpha,
                    lora_dropout=config.lora_dropout,
                    fused_lora=False,
                )
                for _ in range(config.num_experts)
            ]
        )

    def _eager_python_loop_dispatch(
        self,
        flat_x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_idx: torch.Tensor,
        orig_shape: torch.Size,
    ) -> torch.Tensor:
        out = torch.zeros_like(flat_x)
        expert_hit = torch.unique(topk_idx, sorted=True)
        for expert_idx in expert_hit:
            exp_id = int(expert_idx.item())
            token_pos, slot_pos = torch.where(topk_idx == expert_idx)
            tokens_e = flat_x[token_pos]
            weights_e = topk_weights[token_pos, slot_pos].unsqueeze(-1)
            expert_out = self.experts[exp_id](tokens_e) * weights_e
            out.index_add_(0, token_pos, expert_out)
        return out.view(*orig_shape)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        flat_x = hidden_states.reshape(-1, orig_shape[-1])
        router_logits = self.gate(flat_x).float()
        probs = F.softmax(router_logits, dim=-1)
        topk_weights, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(flat_x.dtype)
        return self._eager_python_loop_dispatch(flat_x, topk_weights, topk_idx, orig_shape)


class Qwen4DecoderLayer(nn.Module):
    """Decoder layer pairing Attention + Sparse MoE through 4-stream Hyper-Connections."""

    def __init__(self, config: Qwen4MoeConfig) -> None:
        super().__init__()
        self.attn_norm = Qwen4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Qwen4CausalSelfAttention(config)
        self.attn_hyper = FusedHyperConnectionGatedResidual(
            config.hidden_size,
            num_streams=config.num_hyper_streams,
            eps=config.rms_norm_eps,
            fused=False,
        )
        self.moe_norm = Qwen4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp: nn.Module = Qwen4SparseMoeBlock(config)
        self.moe_hyper = FusedHyperConnectionGatedResidual(
            config.hidden_size,
            num_streams=config.num_hyper_streams,
            eps=config.rms_norm_eps,
            fused=False,
        )
        self.gradient_checkpointing: bool = bool(config.gradient_checkpointing_default)

    def _layer_body(self, streams: torch.Tensor) -> torch.Tensor:
        collapsed_attn = streams.mean(dim=-2)
        attn_out = self.self_attn(self.attn_norm(collapsed_attn))
        streams = self.attn_hyper(streams, attn_out)

        collapsed_moe = streams.mean(dim=-2)
        moe_out = self.mlp(self.moe_norm(collapsed_moe))
        streams = self.moe_hyper(streams, moe_out)
        return streams

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and streams.requires_grad:
            return checkpoint(
                self._layer_body,
                streams,
                use_reentrant=False,
                preserve_rng_state=True,
            )
        return self._layer_body(streams)


class Qwen4PleEmbedding(nn.Module):
    """Per-Layer / N-gram PLE embedding holder matching `ple.ple_embedding.ngram_embedding`."""

    def __init__(self, config: Qwen4MoeConfig) -> None:
        super().__init__()
        self.ngram_embedding: nn.Module = nn.Embedding(config.ngram_vocab_size, config.hidden_size)
        self.ngram_embedding.weight.requires_grad_(False)

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        return self.ngram_embedding(ngram_ids)


class Qwen4PleContainer(nn.Module):
    """PLE container exposing `ple.ple_embedding.ngram_embedding`."""

    def __init__(self, config: Qwen4MoeConfig) -> None:
        super().__init__()
        self.ple_embedding = Qwen4PleEmbedding(config)

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        return self.ple_embedding(ngram_ids)


class Qwen4MoeForCausalLM(nn.Module):
    """Reference Qwen4-MoE CausalLM supporting 4-stream Hyper-Connections & PLE N-gram table."""

    def __init__(self, config: Qwen4MoeConfig) -> None:
        super().__init__()
        self.config = config
        self.model_id = DEFAULT_PRIMARY_MODEL_ID
        self._no_placement_params = (PLE_NGRAM_EMBEDDING_PATH,)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_tokens.weight.requires_grad_(False)

        self.ple = Qwen4PleContainer(config)

        self.layers = nn.ModuleList([Qwen4DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = Qwen4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight.requires_grad_(False)

        # Optional post-load runtime hooks attached by `apply_qwen4_moe_patches`
        self._autohalo_ce: SupervisedChunkedCrossEntropy | None = None
        self._autohalo_gc_planner: SelectiveGCPlanner | None = None

    @property
    def ngram_embedding(self) -> nn.Module:
        return self.ple.ple_embedding.ngram_embedding

    def _compute_ngram_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        prev_ids = torch.roll(input_ids, shifts=1, dims=-1)
        prev_ids[..., 0] = 0
        return ((prev_ids * 131 + input_ids) % self.config.ngram_vocab_size).long()

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        return_logits: bool = False,
    ) -> dict[str, Any]:
        bsz, seq_len = input_ids.shape
        if self._autohalo_gc_planner is not None:
            self._autohalo_gc_planner.apply_to_layers(self.layers, batch_size=bsz, seq_len=seq_len)

        tok_emb = self.embed_tokens(input_ids)
        ngram_emb = self.ple(self._compute_ngram_ids(input_ids))
        h0 = tok_emb + 0.25 * ngram_emb

        streams = h0.unsqueeze(-2).expand(
            bsz,
            seq_len,
            self.config.num_hyper_streams,
            self.config.hidden_size,
        ).contiguous()

        for layer in self.layers:
            streams = layer(streams)

        hidden = self.norm(streams.mean(dim=-2))

        if labels is None:
            logits = self.lm_head(hidden)
            return {"loss": None, "logits": logits}

        if self._autohalo_ce is not None:
            loss, logits_opt = self._autohalo_ce(
                hidden,
                self.lm_head,
                labels,
                return_logits=return_logits,
            )
            return {"loss": loss, "logits": logits_opt}

        # Unpatched baseline materializes full `[B, S, V]` FP32 logits
        full_logits = self.lm_head(hidden)
        shift_logits = full_logits[..., :-1, :].reshape(-1, full_logits.shape[-1]).float()
        shift_labels = labels[..., 1:].reshape(-1)
        if int((shift_labels != -100).sum().item()) == 0:
            loss = (shift_logits.sum() * 0.0).float()
        else:
            loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
        return {"loss": loss, "logits": full_logits if return_logits else None}


@dataclass
class Qwen4PatchController:
    """Runtime controller returned by `apply_qwen4_moe_patches()`."""

    ce_patch: SupervisedChunkedCrossEntropy
    hyper_modules: list[FusedHyperConnectionGatedResidual]
    moe_wrappers: list[GroupedExpertMoEDispatch]
    lora_modules: list[FusedInplaceLoraLinear]
    ngram_offload: PinnedCpuNgramOffload | None
    gc_planner: SelectiveGCPlanner
    applied_summary: dict[str, Any] = field(default_factory=dict)

    def bisect_handles(self, *, include_offload: bool = False) -> list[PatchToggleHandle]:
        """Return toggle handles (`4` core compute patches by default -> `2^4=16` bisection)."""

        def _toggle_ce(flag: bool) -> None:
            self.ce_patch.enabled = bool(flag)

        def _toggle_hyper(flag: bool) -> None:
            for hm in self.hyper_modules:
                hm.enabled = bool(flag)

        def _toggle_moe_and_lora(flag: bool) -> None:
            for mw in self.moe_wrappers:
                mw.enabled = bool(flag)
                mw.moe_block._autohalo_grouped_moe = bool(flag)
            for lm in self.lora_modules:
                lm.set_fused(flag)

        def _toggle_gc(flag: bool) -> None:
            self.gc_planner.enabled = bool(flag)

        handles = [
            PatchToggleHandle("supervised_chunked_ce", _toggle_ce),
            PatchToggleHandle("fused_hyper_connection", _toggle_hyper),
            PatchToggleHandle("grouped_moe_and_fused_lora", _toggle_moe_and_lora),
            PatchToggleHandle("selective_gc_planner", _toggle_gc),
        ]
        if include_offload and self.ngram_offload is not None:
            offload_mod = self.ngram_offload
            handles.append(
                PatchToggleHandle("pinned_cpu_ngram_offload", offload_mod.set_enabled)
            )
        return handles


def apply_qwen4_moe_patches(
    model: nn.Module,
    *,
    chunk_rows: int = 4096,
    enable_ngram_offload: bool = True,
    vram_budget_bytes: int = 141 * (1024**3),
    static_resident_bytes: int = 70 * (1024**3),
) -> Qwen4PatchController:
    """Non-invasively install all 5 Auto-Halo patches onto a loaded Qwen4/Qwen3.6 MoE model."""
    # 1. SupervisedChunkedCrossEntropy
    ce_patch = SupervisedChunkedCrossEntropy(chunk_rows=chunk_rows)
    model._autohalo_ce = ce_patch  # type: ignore[attr-defined]

    # 2. FusedHyperConnectionGatedResidual
    hyper_modules: list[FusedHyperConnectionGatedResidual] = []
    for submod in model.modules():
        if isinstance(submod, FusedHyperConnectionGatedResidual):
            submod.enabled = True
            hyper_modules.append(submod)

    # 3. GroupedExpertMoEDispatch + FusedInplaceLoraLinear
    lora_modules: list[FusedInplaceLoraLinear] = []
    for submod in model.modules():
        if isinstance(submod, FusedInplaceLoraLinear):
            submod.set_fused(True)
            lora_modules.append(submod)

    moe_wrappers: list[GroupedExpertMoEDispatch] = []
    layers = getattr(model, "layers", None)
    if isinstance(layers, nn.ModuleList):
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, Qwen4SparseMoeBlock):
                existing = getattr(mlp, "_autohalo_moe_patch", None)
                if isinstance(existing, GroupedExpertMoEDispatch):
                    existing.enabled = True
                    mlp._autohalo_grouped_moe = True  # type: ignore[attr-defined]
                    moe_wrappers.append(existing)
                else:
                    wrapper = GroupedExpertMoEDispatch(mlp, enabled=True).install()
                    mlp._autohalo_moe_patch = wrapper  # type: ignore[attr-defined]
                    moe_wrappers.append(wrapper)

    # 4. PinnedCpuNgramOffload (`ple.ple_embedding.ngram_embedding` and top-level `ngram_embedding`)
    ngram_offload: PinnedCpuNgramOffload | None = None
    ngram_target_path = ""
    no_placement = set(getattr(model, "_no_placement_params", ()) or ())
    for mod_path, submod in list(model.named_modules()):
        if not mod_path:
            continue
        is_ngram_site = (
            mod_path.endswith("ngram_embedding")
            or mod_path in no_placement
        )
        if not is_ngram_site:
            continue
        parts = mod_path.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        leaf_attr = parts[-1]
        if enable_ngram_offload and isinstance(submod, nn.Embedding):
            ngram_offload = PinnedCpuNgramOffload(submod, enabled=True)
            setattr(parent, leaf_attr, ngram_offload)
            ngram_target_path = mod_path
            break
        if isinstance(submod, PinnedCpuNgramOffload):
            ngram_offload = submod
            ngram_offload.set_enabled(enable_ngram_offload)
            ngram_target_path = mod_path
            break

    # 5. SelectiveGCPlanner
    cfg = getattr(model, "config", None)
    n_layers = len(layers) if isinstance(layers, nn.ModuleList) else int(getattr(cfg, "num_hidden_layers", 64))
    h_size = int(getattr(cfg, "hidden_size", 3584))
    n_streams = int(getattr(cfg, "num_hyper_streams", 4))
    gc_planner = SelectiveGCPlanner(
        vram_budget_bytes=vram_budget_bytes,
        static_resident_bytes=static_resident_bytes,
        num_layers=n_layers,
        hidden_size=h_size,
        num_streams=n_streams,
    )
    model._autohalo_gc_planner = gc_planner  # type: ignore[attr-defined]

    summary = {
        "has_triton": HAS_TRITON,
        "chunk_rows": chunk_rows,
        "hyper_connection_sites": len(hyper_modules),
        "grouped_moe_layers": len(moe_wrappers),
        "fused_lora_modules": len(lora_modules),
        "ngram_offload_path": ngram_target_path,
        "ngram_offload_bytes": ngram_offload.offloaded_hbm_bytes if ngram_offload is not None else 0,
        "selective_gc_layers": n_layers,
    }
    return Qwen4PatchController(
        ce_patch=ce_patch,
        hyper_modules=hyper_modules,
        moe_wrappers=moe_wrappers,
        lora_modules=lora_modules,
        ngram_offload=ngram_offload,
        gc_planner=gc_planner,
        applied_summary=summary,
    )


def install_hf_lora_adapters(
    model: nn.Module,
    *,
    target_leaf_names: tuple[str, ...] = ("q_proj", "v_proj"),
    r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    fused: bool = True,
) -> list[FusedInplaceLoraLinear]:
    """Freeze base weights and upgrade target `nn.Linear` projections to `FusedInplaceLoraLinear`."""
    for weight_tensor in model.parameters():
        weight_tensor.requires_grad_(False)

    installed: list[FusedInplaceLoraLinear] = []
    target_set = set(target_leaf_names)
    for mod_path, submod in list(model.named_modules()):
        if not mod_path or not isinstance(submod, nn.Linear):
            continue
        parts = mod_path.split(".")
        leaf = parts[-1]
        if leaf not in target_set:
            continue
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        lora_mod = FusedInplaceLoraLinear(
            submod.in_features,
            submod.out_features,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias=submod.bias is not None,
            fused=fused,
        ).to(device=submod.weight.device, dtype=submod.weight.dtype)
        with torch.no_grad():
            lora_mod.weight.copy_(submod.weight.detach())
            if submod.bias is not None and lora_mod.bias is not None:
                lora_mod.bias.copy_(submod.bias.detach())
        setattr(parent, leaf, lora_mod)
        installed.append(lora_mod)
    return installed


class PatchedCausalLMOutput(dict):
    """Hybrid dict + attribute output (`out['loss']` and `out.loss`) for HF CausalLM compatibility."""

    @property
    def loss(self) -> torch.Tensor | None:
        return self.get("loss")

    @property
    def logits(self) -> torch.Tensor | None:
        return self.get("logits")


class _ChunkedPerTokenNllFn(torch.autograd.Function):
    """Differentiable chunked per-token NLL (`-log pi(y_t | x)`) for RLOO / CoT-masked objectives."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_valid: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets_valid: torch.Tensor,
        chunk_rows: int = 2048,
    ) -> torch.Tensor:
        h_contig = hidden_valid.contiguous()
        w_contig = weight.contiguous()
        b_contig = bias.contiguous() if bias is not None else None
        t_contig = targets_valid.contiguous()

        n_rows = h_contig.shape[0]
        vocab_size = w_contig.shape[0]
        losses = torch.empty(n_rows, device=h_contig.device, dtype=torch.float32)
        lse = torch.empty(n_rows, device=h_contig.device, dtype=torch.float32)

        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            logits_chunk = F.linear(h_contig[start:end], w_contig, b_contig)
            t_chunk = t_contig[start:end]
            if HAS_TRITON and logits_chunk.is_cuda:
                c_rows = end - start
                with torch.cuda.device(logits_chunk.device):
                    _triton_online_lse_nll_fwd_kernel[(c_rows,)](
                        logits_chunk,
                        t_chunk,
                        losses[start:end],
                        lse[start:end],
                        logits_chunk.stride(0),
                        vocab_size,
                        BLOCK_V=2048,
                        num_warps=8,
                    )
            else:
                logits_f = logits_chunk.float()
                lse_chunk = torch.logsumexp(logits_f, dim=-1)
                picked = logits_f.gather(1, t_chunk.unsqueeze(1)).squeeze(1)
                losses[start:end] = lse_chunk - picked
                lse[start:end] = lse_chunk

        empty_bias = torch.empty(0, device=h_contig.device, dtype=h_contig.dtype)
        ctx.save_for_backward(
            h_contig,
            w_contig,
            b_contig if b_contig is not None else empty_bias,
            t_contig,
            lse,
        )
        ctx.has_bias = b_contig is not None
        ctx.chunk_rows = int(chunk_rows)
        ctx.weight_requires_grad = bool(weight.requires_grad)
        ctx.bias_requires_grad = bool(bias is not None and bias.requires_grad)
        return losses

    @staticmethod
    def backward(
        ctx: Any,
        grad_losses: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, None, None]:
        h_contig, w_contig, b_or_empty, t_contig, lse = ctx.saved_tensors
        n_rows = h_contig.shape[0]
        b_native = b_or_empty if ctx.has_bias else None
        g_vec = grad_losses.float().contiguous()

        grad_h = torch.empty_like(h_contig)
        grad_w = torch.zeros_like(w_contig, dtype=torch.float32) if ctx.weight_requires_grad else None
        grad_b = torch.zeros_like(b_or_empty, dtype=torch.float32) if ctx.bias_requires_grad else None

        for start in range(0, n_rows, ctx.chunk_rows):
            end = min(start + ctx.chunk_rows, n_rows)
            h_chunk = h_contig[start:end]
            logits_chunk = F.linear(h_chunk, w_contig, b_native)
            t_chunk = t_contig[start:end]
            logits_f = logits_chunk.float()
            probs = torch.exp(logits_f - lse[start:end].unsqueeze(1))
            neg_one = torch.full((end - start, 1), -1.0, device=probs.device, dtype=torch.float32)
            probs.scatter_add_(1, t_chunk.unsqueeze(1), neg_one)
            dlogits_f = probs * g_vec[start:end].unsqueeze(1)
            if grad_b is not None:
                grad_b.add_(dlogits_f.sum(dim=0))
            dlogits_native = dlogits_f.to(h_contig.dtype)
            grad_h[start:end] = dlogits_native.matmul(w_contig)
            if grad_w is not None:
                grad_w.add_(dlogits_native.t().matmul(h_chunk).float())

        return (
            grad_h,
            grad_w.to(w_contig.dtype) if grad_w is not None else None,
            grad_b.to(b_or_empty.dtype) if grad_b is not None else None,
            None,
            None,
        )


def compute_chunked_token_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    chunk_rows: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute differentiable per-token log-probs `[B, S-1]` and valid mask `[B, S-1]` in `O(chunk_rows)` HBM.

    Designed for unnormalized `RLOO` + CoT gradient-masked policy updates on `Qwen/Qwen3-30B-A3B`
    without ever allocating the full `[B, S, 151936]` `FP32` logit tensor.
    """
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    gc_planner = getattr(model, "_autohalo_gc_planner", None)
    if isinstance(layers, nn.ModuleList) and isinstance(gc_planner, SelectiveGCPlanner):
        bsz, seq_len = input_ids.shape
        plan = gc_planner.apply_to_layers(layers, batch_size=bsz, seq_len=seq_len)
        if hasattr(backbone, "gradient_checkpointing"):
            backbone.gradient_checkpointing = plan.num_checkpointed_layers > 0

    embed_mod = getattr(backbone, "embed_tokens", None)
    if isinstance(embed_mod, nn.Module) and hasattr(embed_mod, "weight"):
        embed_dev = embed_mod.weight.device
        if input_ids.device != embed_dev:
            input_ids = input_ids.to(embed_dev)
        if isinstance(attention_mask, torch.Tensor) and attention_mask.device != embed_dev:
            attention_mask = attention_mask.to(embed_dev)

    backbone_out = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    hidden_states = (
        backbone_out[0]
        if isinstance(backbone_out, tuple)
        else backbone_out.last_hidden_state
    )
    lm_head_dev = model.lm_head.weight.device
    if hidden_states.device != lm_head_dev:
        hidden_states = hidden_states.to(lm_head_dev)
    shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.shape[-1])
    shift_labels = labels[..., 1:].to(lm_head_dev).reshape(-1)
    valid_mask_flat = shift_labels != -100
    valid_idx = torch.nonzero(valid_mask_flat, as_tuple=False).squeeze(-1)

    bsz, seq_len = input_ids.shape
    out_logprobs = shift_hidden.new_zeros((shift_labels.shape[0],), dtype=torch.float32)
    if valid_idx.numel() > 0:
        h_valid = shift_hidden.index_select(0, valid_idx)
        t_valid = shift_labels.index_select(0, valid_idx)
        lm_ctx = torch.cuda.device(lm_head_dev) if lm_head_dev.type == "cuda" else nullcontext()
        with lm_ctx:
            nll_valid = _ChunkedPerTokenNllFn.apply(
                h_valid,
                model.lm_head.weight,
                model.lm_head.bias,
                t_valid,
                chunk_rows,
            )
        out_logprobs = out_logprobs.index_copy(0, valid_idx, -nll_valid)
    else:
        out_logprobs = out_logprobs + (shift_hidden.sum() * 0.0).float()

    return (
        out_logprobs.view(bsz, seq_len - 1),
        valid_mask_flat.view(bsz, seq_len - 1),
    )


def apply_hf_qwen_moe_patches(
    model: nn.Module,
    *,
    chunk_rows: int = 2048,
    max_tokens_per_dispatch: int = 2048,
    heavy_expert_token_cap: int = 256,
    fp32_router: bool = True,
    tie_consistent_topk: bool = True,
    router_tie_eps: float = 0.0,
    vram_budget_bytes: int = 80 * (1024**3),
    static_resident_bytes: int = 58 * (1024**3),
    min_planning_seq_len: int = 2048,
    respect_explicit_full_gc: bool = True,
) -> Qwen4PatchController:
    """Non-invasively install Auto-Halo patches onto a Hugging Face CausalLM MoE (e.g. `Qwen/Qwen3-30B-A3B`)."""
    from functools import partial

    ce_patch = SupervisedChunkedCrossEntropy(chunk_rows=chunk_rows)
    model._autohalo_ce = ce_patch  # type: ignore[attr-defined]

    lora_modules: list[FusedInplaceLoraLinear] = [
        m for m in model.modules() if isinstance(m, FusedInplaceLoraLinear)
    ]
    for lm in lora_modules:
        lm.set_fused(True)

    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    moe_wrappers: list[GroupedExpertMoEDispatch] = []
    if isinstance(layers, nn.ModuleList):
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and hasattr(mlp, "gate") and isinstance(getattr(mlp, "experts", None), nn.ModuleList):
                existing = getattr(mlp, "_autohalo_moe_patch", None)
                if isinstance(existing, GroupedExpertMoEDispatch):
                    existing.enabled = True
                    existing.fp32_router = bool(fp32_router)
                    existing.tie_consistent_topk = bool(tie_consistent_topk)
                    existing.router_tie_eps = float(router_tie_eps)
                    mlp._autohalo_grouped_moe = True  # type: ignore[attr-defined]
                    moe_wrappers.append(existing)
                else:
                    wrapper = GroupedExpertMoEDispatch(
                        mlp,
                        enabled=True,
                        max_tokens_per_dispatch=max_tokens_per_dispatch,
                        heavy_expert_token_cap=heavy_expert_token_cap,
                        fp32_router=fp32_router,
                        tie_consistent_topk=tie_consistent_topk,
                        router_tie_eps=router_tie_eps,
                    ).install()
                    mlp._autohalo_moe_patch = wrapper  # type: ignore[attr-defined]
                    moe_wrappers.append(wrapper)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cfg = getattr(model, "config", None)
    n_layers = len(layers) if isinstance(layers, nn.ModuleList) else int(getattr(cfg, "num_hidden_layers", 48))
    h_size = int(getattr(cfg, "hidden_size", 2048))
    top_k_cfg = int(getattr(cfg, "num_experts_per_tok", 8))
    # Account for top-k routed padded MoE intermediate activations per uncheckpointed layer
    moe_act_mult = max(16.0, float(top_k_cfg) * 14.0)
    gc_planner = SelectiveGCPlanner(
        vram_budget_bytes=vram_budget_bytes,
        static_resident_bytes=static_resident_bytes,
        ce_workspace_bytes=2 * (1024**3),
        num_layers=n_layers,
        hidden_size=h_size,
        num_streams=1,
        activation_multiplier=moe_act_mult,
        utilization_cap=0.88,
        min_planning_seq_len=min_planning_seq_len,
        respect_explicit_full_gc=respect_explicit_full_gc,
    )
    model._autohalo_gc_planner = gc_planner  # type: ignore[attr-defined]

    # Hook HF per-layer `_gradient_checkpointing_func` so SelectiveGCPlanner toggles individual layers
    if hasattr(backbone, "_gradient_checkpointing_func") and not hasattr(backbone, "_autohalo_orig_gc_fn"):
        orig_gc_fn = backbone._gradient_checkpointing_func
        backbone._autohalo_orig_gc_fn = orig_gc_fn

        def _selective_gc_dispatch(fn: Any, *args: Any, **kwargs: Any) -> Any:
            target_obj = fn.func if isinstance(fn, partial) else fn
            owner = getattr(target_obj, "__self__", None)
            if owner is not None and not getattr(owner, "gradient_checkpointing", True):
                return fn(*args, **kwargs)
            return backbone._autohalo_orig_gc_fn(fn, *args, **kwargs)

        backbone._gradient_checkpointing_func = _selective_gc_dispatch

    # Hook top-level `model.forward` to evaluate SupervisedChunkedCrossEntropy without `[B, S, V]` logits
    if not hasattr(model, "_autohalo_orig_forward"):
        orig_fwd = model.forward
        model._autohalo_orig_forward = orig_fwd

        def _patched_hf_causal_lm_forward(
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            return_logits: bool = False,
            **kwargs: Any,
        ) -> Any:
            if input_ids is not None and isinstance(layers, nn.ModuleList):
                bsz, seq_len = input_ids.shape
                plan = gc_planner.apply_to_layers(layers, batch_size=bsz, seq_len=seq_len)
                if hasattr(backbone, "gradient_checkpointing"):
                    backbone.gradient_checkpointing = plan.num_checkpointed_layers > 0

            embed_mod = getattr(backbone, "embed_tokens", None)
            if input_ids is not None and isinstance(embed_mod, nn.Module) and hasattr(embed_mod, "weight"):
                e_dev = embed_mod.weight.device
                if input_ids.device != e_dev:
                    input_ids = input_ids.to(e_dev)
                if isinstance(attention_mask, torch.Tensor) and attention_mask.device != e_dev:
                    attention_mask = attention_mask.to(e_dev)

            if labels is None or not ce_patch.enabled or kwargs.get("output_router_logits", False):
                if labels is not None and hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
                    labels = labels.to(model.lm_head.weight.device)
                return orig_fwd(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    **kwargs,
                )

            backbone_out = backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                **kwargs,
            )
            hidden_states = (
                backbone_out[0]
                if isinstance(backbone_out, tuple)
                else backbone_out.last_hidden_state
            )
            lm_dev = model.lm_head.weight.device
            if hidden_states.device != lm_dev:
                hidden_states = hidden_states.to(lm_dev)
            lm_ctx = torch.cuda.device(lm_dev) if lm_dev.type == "cuda" else nullcontext()
            with lm_ctx:
                loss, sup_logits = ce_patch(
                    hidden_states,
                    model.lm_head,
                    labels.to(lm_dev),
                    return_logits=return_logits,
                )
            return PatchedCausalLMOutput(loss=loss, logits=sup_logits)

        model.forward = _patched_hf_causal_lm_forward  # type: ignore[method-assign]

    summary = {
        "has_triton": HAS_TRITON,
        "chunk_rows": chunk_rows,
        "max_tokens_per_dispatch": max_tokens_per_dispatch,
        "heavy_expert_token_cap": heavy_expert_token_cap,
        "fp32_router": fp32_router,
        "tie_consistent_topk": tie_consistent_topk,
        "router_tie_eps": router_tie_eps,
        "hyper_connection_sites": 0,
        "grouped_moe_layers": len(moe_wrappers),
        "fused_lora_modules": len(lora_modules),
        "ngram_offload_path": "",
        "ngram_offload_bytes": 0,
        "selective_gc_layers": n_layers,
    }
    return Qwen4PatchController(
        ce_patch=ce_patch,
        hyper_modules=[],
        moe_wrappers=moe_wrappers,
        lora_modules=lora_modules,
        ngram_offload=None,
        gc_planner=gc_planner,
        applied_summary=summary,
    )


# ---------------------------------------------------------------------------
# 6. Real Hugging Face `Qwen/Qwen4-35B-A3B` Loader & Fused Runtime Patcher
# ---------------------------------------------------------------------------

QWEN4_35B_DEFAULT_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
QWEN4_DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "out_proj",
)


class _FusedQwen4LowRankHyperMixFn(torch.autograd.Function):
    """Fused autograd kernel for real HF `Qwen4MoeTextGatedResidual` (`hc_count=4, hc_lowrank=256`).

    Eliminates saving `[B, S, 4*H]` (`8192`-wide) `up_logits`, `sigmoid`, and `product`
    activations across all 81 Hyper-Connection sites (`153x` less extra saved activation HBM).
    """

    @staticmethod
    def forward(
        ctx: Any,
        hyper_input: torch.Tensor,
        norm_weight: torch.Tensor,
        down_weight: torch.Tensor,
        up_weight: torch.Tensor,
        inject_weight: torch.Tensor | None,
        hc_count: int,
        hidden_size: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = hyper_input.shape
        hc_hidden = hc_count * hidden_size
        x_2d = hyper_input.contiguous().view(-1, hc_hidden)
        n_tok = x_2d.shape[0]
        nw_c = norm_weight.contiguous()

        if HAS_TRITON and x_2d.is_cuda and hc_count == 4:
            normed_2d = torch.empty_like(x_2d)
            inv_rms = torch.empty((n_tok, 4), device=x_2d.device, dtype=torch.float32)
            block_h = 512 if hidden_size >= 512 else 64
            with torch.cuda.device(x_2d.device):
                _triton_qwen4_grouped_rmsnorm_1pw_fwd_kernel[(n_tok * 4,)](
                    x_2d,
                    nw_c,
                    normed_2d,
                    inv_rms,
                    hidden_size,
                    float(eps),
                    BLOCK_H=block_h,
                )
        else:
            x_g = x_2d.float().view(n_tok, hc_count, hidden_size)
            inv_rms = torch.rsqrt(x_g.pow(2).mean(dim=-1) + float(eps))
            normed_f = (x_g * inv_rms.unsqueeze(-1)).view(n_tok, hc_hidden) * (1.0 + nw_c.float())
            normed_2d = normed_f.to(x_2d.dtype)

        z_low = F.linear(normed_2d, down_weight)
        act_low = F.silu(z_low / float(hc_count))
        up_logits = F.linear(act_low, up_weight)

        if HAS_TRITON and x_2d.is_cuda and hc_count == 4:
            mixed_2d = torch.empty((n_tok, hidden_size), device=x_2d.device, dtype=x_2d.dtype)
            block_m = 256 if hidden_size >= 256 else 64
            grid_m = (hidden_size + block_m - 1) // block_m
            with torch.cuda.device(x_2d.device):
                _triton_qwen4_4stream_sig_mean_fwd_kernel[(n_tok, grid_m)](
                    up_logits,
                    normed_2d,
                    mixed_2d,
                    hidden_size,
                    BLOCK_H=block_m,
                )
        else:
            mix_w = torch.sigmoid(up_logits).view(n_tok, hc_count, hidden_size)
            mixed_2d = (mix_w * normed_2d.view(n_tok, hc_count, hidden_size)).mean(dim=1)

        has_inject = inject_weight is not None
        if has_inject and inject_weight is not None:
            v_inj = F.linear(normed_2d, inject_weight)
            inj_out = (2.0 * torch.sigmoid(v_inj / float(hc_count))).view(*orig_shape[:-1], hc_count)
            inj_w_save = inject_weight
        else:
            v_inj = torch.empty(0, device=x_2d.device, dtype=x_2d.dtype)
            inj_out = torch.empty(0, device=x_2d.device, dtype=x_2d.dtype)
            inj_w_save = torch.empty(0, device=x_2d.device, dtype=x_2d.dtype)

        ctx.save_for_backward(x_2d, inv_rms, z_low, v_inj, nw_c, down_weight, up_weight, inj_w_save)
        ctx.orig_shape = orig_shape
        ctx.hc_count = hc_count
        ctx.hidden_size = hidden_size
        ctx.eps = float(eps)
        ctx.has_inject = has_inject
        ctx.norm_requires_grad = bool(norm_weight.requires_grad)
        ctx.down_requires_grad = bool(down_weight.requires_grad)
        ctx.up_requires_grad = bool(up_weight.requires_grad)
        ctx.inj_requires_grad = bool(has_inject and inject_weight is not None and inject_weight.requires_grad)

        mixed_shaped = mixed_2d.view(*orig_shape[:-1], hidden_size)
        return mixed_shaped, hyper_input, inj_out

    @staticmethod
    def backward(
        ctx: Any,
        grad_mixed: torch.Tensor,
        grad_hyper_pass: torch.Tensor | None,
        grad_inj: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
    ]:
        x_2d, inv_rms, z_low, v_inj, nw_c, down_w, up_w, inj_w = ctx.saved_tensors
        hc_count = ctx.hc_count
        hidden_size = ctx.hidden_size
        hc_hidden = hc_count * hidden_size
        n_tok = x_2d.shape[0]
        dt = x_2d.dtype

        x_g = x_2d.float().view(n_tok, hc_count, hidden_size)
        u_flat = (x_g * inv_rms.unsqueeze(-1)).view(n_tok, hc_hidden)
        normed_2d = (u_flat * (1.0 + nw_c.float())).to(dt)

        scaled_z_f = z_low.float() / float(hc_count)
        sig_z = torch.sigmoid(scaled_z_f)
        act_low = (scaled_z_f * sig_z).to(dt)
        up_logits = F.linear(act_low, up_w)

        dmixed_2d = grad_mixed.contiguous().view(n_tok, hidden_size)
        if HAS_TRITON and x_2d.is_cuda and hc_count == 4:
            dup_logits = torch.empty_like(up_logits)
            dnormed = torch.empty_like(normed_2d)
            block_m = 256 if hidden_size >= 256 else 64
            grid_m = (hidden_size + block_m - 1) // block_m
            with torch.cuda.device(x_2d.device):
                _triton_qwen4_4stream_sig_mean_bwd_kernel[(n_tok, grid_m)](
                    dmixed_2d,
                    up_logits,
                    normed_2d,
                    dup_logits,
                    dnormed,
                    hidden_size,
                    BLOCK_H=block_m,
                )
        else:
            g_bcast = (dmixed_2d.float() / float(hc_count)).unsqueeze(1)
            sig_up_f = torch.sigmoid(up_logits.float()).view(n_tok, hc_count, hidden_size)
            sig_up_dt = sig_up_f.to(dt).float()
            y_g = normed_2d.float().view(n_tok, hc_count, hidden_size)
            dnormed = (g_bcast * sig_up_dt).to(dt).view(n_tok, hc_hidden)
            dmix_w = (g_bcast * y_g).to(dt).float()
            dup_logits = (dmix_w * sig_up_f * (1.0 - sig_up_f)).to(dt).view(n_tok, hc_hidden)

        dact_low = dup_logits.matmul(up_w)
        dup_w = dup_logits.t().matmul(act_low).to(up_w.dtype) if ctx.up_requires_grad else None

        dz_low = (
            (dact_low.float() / float(hc_count))
            * (sig_z * (1.0 + scaled_z_f * (1.0 - sig_z)))
        ).to(dt)
        dnormed = dnormed + dz_low.matmul(down_w)
        ddown_w = dz_low.t().matmul(normed_2d).to(down_w.dtype) if ctx.down_requires_grad else None

        dinj_w: torch.Tensor | None = None
        if ctx.has_inject and grad_inj is not None and grad_inj.numel() > 0:
            dinj_2d = grad_inj.contiguous().view(n_tok, hc_count).float()
            t_f = v_inj.float() / float(hc_count)
            sig_t = torch.sigmoid(t_f)
            dv = ((2.0 / float(hc_count)) * dinj_2d * sig_t * (1.0 - sig_t)).to(dt)
            dnormed = dnormed + dv.matmul(inj_w)
            if ctx.inj_requires_grad:
                dinj_w = dv.t().matmul(normed_2d).to(inj_w.dtype)

        dnormed_f = dnormed.float()
        dnorm_w = (dnormed_f * u_flat).sum(dim=0).to(nw_c.dtype) if ctx.norm_requires_grad else None

        du_g = (dnormed_f * (1.0 + nw_c.float())).view(n_tok, hc_count, hidden_size)
        u_g = u_flat.view(n_tok, hc_count, hidden_size)
        dx_f = (
            inv_rms.unsqueeze(-1)
            * (du_g - u_g * (du_g * u_g).mean(dim=-1, keepdim=True))
        ).view(n_tok, hc_hidden)
        if ctx.has_inject and grad_hyper_pass is not None and grad_hyper_pass.numel() > 0:
            dx_f = dx_f + grad_hyper_pass.contiguous().view(n_tok, hc_hidden).float()

        return (
            dx_f.to(dt).view(*ctx.orig_shape),
            dnorm_w,
            ddown_w,
            dup_w,
            dinj_w,
            None,
            None,
            None,
        )


class FusedQwen4LowRankHyperConnection:
    """Non-invasive runtime patcher for HF `Qwen4MoeTextGatedResidual` (`81` sites in 40-layer Qwen4)."""

    def __init__(self, hc_module: nn.Module, enabled: bool = True) -> None:
        self.hc_module = hc_module
        self.enabled = bool(enabled)
        self._orig_forward = hc_module.forward

    def install(self) -> FusedQwen4LowRankHyperConnection:
        self.hc_module.forward = self.__call__  # type: ignore[method-assign]
        return self

    def __call__(self, hyper_input: torch.Tensor) -> Any:
        ctx = torch.cuda.device(hyper_input.device) if hyper_input.is_cuda else nullcontext()
        with ctx:
            if not self.enabled:
                return self._orig_forward(hyper_input)
            mod = self.hc_module
            inj_mod = getattr(mod, "block_inject_weight", None)
            inj_w = inj_mod.weight if inj_mod is not None else None
            eps = float(getattr(mod.hc_norm, "eps", 1e-6))
            mixed, hyper_out, inj_weights = _FusedQwen4LowRankHyperMixFn.apply(
                hyper_input,
                mod.hc_norm.weight,
                mod.input_mix_weight_down.weight,
                mod.input_mix_weight_up.weight,
                inj_w,
                int(mod.hc_count),
                int(mod.hidden_size),
                eps,
            )
            if inj_mod is None:
                return mixed
            return mixed, hyper_out, inj_weights


class GroupedQwen4PrepackedMoEDispatch:
    """Non-invasive grouped Tensor-Core MoE dispatcher for real HF `Qwen4MoeTextSparseMoeBlock`.

    Operates directly on `Qwen4MoeTextExperts`'s pre-packed 3D parameters `gate_up_proj`
    (`[256, 1024, 2048]`) and `down_proj` (`[256, 2048, 512]`) with `0` extra HBM bytes,
    replacing `256`-expert Python `for expert_idx in expert_hit:` loops + `torch.where`
    GPU-CPU syncs with `FP32` tie-consistent `256`-expert routing, skew-bounded heavy-hitter
    + full-bank `torch.bmm`, Triton `_FusedSwiGLUFn`, and `2048`-token sub-chunk checkpointing.
    """

    def __init__(
        self,
        moe_block: nn.Module,
        enabled: bool = True,
        *,
        max_tokens_per_dispatch: int = 2048,
        heavy_expert_token_cap: int = 128,
        checkpoint_dispatch_chunks: bool = True,
        fp32_router: bool = True,
        tie_consistent_topk: bool = True,
        router_tie_eps: float = 0.0,
    ) -> None:
        self.moe_block = moe_block
        self.enabled = bool(enabled)
        self.max_tokens_per_dispatch = int(max_tokens_per_dispatch)
        self.heavy_expert_token_cap = int(heavy_expert_token_cap)
        self.checkpoint_dispatch_chunks = bool(checkpoint_dispatch_chunks)
        self.fp32_router = bool(fp32_router)
        self.tie_consistent_topk = bool(tie_consistent_topk)
        self.router_tie_eps = float(router_tie_eps)
        self._orig_forward = moe_block.forward

    def install(self) -> GroupedQwen4PrepackedMoEDispatch:
        self.moe_block._autohalo_grouped_moe = self.enabled  # type: ignore[attr-defined]
        self.moe_block.forward = self.__call__  # type: ignore[method-assign]
        return self

    def _dispatch_prepacked_chunk(
        self,
        chunk_x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_idx: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = chunk_x.shape
        experts_mod = self.moe_block.experts
        gu_bank: torch.Tensor = experts_mod.gate_up_proj
        dn_bank: torch.Tensor = experts_mod.down_proj
        num_experts = int(gu_bank.shape[0])
        top_k = int(topk_idx.shape[-1])

        slot_order = torch.argsort(topk_idx, dim=-1)
        topk_idx_asc = torch.gather(topk_idx, 1, slot_order)
        topk_weights_asc = torch.gather(topk_weights, 1, slot_order)

        flat_expert_ids = topk_idx_asc.reshape(-1)
        flat_weights = topk_weights_asc.reshape(-1).to(chunk_x.dtype)
        sorted_expert_ids, perm = torch.sort(flat_expert_ids, stable=True)
        inv_perm = torch.empty_like(perm)
        inv_perm.scatter_(0, perm, torch.arange(perm.numel(), device=perm.device))
        grouped_x = _BijectiveExpertGatherFn.apply(chunk_x, perm, inv_perm, top_k)
        grouped_w = flat_weights.index_select(0, perm).unsqueeze(-1)

        counts = torch.bincount(sorted_expert_ids, minlength=num_experts)
        active_ids = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1)
        if active_ids.numel() == 0:
            return torch.zeros_like(chunk_x)
        max_cnt = int(counts.max().item())
        n_active = int(active_ids.numel())
        offsets = torch.cumsum(counts, dim=0) - counts

        heavy_cap = max(32, self.heavy_expert_token_cap)
        if max_cnt > heavy_cap and n_active > 1:
            heavy_ids = torch.nonzero(counts > heavy_cap, as_tuple=False).squeeze(-1)
            tail_expert_mask = (counts > 0) & (counts <= heavy_cap)
            grouped_out = grouped_x.new_zeros((grouped_x.shape[0], hidden_dim))

            for eid in heavy_ids.tolist():
                cnt_e = int(counts[eid].item())
                start_e = int(offsets[eid].item())
                end_e = start_e + cnt_e
                x_e = grouped_x[start_e:end_e]
                gu_e = F.linear(x_e, gu_bank[eid])
                inter_e = _FusedSwiGLUFn.apply(gu_e)
                out_e = F.linear(inter_e, dn_bank[eid])
                idx_e = torch.arange(start_e, end_e, device=chunk_x.device)
                grouped_out = grouped_out.index_copy(0, idx_e, out_e)

            if bool(tail_expert_mask.any().item()):
                is_tail_tok = tail_expert_mask.index_select(0, sorted_expert_ids)
                tail_pos = torch.nonzero(is_tail_tok, as_tuple=False).squeeze(-1)
                tail_eids = sorted_expert_ids.index_select(0, tail_pos)
                tail_x = grouped_x.index_select(0, tail_pos)
                tail_counts = torch.where(tail_expert_mask, counts, torch.zeros_like(counts))
                tail_max_cnt = int(tail_counts.max().item())
                tail_active = torch.nonzero(tail_expert_mask, as_tuple=False).squeeze(-1)
                n_tail_active = int(tail_active.numel())
                within_tail = tail_pos - offsets.index_select(0, tail_eids)

                use_full_tail = (
                    not gu_bank.requires_grad
                    and (n_tail_active == num_experts or n_tail_active * 2 >= num_experts)
                )
                if use_full_tail:
                    n_slots_t = num_experts
                    padded_slot_t = tail_eids * tail_max_cnt + within_tail
                    gu_w_t = gu_bank
                    dn_w_t = dn_bank
                else:
                    n_slots_t = n_tail_active
                    cmap = torch.zeros(num_experts, device=chunk_x.device, dtype=torch.long)
                    cmap.scatter_(0, tail_active, torch.arange(n_tail_active, device=chunk_x.device))
                    padded_slot_t = cmap.index_select(0, tail_eids) * tail_max_cnt + within_tail
                    gu_w_t = gu_bank.index_select(0, tail_active)
                    dn_w_t = dn_bank.index_select(0, tail_active)

                padded_tail_x = tail_x.new_zeros((n_slots_t * tail_max_cnt, hidden_dim))
                padded_tail_x = padded_tail_x.index_copy(0, padded_slot_t, tail_x).view(
                    n_slots_t, tail_max_cnt, hidden_dim
                )
                gu_t = torch.bmm(padded_tail_x, gu_w_t.transpose(1, 2))
                inter_t = _FusedSwiGLUFn.apply(gu_t)
                dn_t = torch.bmm(inter_t, dn_w_t.transpose(1, 2))
                tail_out = dn_t.view(n_slots_t * tail_max_cnt, hidden_dim).index_select(0, padded_slot_t)
                grouped_out = grouped_out.index_copy(0, tail_pos, tail_out)
        else:
            within_pos = (
                torch.arange(grouped_x.shape[0], device=chunk_x.device)
                - offsets.index_select(0, sorted_expert_ids)
            )
            use_full_bank = (
                not gu_bank.requires_grad
                and (n_active == num_experts or n_active * 2 >= num_experts)
            )
            if use_full_bank:
                n_slots = num_experts
                padded_slot = sorted_expert_ids * max_cnt + within_pos
                gu_w = gu_bank
                dn_w = dn_bank
            else:
                n_slots = n_active
                cmap = torch.zeros(num_experts, device=chunk_x.device, dtype=torch.long)
                cmap.scatter_(0, active_ids, torch.arange(n_active, device=chunk_x.device))
                padded_slot = cmap.index_select(0, sorted_expert_ids) * max_cnt + within_pos
                gu_w = gu_bank.index_select(0, active_ids)
                dn_w = dn_bank.index_select(0, active_ids)

            padded_x = grouped_x.new_zeros((n_slots * max_cnt, hidden_dim))
            padded_x = padded_x.index_copy(0, padded_slot, grouped_x).view(n_slots, max_cnt, hidden_dim)
            gu_out = torch.bmm(padded_x, gu_w.transpose(1, 2))
            inter_out = _FusedSwiGLUFn.apply(gu_out)
            dn_out = torch.bmm(inter_out, dn_w.transpose(1, 2))
            grouped_out = dn_out.view(n_slots * max_cnt, hidden_dim).index_select(0, padded_slot)

        weighted_out = grouped_out * grouped_w
        return _BijectiveExpertScatterFn.apply(
            weighted_out,
            perm,
            inv_perm,
            num_tokens,
            top_k,
        )

    def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
        ctx = torch.cuda.device(hidden_states.device) if hidden_states.is_cuda else nullcontext()
        with ctx:
            if not self.enabled or len(getattr(self.moe_block.gate, "_forward_hooks", {})) > 0:
                return self._orig_forward(hidden_states)

            orig_shape = hidden_states.shape
            hidden_dim = orig_shape[-1]
            flat_x = hidden_states.reshape(-1, hidden_dim)
            num_tokens = flat_x.shape[0]

            gate_mod = self.moe_block.gate
            top_k = int(gate_mod.top_k)
            norm_topk = bool(getattr(gate_mod, "norm_topk_prob", True))

            shared_out = self.moe_block.shared_expert(flat_x)
            shared_gate = torch.sigmoid(self.moe_block.shared_expert_gate(flat_x))
            shared_contrib = shared_gate * shared_out

            topk_weights, topk_idx, _ = compute_moe_router_topk(
                gate_mod,
                flat_x,
                top_k,
                norm_topk_prob=norm_topk,
                fp32_router=self.fp32_router,
                tie_consistent_topk=self.tie_consistent_topk,
                tie_eps=self.router_tie_eps,
            )

            if num_tokens <= self.max_tokens_per_dispatch:
                routed_out = self._dispatch_prepacked_chunk(flat_x, topk_weights, topk_idx)
            else:
                use_sub_ckpt = (
                    self.checkpoint_dispatch_chunks
                    and self.moe_block.training
                    and flat_x.requires_grad
                )
                chunks: list[torch.Tensor] = []
                for start in range(0, num_tokens, self.max_tokens_per_dispatch):
                    end = min(start + self.max_tokens_per_dispatch, num_tokens)
                    if use_sub_ckpt:
                        chunks.append(
                            checkpoint(
                                self._dispatch_prepacked_chunk,
                                flat_x[start:end],
                                topk_weights[start:end],
                                topk_idx[start:end],
                                use_reentrant=False,
                                preserve_rng_state=True,
                            )
                        )
                    else:
                        chunks.append(
                            self._dispatch_prepacked_chunk(
                                flat_x[start:end],
                                topk_weights[start:end],
                                topk_idx[start:end],
                            )
                        )
                routed_out = torch.cat(chunks, dim=0)

            return (routed_out + shared_contrib).view(*orig_shape)


class Qwen4PinnedCpuNgramGather(nn.Module):
    """Zero-duplication CPU gather + pinned staging H2D wrapper for 38.15 GiB `Qwen4MoeTextNGramEmbedding`."""

    def __init__(self, embedding: nn.Embedding, enabled: bool = True) -> None:
        super().__init__()
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim
        self.padding_idx = embedding.padding_idx
        self.enabled = bool(enabled)
        # Share the existing 38.15 GiB CPU weight parameter WITHOUT copying or doubling host RAM!
        embedding.weight.requires_grad_(False)
        self.weight = embedding.weight

    @property
    def offloaded_hbm_bytes(self) -> int:
        if self.weight.device.type != "cpu":
            return 0
        return int(self.weight.numel() * self.weight.element_size())

    def set_enabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        cpu_ids = ngram_ids.to("cpu") if ngram_ids.device.type != "cpu" else ngram_ids
        gathered = F.embedding(cpu_ids, self.weight, padding_idx=self.padding_idx)
        if self.enabled and torch.cuda.is_available():
            try:
                return gathered.pin_memory()
            except RuntimeError:
                return gathered
        return gathered


def harden_hf_qwen4_moe_routers_fp32(
    model: nn.Module,
    *,
    tie_eps: float = 0.0,
) -> int:
    """Install `FP32` tie-consistent routing onto stock `Qwen4MoeTextTopKRouter` modules."""
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        return 0
    count = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None) if mlp is not None else None
        if gate is None or not hasattr(gate, "weight") or not hasattr(gate, "top_k"):
            continue
        if hasattr(gate, "_autohalo_pre_harden_forward"):
            continue
        gate._autohalo_pre_harden_forward = gate.forward  # type: ignore[attr-defined]

        def _make_gate_fwd(g_mod: nn.Module) -> Any:
            def _fp32_gate_fwd(hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                flat = hidden_states.reshape(-1, int(g_mod.hidden_dim))
                rw, sel, r_logits = compute_moe_router_topk(
                    g_mod,
                    flat,
                    int(g_mod.top_k),
                    norm_topk_prob=bool(getattr(g_mod, "norm_topk_prob", True)),
                    fp32_router=True,
                    tie_consistent_topk=True,
                    tie_eps=tie_eps,
                )
                return r_logits, rw.to(r_logits.dtype), sel

            return _fp32_gate_fwd

        gate.forward = _make_gate_fwd(gate)  # type: ignore[method-assign]
        count += 1
    return count


def restore_hf_qwen4_moe_routers(model: nn.Module) -> int:
    """Restore original `Qwen4MoeTextTopKRouter.forward` after hardened parity evaluation."""
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        return 0
    restored = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None) if mlp is not None else None
        if gate is not None and hasattr(gate, "_autohalo_pre_harden_forward"):
            gate.forward = gate._autohalo_pre_harden_forward  # type: ignore[method-assign]
            delattr(gate, "_autohalo_pre_harden_forward")
            restored += 1
    return restored


def build_qwen4_cpu_ple_device_map(
    text_config: Any,
    *,
    target_device: str = "cuda:0",
    ple_device: str = "cpu",
) -> dict[str, str]:
    """Construct an explicit `device_map` keeping all 40 neural layers (`65.26 GiB`) on `target_device`
    while pinning the `38.15 GiB` `ple.ple_embedding.ngram_embedding` table directly to `ple_device` (`cpu` or GPU).
    """
    n_layers = int(getattr(text_config, "num_hidden_layers", 40))
    ple_1idx = set(getattr(text_config, "ple_layer_ids", None) or [])
    layer_types = list(getattr(text_config, "layer_types", None) or [])

    dmap: dict[str, str] = {
        "model.embed_tokens": target_device,
        "model.rotary_emb": target_device,
        "model.hyper_connection_mixer": target_device,
        "lm_head": target_device,
    }
    for idx in range(n_layers):
        if (idx + 1) in ple_1idx and str(ple_device) != str(target_device):
            ltype = layer_types[idx] if idx < len(layer_types) else "linear_attention"
            attn_attr = "linear_attn" if ltype == "linear_attention" else "self_attn"
            dmap[f"model.layers.{idx}.attn_hyper_connection"] = target_device
            dmap[f"model.layers.{idx}.mlp_hyper_connection"] = target_device
            dmap[f"model.layers.{idx}.{attn_attr}"] = target_device
            dmap[f"model.layers.{idx}.mlp"] = target_device
            dmap[f"model.layers.{idx}.ple.key_proj"] = target_device
            dmap[f"model.layers.{idx}.ple.value_proj"] = target_device
            dmap[f"model.layers.{idx}.ple.norm_key"] = target_device
            dmap[f"model.layers.{idx}.ple.norm_query"] = target_device
            dmap[f"model.layers.{idx}.ple.norm_conv"] = target_device
            dmap[f"model.layers.{idx}.ple.conv1d"] = target_device
            dmap[f"model.layers.{idx}.ple.ple_embedding.layer_multipliers"] = target_device
            dmap[f"model.layers.{idx}.ple.ple_embedding.ngram_heads_vocab_sizes"] = target_device
            dmap[f"model.layers.{idx}.ple.ple_embedding.ngram_heads_offsets"] = target_device
            dmap[f"model.layers.{idx}.ple.ple_embedding.ngram_embedding"] = ple_device
        else:
            dmap[f"model.layers.{idx}"] = target_device
    return dmap


def build_qwen4_balanced_2gpu_device_map(
    text_config: Any,
    *,
    devices: tuple[str, str] = ("cuda:0", "cuda:1"),
    ple_device: str = "cpu",
    split_layer: int | None = None,
) -> dict[str, str]:
    """Construct a balanced 2-GPU NVLink pipeline `device_map` (`~33 GiB` on GPU 0 + `~32 GiB` on GPU 1).

    Places `embed_tokens`, `rotary_emb`, and `layers[0..split-1]` on `devices[0]` (leaving
    `ple.ple_embedding.ngram_embedding` on `ple_device`, default `"cpu"` for `38.15 GiB` HBM savings),
    and `layers[split..n_layers-1]`, `hyper_connection_mixer`, and `lm_head` on `devices[1]`.
    """
    dev0, dev1 = str(devices[0]), str(devices[1])
    n_layers = int(getattr(text_config, "num_hidden_layers", 40))
    split = int(split_layer) if split_layer is not None else (n_layers // 2)
    split = max(1, min(n_layers - 1, split)) if n_layers >= 2 else n_layers
    ple_1idx = set(getattr(text_config, "ple_layer_ids", None) or [])
    layer_types = list(getattr(text_config, "layer_types", None) or [])

    dmap: dict[str, str] = {
        "model.embed_tokens": dev0,
        "model.rotary_emb": dev0,
        "model.hyper_connection_mixer": dev1,
        "lm_head": dev1,
    }
    for idx in range(n_layers):
        stage_dev = dev0 if idx < split else dev1
        if (idx + 1) in ple_1idx and str(ple_device) != stage_dev:
            ltype = layer_types[idx] if idx < len(layer_types) else "linear_attention"
            attn_attr = "linear_attn" if ltype == "linear_attention" else "self_attn"
            dmap[f"model.layers.{idx}.attn_hyper_connection"] = stage_dev
            dmap[f"model.layers.{idx}.mlp_hyper_connection"] = stage_dev
            dmap[f"model.layers.{idx}.{attn_attr}"] = stage_dev
            dmap[f"model.layers.{idx}.mlp"] = stage_dev
            dmap[f"model.layers.{idx}.ple.key_proj"] = stage_dev
            dmap[f"model.layers.{idx}.ple.value_proj"] = stage_dev
            dmap[f"model.layers.{idx}.ple.norm_key"] = stage_dev
            dmap[f"model.layers.{idx}.ple.norm_query"] = stage_dev
            dmap[f"model.layers.{idx}.ple.norm_conv"] = stage_dev
            dmap[f"model.layers.{idx}.ple.conv1d"] = stage_dev
            dmap[f"model.layers.{idx}.ple.ple_embedding.layer_multipliers"] = stage_dev
            dmap[f"model.layers.{idx}.ple.ple_embedding.ngram_heads_vocab_sizes"] = stage_dev
            dmap[f"model.layers.{idx}.ple.ple_embedding.ngram_heads_offsets"] = stage_dev
            dmap[f"model.layers.{idx}.ple.ple_embedding.ngram_embedding"] = str(ple_device)
        else:
            dmap[f"model.layers.{idx}"] = stage_dev
    return dmap


def _move_tensor_tree(obj: Any, target_device: torch.device) -> Any:
    """Recursively align tensors inside positional args, tuples, lists, and dicts to `target_device`."""
    if isinstance(obj, torch.Tensor):
        return obj if obj.device == target_device else obj.to(target_device)
    if isinstance(obj, tuple):
        return tuple(_move_tensor_tree(x, target_device) for x in obj)
    if isinstance(obj, list):
        return [_move_tensor_tree(x, target_device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tensor_tree(v, target_device) for k, v in obj.items()}
    return obj


def _primary_module_device(module: nn.Module) -> torch.device | None:
    """Return the execution device of `module`, ignoring CPU-offloaded `ngram_embedding` tables."""
    for name, param in module.named_parameters():
        if "ngram_embedding" in name:
            continue
        if param.device.type != "meta":
            return param.device
    for name, buf in module.named_buffers():
        if "ngram_embedding" in name:
            continue
        if buf.device.type != "meta":
            return buf.device
    return None


def _wrap_qwen4_layer_gc_cuda_contexts(model: nn.Module) -> int:
    """Wrap each multi-GPU `GradientCheckpointingLayer._gradient_checkpointing_func` with `torch.cuda.device(dev)`.

    Guarantees that both forward execution and `torch.utils.checkpoint` backward recomputation
    of third-party Triton kernels (e.g. `fla`'s `chunk_gated_delta_rule`) and Auto-Halo Triton
    kernels on secondary GPUs (`cuda:1+`) execute on the layer's actual CUDA device context,
    and that `torch.utils.checkpoint` tracks RNG state on the layer's device.
    """
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        return 0
    wrapped = 0
    for layer in layers:
        dev = _primary_module_device(layer)
        if dev is None or dev.type != "cuda":
            continue
        gc_fn = getattr(layer, "_gradient_checkpointing_func", None)
        if not callable(gc_fn):
            continue
        if getattr(gc_fn, "_autohalo_dev_wrapped", None) == str(dev):
            wrapped += 1
            continue

        def _make_dev_gc_fn(orig_gc_fn: Any, target_dev: torch.device) -> Any:
            def _dev_gc_fn(fn: Any, *args: Any, **kwargs: Any) -> Any:
                aligned_args = _move_tensor_tree(args, target_dev)
                aligned_kwargs = _move_tensor_tree(kwargs, target_dev)

                def _wrapped_inner(*i_args: Any, **i_kwargs: Any) -> Any:
                    with torch.cuda.device(target_dev):
                        return fn(*i_args, **i_kwargs)

                with torch.cuda.device(target_dev):
                    return orig_gc_fn(_wrapped_inner, *aligned_args, **aligned_kwargs)

            _dev_gc_fn._autohalo_dev_wrapped = str(target_dev)  # type: ignore[attr-defined]
            return _dev_gc_fn

        layer._gradient_checkpointing_func = _make_dev_gc_fn(gc_fn, dev)  # type: ignore[attr-defined]
        wrapped += 1
    return wrapped


def install_qwen4_pipeline_device_bridges(
    model: nn.Module,
    *,
    force_install: bool = False,
    transform_fn: Any | None = None,
) -> dict[str, Any]:
    """Install checkpoint-safe cross-device pre-hooks & CUDA device contexts across 2-GPU pipeline boundaries (`cuda:0 -> cuda:1`).

    Ensures `hidden_states`, `position_embeddings` `(cos, sin)`, `attention_mask`, `conv_mask`,
    `ple_input_ids`, and any tensor kwargs automatically move to each layer's execution device
    before entering `GradientCheckpointingLayer`, AND ensures every `cuda:1+` module `forward`
    and `_gradient_checkpointing_func` runs inside `with torch.cuda.device(target_dev):` so
    Triton / `fla` kernels never launch on `cuda:0` with `cuda:1` pointers, while leaving CPU
    `ngram_embedding` untouched.
    """
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    embed_mod = getattr(backbone, "embed_tokens", None)
    hc_mixer = getattr(backbone, "hyper_connection_mixer", None)
    lm_head = getattr(model, "lm_head", None)

    stage_devices: list[tuple[str, nn.Module, torch.device]] = []
    if isinstance(embed_mod, nn.Module):
        d = _primary_module_device(embed_mod)
        if d is not None:
            stage_devices.append(("model.embed_tokens", embed_mod, d))
    if isinstance(layers, nn.ModuleList):
        for idx, layer in enumerate(layers):
            d = _primary_module_device(layer)
            if d is not None:
                stage_devices.append((f"model.layers.{idx}", layer, d))
    if isinstance(hc_mixer, nn.Module):
        d = _primary_module_device(hc_mixer)
        if d is not None:
            stage_devices.append(("model.hyper_connection_mixer", hc_mixer, d))
    if isinstance(lm_head, nn.Module):
        d = _primary_module_device(lm_head)
        if d is not None:
            stage_devices.append(("lm_head", lm_head, d))

    unique_devices = sorted({str(d) for _, _, d in stage_devices})
    if len(unique_devices) <= 1 and not force_install:
        return {
            "installed": False,
            "unique_devices": unique_devices,
            "bridged_modules": [],
        }

    # Remove any prior Auto-Halo bridge hooks cleanly for idempotency
    prev_handles = getattr(model, "_autohalo_device_bridge_handles", None)
    if isinstance(prev_handles, list):
        for h in prev_handles:
            h.remove()

    handles = []
    bridged_names: list[str] = []
    mover = transform_fn if callable(transform_fn) else _move_tensor_tree

    for mod_name, mod_obj, target_dev in stage_devices:
        def _make_pre_hook(dev: torch.device, m_name: str):
            def _align_inputs(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
                if callable(transform_fn):
                    return mover(m_name, dev, args, kwargs)
                return _move_tensor_tree(args, dev), _move_tensor_tree(kwargs, dev)

            return _align_inputs

        handles.append(mod_obj.register_forward_pre_hook(_make_pre_hook(target_dev, mod_name), with_kwargs=True))
        # Wrap module forward with `with torch.cuda.device(target_dev):` for non-GC and third-party Triton kernels
        if target_dev.type == "cuda" and not hasattr(mod_obj, "_autohalo_dev_wrapped_fwd"):
            orig_mod_fwd = mod_obj.forward

            def _make_dev_fwd(orig_f: Any, dev: torch.device) -> Any:
                def _dev_fwd(*args: Any, **kwargs: Any) -> Any:
                    with torch.cuda.device(dev):
                        return orig_f(*args, **kwargs)

                return _dev_fwd

            mod_obj._autohalo_dev_wrapped_fwd = orig_mod_fwd  # type: ignore[attr-defined]
            mod_obj.forward = _make_dev_fwd(orig_mod_fwd, target_dev)  # type: ignore[method-assign]
        bridged_names.append(mod_name)

    _wrap_qwen4_layer_gc_cuda_contexts(model)
    # Also ensure any future `model.gradient_checkpointing_enable(...)` call preserves per-layer CUDA device contexts
    if hasattr(model, "gradient_checkpointing_enable") and not hasattr(model, "_autohalo_orig_gc_enable"):
        orig_gc_enable = model.gradient_checkpointing_enable
        model._autohalo_orig_gc_enable = orig_gc_enable  # type: ignore[attr-defined]

        def _wrapped_gc_enable(*args: Any, **kwargs: Any) -> Any:
            res = orig_gc_enable(*args, **kwargs)
            _wrap_qwen4_layer_gc_cuda_contexts(model)
            return res

        model.gradient_checkpointing_enable = _wrapped_gc_enable  # type: ignore[method-assign]

    model._autohalo_device_bridge_handles = handles  # type: ignore[attr-defined]
    model._autohalo_stage_devices = {name: str(dev) for name, _, dev in stage_devices}  # type: ignore[attr-defined]
    return {
        "installed": True,
        "unique_devices": unique_devices,
        "bridged_modules": bridged_names,
    }


def load_hf_qwen4_tokenizer(
    repo_id: str = DEFAULT_PRIMARY_MODEL_ID,
    *,
    revision: str = QWEN4_35B_DEFAULT_REVISION,
    subfolder: str = "tokenizer-compat",
) -> Any:
    """Load the fast Rust `tokenizer-compat` tokenizer for `Qwen/Qwen4-35B-A3B` (`0` `xgrammar` dep)."""
    import os

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo_id, revision=revision, subfolder=subfolder)
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token
    return tok


def load_hf_qwen4_35b_text_causal_lm(
    repo_id: str = DEFAULT_PRIMARY_MODEL_ID,
    *,
    revision: str | None = QWEN4_35B_DEFAULT_REVISION,
    device: str | torch.device = "cuda:0",
    ple_device: str = "cpu",
    offload_ple_ngram: bool = True,
    device_map: str | dict[str, str] | None = None,
    multi_gpu: bool | None = None,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
    experts_implementation: str = "eager",
    use_kernels: bool = False,
    text_config_override: Any | None = None,
) -> Any:
    """Load real 40-layer `Qwen/Qwen4-35B-A3B` into `Qwen4MoeForCausalLM` (`65.26 GiB` neural weights
    + `38.15 GiB` 10M n-gram PLE table; skipping `model.visual.*` and `mtp.*`).

    Supports:
      - Single `80 GB` / `141 GB` GPU with CPU PLE offload (`device="cuda:0", offload_ple_ngram=True`).
      - Single `180 GB` B200 100% HBM3e-resident (`device="cuda:0", offload_ple_ngram=False`).
      - Balanced 2-GPU `160 GB` NVLink pipeline sharding (`device_map="balanced_2gpu"` or `multi_gpu=True`
        on `>= 2` GPUs: `layers[0..19]` on `cuda:0` + `layers[20..39] + lm_head` on `cuda:1` +
        automatic checkpoint-safe cross-device bridges).
    """
    import os

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from accelerate.hooks import remove_hook_from_submodules
    from transformers import AutoConfig, Qwen4MoeForCausalLM

    # Guard upstream `transformers.integrations.moe` against PyTorch < 2.11 missing `memory_clock_rate`
    # on `_CudaDeviceProperties` and PyTorch < 2.9 missing autograd backward on `torch._grouped_mm`.
    try:
        import transformers.integrations.moe as _hf_moe

        def _safe_cuda_strategy(dev: torch.device) -> tuple[float, bool]:
            props = torch.cuda.get_device_properties(dev)
            clk = getattr(props, "memory_clock_rate", 0) or 2_619_000
            bus_bits = getattr(props, "memory_bus_width", 0) or 5120
            bw = 2.0 * float(clk) * 1e3 * float(bus_bits) / 8.0
            return bw, torch.cuda.get_device_capability(dev)[0] in (9, 10)

        _hf_moe._cuda_strategy = _safe_cuda_strategy  # type: ignore[assignment]
        if hasattr(_hf_moe, "_DEVICE_STRATEGIES"):
            _hf_moe._DEVICE_STRATEGIES["cuda"] = _safe_cuda_strategy

        if hasattr(_hf_moe, "_can_use_grouped_mm") and not hasattr(_hf_moe, "_autohalo_orig_can_use_gmm"):
            _orig_can_gmm = _hf_moe._can_use_grouped_mm
            _hf_moe._autohalo_orig_can_use_gmm = _orig_can_gmm  # type: ignore[attr-defined]

            def _safe_can_use_grouped_mm(inp: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> bool:
                if (inp.requires_grad or w.requires_grad) and not hasattr(F, "grouped_mm"):
                    return False
                return bool(_orig_can_gmm(inp, w, offs))

            _hf_moe._can_use_grouped_mm = _safe_can_use_grouped_mm
    except Exception:
        pass

    if text_config_override is not None:
        text_cfg = text_config_override
    else:
        full_cfg = AutoConfig.from_pretrained(repo_id, revision=revision)
        text_cfg = getattr(full_cfg, "text_config", full_cfg)

    text_cfg.__dict__["use_cache"] = False
    if hasattr(text_cfg, "output_router_logits"):
        text_cfg.output_router_logits = False

    target_dev_str = str(device)
    resolved_ple_dev = str(ple_device) if offload_ple_ngram else (
        "cuda:0" if target_dev_str in ("auto", "balanced_2gpu") else target_dev_str
    )

    use_2gpu = (
        device_map == "balanced_2gpu"
        or (device_map is None and multi_gpu is True and torch.cuda.is_available() and torch.cuda.device_count() >= 2)
        or (
            device_map is None
            and multi_gpu is None
            and target_dev_str in ("auto", "balanced_2gpu")
            and torch.cuda.is_available()
            and torch.cuda.device_count() >= 2
        )
    )
    if isinstance(device_map, dict):
        dmap = dict(device_map)
    elif use_2gpu:
        dmap = build_qwen4_balanced_2gpu_device_map(
            text_cfg,
            devices=("cuda:0", "cuda:1"),
            ple_device=resolved_ple_dev,
        )
    else:
        single_dev = "cuda:0" if target_dev_str in ("auto", "balanced_2gpu") else target_dev_str
        dmap = build_qwen4_cpu_ple_device_map(
            text_cfg,
            target_device=single_dev,
            ple_device=resolved_ple_dev,
        )

    model = Qwen4MoeForCausalLM.from_pretrained(
        repo_id,
        revision=revision,
        config=text_cfg,
        dtype=dtype,
        attn_implementation=attn_implementation,
        experts_implementation=experts_implementation,
        low_cpu_mem_usage=True,
        use_kernels=use_kernels,
        device_map=dmap,
    )
    # Strip accelerate's `AlignDevicesHook` so CPU `ngram_embedding.weight` (38.15 GiB) stays permanently on CPU,
    # then install our checkpoint-safe cross-device pipeline bridges if sharded across 2+ GPUs!
    remove_hook_from_submodules(model)
    for mod_name, submod in model.named_modules():
        if mod_name.endswith("ngram_embedding") and hasattr(submod, "weight"):
            submod.weight.requires_grad_(False)
    bridge_info = install_qwen4_pipeline_device_bridges(model)
    model._autohalo_device_map = dmap  # type: ignore[attr-defined]
    model._autohalo_bridge_info = bridge_info  # type: ignore[attr-defined]
    return model


def apply_hf_qwen4_35b_patches(
    model: nn.Module,
    *,
    chunk_rows: int = 1024,
    max_tokens_per_dispatch: int = 2048,
    heavy_expert_token_cap: int = 128,
    fp32_router: bool = True,
    tie_consistent_topk: bool = True,
    router_tie_eps: float = 0.0,
    enable_pinned_ple_staging: bool = True,
    vram_budget_bytes: int = 79 * (1024**3),
    static_resident_bytes: int = 66 * (1024**3),
    min_planning_seq_len: int = 2048,
    respect_explicit_full_gc: bool = True,
) -> Qwen4PatchController:
    """Install all 5 Auto-Halo runtime patches onto a loaded HF `Qwen4MoeForCausalLM` (`Qwen/Qwen4-35B-A3B`).

    Patches installed in-place (`100%` identical `state_dict()` keys, toggleable via `ctrl.bisect_handles()`):
      1. `SupervisedChunkedCrossEntropy`: `248,320`-vocab chunked Triton online-LSE CE (`0.47 GiB` vs `18.95+ GiB`).
      2. `FusedQwen4LowRankHyperConnection`: Fused Triton grouped `(1+w)` RMSNorm + 4-stream low-rank sigmoid mixer across all `81` sites.
      3. `GroupedQwen4PrepackedMoEDispatch` + `FusedInplaceLoraLinear`: `FP32` tie-consistent `256`-expert routing + zero-copy 3D-bank batched `bmm` + Triton `_FusedSwiGLUFn` + sub-chunk checkpointing across all `40` layers (`10,240` experts).
      4. `Qwen4PinnedCpuNgramGather`: Zero-duplication pinned staging gather on the `38.15 GiB` CPU `ngram_embedding`.
      5. `SelectiveGCPlanner`: Per-shape analytical layer checkpointing across all `40` `GradientCheckpointingLayer`s.
    """
    ce_patch = SupervisedChunkedCrossEntropy(chunk_rows=chunk_rows)
    model._autohalo_ce = ce_patch  # type: ignore[attr-defined]

    lora_modules: list[FusedInplaceLoraLinear] = [
        m for m in model.modules() if isinstance(m, FusedInplaceLoraLinear)
    ]
    for lm in lora_modules:
        lm.set_fused(True)

    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)

    # 1. Patch all 81 `Qwen4MoeTextGatedResidual` Hyper-Connection modules
    hyper_patches: list[Any] = []
    for submod in backbone.modules():
        if (
            hasattr(submod, "hc_norm")
            and hasattr(submod, "input_mix_weight_down")
            and hasattr(submod, "input_mix_weight_up")
            and hasattr(submod, "hc_count")
        ):
            existing_hc = getattr(submod, "_autohalo_hc_patch", None)
            if isinstance(existing_hc, FusedQwen4LowRankHyperConnection):
                existing_hc.enabled = True
                hyper_patches.append(existing_hc)
            else:
                hc_p = FusedQwen4LowRankHyperConnection(submod, enabled=True).install()
                submod._autohalo_hc_patch = hc_p  # type: ignore[attr-defined]
                hyper_patches.append(hc_p)

    # 2. Patch all 40 `Qwen4MoeTextSparseMoeBlock` 256-expert 3D-packed MoE blocks
    moe_wrappers: list[Any] = []
    if isinstance(layers, nn.ModuleList):
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            experts_mod = getattr(mlp, "experts", None) if mlp is not None else None
            if (
                mlp is not None
                and hasattr(mlp, "gate")
                and experts_mod is not None
                and hasattr(experts_mod, "gate_up_proj")
                and hasattr(experts_mod, "down_proj")
            ):
                existing_moe = getattr(mlp, "_autohalo_moe_patch", None)
                if isinstance(existing_moe, GroupedQwen4PrepackedMoEDispatch):
                    existing_moe.enabled = True
                    existing_moe.fp32_router = bool(fp32_router)
                    existing_moe.tie_consistent_topk = bool(tie_consistent_topk)
                    existing_moe.router_tie_eps = float(router_tie_eps)
                    mlp._autohalo_grouped_moe = True  # type: ignore[attr-defined]
                    moe_wrappers.append(existing_moe)
                else:
                    mw = GroupedQwen4PrepackedMoEDispatch(
                        mlp,
                        enabled=True,
                        max_tokens_per_dispatch=max_tokens_per_dispatch,
                        heavy_expert_token_cap=heavy_expert_token_cap,
                        fp32_router=fp32_router,
                        tie_consistent_topk=tie_consistent_topk,
                        router_tie_eps=router_tie_eps,
                    ).install()
                    mlp._autohalo_moe_patch = mw  # type: ignore[attr-defined]
                    moe_wrappers.append(mw)

    # 3. Wrap CPU `ple.ple_embedding.ngram_embedding` with zero-duplication pinned staging gather
    ngram_offload: Any = None
    ngram_path = ""
    for mod_path, submod in list(model.named_modules()):
        if not mod_path.endswith("ngram_embedding"):
            continue
        parts = mod_path.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        leaf = parts[-1]
        if isinstance(submod, nn.Embedding) and submod.weight.device.type == "cpu":
            ngram_offload = Qwen4PinnedCpuNgramGather(submod, enabled=enable_pinned_ple_staging)
            setattr(parent, leaf, ngram_offload)
            ngram_path = mod_path
            break
        if isinstance(submod, Qwen4PinnedCpuNgramGather):
            ngram_offload = submod
            ngram_offload.set_enabled(enable_pinned_ple_staging)
            ngram_path = mod_path
            break

    # 4. Calibrate `SelectiveGCPlanner` for 40-layer hybrid Qwen4Moe (`65.26 GiB` neural resident on `79.18 GiB` H100)
    cfg = getattr(model, "config", None)
    n_layers = len(layers) if isinstance(layers, nn.ModuleList) else int(getattr(cfg, "num_hidden_layers", 40))
    h_size = int(getattr(cfg, "hidden_size", 2048))
    hc_cnt = int(getattr(cfg, "hc_count", 4))
    top_k_cfg = int(getattr(cfg, "num_experts_per_tok", 8))
    qwen4_act_mult = max(48.0, float(top_k_cfg) * 16.0)

    # Ensure every `GradientCheckpointingLayer` has a non-reentrant `_gradient_checkpointing_func` assigned
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    _wrap_qwen4_layer_gc_cuda_contexts(model)

    gc_planner = SelectiveGCPlanner(
        vram_budget_bytes=vram_budget_bytes,
        static_resident_bytes=static_resident_bytes,
        ce_workspace_bytes=1 * (1024**3),
        num_layers=n_layers,
        hidden_size=h_size,
        num_streams=hc_cnt,
        activation_multiplier=qwen4_act_mult,
        transient_bwd_multiplier=64.0,
        utilization_cap=0.90,
        min_planning_seq_len=min_planning_seq_len,
        respect_explicit_full_gc=respect_explicit_full_gc,
    )
    model._autohalo_gc_planner = gc_planner  # type: ignore[attr-defined]

    # 5. Hook top-level `model.forward` for `SupervisedChunkedCrossEntropy` + `SelectiveGCPlanner`
    if not hasattr(model, "_autohalo_orig_forward"):
        orig_fwd = model.forward
        model._autohalo_orig_forward = orig_fwd

        def _patched_qwen4_causal_lm_forward(
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            return_logits: bool = False,
            **kwargs: Any,
        ) -> Any:
            if input_ids is not None and isinstance(layers, nn.ModuleList):
                bsz, seq_len = input_ids.shape
                plan = gc_planner.apply_to_layers(layers, batch_size=bsz, seq_len=seq_len)
                if hasattr(backbone, "gradient_checkpointing"):
                    backbone.gradient_checkpointing = plan.num_checkpointed_layers > 0

            embed_mod = getattr(backbone, "embed_tokens", None)
            if input_ids is not None and isinstance(embed_mod, nn.Module) and hasattr(embed_mod, "weight"):
                e_dev = embed_mod.weight.device
                if input_ids.device != e_dev:
                    input_ids = input_ids.to(e_dev)
                if isinstance(attention_mask, torch.Tensor) and attention_mask.device != e_dev:
                    attention_mask = attention_mask.to(e_dev)

            if labels is None or not ce_patch.enabled or kwargs.get("output_router_logits", False):
                if labels is not None and hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
                    labels = labels.to(model.lm_head.weight.device)
                return orig_fwd(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    **kwargs,
                )

            backbone_out = backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                **kwargs,
            )
            hidden_states = (
                backbone_out[0]
                if isinstance(backbone_out, tuple)
                else backbone_out.last_hidden_state
            )
            lm_dev = model.lm_head.weight.device
            if hidden_states.device != lm_dev:
                hidden_states = hidden_states.to(lm_dev)
            lm_ctx = torch.cuda.device(lm_dev) if lm_dev.type == "cuda" else nullcontext()
            with lm_ctx:
                loss, sup_logits = ce_patch(
                    hidden_states,
                    model.lm_head,
                    labels.to(lm_dev),
                    return_logits=return_logits,
                )
            return PatchedCausalLMOutput(loss=loss, logits=sup_logits)

        model.forward = _patched_qwen4_causal_lm_forward  # type: ignore[method-assign]

    summary = {
        "has_triton": HAS_TRITON,
        "chunk_rows": chunk_rows,
        "max_tokens_per_dispatch": max_tokens_per_dispatch,
        "heavy_expert_token_cap": heavy_expert_token_cap,
        "fp32_router": fp32_router,
        "tie_consistent_topk": tie_consistent_topk,
        "router_tie_eps": router_tie_eps,
        "hyper_connection_sites": len(hyper_patches),
        "grouped_moe_layers": len(moe_wrappers),
        "fused_lora_modules": len(lora_modules),
        "ngram_offload_path": ngram_path,
        "ngram_offload_bytes": ngram_offload.offloaded_hbm_bytes if ngram_offload is not None else 0,
        "selective_gc_layers": n_layers,
    }
    return Qwen4PatchController(
        ce_patch=ce_patch,
        hyper_modules=hyper_patches,
        moe_wrappers=moe_wrappers,
        lora_modules=lora_modules,
        ngram_offload=ngram_offload,
        gc_planner=gc_planner,
        applied_summary=summary,
    )

"""Auto-Halo `Inkling-2-Mini` (`thinkingmachines/Inkling-2-Mini`, `inkling2_loop`) Cartridge.

Provides non-invasive post-load patches, recurrent-depth LoRA targeting, softcapped
chunked Cross-Entropy / RLOO log-prob kernels, and `FP32` tie-consistent `128`-expert
MoE dispatch for `Inkling2LoopForCausalLM` (`26.39B` params, `24` physical layers with
layers `6..17` looped `3x` = `48` layer calls, `4` recurrent `MessageGate` controllers
per looped layer, `vocab=201,024` / `unpadded=200,058` with `30.0 * tanh(x / 30.0)`
final logit softcapping, `128` routed experts with `top_k=8`, `route_scale=8.0`, and
softcapped SwiGLU `gate_cap=4.0, up_cap=25.0`).

Native `transformers >= 5.24.0` (including `transformers` `main` / `5.28.0.dev0`,
optionally cached via `AUTOHALO_WHEELS_GCS_URI`) includes `Inkling2LoopForCausalLM`
and pure-PyTorch `Inkling2LoopDequantizeExperts` out of the box, requiring zero
`trust_remote_code=True` and zero `modelopt` runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from autohalo.patches.qwen4_moe import (
    HAS_TRITON,
    FusedInplaceLoraLinear,
    PatchToggleHandle,
    PatchedCausalLMOutput,
    SelectiveGCPlanner,
    _BijectiveExpertGatherFn,
    _BijectiveExpertScatterFn,
)

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _triton_softcap_online_lse_nll_fwd_kernel(
        logits_ptr,
        targets_ptr,
        losses_ptr,
        lse_ptr,
        stride_row,
        vocab_size,
        softcap,
        BLOCK_V: tl.constexpr,
    ):
        """Fused Triton online-LSE forward kernel for softcapped logits `s * tanh(x / s)`."""
        row_idx = tl.program_id(0)
        row_base = logits_ptr + row_idx * stride_row
        target = tl.load(targets_ptr + row_idx).to(tl.int32)

        inv_cap = 1.0 / softcap
        running_max = -float("inf")
        running_sum = 0.0
        target_logit = 0.0

        for col_start in range(0, vocab_size, BLOCK_V):
            offs = col_start + tl.arange(0, BLOCK_V)
            mask = offs < vocab_size
            raw = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
            # tanh(z) = 2 * sigmoid(2z) - 1 (exact & overflow-safe without libdevice)
            z = raw * inv_cap
            t = 2.0 * tl.sigmoid(2.0 * z) - 1.0
            vals = tl.where(mask, softcap * t, -float("inf"))

            block_max = tl.max(vals, axis=0)
            new_max = tl.maximum(running_max, block_max)
            running_sum = running_sum * tl.exp(running_max - new_max) + tl.sum(
                tl.exp(vals - new_max), axis=0
            )
            running_max = new_max
            target_logit += tl.sum(tl.where(mask & (offs == target), vals, 0.0), axis=0)

        lse = running_max + tl.log(running_sum)
        tl.store(lse_ptr + row_idx, lse)
        tl.store(losses_ptr + row_idx, lse - target_logit)

    @triton.jit
    def _triton_uncapped_online_lse_nll_fwd_kernel(
        logits_ptr,
        targets_ptr,
        losses_ptr,
        lse_ptr,
        stride_row,
        vocab_size,
        BLOCK_V: tl.constexpr,
    ):
        """Fallback Triton online-LSE kernel when `softcap <= 0`."""
        row_idx = tl.program_id(0)
        row_base = logits_ptr + row_idx * stride_row
        target = tl.load(targets_ptr + row_idx).to(tl.int32)

        running_max = -float("inf")
        running_sum = 0.0
        target_logit = 0.0

        for col_start in range(0, vocab_size, BLOCK_V):
            offs = col_start + tl.arange(0, BLOCK_V)
            mask = offs < vocab_size
            vals = tl.load(row_base + offs, mask=mask, other=-float("inf")).to(tl.float32)
            block_max = tl.max(vals, axis=0)
            new_max = tl.maximum(running_max, block_max)
            running_sum = running_sum * tl.exp(running_max - new_max) + tl.sum(
                tl.exp(vals - new_max), axis=0
            )
            running_max = new_max
            target_logit += tl.sum(tl.where(mask & (offs == target), vals, 0.0), axis=0)

        lse = running_max + tl.log(running_sum)
        tl.store(lse_ptr + row_idx, lse)
        tl.store(losses_ptr + row_idx, lse - target_logit)


INKLING2_DEFAULT_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
INKLING2_DEFAULT_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
INKLING2_DEFAULT_PAD_TOKEN = "<|endoftext|>"
INKLING2_RECURRENT_LAYER_START = 6
INKLING2_RECURRENT_LAYER_END = 18  # exclusive -> physical layers 6..17 looped 3x
INKLING2_RECURRENT_NUM_PASSES = 3
INKLING2_DEFAULT_LOGIT_SOFTCAP = 30.0
INKLING2_DEFAULT_MLP_GATE_SOFTCAP = 4.0
INKLING2_DEFAULT_MLP_UP_SOFTCAP = 25.0
INKLING2_DEFAULT_ROUTE_SCALE = 8.0

INKLING2_ATTN_LORA_TARGETS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
INKLING2_RECURRENT_GATE_MODULES: tuple[str, ...] = (
    "q_message_gate",
    "k_message_gate",
    "v_message_gate",
    "mlp_message_gate",
)
INKLING2_RECURRENT_GATE_PROJS: tuple[str, ...] = (
    "down_proj",
    "forget_gate_proj",
    "message_gate_proj",
)


def _apply_softcap_fp32(logits: torch.Tensor, softcap: float | None) -> torch.Tensor:
    logits_f = logits.float()
    if softcap is None or float(softcap) <= 0.0:
        return logits_f
    cap = float(softcap)
    return torch.tanh(logits_f / cap) * cap


def _resolve_model_logit_softcap(model: nn.Module, explicit_softcap: float | None) -> float | None:
    if explicit_softcap is not None:
        return float(explicit_softcap) if float(explicit_softcap) > 0.0 else None
    sc_mod = getattr(model, "logit_softcap", None)
    if sc_mod is not None and hasattr(sc_mod, "softcap"):
        val = getattr(sc_mod, "softcap", None)
        if val is not None and float(val) > 0.0:
            return float(val)
    cfg = getattr(model, "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", cfg)
        val = getattr(text_cfg, "final_logit_softcapping", None)
        if val is not None and float(val) > 0.0:
            return float(val)
    return INKLING2_DEFAULT_LOGIT_SOFTCAP


def _resolve_model_lm_head(model: nn.Module) -> nn.Linear:
    lm_head = getattr(model, "lm_head", None)
    if isinstance(lm_head, nn.Linear):
        return lm_head
    raise AttributeError(f"Expected `lm_head` nn.Linear on {type(model).__name__}")


def _resolve_text_backbone(model: nn.Module) -> nn.Module:
    inner = getattr(model, "model", model)
    lang = getattr(inner, "language_model", None)
    if isinstance(lang, nn.Module):
        return lang
    return inner


def _patch_transformers_moe_compat() -> None:
    """Guard upstream `transformers.integrations.moe` against PyTorch < 2.11 / < 2.9 quirks."""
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


# ---------------------------------------------------------------------------
# 1. Chunked Softcapped Cross-Entropy & Per-Token RLOO Log-Probs (`30.0 * tanh(x / 30.0)`)
# ---------------------------------------------------------------------------


class _ChunkedSoftcapCrossEntropyFn(torch.autograd.Function):
    """Exact differentiable chunked CE over `softcap * tanh(H @ W^T / softcap)` in `O(chunk_rows)` HBM."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_valid: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets_valid: torch.Tensor,
        chunk_rows: int = 1024,
        softcap: float = INKLING2_DEFAULT_LOGIT_SOFTCAP,
    ) -> torch.Tensor:
        h_contig = hidden_valid.contiguous()
        w_contig = weight.contiguous()
        b_contig = bias.contiguous() if bias is not None else None
        t_contig = targets_valid.contiguous()

        n_rows = int(h_contig.shape[0])
        vocab_size = int(w_contig.shape[0])
        cap = float(softcap)
        use_cap = cap > 0.0

        losses = torch.empty(n_rows, device=h_contig.device, dtype=torch.float32)
        lse = torch.empty(n_rows, device=h_contig.device, dtype=torch.float32)

        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            raw_chunk = F.linear(h_contig[start:end], w_contig, b_contig)
            t_chunk = t_contig[start:end]
            if HAS_TRITON and raw_chunk.is_cuda:
                c_rows = end - start
                with torch.cuda.device(raw_chunk.device):
                    if use_cap:
                        _triton_softcap_online_lse_nll_fwd_kernel[(c_rows,)](
                            raw_chunk,
                            t_chunk,
                            losses[start:end],
                            lse[start:end],
                            raw_chunk.stride(0),
                            vocab_size,
                            cap,
                            BLOCK_V=2048,
                            num_warps=8,
                        )
                    else:
                        _triton_uncapped_online_lse_nll_fwd_kernel[(c_rows,)](
                            raw_chunk,
                            t_chunk,
                            losses[start:end],
                            lse[start:end],
                            raw_chunk.stride(0),
                            vocab_size,
                            BLOCK_V=2048,
                            num_warps=8,
                        )
            else:
                capped = _apply_softcap_fp32(raw_chunk, cap if use_cap else None)
                lse_chunk = torch.logsumexp(capped, dim=-1)
                picked = capped.gather(1, t_chunk.unsqueeze(1)).squeeze(1)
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
        ctx.softcap = cap
        ctx.weight_requires_grad = bool(weight.requires_grad)
        ctx.bias_requires_grad = bool(bias is not None and bias.requires_grad)
        return losses.mean()

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, None, None, None]:
        h_contig, w_contig, b_or_empty, t_contig, lse = ctx.saved_tensors
        n_rows = int(h_contig.shape[0])
        b_native = b_or_empty if ctx.has_bias else None
        cap = float(ctx.softcap)
        use_cap = cap > 0.0
        scale = grad_out.float() / float(max(n_rows, 1))

        grad_h = torch.empty_like(h_contig)
        grad_w = torch.zeros_like(w_contig, dtype=torch.float32) if ctx.weight_requires_grad else None
        grad_b = torch.zeros_like(b_or_empty, dtype=torch.float32) if ctx.bias_requires_grad else None

        for start in range(0, n_rows, ctx.chunk_rows):
            end = min(start + ctx.chunk_rows, n_rows)
            h_chunk = h_contig[start:end]
            raw_f = F.linear(h_chunk, w_contig, b_native).float()
            t_chunk = t_contig[start:end]

            if use_cap:
                t_val = torch.tanh(raw_f / cap)
                capped = cap * t_val
            else:
                t_val = None
                capped = raw_f

            probs = torch.exp(capped - lse[start:end].unsqueeze(1))
            neg_one = torch.full((end - start, 1), -1.0, device=probs.device, dtype=torch.float32)
            probs.scatter_add_(1, t_chunk.unsqueeze(1), neg_one)
            d_capped = probs * scale
            d_raw = d_capped * (1.0 - t_val * t_val) if t_val is not None else d_capped

            if grad_b is not None:
                grad_b.add_(d_raw.sum(dim=0))
            d_raw_native = d_raw.to(h_contig.dtype)
            grad_h[start:end] = d_raw_native.matmul(w_contig)
            if grad_w is not None:
                grad_w.add_(d_raw_native.t().matmul(h_chunk).float())

        return (
            grad_h,
            grad_w.to(w_contig.dtype) if grad_w is not None else None,
            grad_b.to(b_or_empty.dtype) if grad_b is not None else None,
            None,
            None,
            None,
        )


class _ChunkedSoftcapPerTokenNllFn(torch.autograd.Function):
    """Differentiable per-token softcapped NLL (`-log pi(y_t | x)`) in `O(chunk_rows)` HBM for RLOO."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_valid: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets_valid: torch.Tensor,
        chunk_rows: int = 1024,
        softcap: float = INKLING2_DEFAULT_LOGIT_SOFTCAP,
    ) -> torch.Tensor:
        h_contig = hidden_valid.contiguous()
        w_contig = weight.contiguous()
        b_contig = bias.contiguous() if bias is not None else None
        t_contig = targets_valid.contiguous()

        n_rows = int(h_contig.shape[0])
        vocab_size = int(w_contig.shape[0])
        cap = float(softcap)
        use_cap = cap > 0.0

        losses = torch.empty(n_rows, device=h_contig.device, dtype=torch.float32)
        lse = torch.empty(n_rows, device=h_contig.device, dtype=torch.float32)

        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            raw_chunk = F.linear(h_contig[start:end], w_contig, b_contig)
            t_chunk = t_contig[start:end]
            if HAS_TRITON and raw_chunk.is_cuda:
                c_rows = end - start
                with torch.cuda.device(raw_chunk.device):
                    if use_cap:
                        _triton_softcap_online_lse_nll_fwd_kernel[(c_rows,)](
                            raw_chunk,
                            t_chunk,
                            losses[start:end],
                            lse[start:end],
                            raw_chunk.stride(0),
                            vocab_size,
                            cap,
                            BLOCK_V=2048,
                            num_warps=8,
                        )
                    else:
                        _triton_uncapped_online_lse_nll_fwd_kernel[(c_rows,)](
                            raw_chunk,
                            t_chunk,
                            losses[start:end],
                            lse[start:end],
                            raw_chunk.stride(0),
                            vocab_size,
                            BLOCK_V=2048,
                            num_warps=8,
                        )
            else:
                capped = _apply_softcap_fp32(raw_chunk, cap if use_cap else None)
                lse_chunk = torch.logsumexp(capped, dim=-1)
                picked = capped.gather(1, t_chunk.unsqueeze(1)).squeeze(1)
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
        ctx.softcap = cap
        ctx.weight_requires_grad = bool(weight.requires_grad)
        ctx.bias_requires_grad = bool(bias is not None and bias.requires_grad)
        return losses

    @staticmethod
    def backward(
        ctx: Any,
        grad_losses: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, None, None, None]:
        h_contig, w_contig, b_or_empty, t_contig, lse = ctx.saved_tensors
        n_rows = int(h_contig.shape[0])
        b_native = b_or_empty if ctx.has_bias else None
        cap = float(ctx.softcap)
        use_cap = cap > 0.0
        g_vec = grad_losses.float().contiguous()

        grad_h = torch.empty_like(h_contig)
        grad_w = torch.zeros_like(w_contig, dtype=torch.float32) if ctx.weight_requires_grad else None
        grad_b = torch.zeros_like(b_or_empty, dtype=torch.float32) if ctx.bias_requires_grad else None

        for start in range(0, n_rows, ctx.chunk_rows):
            end = min(start + ctx.chunk_rows, n_rows)
            h_chunk = h_contig[start:end]
            raw_f = F.linear(h_chunk, w_contig, b_native).float()
            t_chunk = t_contig[start:end]

            if use_cap:
                t_val = torch.tanh(raw_f / cap)
                capped = cap * t_val
            else:
                t_val = None
                capped = raw_f

            probs = torch.exp(capped - lse[start:end].unsqueeze(1))
            neg_one = torch.full((end - start, 1), -1.0, device=probs.device, dtype=torch.float32)
            probs.scatter_add_(1, t_chunk.unsqueeze(1), neg_one)
            d_capped = probs * g_vec[start:end].unsqueeze(1)
            d_raw = d_capped * (1.0 - t_val * t_val) if t_val is not None else d_capped

            if grad_b is not None:
                grad_b.add_(d_raw.sum(dim=0))
            d_raw_native = d_raw.to(h_contig.dtype)
            grad_h[start:end] = d_raw_native.matmul(w_contig)
            if grad_w is not None:
                grad_w.add_(d_raw_native.t().matmul(h_chunk).float())

        return (
            grad_h,
            grad_w.to(w_contig.dtype) if grad_w is not None else None,
            grad_b.to(b_or_empty.dtype) if grad_b is not None else None,
            None,
            None,
            None,
        )


class SupervisedChunkedSoftcapCrossEntropy(nn.Module):
    """Chunked softcapped CE (`30.0 * tanh(x / 30.0)`) avoiding `[B, S, 200058]` `FP32` logit materialization."""

    def __init__(
        self,
        chunk_rows: int = 1024,
        softcap: float | None = INKLING2_DEFAULT_LOGIT_SOFTCAP,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.chunk_rows = int(chunk_rows)
        self.softcap = float(softcap) if (softcap is not None and float(softcap) > 0.0) else 0.0
        self.ignore_index = int(ignore_index)
        self.enabled = True

    def set_enabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: nn.Linear,
        labels: torch.Tensor,
        return_logits: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_labels = labels[..., 1:].to(hidden_states.device).reshape(-1)

        if not self.enabled:
            full_logits = _apply_softcap_fp32(lm_head(shift_hidden), self.softcap if self.softcap > 0.0 else None)
            valid_mask = shift_labels != self.ignore_index
            if not bool(valid_mask.any().item()):
                zero = (full_logits.sum() * 0.0).float()
                return zero, (full_logits if return_logits else None)
            loss = F.cross_entropy(full_logits, shift_labels, ignore_index=self.ignore_index)
            return loss, (full_logits if return_logits else None)

        valid_mask = shift_labels != self.ignore_index
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            zero = (shift_hidden.sum() * 0.0).float()
            empty_logits = (
                shift_hidden.new_empty((0, lm_head.out_features), dtype=torch.float32)
                if return_logits
                else None
            )
            return zero, empty_logits

        h_valid = shift_hidden.index_select(0, valid_idx)
        t_valid = shift_labels.index_select(0, valid_idx)
        loss = _ChunkedSoftcapCrossEntropyFn.apply(
            h_valid,
            lm_head.weight,
            lm_head.bias,
            t_valid,
            self.chunk_rows,
            self.softcap,
        )
        sup_logits = (
            _apply_softcap_fp32(lm_head(h_valid), self.softcap if self.softcap > 0.0 else None)
            if return_logits
            else None
        )
        return loss, sup_logits


def compute_chunked_softcap_token_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    chunk_rows: int = 1024,
    softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable per-token softcapped log-probs `[B, S-1]` & valid mask `[B, S-1]` in `O(chunk_rows)` HBM.

    Designed for `0-CoT` RLOO / SFT updates on `thinkingmachines/Inkling-2-Mini` (`vocab=200,058`,
    `final_logit_softcapping=30.0`) without materializing `[B, S, 200058]` `FP32` logits.
    """
    backbone = _resolve_text_backbone(model)
    layers = getattr(backbone, "layers", None)
    gc_planner = getattr(model, "_autohalo_gc_planner", None)
    if isinstance(layers, nn.ModuleList) and isinstance(gc_planner, SelectiveGCPlanner):
        bsz_p, seq_len_p = input_ids.shape
        plan = gc_planner.apply_to_layers(layers, batch_size=bsz_p, seq_len=seq_len_p)
        if hasattr(backbone, "gradient_checkpointing"):
            backbone.gradient_checkpointing = plan.num_checkpointed_layers > 0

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
    lm_head = _resolve_model_lm_head(model)
    resolved_cap = _resolve_model_logit_softcap(model, softcap)
    cap_val = float(resolved_cap) if resolved_cap is not None else 0.0

    shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.shape[-1])
    shift_labels = labels[..., 1:].to(hidden_states.device).reshape(-1)
    valid_mask_flat = shift_labels != -100
    valid_idx = torch.nonzero(valid_mask_flat, as_tuple=False).squeeze(-1)

    bsz, seq_len = input_ids.shape
    out_logprobs = shift_hidden.new_zeros((shift_labels.shape[0],), dtype=torch.float32)
    if valid_idx.numel() > 0:
        h_valid = shift_hidden.index_select(0, valid_idx)
        t_valid = shift_labels.index_select(0, valid_idx)
        nll_valid = _ChunkedSoftcapPerTokenNllFn.apply(
            h_valid,
            lm_head.weight,
            lm_head.bias,
            t_valid,
            chunk_rows,
            cap_val,
        )
        out_logprobs = out_logprobs.index_copy(0, valid_idx, -nll_valid)
    else:
        out_logprobs = out_logprobs + (shift_hidden.sum() * 0.0).float()

    return (
        out_logprobs.view(bsz, seq_len - 1),
        valid_mask_flat.view(bsz, seq_len - 1),
    )


def score_inkling2_ordinal_5bin_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    bin_token_ids: torch.Tensor | list[int] | tuple[int, ...],
    *,
    attention_mask: torch.Tensor | None = None,
    softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-forward `0-CoT` readout returning `(5bin_logprobs [B, K], 5bin_probs [B, K])` at the final token.

    Computes `lm_head` ONLY on the final non-padding hidden state `[B, 1, H]` (`~0.8 MB`
    instead of `[B, S, 200058]`), applies `final_logit_softcapping=30.0`, and extracts
    normalized probabilities over `bin_token_ids` (`0` generated CoT tokens!).
    """
    backbone = _resolve_text_backbone(model)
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
    bsz, seq_len, _ = hidden_states.shape
    if attention_mask is not None:
        last_idx = (attention_mask.long().sum(dim=-1) - 1).clamp(min=0, max=seq_len - 1)
        last_hidden = hidden_states[torch.arange(bsz, device=hidden_states.device), last_idx]
    else:
        last_hidden = hidden_states[:, -1, :]

    lm_head = _resolve_model_lm_head(model)
    resolved_cap = _resolve_model_logit_softcap(model, softcap)
    capped_logits = _apply_softcap_fp32(lm_head(last_hidden), resolved_cap)
    bin_ids_t = torch.as_tensor(bin_token_ids, device=capped_logits.device, dtype=torch.long)
    selected_logits = capped_logits.index_select(-1, bin_ids_t)
    log_probs = F.log_softmax(selected_logits, dim=-1)
    return log_probs, torch.exp(log_probs)


# ---------------------------------------------------------------------------
# 2. FP32 Tie-Consistent 128-Expert Router & Grouped Prepacked MoE Dispatch
# ---------------------------------------------------------------------------


def compute_inkling2_router_topk(
    gate: nn.Module,
    flat_x: torch.Tensor,
    top_k: int,
    *,
    fp32_router: bool = True,
    tie_consistent_topk: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact `Inkling2LoopTopKRouter` dispatch in `FP32` with deterministic `stable=True` tie breaking.

    Matches `modeling_inkling2_loop.py::Inkling2LoopTopKRouter`:
      `scores = score_fn(F.linear(flat_x.float(), weight.float()))`
      `indices = topk(scores + e_score_correction_bias, top_k)` (stable descending sort on ties)
      `weights = scores.gather(1, indices)`
      `weights = (weights / (weights.sum(-1, keepdim=True) + 1e-20)) * routed_scaling_factor`
    """
    if fp32_router:
        router_logits = F.linear(flat_x.float(), gate.weight.float())
    else:
        router_logits = F.linear(flat_x, gate.weight.to(flat_x.dtype)).float()

    score_fn = getattr(gate, "score_fn", None)
    scores = score_fn(router_logits) if callable(score_fn) else torch.sigmoid(router_logits)
    scores = scores.float()

    corr_bias = getattr(gate, "e_score_correction_bias", None)
    selection_scores = scores + corr_bias.float() if isinstance(corr_bias, torch.Tensor) else scores

    if tie_consistent_topk:
        _, sorted_idx = torch.sort(selection_scores, dim=-1, descending=True, stable=True)
        topk_idx = sorted_idx[:, :top_k]
    else:
        topk_idx = torch.topk(selection_scores, k=top_k, dim=-1, sorted=False).indices

    topk_weights = scores.gather(1, topk_idx)
    topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    route_scale = float(getattr(gate, "routed_scaling_factor", INKLING2_DEFAULT_ROUTE_SCALE))
    return topk_weights * route_scale, topk_idx, router_logits


def audit_inkling2_router_tie_rates(
    gate: nn.Module,
    hidden_states: torch.Tensor,
    top_k: int,
) -> dict[str, float | int]:
    """Measure exact `k=8` boundary tie rates for `Inkling2LoopTopKRouter` under `BF16` vs `FP32`."""
    with torch.no_grad():
        flat_x = hidden_states.detach().reshape(-1, hidden_states.shape[-1])
        n_tokens = int(flat_x.shape[0])
        score_fn = getattr(gate, "score_fn", None) or torch.sigmoid
        corr_bias = getattr(gate, "e_score_correction_bias", None)

        bf16_logits = F.linear(flat_x.to(torch.bfloat16), gate.weight.to(torch.bfloat16))
        bf16_scores = score_fn(bf16_logits.float())
        if isinstance(corr_bias, torch.Tensor):
            bf16_scores = bf16_scores + corr_bias.float()
        sorted_bf16, _ = torch.sort(bf16_scores, dim=-1, descending=True, stable=True)
        bf16_ties = (
            int((sorted_bf16[:, top_k - 1] == sorted_bf16[:, top_k]).sum().item())
            if sorted_bf16.shape[-1] > top_k
            else 0
        )

        fp32_logits = F.linear(flat_x.float(), gate.weight.float())
        fp32_scores = score_fn(fp32_logits)
        if isinstance(corr_bias, torch.Tensor):
            fp32_scores = fp32_scores + corr_bias.float()
        sorted_fp32, _ = torch.sort(fp32_scores, dim=-1, descending=True, stable=True)
        fp32_ties = (
            int((sorted_fp32[:, top_k - 1] == sorted_fp32[:, top_k]).sum().item())
            if sorted_fp32.shape[-1] > top_k
            else 0
        )

    return {
        "num_tokens": n_tokens,
        "bf16_boundary_tie_tokens": bf16_ties,
        "bf16_boundary_tie_frac": bf16_ties / float(max(n_tokens, 1)),
        "fp32_boundary_tie_tokens": fp32_ties,
        "fp32_boundary_tie_frac": fp32_ties / float(max(n_tokens, 1)),
    }


def harden_hf_inkling2_moe_routers_fp32(model: nn.Module) -> int:
    """Install deterministic `FP32` `stable=True` routing onto `Inkling2LoopTopKRouter` modules."""
    backbone = _resolve_text_backbone(model)
    layers = getattr(backbone, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        return 0
    count = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None) if mlp is not None else None
        if gate is None or not hasattr(gate, "weight") or hasattr(gate, "_autohalo_pre_harden_forward"):
            continue
        gate._autohalo_pre_harden_forward = gate.forward  # type: ignore[attr-defined]

        def _make_gate_fwd(g_mod: nn.Module) -> Any:
            def _fp32_stable_gate_fwd(hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                flat = hidden_states.reshape(-1, int(g_mod.hidden_dim))
                rw, sel, r_logits = compute_inkling2_router_topk(
                    g_mod,
                    flat,
                    int(g_mod.top_k),
                    fp32_router=True,
                    tie_consistent_topk=True,
                )
                return r_logits, rw, sel

            return _fp32_stable_gate_fwd

        gate.forward = _make_gate_fwd(gate)  # type: ignore[method-assign]
        count += 1
    return count


def restore_hf_inkling2_moe_routers(model: nn.Module) -> int:
    """Restore original `Inkling2LoopTopKRouter.forward`."""
    backbone = _resolve_text_backbone(model)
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


def _softcapped_swiglu(
    gate_up: torch.Tensor,
    gate_cap: float = INKLING2_DEFAULT_MLP_GATE_SOFTCAP,
    up_cap: float = INKLING2_DEFAULT_MLP_UP_SOFTCAP,
) -> torch.Tensor:
    """Exact `Inkling2LoopSoftcappedSwiGLU`: `softcap(gate, 4) * sigmoid(gate) * softcap(up, 25)` in `FP32`."""
    input_dtype = gate_up.dtype
    gate, up = gate_up.chunk(2, dim=-1)
    g_f = gate.float()
    u_f = up.float()
    g_capped = torch.tanh(g_f / gate_cap) * gate_cap if gate_cap > 0.0 else g_f
    u_capped = torch.tanh(u_f / up_cap) * up_cap if up_cap > 0.0 else u_f
    return (g_capped * torch.sigmoid(g_f) * u_capped).to(input_dtype)


class GroupedInkling2MoEDispatch:
    """Zero-copy 3D-bank batched `bmm` + `Inkling2LoopSoftcappedSwiGLU` MoE dispatcher (`128` experts)."""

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
    ) -> None:
        self.moe_block = moe_block
        self.enabled = bool(enabled)
        self.max_tokens_per_dispatch = int(max_tokens_per_dispatch)
        self.heavy_expert_token_cap = int(heavy_expert_token_cap)
        self.checkpoint_dispatch_chunks = bool(checkpoint_dispatch_chunks)
        self.fp32_router = bool(fp32_router)
        self.tie_consistent_topk = bool(tie_consistent_topk)
        self._orig_forward = moe_block.forward

        act_fn = getattr(moe_block.experts, "act_fn", None)
        g_sc = getattr(getattr(act_fn, "gate_softcap", None), "softcap", INKLING2_DEFAULT_MLP_GATE_SOFTCAP)
        u_sc = getattr(getattr(act_fn, "up_softcap", None), "softcap", INKLING2_DEFAULT_MLP_UP_SOFTCAP)
        self.gate_softcap = float(g_sc)
        self.up_softcap = float(u_sc)

    def install(self) -> "GroupedInkling2MoEDispatch":
        self.moe_block.forward = self.__call__  # type: ignore[method-assign]
        self.moe_block._autohalo_grouped_moe = self.enabled  # type: ignore[attr-defined]
        return self

    def set_enabled(self, flag: bool) -> None:
        self.enabled = bool(flag)
        self.moe_block._autohalo_grouped_moe = self.enabled  # type: ignore[attr-defined]

    def _dispatch_prepacked_chunk(
        self,
        chunk_x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_idx: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = chunk_x.shape
        top_k = topk_idx.shape[1]
        gu_bank: torch.Tensor = self.moe_block.experts.gate_up_proj
        dn_bank: torch.Tensor = self.moe_block.experts.down_proj
        num_experts = int(gu_bank.shape[0])

        flat_expert_ids = topk_idx.reshape(-1)
        flat_weights = topk_weights.reshape(-1, 1).float()
        sorted_expert_ids, perm = torch.sort(flat_expert_ids, stable=True)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.numel(), device=perm.device)

        grouped_x = _BijectiveExpertGatherFn.apply(chunk_x, perm, inv_perm, top_k)
        grouped_w = flat_weights.index_select(0, perm)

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
                inter_e = _softcapped_swiglu(gu_e, self.gate_softcap, self.up_softcap)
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
                inter_t = _softcapped_swiglu(gu_t, self.gate_softcap, self.up_softcap)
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
            inter_out = _softcapped_swiglu(gu_out, self.gate_softcap, self.up_softcap)
            dn_out = torch.bmm(inter_out, dn_w.transpose(1, 2))
            grouped_out = dn_out.view(n_slots * max_cnt, hidden_dim).index_select(0, padded_slot)

        # Accumulate top-k expert outputs in fp32 (exact match to `Inkling2LoopExperts.forward`)
        weighted_out_fp32 = grouped_out.float() * grouped_w
        scattered_fp32 = _BijectiveExpertScatterFn.apply(
            weighted_out_fp32,
            perm,
            inv_perm,
            num_tokens,
            top_k,
        )
        return scattered_fp32.to(chunk_x.dtype)

    def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.enabled or len(getattr(self.moe_block.gate, "_forward_hooks", {})) > 0:
            return self._orig_forward(hidden_states)

        orig_shape = hidden_states.shape
        hidden_dim = orig_shape[-1]
        flat_x = hidden_states.reshape(-1, hidden_dim)
        num_tokens = int(flat_x.shape[0])

        gate_mod = self.moe_block.gate
        top_k = int(gate_mod.top_k)
        topk_weights, topk_idx, _ = compute_inkling2_router_topk(
            gate_mod,
            flat_x,
            top_k,
            fp32_router=self.fp32_router,
            tie_consistent_topk=self.tie_consistent_topk,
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

        return routed_out.view(*orig_shape)


# ---------------------------------------------------------------------------
# 3. Loader, Recurrent-Loop LoRA Installer & Unified Patch Controller
# ---------------------------------------------------------------------------


def load_hf_inkling2_tokenizer(
    repo_id: str = INKLING2_DEFAULT_MODEL_ID,
    *,
    revision: str = INKLING2_DEFAULT_REVISION,
    pad_token: str = INKLING2_DEFAULT_PAD_TOKEN,
) -> Any:
    """Load `thinkingmachines/Inkling-2-Mini` tokenizer and ensure `pad_token` is configured."""
    import os

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo_id, revision=revision)
    if getattr(tok, "pad_token", None) is None:
        if pad_token in tok.get_vocab():
            tok.pad_token = pad_token
        elif getattr(tok, "eos_token", None) is not None:
            tok.pad_token = tok.eos_token
    return tok


def load_hf_inkling2_mini_text_causal_lm(
    repo_id: str = INKLING2_DEFAULT_MODEL_ID,
    *,
    revision: str | None = INKLING2_DEFAULT_REVISION,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    experts_implementation: str = "eager",
    attn_implementation: str | None = None,
) -> Any:
    """Load `thinkingmachines/Inkling-2-Mini` into text-only `Inkling2LoopForCausalLM` (`~49-52.8 GiB` BF16).

    Native `transformers >= 5.24.0` automatically runs `Inkling2LoopDequantizeExperts`
    (NVFP4/MXFP8 -> BF16) while skipping `model.visual.*` and `mtp.safetensors`, requiring
    `0` `trust_remote_code` and `0` `modelopt` runtime.
    """
    import os

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    _patch_transformers_moe_compat()

    from transformers import AutoConfig, Inkling2LoopForCausalLM

    full_cfg = AutoConfig.from_pretrained(repo_id, revision=revision)
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    text_cfg.__dict__["use_cache"] = False
    if hasattr(text_cfg, "output_router_logits"):
        text_cfg.output_router_logits = False

    load_kwargs: dict[str, Any] = {
        "revision": revision,
        "config": text_cfg,
        "dtype": dtype,
        "experts_implementation": experts_implementation,
        "low_cpu_mem_usage": True,
        "device_map": {"": str(device)},
    }
    if attn_implementation is not None:
        load_kwargs["attn_implementation"] = attn_implementation

    model = Inkling2LoopForCausalLM.from_pretrained(repo_id, **load_kwargs)
    # Drop `modelopt` quantization metadata once experts are dequantized to BF16 so `save_pretrained` works cleanly.
    if hasattr(model.config, "quantization_config"):
        model.config.__dict__.pop("quantization_config", None)
    return model


def _extract_layer_idx(module_path: str) -> int | None:
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", module_path)
    return int(m.group(1)) if m is not None else None


def install_inkling2_recurrent_lora_adapters(
    model: nn.Module,
    *,
    r: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    fused: bool = True,
    attn_targets: tuple[str, ...] = INKLING2_ATTN_LORA_TARGETS,
    include_relative_position_bias: bool = False,
    include_recurrent_message_gates: bool = True,
    recurrent_layer_range: range | tuple[int, ...] = range(
        INKLING2_RECURRENT_LAYER_START,
        INKLING2_RECURRENT_LAYER_END,
    ),
    gate_proj_names: tuple[str, ...] = INKLING2_RECURRENT_GATE_PROJS,
) -> list[FusedInplaceLoraLinear]:
    """Freeze base weights and install `FusedInplaceLoraLinear` on text attention + recurrent message gates.

    Targets:
      1. Text-tower attention projections (`q_proj, k_proj, v_proj, o_proj`, supporting BOTH
         Inkling-2's wrapped `self_attn.<proj>.linear` AND plain `nn.Linear` projections;
         optionally `relative_position_bias.linear`) across all text layers (never vision tower!).
      2. All 4 recurrent message gates (`q_message_gate, k_message_gate, v_message_gate,
         mlp_message_gate`) across looped core layers `6..17` (`down_proj, forget_gate_proj,
         message_gate_proj`, automatically preserving their native `float32` dtype!).
    """
    for param in model.parameters():
        param.requires_grad_(False)

    attn_set = set(attn_targets)
    if include_relative_position_bias:
        attn_set.add("relative_position_bias")
    gate_mod_set = set(INKLING2_RECURRENT_GATE_MODULES)
    gate_proj_set = set(gate_proj_names)
    loop_layers = set(int(i) for i in recurrent_layer_range)

    installed: list[FusedInplaceLoraLinear] = []
    attn_count = 0
    gate_count = 0
    covered_loop_layers: set[int] = set()

    for name, submod in list(model.named_modules()):
        if not isinstance(submod, nn.Linear) or isinstance(submod, FusedInplaceLoraLinear):
            continue
        if "visual" in name.split("."):
            continue

        parts = name.split(".")
        leaf = parts[-1]
        parent_name = parts[-2] if len(parts) >= 2 else ""
        layer_idx = _extract_layer_idx(name)

        is_attn_target = (
            ("self_attn" in parts or "attn" in parts)
            and (
                (leaf == "linear" and parent_name in attn_set)
                or (leaf in attn_set)
            )
        )
        is_gate_target = (
            include_recurrent_message_gates
            and layer_idx is not None
            and layer_idx in loop_layers
            and parent_name in gate_mod_set
            and leaf in gate_proj_set
        )
        if not (is_attn_target or is_gate_target):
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
        if is_attn_target:
            attn_count += 1
        if is_gate_target:
            gate_count += 1
            assert layer_idx is not None
            covered_loop_layers.add(layer_idx)

    model._autohalo_inkling2_lora_summary = {  # type: ignore[attr-defined]
        "total_lora_modules": len(installed),
        "attn_lora_modules": attn_count,
        "recurrent_gate_lora_modules": gate_count,
        "recurrent_layers_covered": sorted(covered_loop_layers),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    return installed


@dataclass
class Inkling2PatchController:
    """Toggleable handle for all Auto-Halo `Inkling-2-Mini` runtime patches."""

    ce_patch: SupervisedChunkedSoftcapCrossEntropy
    moe_wrappers: list[GroupedInkling2MoEDispatch]
    lora_modules: list[FusedInplaceLoraLinear]
    gc_planner: SelectiveGCPlanner
    applied_summary: dict[str, Any]

    def bisect_handles(self) -> list[PatchToggleHandle]:
        def _toggle_ce(flag: bool) -> None:
            self.ce_patch.set_enabled(flag)

        def _toggle_moe_lora(flag: bool) -> None:
            for mw in self.moe_wrappers:
                mw.set_enabled(flag)
            for lm in self.lora_modules:
                lm.set_fused(flag)

        def _toggle_gc(flag: bool) -> None:
            self.gc_planner.enabled = bool(flag)

        return [
            PatchToggleHandle("chunked_softcap_ce", _toggle_ce),
            PatchToggleHandle("grouped_moe_and_lora", _toggle_moe_lora),
            PatchToggleHandle("selective_gc", _toggle_gc),
        ]

    def set_all_enabled(self, flag: bool) -> None:
        for h in self.bisect_handles():
            h.set_enabled(flag)


def apply_hf_inkling2_mini_patches(
    model: nn.Module,
    *,
    chunk_rows: int = 1024,
    softcap: float | None = None,
    max_tokens_per_dispatch: int = 2048,
    heavy_expert_token_cap: int = 128,
    fp32_router: bool = True,
    tie_consistent_topk: bool = True,
    use_reentrant_gc: bool = False,
    vram_budget_bytes: int = 79 * (1024**3),
    static_resident_bytes: int = 53 * (1024**3),
    min_planning_seq_len: int = 2048,
    respect_explicit_full_gc: bool = True,
) -> Inkling2PatchController:
    """Install all Auto-Halo runtime patches onto a loaded `Inkling2LoopForCausalLM`.

    Patches installed in-place (`100%` identical `state_dict()` keys):
      1. `SupervisedChunkedSoftcapCrossEntropy`: `200,058`-vocab `30.0 * tanh(x / 30.0)`
         chunked Triton online-LSE CE (`< 0.5 GiB` vs `9.2-18.3 GiB` FP32 logit spikes).
      2. `GroupedInkling2MoEDispatch` + `FusedInplaceLoraLinear`: `FP32` tie-consistent
         `128`-expert routing + zero-copy 3D-bank batched `bmm` + exact `Inkling2LoopSoftcappedSwiGLU`.
      3. Non-reentrant gradient checkpointing + hardened `SelectiveGCPlanner`
         (`respect_explicit_full_gc=True`, `min_planning_seq_len=2048` so short warm-ups
         NEVER disable gradient checkpointing!).
    """
    resolved_cap = _resolve_model_logit_softcap(model, softcap)
    ce_patch = SupervisedChunkedSoftcapCrossEntropy(chunk_rows=chunk_rows, softcap=resolved_cap)
    model._autohalo_ce = ce_patch  # type: ignore[attr-defined]

    lora_modules: list[FusedInplaceLoraLinear] = [
        m for m in model.modules() if isinstance(m, FusedInplaceLoraLinear)
    ]
    for lm in lora_modules:
        lm.set_fused(True)

    backbone = _resolve_text_backbone(model)
    layers = getattr(backbone, "layers", None)

    moe_wrappers: list[GroupedInkling2MoEDispatch] = []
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
                existing = getattr(mlp, "_autohalo_moe_patch", None)
                if isinstance(existing, GroupedInkling2MoEDispatch):
                    existing.enabled = True
                    existing.fp32_router = bool(fp32_router)
                    existing.tie_consistent_topk = bool(tie_consistent_topk)
                    mlp._autohalo_grouped_moe = True  # type: ignore[attr-defined]
                    moe_wrappers.append(existing)
                else:
                    mw = GroupedInkling2MoEDispatch(
                        mlp,
                        enabled=True,
                        max_tokens_per_dispatch=max_tokens_per_dispatch,
                        heavy_expert_token_cap=heavy_expert_token_cap,
                        fp32_router=fp32_router,
                        tie_consistent_topk=tie_consistent_topk,
                    ).install()
                    mlp._autohalo_moe_patch = mw  # type: ignore[attr-defined]
                    moe_wrappers.append(mw)

    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    n_layers = len(layers) if isinstance(layers, nn.ModuleList) else int(getattr(text_cfg, "num_hidden_layers", 24))
    h_size = int(getattr(text_cfg, "hidden_size", 2304))

    # Enable non-reentrant gradient checkpointing on all layers; SelectiveGCPlanner preserves it
    # when `respect_explicit_full_gc=True`.
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": bool(use_reentrant_gc)})
    if isinstance(layers, nn.ModuleList):
        for layer in layers:
            layer.gradient_checkpointing = True
    if hasattr(backbone, "gradient_checkpointing"):
        backbone.gradient_checkpointing = True

    # Looped core runs 12 layers x 3 passes = 48 effective calls; size planner conservatively.
    gc_planner = SelectiveGCPlanner(
        vram_budget_bytes=vram_budget_bytes,
        static_resident_bytes=static_resident_bytes,
        ce_workspace_bytes=1 * (1024**3),
        num_layers=n_layers,
        hidden_size=h_size,
        num_streams=2,
        activation_multiplier=160.0,
        transient_bwd_multiplier=96.0,
        utilization_cap=0.90,
        min_planning_seq_len=min_planning_seq_len,
        respect_explicit_full_gc=respect_explicit_full_gc,
    )
    model._autohalo_gc_planner = gc_planner  # type: ignore[attr-defined]

    if not hasattr(model, "_autohalo_orig_forward"):
        orig_fwd = model.forward
        model._autohalo_orig_forward = orig_fwd

        def _patched_inkling2_causal_lm_forward(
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

            if labels is None or not ce_patch.enabled or kwargs.get("output_router_logits", False):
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
            lm_head = _resolve_model_lm_head(model)
            loss, sup_logits = ce_patch(
                hidden_states,
                lm_head,
                labels,
                return_logits=return_logits,
            )
            return PatchedCausalLMOutput(loss=loss, logits=sup_logits)

        model.forward = _patched_inkling2_causal_lm_forward  # type: ignore[method-assign]

    summary = {
        "has_triton": HAS_TRITON,
        "chunk_rows": chunk_rows,
        "logit_softcap": resolved_cap,
        "max_tokens_per_dispatch": max_tokens_per_dispatch,
        "heavy_expert_token_cap": heavy_expert_token_cap,
        "fp32_router": fp32_router,
        "tie_consistent_topk": tie_consistent_topk,
        "grouped_moe_layers": len(moe_wrappers),
        "fused_lora_modules": len(lora_modules),
        "selective_gc_layers": n_layers,
        "use_reentrant_gc": bool(use_reentrant_gc),
        "min_planning_seq_len": int(min_planning_seq_len),
        "respect_explicit_full_gc": bool(respect_explicit_full_gc),
    }
    return Inkling2PatchController(
        ce_patch=ce_patch,
        moe_wrappers=moe_wrappers,
        lora_modules=lora_modules,
        gc_planner=gc_planner,
        applied_summary=summary,
    )


__all__ = [
    "INKLING2_ATTN_LORA_TARGETS",
    "INKLING2_DEFAULT_LOGIT_SOFTCAP",
    "INKLING2_DEFAULT_MLP_GATE_SOFTCAP",
    "INKLING2_DEFAULT_MLP_UP_SOFTCAP",
    "INKLING2_DEFAULT_MODEL_ID",
    "INKLING2_DEFAULT_PAD_TOKEN",
    "INKLING2_DEFAULT_REVISION",
    "INKLING2_DEFAULT_ROUTE_SCALE",
    "INKLING2_RECURRENT_GATE_MODULES",
    "INKLING2_RECURRENT_GATE_PROJS",
    "INKLING2_RECURRENT_LAYER_END",
    "INKLING2_RECURRENT_LAYER_START",
    "INKLING2_RECURRENT_NUM_PASSES",
    "GroupedInkling2MoEDispatch",
    "Inkling2PatchController",
    "SupervisedChunkedSoftcapCrossEntropy",
    "apply_hf_inkling2_mini_patches",
    "audit_inkling2_router_tie_rates",
    "compute_chunked_softcap_token_logprobs",
    "compute_inkling2_router_topk",
    "harden_hf_inkling2_moe_routers_fp32",
    "install_inkling2_recurrent_lora_adapters",
    "load_hf_inkling2_mini_text_causal_lm",
    "load_hf_inkling2_tokenizer",
    "restore_hf_inkling2_moe_routers",
    "score_inkling2_ordinal_5bin_logprobs",
]

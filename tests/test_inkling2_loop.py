"""Unit tests for Auto-Halo's `Inkling-2-Mini` (`inkling2_loop`) cartridge."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from autohalo.oracle import (
    PencilWhipKernelAuditor,
    compute_module_grad_norms,
    max_grad_norm_rel_error,
)
from autohalo.patches import inkling2_loop
from autohalo.patches.inkling2_loop import (
    INKLING2_DEFAULT_LOGIT_SOFTCAP,
    GroupedInkling2MoEDispatch,
    SupervisedChunkedSoftcapCrossEntropy,
    apply_hf_inkling2_mini_patches,
    audit_inkling2_router_tie_rates,
    compute_chunked_softcap_token_logprobs,
    compute_inkling2_router_topk,
    harden_hf_inkling2_moe_routers_fp32,
    install_inkling2_recurrent_lora_adapters,
    restore_hf_inkling2_moe_routers,
    score_inkling2_ordinal_5bin_logprobs,
)


class _MockSoftcap(nn.Module):
    def __init__(self, softcap: float) -> None:
        super().__init__()
        self.softcap = float(softcap)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x / self.softcap) * self.softcap


class _MockSoftcappedSwiGLU(nn.Module):
    def __init__(self, gate_cap: float = 4.0, up_cap: float = 25.0) -> None:
        super().__init__()
        self.gate_softcap = _MockSoftcap(gate_cap)
        self.up_softcap = _MockSoftcap(up_cap)

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        dt = gate.dtype
        g_f, u_f = gate.float(), up.float()
        return (self.gate_softcap(g_f) * torch.sigmoid(g_f) * self.up_softcap(u_f)).to(dt)


class _MockInkling2TopKRouter(nn.Module):
    def __init__(self, hidden: int, num_experts: int, top_k: int, route_scale: float = 8.0) -> None:
        super().__init__()
        self.hidden_dim = hidden
        self.num_experts = num_experts
        self.top_k = top_k
        self.routed_scaling_factor = route_scale
        self.score_fn = torch.sigmoid
        self.weight = nn.Parameter(torch.randn(num_experts, hidden, dtype=torch.float32) * 0.08)
        self.register_buffer("e_score_correction_bias", torch.randn(num_experts, dtype=torch.float32) * 0.02)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.float().reshape(-1, self.hidden_dim)
        logits = F.linear(flat, self.weight)
        scores = self.score_fn(logits)
        indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, weights * self.routed_scaling_factor, indices


class _MockInkling2Experts(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden
        self.intermediate_dim = inter
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, hidden) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter) * 0.05)
        self.act_fn = _MockSoftcappedSwiGLU(4.0, 25.0)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        final_h = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            eid = int(expert_idx[0].item())
            if eid == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[eid])
            cur = hidden_states[token_idx]
            gu = F.linear(cur, self.gate_up_proj[eid])
            gate, up = gu.chunk(2, dim=-1)
            inter = self.act_fn(gate, up)
            out = F.linear(inter, self.down_proj[eid]) * top_k_weights[token_idx, top_k_pos, None]
            final_h.index_add_(0, token_idx, out.float())
        return final_h.to(hidden_states.dtype)


class _MockInkling2SparseMoeBlock(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.gate = _MockInkling2TopKRouter(hidden, num_experts, top_k)
        self.experts = _MockInkling2Experts(hidden, inter, num_experts)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, slen, hdim = hidden_states.shape
        flat = hidden_states.view(-1, hdim)
        _, rw, sel = self.gate(flat)
        out = self.experts(flat, sel, rw)
        return out.reshape(bsz, slen, hdim)


class _MockWrappedLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_f, out_f, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _MockInkling2MessageGate(nn.Module):
    def __init__(self, hidden: int, gate_rank: int = 8) -> None:
        super().__init__()
        self.down_proj = nn.Linear(2 * hidden, gate_rank, bias=False, dtype=torch.float32)
        self.forget_gate_proj = nn.Linear(gate_rank, hidden, bias=False, dtype=torch.float32)
        self.message_gate_proj = nn.Linear(gate_rank, hidden, bias=False, dtype=torch.float32)

    def forward(self, h: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        h_f, m_f = h.float(), msg.float()
        g = self.down_proj(torch.cat([h_f, m_f], dim=-1))
        fg = torch.tanh(self.forget_gate_proj(g))
        mg = torch.tanh(self.message_gate_proj(g))
        return ((1.0 - fg) * h_f + mg * m_f).to(h.dtype)


class _MockInkling2DecoderLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int, top_k: int, looped: bool) -> None:
        super().__init__()
        self.looped = looped
        self.self_attn = nn.Module()
        self.self_attn.q_proj = _MockWrappedLinear(hidden, hidden)
        self.self_attn.k_proj = _MockWrappedLinear(hidden, hidden)
        self.self_attn.v_proj = _MockWrappedLinear(hidden, hidden)
        self.self_attn.o_proj = _MockWrappedLinear(hidden, hidden)
        if looped:
            self.q_message_gate = _MockInkling2MessageGate(hidden)
            self.k_message_gate = _MockInkling2MessageGate(hidden)
            self.v_message_gate = _MockInkling2MessageGate(hidden)
            self.mlp_message_gate = _MockInkling2MessageGate(hidden)
        self.mlp = _MockInkling2SparseMoeBlock(hidden, inter, num_experts, top_k)
        self.gradient_checkpointing = False

    def _body(self, h: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        if self.looped:
            q = self.self_attn.q_proj(self.q_message_gate(h, msg))
            k = self.self_attn.k_proj(self.k_message_gate(h, msg))
            v = self.self_attn.v_proj(self.v_message_gate(h, msg))
            h = h + self.self_attn.o_proj((q + k + v) / 3.0)
            m_in = self.mlp_message_gate(h, msg)
        else:
            q = self.self_attn.q_proj(h)
            k = self.self_attn.k_proj(h)
            v = self.self_attn.v_proj(h)
            h = h + self.self_attn.o_proj((q + k + v) / 3.0)
            m_in = h
        return h + self.mlp(m_in)

    def forward(self, h: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and h.requires_grad:
            return torch.utils.checkpoint.checkpoint(self._body, h, msg, use_reentrant=False)
        return self._body(h, msg)


class _MockInkling2Output:
    def __init__(self, loss: torch.Tensor | None = None, logits: torch.Tensor | None = None, last_hidden_state: torch.Tensor | None = None) -> None:
        self.loss = loss
        self.logits = logits
        self.last_hidden_state = last_hidden_state


class _MockInkling2ForCausalLM(nn.Module):
    def __init__(
        self,
        vocab: int = 256,
        hidden: int = 24,
        inter: int = 12,
        n_layers: int = 24,
        core_start: int = 6,
        core_end: int = 18,
        num_passes: int = 3,
        num_experts: int = 16,
        top_k: int = 4,
        softcap: float = INKLING2_DEFAULT_LOGIT_SOFTCAP,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab,
            unpadded_vocab_size=vocab,
            hidden_size=hidden,
            num_hidden_layers=n_layers,
            n_routed_experts=num_experts,
            num_experts_per_tok=top_k,
            final_logit_softcapping=softcap,
        )
        self.core_start = core_start
        self.core_end = core_end
        self.num_passes = num_passes
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList(
            [
                _MockInkling2DecoderLayer(
                    hidden=hidden,
                    inter=inter,
                    num_experts=num_experts,
                    top_k=top_k,
                    looped=(core_start <= i < core_end),
                )
                for i in range(n_layers)
            ]
        )
        # Decoy vision module to verify LoRA targeting strictly ignores `visual`
        self.visual = nn.Module()
        self.visual.self_attn = nn.Module()
        self.visual.self_attn.q_proj = _MockWrappedLinear(hidden, hidden)
        self.model.gradient_checkpointing = False
        self.model.forward = self._backbone_forward  # type: ignore[method-assign]
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.logit_softcap = _MockSoftcap(softcap)

    def enable_input_require_grads(self) -> None:
        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            out.requires_grad_(True)

        self.model.embed_tokens.register_forward_hook(_hook)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict[str, Any] | None = None) -> None:
        self.model.gradient_checkpointing = True
        for layer in self.model.layers:
            layer.gradient_checkpointing = True

    def _backbone_forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> _MockInkling2Output:
        h = self.model.embed_tokens(input_ids)
        for i in range(self.core_start):
            h = self.model.layers[i](h, h)
        pre_loop = h
        msg = pre_loop
        for _ in range(self.num_passes):
            cur = pre_loop
            for i in range(self.core_start, self.core_end):
                cur = self.model.layers[i](cur, msg)
            msg = cur
        h = msg
        for i in range(self.core_end, len(self.model.layers)):
            h = self.model.layers[i](h, h)
        return _MockInkling2Output(last_hidden_state=h)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> _MockInkling2Output:
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs).last_hidden_state
        logits = self.logit_softcap(self.lm_head(h).float())
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.config.vocab_size),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return _MockInkling2Output(loss=loss, logits=logits)


def test_inkling2_loop_tier1_pencil_whip_zero_violations() -> None:
    auditor = PencilWhipKernelAuditor()
    rep = auditor.audit_object(inkling2_loop)
    assert rep.passed is True, f"Tier-1 static audit failed on inkling2_loop: {rep.to_dict()}"
    assert rep.violations == []


def test_softcapped_chunked_ce_and_rloo_logprobs_exact_autograd_parity() -> None:
    torch.manual_seed(303)
    vocab, hidden = 313, 32
    softcap = 30.0
    lm_head_ref = nn.Linear(hidden, vocab, bias=False)
    lm_head_pat = nn.Linear(hidden, vocab, bias=False)
    lm_head_pat.load_state_dict(lm_head_ref.state_dict())

    h_ref = (torch.randn(2, 29, hidden) * 2.5).requires_grad_(True)
    h_pat = h_ref.detach().clone().requires_grad_(True)
    labels = torch.randint(0, vocab, (2, 29))
    labels[:, :11] = -100

    # Eager reference softcapped CE
    logits_ref = torch.tanh(lm_head_ref(h_ref).float() / softcap) * softcap
    loss_ref = F.cross_entropy(
        logits_ref[:, :-1, :].reshape(-1, vocab),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    loss_ref.backward()

    # Auto-Halo chunked softcapped CE (`chunk_rows=7` forces multiple ragged chunks!)
    ce = SupervisedChunkedSoftcapCrossEntropy(chunk_rows=7, softcap=softcap)
    loss_pat, _ = ce(h_pat, lm_head_pat, labels)
    loss_pat.backward()

    assert abs(float(loss_pat.item()) - float(loss_ref.item())) < 1e-6
    h_err = float((h_pat.grad - h_ref.grad).norm() / h_ref.grad.norm())
    w_err = float((lm_head_pat.weight.grad - lm_head_ref.weight.grad).norm() / lm_head_ref.weight.grad.norm())
    assert h_err < 1e-5
    assert w_err < 1e-5

    # All -100 mask must yield exact 0.0 finite loss and 0.0 finite grad
    h_zero = torch.randn(1, 13, hidden, requires_grad=True)
    all_ign = torch.full((1, 13), -100, dtype=torch.long)
    z_loss, _ = ce(h_zero, lm_head_pat, all_ign)
    z_loss.backward()
    assert float(z_loss.item()) == 0.0
    assert torch.isfinite(h_zero.grad).all() and float(h_zero.grad.abs().max().item()) == 0.0

    # Verify `compute_chunked_softcap_token_logprobs` matches eager per-token log_softmax + gradients
    model = _MockInkling2ForCausalLM(vocab=128, hidden=24, inter=12, n_layers=4, core_start=1, core_end=3, num_passes=2)
    ids = torch.randint(0, 128, (2, 19))
    lbl = ids.clone()
    lbl[:, :7] = -100

    model.zero_grad(set_to_none=True)
    ref_out = model(input_ids=ids, labels=lbl)
    ref_out.loss.backward()
    ref_gn = compute_module_grad_norms(model)
    ref_loss_val = float(ref_out.loss.detach().item())

    model.zero_grad(set_to_none=True)
    tok_lp, valid_mask = compute_chunked_softcap_token_logprobs(model, ids, lbl, chunk_rows=5)
    assert tok_lp.shape == (2, 18)
    assert valid_mask.shape == (2, 18)
    rloo_equiv = -tok_lp[valid_mask].mean()
    rloo_equiv.backward()
    pat_gn = compute_module_grad_norms(model)

    assert abs(float(rloo_equiv.item()) - ref_loss_val) < 1e-5
    rel_err, _ = max_grad_norm_rel_error(ref_gn, pat_gn)
    assert rel_err < 1e-5


def test_inkling2_ordinal_5bin_single_forward_readout_exact_parity() -> None:
    torch.manual_seed(404)
    model = _MockInkling2ForCausalLM(vocab=128, hidden=24, inter=12, n_layers=4, core_start=1, core_end=3, num_passes=2)
    model.eval()

    ids = torch.randint(0, 128, (2, 15))
    attn_mask = torch.ones((2, 15), dtype=torch.long)
    attn_mask[0, 11:] = 0  # ragged prompt lengths: row 0 ends at index 10, row 1 at index 14
    bin_tokens = [10, 20, 30, 40, 50]

    with torch.no_grad():
        full_logits = model(input_ids=ids, attention_mask=attn_mask).logits
        ref_last = torch.stack([full_logits[0, 10], full_logits[1, 14]], dim=0)[:, bin_tokens]
        ref_lp = F.log_softmax(ref_last, dim=-1)
        ref_p = torch.exp(ref_lp)

        fast_lp, fast_p = score_inkling2_ordinal_5bin_logprobs(
            model,
            ids,
            bin_tokens,
            attention_mask=attn_mask,
        )

    assert fast_lp.shape == (2, 5)
    assert fast_p.shape == (2, 5)
    assert torch.allclose(fast_p.sum(dim=-1), torch.ones(2), atol=1e-6)
    assert float((fast_lp - ref_lp).abs().max().item()) < 1e-6
    assert float((fast_p - ref_p).abs().max().item()) < 1e-6


def test_inkling2_router_fp32_tie_consistency_and_grouped_softcapped_swiglu_moe_parity() -> None:
    torch.manual_seed(505)
    hidden, inter, n_experts, top_k = 32, 16, 128, 8
    moe_ref = _MockInkling2SparseMoeBlock(hidden, inter, n_experts, top_k)

    # Audit BF16 vs FP32 boundary ties on 128 experts with skewed activations
    x_tie = torch.randn(64, hidden) * 0.25
    stats = audit_inkling2_router_tie_rates(moe_ref.gate, x_tie, top_k)
    assert stats["num_tokens"] == 64
    assert stats["fp32_boundary_tie_tokens"] <= stats["bf16_boundary_tie_tokens"]

    # Chunk-split invariance check under `tie_consistent_topk=True`
    _, idx_full, _ = compute_inkling2_router_topk(moe_ref.gate, x_tie, top_k, fp32_router=True, tie_consistent_topk=True)
    _, idx_a, _ = compute_inkling2_router_topk(moe_ref.gate, x_tie[:32], top_k, fp32_router=True, tie_consistent_topk=True)
    _, idx_b, _ = compute_inkling2_router_topk(moe_ref.gate, x_tie[32:], top_k, fp32_router=True, tie_consistent_topk=True)
    assert torch.equal(idx_full, torch.cat([idx_a, idx_b], dim=0))

    # Exact autograd parity: GroupedInkling2MoEDispatch (including sub-chunking + heavy-hitter split) vs eager
    moe_pat = _MockInkling2SparseMoeBlock(hidden, inter, n_experts, top_k)
    moe_pat.load_state_dict(moe_ref.state_dict())
    wrapper = GroupedInkling2MoEDispatch(
        moe_pat,
        enabled=True,
        max_tokens_per_dispatch=19,
        heavy_expert_token_cap=4,
        fp32_router=True,
        tie_consistent_topk=True,
    ).install()

    x_ref = torch.randn(2, 17, hidden, requires_grad=True)
    x_pat = x_ref.detach().clone().requires_grad_(True)

    y_ref = moe_ref(x_ref)
    y_ref.square().mean().backward()

    y_pat = moe_pat(x_pat)
    y_pat.square().mean().backward()

    assert float((y_pat - y_ref).abs().max().item()) < 1e-5
    dx_err = float((x_pat.grad - x_ref.grad).norm() / x_ref.grad.norm())
    assert dx_err < 1e-5
    assert list(moe_pat.state_dict().keys()) == list(moe_ref.state_dict().keys())

    # Toggle disable restores eager path
    wrapper.set_enabled(False)
    assert moe_pat._autohalo_grouped_moe is False


def test_inkling2_recurrent_lora_targeting_and_post_load_patch_parity() -> None:
    torch.manual_seed(606)
    # Full 24-layer Inkling-2-Mini topology (layers 6..17 looped 3x with 4 recurrent message gates each!)
    model = _MockInkling2ForCausalLM(
        vocab=128,
        hidden=16,
        inter=8,
        n_layers=24,
        core_start=6,
        core_end=18,
        num_passes=3,
        num_experts=16,
        top_k=4,
    )
    lora_mods = install_inkling2_recurrent_lora_adapters(
        model,
        r=4,
        lora_alpha=8.0,
        fused=False,
    )
    summary = model._autohalo_inkling2_lora_summary  # type: ignore[attr-defined]
    # 24 layers * 4 attn projections = 96; 12 looped layers (6..17) * 4 gates * 3 projs = 144 -> 240 total
    assert summary["attn_lora_modules"] == 96
    assert summary["recurrent_gate_lora_modules"] == 144
    assert summary["total_lora_modules"] == 240
    assert len(lora_mods) == 240
    assert summary["recurrent_layers_covered"] == list(range(6, 18))
    # Decoy visual tower must remain frozen (`0` trainable params)
    assert all(not p.requires_grad for p in model.visual.parameters())
    # Recurrent message gates remain float32
    assert model.model.layers[6].q_message_gate.down_proj.lora_A.dtype == torch.float32

    # Verify hardened router toggle + post-load patch parity on a compact 6-layer looped model
    small = _MockInkling2ForCausalLM(
        vocab=128,
        hidden=24,
        inter=12,
        n_layers=6,
        core_start=2,
        core_end=4,
        num_passes=3,
        num_experts=16,
        top_k=4,
    )
    install_inkling2_recurrent_lora_adapters(small, r=4, lora_alpha=8.0, fused=False, recurrent_layer_range=range(2, 4))
    assert harden_hf_inkling2_moe_routers_fp32(small) == 6
    small.enable_input_require_grads()
    small.train()

    ids = torch.randint(0, 128, (2, 17))
    lbl = ids.clone()
    lbl[:, :6] = -100

    out_ref = small(input_ids=ids, labels=lbl)
    ref_loss = float(out_ref.loss.detach().item())
    out_ref.loss.backward()
    ref_gn = compute_module_grad_norms(small)
    small.zero_grad(set_to_none=True)

    keys_before = list(small.state_dict().keys())
    ctrl = apply_hf_inkling2_mini_patches(
        small,
        chunk_rows=7,
        max_tokens_per_dispatch=16,
        heavy_expert_token_cap=4,
    )
    assert ctrl.applied_summary["grouped_moe_layers"] == 6
    assert ctrl.applied_summary["logit_softcap"] == INKLING2_DEFAULT_LOGIT_SOFTCAP
    assert list(small.state_dict().keys()) == keys_before

    out_pat = small(input_ids=ids, labels=lbl)
    pat_loss = float(out_pat.loss.detach().item())
    out_pat.loss.backward()
    pat_gn = compute_module_grad_norms(small)

    assert abs(pat_loss - ref_loss) < 1e-5
    rel_err, _ = max_grad_norm_rel_error(ref_gn, pat_gn)
    assert rel_err < 1e-5
    assert len(ctrl.bisect_handles()) == 3
    assert restore_hf_inkling2_moe_routers(small) == 6

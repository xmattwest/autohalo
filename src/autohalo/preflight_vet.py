"""Auto-Halo Permanent Pre-Launch GPU Vetter (`$0.00` Local CPU Pre-Submit Gates).

Prevents avoidable cloud GPU pod failures (silent gradient-checkpointing disable on
short warm-up tensors, HBM budget overshoots, identical-token MoE warm-up spikes,
and JSON/dataclass serialization crashes at receipt write time) before any paid
Vertex AI / RunPod / Azure / Lambda job is dispatched.

Three mandatory gates:
  1. Post-Warmup GC Survival Check: verifies explicit full gradient checkpointing
     survives both a `[1, 128]` warm-up forward+backward AND a `[1, 1024]` training step
     through Auto-Halo's `SelectiveGCPlanner` + chunked log-prob helpers.
  2. Analytical Peak HBM Budget (`<= 92%` target GPU VRAM): sums
     `static_weights_gib + lora_opt_gib + uncheckpointed_act_gib + chunked_ce_gib + triton_autotune_buffer_gib`.
  3. JSON, Checkpoint & Static Script Trap Validator: verifies strict `allow_nan=False`
     JSON serialization of structured outputs (dataclasses, numpy scalars, tensors) and
     optionally scans a target worker script AST for known GPU pod-killer traps.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, is_dataclass
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from autohalo.patches.inkling2_loop import (
    INKLING2_DEFAULT_LOGIT_SOFTCAP,
    INKLING2_DEFAULT_MODEL_ID,
    apply_hf_inkling2_mini_patches,
    compute_chunked_softcap_token_logprobs,
    install_inkling2_recurrent_lora_adapters,
)
from autohalo.patches.qwen4_moe import (
    DEFAULT_PRIMARY_MODEL_ID,
    QWEN4_DEFAULT_LORA_TARGETS,
    apply_hf_qwen4_35b_patches,
    compute_chunked_token_logprobs,
    install_hf_lora_adapters,
)

GIB = float(1024**3)


@dataclass(frozen=True)
class ModelHbmProfile:
    """Empirical + analytical VRAM footprint profile for a supported MoE backbone."""

    model_id: str
    arch: str  # "qwen4_moe" | "qwen3_moe" | "inkling2_loop"
    static_weights_gib: float
    num_layers: int
    effective_layer_calls: int
    hidden_size: int
    num_streams: int
    vocab_size: int
    default_lora_params: int
    triton_autotune_buffer_gib: float
    act_gib_per_1k_tok_full_gc: float
    act_gib_per_1k_tok_unckpt_layer: float
    logit_softcap: float | None = None


MODEL_HBM_PROFILES: dict[str, ModelHbmProfile] = {
    DEFAULT_PRIMARY_MODEL_ID: ModelHbmProfile(
        model_id=DEFAULT_PRIMARY_MODEL_ID,
        arch="qwen4_moe",
        static_weights_gib=65.30,  # 35.04B neural BF16 on GPU; 38.15 GiB PLE table on CPU
        num_layers=40,
        effective_layer_calls=40,
        hidden_size=2048,
        num_streams=4,
        vocab_size=248320,
        default_lora_params=5_447_680,
        triton_autotune_buffer_gib=1.80,
        act_gib_per_1k_tok_full_gc=0.95,
        act_gib_per_1k_tok_unckpt_layer=0.22,
        logit_softcap=None,
    ),
    "Qwen/Qwen3.6-35B-A3B": ModelHbmProfile(
        model_id="Qwen/Qwen3.6-35B-A3B",
        arch="qwen4_moe",
        static_weights_gib=65.30,
        num_layers=40,
        effective_layer_calls=40,
        hidden_size=2048,
        num_streams=4,
        vocab_size=248320,
        default_lora_params=5_447_680,
        triton_autotune_buffer_gib=1.80,
        act_gib_per_1k_tok_full_gc=0.95,
        act_gib_per_1k_tok_unckpt_layer=0.22,
        logit_softcap=None,
    ),
    "Qwen/Qwen3-30B-A3B": ModelHbmProfile(
        model_id="Qwen/Qwen3-30B-A3B",
        arch="qwen3_moe",
        static_weights_gib=56.91,
        num_layers=48,
        effective_layer_calls=48,
        hidden_size=2048,
        num_streams=1,
        vocab_size=151936,
        default_lora_params=3_342_336,
        triton_autotune_buffer_gib=1.20,
        act_gib_per_1k_tok_full_gc=0.32,
        act_gib_per_1k_tok_unckpt_layer=0.14,
        logit_softcap=None,
    ),
    INKLING2_DEFAULT_MODEL_ID: ModelHbmProfile(
        model_id=INKLING2_DEFAULT_MODEL_ID,
        arch="inkling2_loop",
        static_weights_gib=52.80,  # NVFP4/MXFP8 dequantized to BF16 text tower on 1 GPU
        num_layers=24,
        effective_layer_calls=48,  # layers 6..17 looped 3x
        hidden_size=2304,
        num_streams=2,
        vocab_size=200058,
        default_lora_params=16_500_000,  # r=16 attn + 4 recurrent message gates x 12 looped layers
        triton_autotune_buffer_gib=1.50,
        act_gib_per_1k_tok_full_gc=1.85,
        act_gib_per_1k_tok_unckpt_layer=0.28,
        logit_softcap=INKLING2_DEFAULT_LOGIT_SOFTCAP,
    ),
}


def resolve_model_hbm_profile(model_id: str) -> ModelHbmProfile:
    """Resolve a model ID or short alias to its `ModelHbmProfile`."""
    if model_id in MODEL_HBM_PROFILES:
        return MODEL_HBM_PROFILES[model_id]
    low = model_id.strip().lower()
    if "inkling" in low:
        return MODEL_HBM_PROFILES[INKLING2_DEFAULT_MODEL_ID]
    if "qwen3-30b" in low or "qwen3_30b" in low:
        return MODEL_HBM_PROFILES["Qwen/Qwen3-30B-A3B"]
    if "qwen3.6" in low:
        return MODEL_HBM_PROFILES["Qwen/Qwen3.6-35B-A3B"]
    return MODEL_HBM_PROFILES[DEFAULT_PRIMARY_MODEL_ID]


# ---------------------------------------------------------------------------
# Gate 1: Miniature 2-Layer Post-Warmup GC Survival Verification (`$0` CPU)
# ---------------------------------------------------------------------------


class _MiniOutput:
    def __init__(self, loss: torch.Tensor | None = None, logits: torch.Tensor | None = None, last_hidden_state: torch.Tensor | None = None) -> None:
        self.loss = loss
        self.logits = logits
        self.last_hidden_state = last_hidden_state


class _MiniQwen4Layer(nn.Module):
    def __init__(self, hidden: int = 32, inter: int = 16, num_experts: int = 8, top_k: int = 2) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Module()
        self.mlp.gate.top_k = top_k
        self.mlp.gate.norm_topk_prob = True
        self.mlp.gate.weight = nn.Parameter(torch.randn(num_experts, hidden) * 0.05)
        self.mlp.experts = nn.Module()
        self.mlp.experts.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, hidden) * 0.05)
        self.mlp.experts.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter) * 0.05)
        self.mlp.shared_expert = nn.Linear(hidden, hidden, bias=False)
        self.mlp.shared_expert_gate = nn.Linear(hidden, 1, bias=False)
        self.mlp.forward = self._eager_mlp  # type: ignore[method-assign]
        self.gradient_checkpointing = True

    def _eager_mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp.shared_expert(x) * torch.sigmoid(self.mlp.shared_expert_gate(x))

    def _body(self, h: torch.Tensor) -> torch.Tensor:
        a = self.self_attn.o_proj(self.self_attn.q_proj(h) + self.self_attn.v_proj(h))
        return h + a + self.mlp(h + a)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and h.requires_grad:
            return torch.utils.checkpoint.checkpoint(self._body, h, use_reentrant=False)
        return self._body(h)


class _MiniQwen4CausalLM(nn.Module):
    def __init__(self, vocab: int = 256, hidden: int = 32, n_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab,
            hidden_size=hidden,
            num_hidden_layers=n_layers,
            num_experts=8,
            num_experts_per_tok=2,
            hc_count=4,
            hc_lowrank=8,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_MiniQwen4Layer(hidden=hidden) for _ in range(n_layers)])
        self.model.gradient_checkpointing = True
        self.model.forward = self._backbone_forward  # type: ignore[method-assign]
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def enable_input_require_grads(self) -> None:
        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            out.requires_grad_(True)

        self.model.embed_tokens.register_forward_hook(_hook)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict[str, Any] | None = None) -> None:
        self.model.gradient_checkpointing = True
        for layer in self.model.layers:
            layer.gradient_checkpointing = True

    def _backbone_forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> _MiniOutput:
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return _MiniOutput(last_hidden_state=h)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> _MiniOutput:
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs).last_hidden_state
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.config.vocab_size).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return _MiniOutput(loss=loss, logits=logits)


class _MiniInkling2WrappedLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_f, out_f, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _MiniInkling2MessageGate(nn.Module):
    def __init__(self, hidden: int = 32, gate_rank: int = 8) -> None:
        super().__init__()
        self.down_proj = nn.Linear(2 * hidden, gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(gate_rank, hidden, bias=False)
        self.message_gate_proj = nn.Linear(gate_rank, hidden, bias=False)

    def forward(self, h: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([h.float(), msg.float()], dim=-1)
        g = self.down_proj(cat)
        fg = torch.tanh(self.forget_gate_proj(g))
        mg = torch.tanh(self.message_gate_proj(g))
        return ((1.0 - fg) * h.float() + mg * msg.float()).to(h.dtype)


class _MiniInkling2Layer(nn.Module):
    def __init__(self, hidden: int = 32, inter: int = 16, num_experts: int = 8, top_k: int = 2) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = _MiniInkling2WrappedLinear(hidden, hidden)
        self.self_attn.k_proj = _MiniInkling2WrappedLinear(hidden, hidden)
        self.self_attn.v_proj = _MiniInkling2WrappedLinear(hidden, hidden)
        self.self_attn.o_proj = _MiniInkling2WrappedLinear(hidden, hidden)
        self.q_message_gate = _MiniInkling2MessageGate(hidden)
        self.k_message_gate = _MiniInkling2MessageGate(hidden)
        self.v_message_gate = _MiniInkling2MessageGate(hidden)
        self.mlp_message_gate = _MiniInkling2MessageGate(hidden)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Module()
        self.mlp.gate.top_k = top_k
        self.mlp.gate.num_experts = num_experts
        self.mlp.gate.hidden_dim = hidden
        self.mlp.gate.routed_scaling_factor = 8.0
        self.mlp.gate.score_fn = torch.sigmoid
        self.mlp.gate.weight = nn.Parameter(torch.randn(num_experts, hidden) * 0.05)
        self.mlp.gate.e_score_correction_bias = torch.zeros(num_experts)
        self.mlp.experts = nn.Module()
        self.mlp.experts.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, hidden) * 0.05)
        self.mlp.experts.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter) * 0.05)
        self.mlp.forward = self._eager_mlp  # type: ignore[method-assign]
        self.gradient_checkpointing = True

    def _eager_mlp(self, x: torch.Tensor) -> torch.Tensor:
        return x * 0.0

    def _body(self, h: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        q = self.self_attn.q_proj(self.q_message_gate(h, msg))
        k = self.self_attn.k_proj(self.k_message_gate(h, msg))
        v = self.self_attn.v_proj(self.v_message_gate(h, msg))
        h = h + self.self_attn.o_proj((q + k + v) / 3.0)
        m_in = self.mlp_message_gate(h, msg)
        return h + self.mlp(m_in)

    def forward(self, h: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and h.requires_grad:
            return torch.utils.checkpoint.checkpoint(self._body, h, msg, use_reentrant=False)
        return self._body(h, msg)


class _MiniInkling2CausalLM(nn.Module):
    def __init__(self, vocab: int = 256, hidden: int = 32, n_layers: int = 2, softcap: float = 30.0) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab,
            unpadded_vocab_size=vocab,
            hidden_size=hidden,
            num_hidden_layers=n_layers,
            n_routed_experts=8,
            num_experts_per_tok=2,
            final_logit_softcapping=softcap,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_MiniInkling2Layer(hidden=hidden) for _ in range(n_layers)])
        self.model.gradient_checkpointing = True
        self.model.forward = self._backbone_forward  # type: ignore[method-assign]
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.logit_softcap = SimpleNamespace(softcap=softcap)

    def enable_input_require_grads(self) -> None:
        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            out.requires_grad_(True)

        self.model.embed_tokens.register_forward_hook(_hook)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict[str, Any] | None = None) -> None:
        self.model.gradient_checkpointing = True
        for layer in self.model.layers:
            layer.gradient_checkpointing = True

    def _backbone_forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> _MiniOutput:
        h = self.model.embed_tokens(input_ids)
        msg = h
        for layer in self.model.layers:
            h = layer(h, msg)
            msg = h
        return _MiniOutput(last_hidden_state=h)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> _MiniOutput:
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs).last_hidden_state
        cap = float(self.logit_softcap.softcap)
        logits = torch.tanh(self.lm_head(h).float() / cap) * cap
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.config.vocab_size),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return _MiniOutput(loss=loss, logits=logits)


@dataclass
class GcSurvivalReport:
    passed: bool
    arch: str
    num_layers: int
    warmup_seq_len: int
    step_seq_len: int
    gc_on_after_patch: int
    gc_on_after_warmup: int
    gc_on_after_step: int
    gc_on_after_rloo_helper: int
    finite_loss: bool
    nonzero_lora_grads: int
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_post_warmup_gc_survival_check(
    arch: str = "qwen4_moe",
    *,
    warmup_seq_len: int = 128,
    step_seq_len: int = 1024,
    respect_explicit_full_gc: bool = True,
    min_planning_seq_len: int = 2048,
) -> GcSurvivalReport:
    """Gate 1: Verify explicit gradient checkpointing survives `[1, 128]` warm-up + `[1, 1024]` step."""
    torch.manual_seed(17)
    is_inkling = "inkling" in arch.lower()
    if is_inkling:
        model: nn.Module = _MiniInkling2CausalLM(vocab=256, hidden=32, n_layers=2)
        install_inkling2_recurrent_lora_adapters(
            model,
            r=4,
            lora_alpha=8.0,
            fused=True,
            recurrent_layer_range=range(0, 2),
        )
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        apply_hf_inkling2_mini_patches(
            model,
            chunk_rows=64,
            max_tokens_per_dispatch=128,
            heavy_expert_token_cap=16,
            vram_budget_bytes=80 * (1024**3),
            static_resident_bytes=53 * (1024**3),
            min_planning_seq_len=min_planning_seq_len,
            respect_explicit_full_gc=respect_explicit_full_gc,
        )
    else:
        model = _MiniQwen4CausalLM(vocab=256, hidden=32, n_layers=2)
        install_hf_lora_adapters(model, target_leaf_names=QWEN4_DEFAULT_LORA_TARGETS, r=4, fused=True)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        apply_hf_qwen4_35b_patches(
            model,
            chunk_rows=64,
            max_tokens_per_dispatch=128,
            heavy_expert_token_cap=16,
            vram_budget_bytes=80 * (1024**3),
            static_resident_bytes=65 * (1024**3),
            min_planning_seq_len=min_planning_seq_len,
            respect_explicit_full_gc=respect_explicit_full_gc,
        )

    model.train()
    layers = model.model.layers
    n_layers = len(layers)
    gc_after_patch = sum(1 for ly in layers if bool(getattr(ly, "gradient_checkpointing", False)))

    # 1. Diverse-token `[1, warmup_seq_len]` warm-up
    warm_ids = (torch.arange(warmup_seq_len, dtype=torch.long) % 256).unsqueeze(0)
    warm_lbl = warm_ids.clone()
    warm_lbl[:, : max(1, warmup_seq_len // 2)] = -100
    model.zero_grad(set_to_none=True)
    w_out = model(input_ids=warm_ids, labels=warm_lbl)
    w_out.loss.backward()
    gc_after_warmup = sum(1 for ly in layers if bool(getattr(ly, "gradient_checkpointing", False)))

    # 2. `[1, step_seq_len]` training step
    step_ids = (torch.arange(step_seq_len, dtype=torch.long) % 256).unsqueeze(0)
    step_lbl = step_ids.clone()
    step_lbl[:, : max(1, step_seq_len // 2)] = -100
    model.zero_grad(set_to_none=True)
    s_out = model(input_ids=step_ids, labels=step_lbl)
    loss_val = float(s_out.loss.detach().item())
    s_out.loss.backward()
    gc_after_step = sum(1 for ly in layers if bool(getattr(ly, "gradient_checkpointing", False)))
    nonzero_grads = sum(
        1
        for p in model.parameters()
        if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0
    )

    # 3. Chunked RLOO helper at short warm-up shape (`[1, warmup_seq_len]`)
    model.zero_grad(set_to_none=True)
    if is_inkling:
        lp, mask = compute_chunked_softcap_token_logprobs(model, warm_ids, warm_lbl, chunk_rows=64)
    else:
        lp, mask = compute_chunked_token_logprobs(model, warm_ids, warm_lbl, chunk_rows=64)
    (-lp[mask].mean()).backward()
    gc_after_rloo = sum(1 for ly in layers if bool(getattr(ly, "gradient_checkpointing", False)))

    finite_loss = math.isfinite(loss_val)
    all_survived = (
        gc_after_patch == n_layers
        and gc_after_warmup == n_layers
        and gc_after_step == n_layers
        and gc_after_rloo == n_layers
        and finite_loss
        and nonzero_grads > 0
    )
    reason = ""
    if not all_survived:
        reason = (
            f"GC survival violated: after_patch={gc_after_patch}/{n_layers}, "
            f"after_warmup={gc_after_warmup}/{n_layers}, after_step={gc_after_step}/{n_layers}, "
            f"after_rloo={gc_after_rloo}/{n_layers}, finite_loss={finite_loss}, nonzero_grads={nonzero_grads}"
        )
    return GcSurvivalReport(
        passed=all_survived,
        arch="inkling2_loop" if is_inkling else "qwen4_moe",
        num_layers=n_layers,
        warmup_seq_len=warmup_seq_len,
        step_seq_len=step_seq_len,
        gc_on_after_patch=gc_after_patch,
        gc_on_after_warmup=gc_after_warmup,
        gc_on_after_step=gc_after_step,
        gc_on_after_rloo_helper=gc_after_rloo,
        finite_loss=finite_loss,
        nonzero_lora_grads=nonzero_grads,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Gate 2: Analytical Peak HBM Budget (`<= 92%` Target GPU VRAM)
# ---------------------------------------------------------------------------


@dataclass
class PeakHbmBudgetReport:
    passed: bool
    model_id: str
    arch: str
    vram_gib: float
    max_utilization: float
    max_allowed_gib: float
    micro_batch_size: int
    max_seq_len: int
    use_chunked_ce: bool
    chunk_rows: int
    num_uncheckpointed_layers: int
    static_weights_gib: float
    lora_opt_gib: float
    uncheckpointed_act_gib: float
    chunked_ce_gib: float
    triton_autotune_buffer_gib: float
    estimated_peak_gib: float
    utilization_ratio: float
    headroom_gib: float
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_analytical_peak_hbm_budget(
    model_id: str,
    *,
    vram_gib: float = 79.179,
    max_seq_len: int = 4096,
    micro_batch_size: int = 1,
    use_chunked_ce: bool = True,
    chunk_rows: int = 1024,
    num_uncheckpointed_layers: int = 0,
    lora_params: int | None = None,
    static_weights_gib_override: float | None = None,
    triton_autotune_buffer_gib_override: float | None = None,
    max_utilization: float = 0.92,
) -> PeakHbmBudgetReport:
    """Gate 2: Compute analytical peak HBM and enforce `<= 92%` of target GPU VRAM."""
    prof = resolve_model_hbm_profile(model_id)
    static_gib = float(static_weights_gib_override if static_weights_gib_override is not None else prof.static_weights_gib)
    triton_gib = float(
        triton_autotune_buffer_gib_override
        if triton_autotune_buffer_gib_override is not None
        else prof.triton_autotune_buffer_gib
    )
    n_lora = int(lora_params if lora_params is not None else prof.default_lora_params)
    # AdamW fp32 master + m + v + grad (~16 bytes/param) + allocator overhead floor
    lora_opt_gib = max(0.15, (n_lora * 16.0) / GIB)

    total_tokens = max(1, int(micro_batch_size) * int(max_seq_len))
    tok_k = total_tokens / 1024.0
    unckpt_layers = max(0, min(int(num_uncheckpointed_layers), prof.num_layers))
    base_full_gc_act_gib = tok_k * prof.act_gib_per_1k_tok_full_gc
    extra_unckpt_act_gib = tok_k * unckpt_layers * prof.act_gib_per_1k_tok_unckpt_layer
    act_gib = base_full_gc_act_gib + extra_unckpt_act_gib

    # CE workspace: 3 fp32 buffers (logits + softmax/softcap + dlogits)
    if use_chunked_ce:
        eff_rows = min(total_tokens, max(1, int(chunk_rows)))
        # Chunked CE recomputes per chunk so transient peak is ~1.5x one fp32 chunk buffer
        chunked_ce_gib = (eff_rows * prof.vocab_size * 4.0 * 1.5) / GIB
    else:
        # Unchunked full [B, S, V] fp32 logits + softcap/softmax + backward gradient buffer
        mult = 3.0 if prof.logit_softcap is not None else 2.5
        chunked_ce_gib = (total_tokens * prof.vocab_size * 4.0 * mult) / GIB

    est_peak = static_gib + lora_opt_gib + act_gib + chunked_ce_gib + triton_gib
    max_allowed = float(vram_gib) * float(max_utilization)
    util = est_peak / max(float(vram_gib), 1e-6)
    headroom = float(vram_gib) - est_peak
    passed = est_peak <= max_allowed
    reason = ""
    if not passed:
        reason = (
            f"Estimated peak HBM {est_peak:.2f} GiB ({util * 100.0:.1f}% of {vram_gib:.2f} GiB) "
            f"exceeds {max_utilization * 100.0:.0f}% ceiling ({max_allowed:.2f} GiB): "
            f"static={static_gib:.2f} + lora_opt={lora_opt_gib:.2f} + act={act_gib:.2f} "
            f"+ ce={chunked_ce_gib:.2f} + triton={triton_gib:.2f} GiB"
        )
    return PeakHbmBudgetReport(
        passed=passed,
        model_id=prof.model_id,
        arch=prof.arch,
        vram_gib=round(float(vram_gib), 3),
        max_utilization=float(max_utilization),
        max_allowed_gib=round(max_allowed, 3),
        micro_batch_size=int(micro_batch_size),
        max_seq_len=int(max_seq_len),
        use_chunked_ce=bool(use_chunked_ce),
        chunk_rows=int(chunk_rows),
        num_uncheckpointed_layers=unckpt_layers,
        static_weights_gib=round(static_gib, 4),
        lora_opt_gib=round(lora_opt_gib, 4),
        uncheckpointed_act_gib=round(act_gib, 4),
        chunked_ce_gib=round(chunked_ce_gib, 4),
        triton_autotune_buffer_gib=round(triton_gib, 4),
        estimated_peak_gib=round(est_peak, 4),
        utilization_ratio=round(util, 4),
        headroom_gib=round(headroom, 4),
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Gate 3: Strict JSON Serialization & Static Script Trap Validator
# ---------------------------------------------------------------------------


def to_json_safe(obj: Any) -> Any:
    """Recursively convert dataclasses, numpy scalars/arrays, Paths, and torch scalars to JSON-safe types."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return to_json_safe(asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            val = obj.detach().cpu().item()
            return to_json_safe(val)
        return to_json_safe(obj.detach().cpu().tolist())
    if hasattr(obj, "item") and callable(obj.item) and type(obj).__module__.startswith("numpy"):
        return to_json_safe(obj.item())
    if hasattr(obj, "tolist") and callable(obj.tolist) and type(obj).__module__.startswith("numpy"):
        return to_json_safe(obj.tolist())
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float cannot be serialized to strict JSON: {obj!r}")
        return obj
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    raise TypeError(f"Unsupported non-JSON-serializable object of type {type(obj).__name__}: {obj!r}")


@dataclass
class JsonAndScriptGateReport:
    passed: bool
    json_roundtrip_ok: bool
    checked_script: str | None
    script_traps: list[dict[str, Any]]
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def scan_worker_script_for_gpu_traps(script_path: Path) -> list[dict[str, Any]]:
    """Static AST check for known GPU pod-killer bugs (`torch.full` identical-token warmup, syntax errors)."""
    traps: list[dict[str, Any]] = []
    source = script_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(script_path))
    except SyntaxError as exc:
        traps.append(
            {
                "code": "TRAP_SYNTAX_ERROR",
                "line": exc.lineno or 0,
                "message": f"SyntaxError in {script_path.name}: {exc.msg}",
            }
        )
        return traps

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                fn_name = node.func.id

            # Detect `torch.full((1, N), const)` assigned to warmup/input_ids (routes all tokens to 1 expert set!)
            if fn_name == "full" and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                    src_seg = ast.get_source_segment(source, node) or ""
                    line_txt = source.splitlines()[node.lineno - 1] if node.lineno - 1 < len(source.splitlines()) else ""
                    if any(tok in line_txt.lower() for tok in ("warm", "input_ids", "dummy")):
                        traps.append(
                            {
                                "code": "TRAP_IDENTICAL_TOKEN_MOE_WARMUP",
                                "line": node.lineno,
                                "message": (
                                    f"Identical-token warm-up `{src_seg}` routes all tokens to the same top-k "
                                    "experts, risking OOM in MoE BMM/autotune. Use `torch.arange(...)` instead."
                                ),
                            }
                        )

            # Detect `json.dumps(..., allow_nan=True)` (silently emits invalid NaN/Infinity into receipts!)
            if fn_name in ("dumps", "dump"):
                for kw in node.keywords:
                    if kw.arg == "allow_nan" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        traps.append(
                            {
                                "code": "TRAP_ALLOW_NAN_JSON",
                                "line": node.lineno,
                                "message": "json.dumps/dump explicitly sets allow_nan=True; enforce finite JSON receipts.",
                            }
                        )

    return traps


def validate_json_and_checkpoint_gate(
    sample_payload: Any | None = None,
    *,
    script_path: Path | None = None,
) -> JsonAndScriptGateReport:
    """Gate 3: Validate strict `allow_nan=False` JSON serialization + optional script AST traps."""
    json_ok = True
    json_err = ""
    probe = (
        sample_payload
        if sample_payload is not None
        else {
            "gate": "preflight_json_probe",
            "dataclass_probe": GcSurvivalReport(
                passed=True,
                arch="qwen4_moe",
                num_layers=2,
                warmup_seq_len=128,
                step_seq_len=1024,
                gc_on_after_patch=2,
                gc_on_after_warmup=2,
                gc_on_after_step=2,
                gc_on_after_rloo_helper=2,
                finite_loss=True,
                nonzero_lora_grads=4,
            ),
            "tensor_scalar": torch.tensor(1.25),
            "path_obj": Path("runs/preflight_probe.json"),
        }
    )
    try:
        safe = to_json_safe(probe)
        dumped = json.dumps(safe, allow_nan=False)
        reloaded = json.loads(dumped)
        json_ok = reloaded is not None
    except Exception as exc:
        json_ok = False
        json_err = f"{type(exc).__name__}: {exc}"

    traps: list[dict[str, Any]] = []
    if script_path is not None:
        if not script_path.is_file():
            traps.append(
                {
                    "code": "TRAP_MISSING_SCRIPT",
                    "line": 0,
                    "message": f"Target script not found: {script_path}",
                }
            )
        else:
            traps = scan_worker_script_for_gpu_traps(script_path)

    passed = json_ok and len(traps) == 0
    reason_parts = []
    if not json_ok:
        reason_parts.append(f"JSON serialization failed: {json_err}")
    if traps:
        reason_parts.append(f"{len(traps)} script trap(s): {[t['code'] for t in traps]}")
    return JsonAndScriptGateReport(
        passed=passed,
        json_roundtrip_ok=json_ok,
        checked_script=script_path.name if script_path is not None else None,
        script_traps=traps,
        reason="; ".join(reason_parts),
    )


# ---------------------------------------------------------------------------
# Unified 3-Gate Pre-Launch Vetter Orchestrator
# ---------------------------------------------------------------------------


@dataclass
class PreflightGpuVetReport:
    passed: bool
    model_id: str
    vram_gib: float
    gc_survival: GcSurvivalReport
    hbm_budget: PeakHbmBudgetReport
    json_and_script: JsonAndScriptGateReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "model_id": self.model_id,
            "vram_gib": self.vram_gib,
            "gc_survival": self.gc_survival.to_dict(),
            "hbm_budget": self.hbm_budget.to_dict(),
            "json_and_script": self.json_and_script.to_dict(),
        }


def run_preflight_gpu_vet(
    *,
    model_id: str = DEFAULT_PRIMARY_MODEL_ID,
    vram_gib: float = 79.179,
    max_seq_len: int = 4096,
    micro_batch_size: int = 1,
    use_chunked_ce: bool = True,
    chunk_rows: int = 1024,
    num_uncheckpointed_layers: int = 0,
    max_utilization: float = 0.92,
    script_path: Path | None = None,
    sample_payload: Any | None = None,
) -> PreflightGpuVetReport:
    """Execute all 3 mandatory `$0` pre-launch GPU vetting gates."""
    prof = resolve_model_hbm_profile(model_id)
    gc_rep = run_post_warmup_gc_survival_check(arch=prof.arch)
    hbm_rep = evaluate_analytical_peak_hbm_budget(
        model_id,
        vram_gib=vram_gib,
        max_seq_len=max_seq_len,
        micro_batch_size=micro_batch_size,
        use_chunked_ce=use_chunked_ce,
        chunk_rows=chunk_rows,
        num_uncheckpointed_layers=num_uncheckpointed_layers,
        max_utilization=max_utilization,
    )
    js_rep = validate_json_and_checkpoint_gate(
        sample_payload=sample_payload,
        script_path=script_path,
    )
    return PreflightGpuVetReport(
        passed=bool(gc_rep.passed and hbm_rep.passed and js_rep.passed),
        model_id=prof.model_id,
        vram_gib=float(vram_gib),
        gc_survival=gc_rep,
        hbm_budget=hbm_rep,
        json_and_script=js_rep,
    )


def cli_main(argv: list[str] | None = None) -> int:
    """Console script entrypoint for `autohalo-vet`."""
    import argparse

    from autohalo.cloud_backends import resolve_backend

    parser = argparse.ArgumentParser(
        prog="autohalo-vet",
        description="Auto-Halo $0 Pre-Launch GPU Vetter (GC survival, <=92% HBM budget, JSON/AST gate).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_PRIMARY_MODEL_ID,
        help="Target HF model ID or alias (e.g. Qwen/Qwen4-35B-A3B, thinkingmachines/Inkling-2-Mini).",
    )
    parser.add_argument(
        "--backend",
        default="",
        help="Optional cloud backend ID (e.g. gcp-vertex-spot-h100-1g) to infer target per-GPU VRAM.",
    )
    parser.add_argument(
        "--vram-gib",
        type=float,
        default=0.0,
        help="Explicit target GPU VRAM in GiB (overrides --backend; default 79.179 GiB H100 80GB).",
    )
    parser.add_argument(
        "--vram-gb",
        type=float,
        default=0.0,
        help="Explicit target total GPU VRAM in advertised GB (e.g. 160 for 2x80GB -> 158.352 GiB).",
    )
    parser.add_argument("--max-seq-len", "--seq-len", dest="max_seq_len", type=int, default=4096)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--chunk-rows", type=int, default=1024)
    parser.add_argument("--no-chunked-ce", action="store_true")
    parser.add_argument("--num-uncheckpointed-layers", type=int, default=0)
    parser.add_argument("--max-utilization", type=float, default=0.92)
    parser.add_argument("--script", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.vram_gib > 0.0:
        vram_gib = float(args.vram_gib)
    elif args.vram_gb > 0.0:
        vram_gib = round(float(args.vram_gb) * 0.9897, 3)
    elif args.backend:
        spec = resolve_backend(args.backend)
        per_gpu_gb = float(spec.total_vram_gb) / float(max(int(spec.gpu_count), 1))
        vram_gib = round(per_gpu_gb * 0.9897, 3)
    else:
        vram_gib = 79.179

    report = run_preflight_gpu_vet(
        model_id=args.model,
        vram_gib=vram_gib,
        max_seq_len=args.max_seq_len,
        micro_batch_size=args.micro_batch_size,
        use_chunked_ce=not args.no_chunked_ce,
        chunk_rows=args.chunk_rows,
        num_uncheckpointed_layers=args.num_uncheckpointed_layers,
        max_utilization=args.max_utilization,
        script_path=args.script,
    )
    print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
    return 0 if report.passed else 1


__all__ = [
    "GcSurvivalReport",
    "JsonAndScriptGateReport",
    "MODEL_HBM_PROFILES",
    "ModelHbmProfile",
    "PeakHbmBudgetReport",
    "PreflightGpuVetReport",
    "cli_main",
    "evaluate_analytical_peak_hbm_budget",
    "resolve_model_hbm_profile",
    "run_post_warmup_gc_survival_check",
    "run_preflight_gpu_vet",
    "scan_worker_script_for_gpu_traps",
    "to_json_safe",
    "validate_json_and_checkpoint_gate",
]

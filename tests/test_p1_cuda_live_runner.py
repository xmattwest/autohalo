"""Unit tests for Phase P1 CUDA live runner, zero-copy packed MoE dispatch,
atomic-free bijective permutation, HF Qwen3-MoE post-load patching, and repo hygiene.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from autohalo.oracle import (
    HostileShapeAndRngFuzzer,
    PencilWhipKernelAuditor,
    SingleLoadGradNormBisector,
    compute_module_grad_norms,
    max_grad_norm_rel_error,
)
from autohalo.patches import qwen4_moe
from autohalo.patches.qwen4_moe import (
    GroupedExpertMoEDispatch,
    PatchedCausalLMOutput,
    Qwen4MoeConfig,
    Qwen4MoeForCausalLM,
    _BijectiveExpertGatherFn,
    _BijectiveExpertScatterFn,
    _FusedSwiGLUFn,
    apply_hf_qwen_moe_patches,
    apply_hf_qwen4_35b_patches,
    apply_qwen4_moe_patches,
    audit_moe_router_tie_rates,
    build_qwen4_cpu_ple_device_map,
    compute_chunked_token_logprobs,
    compute_moe_router_topk,
    harden_hf_moe_routers_fp32,
    harden_hf_qwen4_moe_routers_fp32,
    install_hf_lora_adapters,
    QWEN4_DEFAULT_LORA_TARGETS,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_fused_swiglu_and_bijective_permute_autograd_parity() -> None:
    torch.manual_seed(31)
    gu_ref = torch.randn(5, 13, 64, requires_grad=True)
    gu_pat = gu_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(5, 13, 32)

    y_ref = F.silu(gu_ref[..., :32]) * gu_ref[..., 32:]
    (y_ref * dy).sum().backward()

    y_pat = _FusedSwiGLUFn.apply(gu_pat)
    (y_pat * dy).sum().backward()

    assert float((y_pat - y_ref).abs().max().item()) < 1e-6
    assert float((gu_pat.grad - gu_ref.grad).norm() / gu_ref.grad.norm()) < 1e-6

    # Bijective gather + scatter round-trip gradient parity
    n_tok, top_k, h_dim = 19, 4, 32
    x_ref = torch.randn(n_tok, h_dim, requires_grad=True)
    x_pat = x_ref.detach().clone().requires_grad_(True)
    perm = torch.randperm(n_tok * top_k)
    inv_perm = torch.empty_like(perm)
    inv_perm.scatter_(0, perm, torch.arange(perm.numel()))
    w = torch.rand(n_tok * top_k, 1)
    grad_out = torch.randn(n_tok, h_dim)

    gx_pat = _BijectiveExpertGatherFn.apply(x_pat, perm, inv_perm, top_k)
    out_pat = _BijectiveExpertScatterFn.apply(gx_pat * w, perm, inv_perm, n_tok, top_k)
    (out_pat * grad_out).sum().backward()

    expanded_ref = x_ref.unsqueeze(1).expand(n_tok, top_k, h_dim).reshape(-1, h_dim)
    gx_ref = expanded_ref.index_select(0, perm)
    unperm_ref = (gx_ref * w).index_select(0, inv_perm).view(n_tok, top_k, h_dim).sum(dim=1)
    (unperm_ref * grad_out).sum().backward()

    assert float((out_pat - unperm_ref).abs().max().item()) < 1e-6
    assert float((x_pat.grad - x_ref.grad).norm() / x_ref.grad.norm()) < 1e-6


def test_zero_copy_storage_aliased_moe_packing_preserves_state_dict() -> None:
    torch.manual_seed(55)
    cfg = Qwen4MoeConfig(
        vocab_size=256,
        ngram_vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_experts=8,
        top_k=2,
        lora_r=4,
        lora_dropout=0.0,
    )
    ref = Qwen4MoeForCausalLM(cfg)
    pat = copy.deepcopy(ref)
    orig_keys = set(pat.state_dict().keys())

    ctrl = apply_qwen4_moe_patches(pat, chunk_rows=32, enable_ngram_offload=True)
    assert set(pat.state_dict().keys()) == orig_keys
    wrapper = ctrl.moe_wrappers[0]
    assert wrapper._packed_gate_up_w is not None
    assert wrapper._packed_down_w is not None
    # Verify zero-copy storage aliasing: expert 0 weight shares storage with packed bank
    exp0 = pat.layers[0].mlp.experts[0]
    assert exp0.gate_proj.weight.data_ptr() == wrapper._packed_gate_up_w.data_ptr()


@dataclass
class _MockHfOutput:
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None


class _MockQwen3MoeMLP(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockHfQwen3MoeSparseBlock(nn.Module):
    """Mirrors `transformers==4.51.3` `Qwen3MoeSparseMoeBlock` returning `(out, router_logits)`."""

    def __init__(self, hidden: int, inter: int, num_experts: int = 6, top_k: int = 2) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = True
        self.gate = nn.Linear(hidden, num_experts, bias=False)
        self.experts = nn.ModuleList([_MockQwen3MoeMLP(hidden, inter) for _ in range(num_experts)])

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, h_dim = hidden_states.shape
        flat = hidden_states.view(-1, h_dim)
        router_logits = self.gate(flat)
        rw = F.softmax(router_logits, dim=1, dtype=torch.float)
        rw, sel = torch.topk(rw, self.top_k, dim=-1)
        rw = (rw / rw.sum(dim=-1, keepdim=True)).to(flat.dtype)
        final_h = torch.zeros_like(flat)
        mask = F.one_hot(sel, num_classes=self.num_experts).permute(2, 1, 0)
        for exp_idx in range(self.num_experts):
            idx, top_x = torch.where(mask[exp_idx])
            cur = flat[None, top_x].reshape(-1, h_dim)
            out_e = self.experts[exp_idx](cur) * rw[top_x, idx, None]
            final_h.index_add_(0, top_x, out_e.to(flat.dtype))
        return final_h.view(bsz, seq_len, h_dim), router_logits


class _MockHfDecoderLayer(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = _MockHfQwen3MoeSparseBlock(hidden, inter)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor]:
        attn = self.q_proj(h) + self.v_proj(h)
        h = h + 0.5 * attn
        moe_out, _ = self.mlp(h)
        return (h + 0.5 * moe_out,)


class _MockHfBackbone(nn.Module):
    def __init__(self, vocab: int, hidden: int, inter: int, n_layers: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_MockHfDecoderLayer(hidden, inter) for _ in range(n_layers)])
        self.gradient_checkpointing = True
        self._gradient_checkpointing_func = lambda fn, *a, **kw: torch.utils.checkpoint.checkpoint(
            fn, *a, use_reentrant=False, **kw
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs):
        from functools import partial

        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                h = self._gradient_checkpointing_func(partial(layer.__call__), h)[0]
            else:
                h = layer(h)[0]
        return _MockHfOutput(last_hidden_state=h)


class _MockHfQwen3MoeForCausalLM(nn.Module):
    def __init__(self, vocab: int = 256, hidden: int = 64, inter: int = 96, n_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab, hidden_size=hidden, num_hidden_layers=n_layers)
        self.model = _MockHfBackbone(vocab, hidden, inter, n_layers)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, labels: torch.Tensor | None = None, **kwargs):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        logits = self.lm_head(out.last_hidden_state)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.config.vocab_size).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return _MockHfOutput(loss=loss, logits=logits)


def test_hf_qwen3_moe_post_load_patcher_parity_and_toggle() -> None:
    torch.manual_seed(101)
    model = _MockHfQwen3MoeForCausalLM()
    lora_mods = install_hf_lora_adapters(model, target_leaf_names=("q_proj", "v_proj"), r=4, fused=False)
    assert len(lora_mods) == 4
    model.train()

    ids = torch.randint(0, 256, (2, 29))
    lbl = ids.clone()
    lbl[:, :10] = -100

    # Baseline unpatched step
    ref_out = model(input_ids=ids, labels=lbl)
    assert ref_out.loss is not None
    ref_loss = float(ref_out.loss.item())
    ref_out.loss.backward()
    ref_gn = compute_module_grad_norms(model)
    model.zero_grad(set_to_none=True)

    # Apply HF Qwen MoE patches (tuple-returning MoE block + chunked CE + selective GC)
    ctrl = apply_hf_qwen_moe_patches(
        model,
        chunk_rows=16,
        vram_budget_bytes=80 * (1024**3),
        static_resident_bytes=1 * (1024**3),
    )
    assert len(ctrl.moe_wrappers) == 2
    assert ctrl.moe_wrappers[0]._returns_router_logits is True

    pat_out = model(input_ids=ids, labels=lbl)
    pat_loss = float(pat_out["loss"].item())
    pat_out["loss"].backward()
    pat_gn = compute_module_grad_norms(model)

    assert abs(pat_loss - ref_loss) < 1e-5
    rel_err, _ = max_grad_norm_rel_error(ref_gn, pat_gn)
    assert rel_err < 1e-5

    # Toggle all patches OFF -> falls back cleanly to original HF forward
    for h in ctrl.bisect_handles():
        h.set_enabled(False)
    model.zero_grad(set_to_none=True)
    off_out = model(input_ids=ids, labels=lbl)
    assert abs(float(off_out.loss.item()) - ref_loss) < 1e-6


def test_p1_cuda_live_runner_cpu_smoke_and_static_audit(tmp_path: Path) -> None:
    runner_path = REPO_ROOT / "scripts" / "p1_cuda_live_runner.py"
    out_json = tmp_path / "smoke_receipt.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(runner_path),
            "--cpu-smoke",
            "--skip-hf-download",
            "--steps",
            "4",
            "--output",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "===AUTOHALO_SUMMARY_BEGIN===" in proc.stdout
    receipt = json.loads(out_json.read_text(encoding="utf-8"))
    assert receipt["mode"] == "cpu_smoke_verified"
    assert receipt["oracle_3tier_cuda"]["all_tiers_passed"] is True
    assert receipt["oracle_3tier_cuda"]["tier3_bisection"]["num_bitmasks_passed"] == 16
    assert receipt["stage4_rloo_flywheel"]["pencil_whipped_cheater_10x"]["reward"] == 0.0


def test_saved_p1_cuda_receipt_integrity() -> None:
    receipt_path = REPO_ROOT / "runs" / "p1_gpu_verify" / "p1_cuda_receipt.json"
    assert receipt_path.is_file(), "Missing live CUDA receipt runs/p1_gpu_verify/p1_cuda_receipt.json"
    assert receipt_path.stat().st_size < 2 * 1024 * 1024

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["mode"] == "live_cuda_verified"
    hw = receipt["hardware_provenance"]
    assert hw["cuda_available"] is True
    assert hw["has_triton"] is True
    assert hw["spot"] is True

    oracle = receipt["oracle_3tier_cuda"]
    assert oracle["all_tiers_passed"] is True
    assert oracle["tier1_audit"]["seeded_cheats_caught_count"] == 10
    assert oracle["tier2_fuzz"]["passed"] is True
    t3 = oracle["tier3_bisection"]
    assert t3["num_bitmasks_passed"] == 16
    assert t3["max_module_step1_grad_norm_rel_err"] <= 1e-3
    assert t3["max_output_kl_div"] <= 1e-4
    assert t3["all_batch_digests_matched"] is True
    assert t3["loss_mean_rel_delta"] <= 5e-3

    wa = receipt["workload_a_qwen4_full_width"]["ab_benchmark"]
    assert wa["geomean_speedup_4mad"] >= 1.50
    assert wa["max_measured_peak_hbm_reduction_pct"] >= 25.0
    assert len(wa["oom_to_fit_unlocked_shapes"]) >= 1

    wb = receipt["workload_b_hf_pretrained_moe"]
    assert wb["hf_repo_id"] == "Qwen/Qwen3-30B-A3B"
    assert len(wb["hf_commit_sha"]) == 40
    assert wb["ab_benchmark"]["geomean_speedup_4mad"] >= 1.50
    assert len(wb["ab_benchmark"]["oom_to_fit_unlocked_shapes"]) >= 1


def test_n1_1_fp32_tie_consistent_router_eliminates_bf16_ties_and_chunk_flips() -> None:
    torch.manual_seed(123)
    gate = nn.Linear(256, 128, bias=False).to(torch.bfloat16)
    with torch.no_grad():
        gate.weight.mul_(0.4)
    x = torch.randn(256, 256, dtype=torch.bfloat16)

    stats = audit_moe_router_tie_rates(gate, x, top_k=8)
    assert int(stats["bf16_boundary_tie_tokens"]) > 0
    assert int(stats["fp32_boundary_tie_tokens"]) == 0

    # Even on exact synthetic ties, `tie_consistent_topk=True` picks ascending expert indices [0, 1, 2, 3]
    zero_gate = nn.Linear(16, 12, bias=False).to(torch.bfloat16)
    with torch.no_grad():
        zero_gate.weight.zero_()
    rw, idx, _ = compute_moe_router_topk(
        zero_gate,
        torch.ones(5, 16, dtype=torch.bfloat16),
        top_k=4,
        fp32_router=True,
        tie_consistent_topk=True,
    )
    assert torch.equal(idx, torch.tensor([[0, 1, 2, 3]] * 5))
    assert torch.allclose(rw.sum(dim=-1), torch.ones(5))

    # Full-batch vs split-chunk routing invariance
    _, idx_full, _ = compute_moe_router_topk(gate, x, top_k=8, fp32_router=True, tie_consistent_topk=True)
    _, idx_a, _ = compute_moe_router_topk(gate, x[:128], top_k=8, fp32_router=True, tie_consistent_topk=True)
    _, idx_b, _ = compute_moe_router_topk(gate, x[128:], top_k=8, fp32_router=True, tie_consistent_topk=True)
    assert torch.equal(idx_full, torch.cat([idx_a, idx_b], dim=0))


def test_skewed_heavy_hitter_hybrid_dispatch_and_subchunk_checkpoint_parity() -> None:
    torch.manual_seed(303)
    block_ref = _MockHfQwen3MoeSparseBlock(hidden=64, inter=48, num_experts=8, top_k=2)
    with torch.no_grad():
        # Bias expert 0 strongly so expert 0 receives all tokens (> heavy_expert_token_cap=32)
        # while expert 1..7 receive sparse tail tokens (<= 32)
        block_ref.gate.weight.normal_(0.0, 0.05)
        block_ref.gate.weight[0].fill_(0.5)
    for p in block_ref.parameters():
        p.requires_grad_(False)

    block_pat = copy.deepcopy(block_ref)
    holder_layer = nn.Module()
    holder_layer.mlp = block_ref
    holder_model = nn.Module()
    holder_model.layers = nn.ModuleList([holder_layer])
    assert harden_hf_moe_routers_fp32(holder_model) == 1
    wrapper = GroupedExpertMoEDispatch(
        block_pat,
        enabled=True,
        max_tokens_per_dispatch=40,
        heavy_expert_token_cap=32,
        checkpoint_dispatch_chunks=True,
        fp32_router=True,
        tie_consistent_topk=True,
    ).install()
    assert wrapper._packed_gate_up_w is not None

    x_ref = torch.randn(2, 48, 64, requires_grad=True)
    x_pat = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(2, 48, 64)

    y_ref, _ = block_ref(x_ref)
    (y_ref * dy).sum().backward()

    y_pat, _ = block_pat(x_pat)
    (y_pat * dy).sum().backward()

    assert float((y_pat - y_ref).abs().max().item()) < 1e-5
    assert float((x_pat.grad - x_ref.grad).norm() / x_ref.grad.norm()) < 1e-5


def test_patched_causal_lm_output_attrs_and_chunked_rloo_token_logprobs_parity() -> None:
    torch.manual_seed(404)
    model = _MockHfQwen3MoeForCausalLM(vocab=128, hidden=48, inter=64, n_layers=2)
    install_hf_lora_adapters(model, r=4, fused=False)
    apply_hf_qwen_moe_patches(model, chunk_rows=16, max_tokens_per_dispatch=16)
    model.train()

    ids = torch.randint(0, 128, (2, 21))
    lbl = ids.clone()
    lbl[:, :7] = -100

    out = model(input_ids=ids, labels=lbl)
    assert isinstance(out, PatchedCausalLMOutput)
    assert out.loss is not None
    assert torch.equal(out.loss, out["loss"])
    loss_ce = float(out.loss.detach().item())
    out.loss.backward()
    gn_ce = compute_module_grad_norms(model)
    model.zero_grad(set_to_none=True)

    token_lp, valid_mask = compute_chunked_token_logprobs(model, ids, lbl, chunk_rows=11)
    assert token_lp.shape == (2, 20)
    assert valid_mask.shape == (2, 20)
    n_sup = int(valid_mask.sum().item())
    loss_from_lp = -token_lp.sum() / float(n_sup)
    assert abs(float(loss_from_lp.detach().item()) - loss_ce) < 1e-5
    loss_from_lp.backward()
    gn_lp = compute_module_grad_norms(model)
    rel_err, _ = max_grad_norm_rel_error(gn_ce, gn_lp)
    assert rel_err < 1e-5


def test_p1b_full_48layer_30b_runner_cpu_smoke(tmp_path: Path) -> None:
    runner = REPO_ROOT / "scripts" / "p1b_full_48layer_30b_runner.py"
    out_json = tmp_path / "p1b_smoke.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(runner),
            "--cpu-smoke",
            "--output",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "===AUTOHALO_48LAYER_SUMMARY_BEGIN===" in proc.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mode"] == "cpu_smoke_48layer_runner_verified"
    assert data["tier1_static_audit"]["passed"] is True
    assert data["n1_1_router_tie_resolution_audit"]["chunk_split_routing_flips_autohalo_fp32"] == 0
    assert data["multistep_48layer_lora_parity"]["fp32_tie_consistent_router_aligned_parity"]["passed"] is True


def test_saved_p1b_full_48layer_30b_receipt_integrity() -> None:
    receipt_path = REPO_ROOT / "runs" / "p1_gpu_verify" / "p1b_full_48layer_30b_receipt.json"
    assert receipt_path.is_file(), "Missing Wave-2 48-layer receipt runs/p1_gpu_verify/p1b_full_48layer_30b_receipt.json"
    assert receipt_path.stat().st_size < 2 * 1024 * 1024

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["mode"] == "live_cuda_full_48layer_verified"
    hw = receipt["hardware_provenance"]
    assert hw["cuda_available"] is True
    assert hw["has_triton"] is True
    assert hw["per_gpu_total_vram_gib"] >= 75.0

    mp = receipt["model_provenance"]
    assert mp["hf_repo_id"] == "Qwen/Qwen3-30B-A3B"
    assert mp["hf_commit_sha"] == "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
    assert mp["num_hidden_layers"] == 48
    assert mp["total_parameters"] == 30535464960

    ties = receipt["n1_1_router_tie_resolution_audit"]
    assert ties["num_moe_layers_audited"] == 48
    assert ties["stock_bf16_boundary_tie_tokens"] > 0
    assert ties["autohalo_fp32_boundary_tie_tokens"] == 0
    assert ties["chunk_split_routing_flips_autohalo_fp32"] == 0

    par = receipt["multistep_48layer_lora_parity"]
    assert par["all_batch_digests_matched"] is True
    assert par["fp32_tie_consistent_router_aligned_parity"]["loss_mean_rel_delta"] <= 5e-3
    assert par["fp32_tie_consistent_router_aligned_parity"]["median_module_step1_grad_norm_rel_err"] <= 1e-2

    ab = receipt["full_48layer_ab_benchmark"]
    assert ab["geomean_speedup_4mad"] >= 1.50
    assert ab["max_seq_len_stock_hf"] == 8192
    assert ab["max_seq_len_autohalo"] == 40960
    assert ab["oom_to_fit_unlocked_shapes"] == [16384, 32768, 40960]


class _MockQwen4GroupedRMSNorm(nn.Module):
    def __init__(self, hc_hidden: int, group_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hc_hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float().reshape(*x.shape[:-1], -1, self.group_size)
        out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).flatten(-2)
        return (out * (1.0 + self.weight.float())).type_as(x)


class _MockQwen4GatedResidual(nn.Module):
    def __init__(self, hidden: int, hc_count: int = 4, hc_lowrank: int = 16, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden
        hc_hidden = hc_count * hidden
        self.hc_norm = _MockQwen4GroupedRMSNorm(hc_hidden, group_size=hidden)
        self.input_mix_weight_down = nn.Linear(hc_hidden, hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(hc_lowrank, hc_hidden, bias=False)
        self.block_inject_weight = nn.Linear(hc_hidden, hc_count, bias=False) if use_combine else None

    def forward(self, hyper_input: torch.Tensor):
        normed = self.hc_norm(hyper_input)
        mix = F.silu(self.input_mix_weight_down(normed) / self.hc_count)
        mix = torch.sigmoid(self.input_mix_weight_up(mix)).unflatten(-1, (self.hc_count, self.hidden_size))
        mixed = (mix * normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed
        inj = 2.0 * torch.sigmoid(self.block_inject_weight(normed) / self.hc_count)
        return mixed, hyper_input, inj


class _MockQwen4TopKRouter(nn.Module):
    def __init__(self, hidden: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.norm_topk_prob = True
        self.hidden_dim = hidden
        self.weight = nn.Parameter(torch.randn(num_experts, hidden) * 0.05)

    def forward(self, hidden_states: torch.Tensor):
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(flat, self.weight)
        probs = F.softmax(logits, dtype=torch.float32, dim=-1)
        vals, idx = torch.topk(probs, self.top_k, dim=-1)
        vals = (vals / vals.sum(dim=-1, keepdim=True)).to(logits.dtype)
        return logits, vals, idx


class _MockQwen4Experts3D(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden
        self.intermediate_dim = inter
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, hidden) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter) * 0.02)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
        for eid in range(self.num_experts):
            pos, tok = torch.where(mask[eid])
            if tok.numel() == 0:
                continue
            cur = hidden_states[tok]
            g, u = F.linear(cur, self.gate_up_proj[eid]).chunk(2, dim=-1)
            h = F.linear(F.silu(g) * u, self.down_proj[eid]) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, h.to(out.dtype))
        return out


class _MockQwen4SparseMoeBlock(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.gate = _MockQwen4TopKRouter(hidden, num_experts, top_k)
        self.experts = _MockQwen4Experts3D(hidden, inter, num_experts)
        self.shared_expert = _MockQwen3MoeMLP(hidden, inter)
        self.shared_expert_gate = nn.Linear(hidden, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, h_dim = hidden_states.shape
        flat = hidden_states.view(-1, h_dim)
        sh = self.shared_expert(flat)
        _, rw, sel = self.gate(flat)
        routed = self.experts(flat, sel, rw)
        sh = torch.sigmoid(self.shared_expert_gate(flat)) * sh
        return (routed + sh).view(bsz, seq_len, h_dim)


class _MockQwen4HybridLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int, top_k: int, hc_count: int, hc_lowrank: int, layer_idx: int) -> None:
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden
        self.is_linear = (layer_idx + 1) % 4 != 0
        if self.is_linear:
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(hidden, hidden, bias=False)
            self.linear_attn.out_proj = nn.Linear(hidden, hidden, bias=False)
        else:
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        if layer_idx == 1:
            self.ple = nn.Module()
            self.ple.ple_embedding = nn.Module()
            self.ple.ple_embedding.ngram_embedding = nn.Embedding(256, hc_count * hidden)
            self.ple.ple_embedding.ngram_embedding.weight.requires_grad_(False)
        else:
            self.ple = None
        self.attn_hyper_connection = _MockQwen4GatedResidual(hidden, hc_count, hc_lowrank, use_combine=True)
        self.mlp = _MockQwen4SparseMoeBlock(hidden, inter, num_experts, top_k)
        self.mlp_hyper_connection = _MockQwen4GatedResidual(hidden, hc_count, hc_lowrank, use_combine=True)
        self.gradient_checkpointing = True

    def _body(self, h: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        if self.ple is not None:
            h = h + 0.1 * self.ple.ple_embedding.ngram_embedding(ids % 256).to(h.device, dtype=h.dtype)
        m_attn, hyper_in, inj_a = self.attn_hyper_connection(h)
        if self.is_linear:
            a_out = self.linear_attn.out_proj(F.silu(self.linear_attn.in_proj_qkv(m_attn)))
        else:
            a_out = self.self_attn.o_proj(self.self_attn.q_proj(m_attn) + self.self_attn.v_proj(m_attn))
        h = hyper_in + (a_out.unsqueeze(-2) * inj_a.unsqueeze(-1)).flatten(-2)
        m_mlp, hyper_in2, inj_m = self.mlp_hyper_connection(h)
        m_out = self.mlp(m_mlp)
        return hyper_in2 + (m_out.unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2)

    def forward(self, h: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and h.requires_grad:
            return torch.utils.checkpoint.checkpoint(self._body, h, ids, use_reentrant=False)
        return self._body(h, ids)


class _MockHfQwen4Backbone(nn.Module):
    def __init__(self, vocab: int, hidden: int, inter: int, n_layers: int, n_experts: int, top_k: int, hc_count: int, hc_lowrank: int) -> None:
        super().__init__()
        self.hc_count = hc_count
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            [_MockQwen4HybridLayer(hidden, inter, n_experts, top_k, hc_count, hc_lowrank, i) for i in range(n_layers)]
        )
        self.hyper_connection_mixer = _MockQwen4GatedResidual(hidden, hc_count, hc_lowrank, use_combine=False)
        self.gradient_checkpointing = True

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs):
        h = self.embed_tokens(input_ids).repeat(1, 1, self.hc_count)
        for layer in self.layers:
            h = layer(h, input_ids)
        return _MockHfOutput(last_hidden_state=self.hyper_connection_mixer(h))


class _MockHfQwen4ForCausalLM(nn.Module):
    def __init__(
        self,
        vocab: int = 512,
        hidden: int = 64,
        inter: int = 32,
        n_layers: int = 4,
        n_experts: int = 16,
        top_k: int = 4,
        hc_count: int = 4,
        hc_lowrank: int = 16,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab,
            hidden_size=hidden,
            num_hidden_layers=n_layers,
            num_experts=n_experts,
            num_experts_per_tok=top_k,
            hc_count=hc_count,
            hc_lowrank=hc_lowrank,
            ple_layer_ids=[2],
            layer_types=["linear_attention" if (i + 1) % 4 else "indexed_attention" for i in range(n_layers)],
        )
        self.model = _MockHfQwen4Backbone(vocab, hidden, inter, n_layers, n_experts, top_k, hc_count, hc_lowrank)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, labels: torch.Tensor | None = None, **kwargs):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        logits = self.lm_head(out.last_hidden_state)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.config.vocab_size).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return _MockHfOutput(loss=loss, logits=logits)


def test_qwen4_lowrank_hyper_connection_and_prepacked_3d_moe_parity() -> None:
    torch.manual_seed(612)
    model = _MockHfQwen4ForCausalLM().to(torch.float32)
    lora_mods = install_hf_lora_adapters(model, target_leaf_names=QWEN4_DEFAULT_LORA_TARGETS, r=4, fused=False)
    assert len(lora_mods) == 9
    harden_hf_qwen4_moe_routers_fp32(model)
    model.train()

    ids = torch.randint(0, 512, (2, 25))
    lbl = ids.clone()
    lbl[:, :9] = -100

    out_ref = model(input_ids=ids, labels=lbl)
    assert out_ref.loss is not None
    ref_loss = float(out_ref.loss.detach().item())
    out_ref.loss.backward()
    ref_gn = compute_module_grad_norms(model)
    model.zero_grad(set_to_none=True)

    ctrl = apply_hf_qwen4_35b_patches(
        model,
        chunk_rows=16,
        max_tokens_per_dispatch=16,
        heavy_expert_token_cap=4,
    )
    assert ctrl.applied_summary["hyper_connection_sites"] == 9
    assert ctrl.applied_summary["grouped_moe_layers"] == 4

    out_pat = model(input_ids=ids, labels=lbl)
    assert out_pat.loss is not None
    pat_loss = float(out_pat.loss.detach().item())
    out_pat.loss.backward()
    pat_gn = compute_module_grad_norms(model)

    assert abs(pat_loss - ref_loss) < 1e-5
    rel_err, _ = max_grad_norm_rel_error(ref_gn, pat_gn)
    assert rel_err < 1e-5


def test_build_qwen4_cpu_ple_device_map_isolation() -> None:
    cfg = SimpleNamespace(
        num_hidden_layers=40,
        ple_layer_ids=[2],
        layer_types=["linear_attention" if (i + 1) % 4 else "indexed_attention" for i in range(40)],
    )
    dmap = build_qwen4_cpu_ple_device_map(cfg, target_device="cuda:0", ple_device="cpu")
    assert dmap["model.layers.1.ple.ple_embedding.ngram_embedding"] == "cpu"
    assert dmap["model.layers.1.ple.key_proj"] == "cuda:0"
    assert dmap["model.layers.1.linear_attn"] == "cuda:0"
    assert dmap["model.layers.0"] == "cuda:0"
    assert dmap["model.layers.39"] == "cuda:0"
    assert dmap["lm_head"] == "cuda:0"
    cpu_keys = [k for k, v in dmap.items() if v == "cpu"]
    assert cpu_keys == ["model.layers.1.ple.ple_embedding.ngram_embedding"]


def test_p1c_real_qwen4_35b_h100_runner_cpu_smoke(tmp_path: Path) -> None:
    runner = REPO_ROOT / "scripts" / "p1c_real_qwen4_35b_h100_runner.py"
    out_json = tmp_path / "p1c_qwen4_smoke.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(runner),
            "--cpu-smoke",
            "--output",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "===AUTOHALO_REAL_QWEN4_SUMMARY_BEGIN===" in proc.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mode"] == "cpu_smoke_qwen4_35b_runner_verified"
    assert data["tier1_static_audit"]["passed"] is True
    assert data["qwen4_256expert_router_tie_audit"]["chunk_split_routing_flips_autohalo_fp32"] == 0
    assert data["multistep_40layer_lora_parity"]["all_batch_digests_matched"] is True


def test_saved_p1c_real_qwen4_35b_h100_receipt_integrity() -> None:
    receipt_path = REPO_ROOT / "runs" / "p1_gpu_verify" / "p1c_real_qwen4_35b_h100_receipt.json"
    assert receipt_path.is_file(), "Expected Wave-3 real Qwen4-35B-A3B H100 receipt to exist"
    assert receipt_path.stat().st_size < 2 * 1024 * 1024
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

    assert receipt["mode"] == "live_cuda_real_qwen4_35b_verified"
    hw = receipt["hardware_provenance"]
    assert hw["cuda_available"] is True
    assert "H100" in hw["cuda_device_name"]
    assert hw["transformers_version"].startswith("5.")

    assert receipt["tier1_static_audit"]["passed"] is True
    mp = receipt["model_provenance"]
    assert mp["hf_repo_id"] == "Qwen/Qwen4-35B-A3B"
    assert mp["hf_commit_sha"] == "c93e56b88723044caa5fb44d752795e41f7a0cc8"
    assert mp["architecture"] == "Qwen4MoeForCausalLM"
    assert mp["vocab_size"] == 248320
    assert mp["num_hidden_layers"] == 40
    assert mp["num_experts"] == 256
    assert mp["hc_count"] == 4
    assert mp["total_parameters"] == 55523513472
    assert mp["ple_ngram_device"] == "cpu"
    assert mp["ple_ngram_cpu_gib"] > 38.0
    assert mp["applied_patch_summary"]["hyper_connection_sites"] == 81
    assert mp["applied_patch_summary"]["grouped_moe_layers"] == 40

    ties = receipt["qwen4_256expert_router_tie_audit"]
    assert ties["num_moe_layers_audited"] == 40
    assert ties["stock_bf16_boundary_tie_tokens"] > 0
    assert ties["autohalo_fp32_boundary_tie_tokens"] == 0
    assert ties["chunk_split_routing_flips_autohalo_fp32"] == 0

    par = receipt["multistep_40layer_lora_parity"]
    assert par["all_batch_digests_matched"] is True
    assert par["fp32_tie_consistent_router_aligned_parity"]["trajectory_parity_le_0p5pct"] is True
    assert par["fp32_tie_consistent_router_aligned_parity"]["loss_mean_rel_delta"] <= 5e-3
    assert par["chunked_rloo_token_logprobs_helper_parity"]["loss_abs_err_vs_chunked_ce"] <= 1e-4

    ab = receipt["real_qwen4_35b_ab_benchmark"]
    assert ab["geomean_speedup_4mad"] >= 1.5
    assert ab["max_seq_len_stock_hf"] == 1024
    assert ab["max_seq_len_autohalo"] >= 8192
    assert 4096 in ab["oom_to_fit_unlocked_shapes"]
    assert 8192 in ab["oom_to_fit_unlocked_shapes"]


def test_repo_hygiene_no_local_paths_large_files_or_em_dashes() -> None:
    auditor = PencilWhipKernelAuditor()
    assert auditor.audit_object(qwen4_moe).passed

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "\u2014" not in readme_text, "README.md must contain zero em-dashes"

    tracked = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files"],
        text=True,
    ).splitlines()
    forbidden_home = "/" + "Users" + "/" + "m13"
    for rel in tracked:
        fpath = REPO_ROOT / rel
        if not fpath.is_file():
            continue
        assert fpath.stat().st_size < 2 * 1024 * 1024, f"Tracked file > 2 MB: {rel}"
        try:
            txt = fpath.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        assert forbidden_home not in txt, f"Hardcoded local user path found in tracked file: {rel}"

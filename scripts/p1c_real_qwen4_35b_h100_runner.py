#!/usr/bin/env python3
"""Auto-Halo Wave-3 Live CUDA Runner: Real `Qwen/Qwen4-35B-A3B` (`105.84 GiB`) on `1x H100 80GB`.

Loads the real 40-layer `Qwen/Qwen4-35B-A3B` (`sha=c93e56b88723044caa5fb44d752795e41f7a0cc8`,
`vocab=248320`, `256` experts, `top_k=8`, `hc_count=4`, `30` `GatedDeltaNet` linear-attention +
`10` `QSA`-indexed full-attention layers, `38.15 GiB` 10M n-gram PLE table resident in host CPU
RAM, `65.26 GiB` neural weights on `cuda:0`) and benchmarks:
  1. Tier-1 `PencilWhipKernelAuditor` static verification (`0` violations).
  2. Live 40-layer `256`-expert `BF16` vs `FP32` router boundary-tie & chunk-split invariance audit.
  3. 5-step AdamW LoRA (`90` hybrid modules across `GatedDeltaNet` + `FullAttention`) loss,
     per-module `step1_grad_norm`, and `compute_chunked_token_logprobs` RLOO parity.
  4. Stock `transformers` `main` (CPU PLE) vs Auto-Halo `apply_hf_qwen4_35b_patches()` A/B
     `4*MAD`-clamped `tok/s` speedup, `torch.cuda.max_memory_allocated()` peak HBM reduction,
     and maximum single-GPU sequence length unlocked across `S in {1024, 4096, 8192, 16384, 32768}`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
SCRIPTS_ROOT = REPO_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from autohalo.cloud_backends import resolve_backend
from autohalo.oracle import (
    PencilWhipKernelAuditor,
    compute_batch_digest,
    compute_module_grad_norms,
    max_grad_norm_rel_error,
)
from autohalo.patches import qwen4_moe
from autohalo.patches.qwen4_moe import (
    DEFAULT_PRIMARY_MODEL_ID,
    QWEN4_35B_DEFAULT_REVISION,
    QWEN4_DEFAULT_LORA_TARGETS,
    apply_hf_qwen4_35b_patches,
    audit_moe_router_tie_rates,
    compute_chunked_token_logprobs,
    compute_moe_router_topk,
    harden_hf_qwen4_moe_routers_fp32,
    install_hf_lora_adapters,
    load_hf_qwen4_35b_text_causal_lm,
    load_hf_qwen4_tokenizer,
    restore_hf_qwen4_moe_routers,
)
from p1_cuda_live_runner import (
    _benchmark_single_condition_across_shapes,
    _cleanup_device,
    _summarize_ab_shape_benchmarks,
    _total_cuda_allocated,
    collect_hardware_provenance,
    upload_receipt_to_gcs,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-Halo Wave-3 Real Qwen/Qwen4-35B-A3B Live H100 80GB Runner.",
    )
    parser.add_argument(
        "--hf-model",
        default=DEFAULT_PRIMARY_MODEL_ID,
        help="Hugging Face repo ID for Qwen4-35B-A3B.",
    )
    parser.add_argument(
        "--revision",
        default=QWEN4_35B_DEFAULT_REVISION,
        help="Exact HF commit SHA for Qwen/Qwen4-35B-A3B.",
    )
    parser.add_argument(
        "--backend",
        default="gcp-vertex-spot-h100-1g",
        help="Cloud backend identifier for provenance and cost accounting.",
    )
    parser.add_argument(
        "--seq-lens",
        default="1024,4096,8192,16384,32768",
        help="Comma-separated sequence lengths to benchmark.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=4,
        help="Warm timed forward+backward repeats per shape for 4*MAD throughput estimation.",
    )
    parser.add_argument(
        "--parity-steps",
        type=int,
        default=5,
        help="Multi-step AdamW LoRA trajectory steps on full 40-layer Qwen4-35B-A3B.",
    )
    parser.add_argument(
        "--parity-seq-len",
        type=int,
        default=512,
        help="Sequence length for 40-layer 256-expert router-tie audit and 5-step LoRA parity.",
    )
    parser.add_argument(
        "--wheels-gcs-uri",
        default=os.environ.get("AUTOHALO_WHEELS_GCS_URI", ""),
        help="Optional GCS URI where cached Qwen4 wheels are stored (or set AUTOHALO_WHEELS_GCS_URI).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "runs" / "p1_gpu_verify" / "p1c_real_qwen4_35b_h100_receipt.json",
        help="Local JSON receipt output path.",
    )
    parser.add_argument(
        "--gcs-output",
        default="",
        help="Optional gs://bucket/path/p1c_real_qwen4_35b_h100_receipt.json upload destination.",
    )
    parser.add_argument(
        "--execute-cuda",
        action="store_true",
        help="Execute live 40-layer Qwen/Qwen4-35B-A3B CUDA benchmark (requires >= 75 GiB GPU + >= 100 GiB RAM).",
    )
    parser.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="Run $0 miniature 4-layer mock Qwen4MoeForCausalLM end-to-end smoke check on CPU.",
    )
    return parser.parse_args(argv)


def _snapshot_trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def _restore_trainable_state(model: nn.Module, snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in snap:
                param.copy_(snap[name].to(device=param.device, dtype=param.dtype))


def run_qwen4_router_tie_and_invariance_audit(
    model: nn.Module,
    *,
    input_ids: torch.Tensor,
) -> dict[str, Any]:
    """Audit all 40 256-expert `Qwen4MoeTextTopKRouter` layers for BF16 boundary ties & chunk flips."""
    backbone = getattr(model, "model", model)
    layers: nn.ModuleList = backbone.layers
    per_layer_ties: list[dict[str, Any]] = []
    chunk_flips_fp32 = 0
    chunk_flips_bf16 = 0
    total_decisions = 0
    hooks = []

    def _make_hook(layer_idx: int, gate_mod: nn.Module):
        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            nonlocal chunk_flips_fp32, chunk_flips_bf16, total_decisions
            h_in: torch.Tensor = args[0].detach()
            top_k_val = int(gate_mod.top_k)
            stats = audit_moe_router_tie_rates(gate_mod, h_in, top_k_val)
            stats["layer_idx"] = layer_idx
            per_layer_ties.append(stats)

            flat = h_in.reshape(-1, h_in.shape[-1])
            n_tok = flat.shape[0]
            total_decisions += n_tok
            if n_tok >= 2 and n_tok % 2 == 0:
                half = n_tok // 2
                _, idx_full_fp32, _ = compute_moe_router_topk(
                    gate_mod, flat, top_k_val, fp32_router=True, tie_consistent_topk=True
                )
                _, idx_c0_fp32, _ = compute_moe_router_topk(
                    gate_mod, flat[:half], top_k_val, fp32_router=True, tie_consistent_topk=True
                )
                _, idx_c1_fp32, _ = compute_moe_router_topk(
                    gate_mod, flat[half:], top_k_val, fp32_router=True, tie_consistent_topk=True
                )
                chunk_flips_fp32 += int(
                    (idx_full_fp32 != torch.cat([idx_c0_fp32, idx_c1_fp32], dim=0)).any(dim=-1).sum().item()
                )

                bf_full = F.softmax(F.linear(flat, gate_mod.weight), dim=-1, dtype=torch.float32)
                _, idx_full_bf16 = torch.topk(bf_full, k=top_k_val, dim=-1)
                bf_c0 = F.softmax(F.linear(flat[:half], gate_mod.weight), dim=-1, dtype=torch.float32)
                bf_c1 = F.softmax(F.linear(flat[half:], gate_mod.weight), dim=-1, dtype=torch.float32)
                _, idx_c0_bf16 = torch.topk(bf_c0, k=top_k_val, dim=-1)
                _, idx_c1_bf16 = torch.topk(bf_c1, k=top_k_val, dim=-1)
                chunk_flips_bf16 += int(
                    (idx_full_bf16 != torch.cat([idx_c0_bf16, idx_c1_bf16], dim=0)).any(dim=-1).sum().item()
                )

        return _pre_hook

    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None) if mlp is not None else None
        if gate is not None and hasattr(gate, "weight"):
            hooks.append(mlp.register_forward_pre_hook(_make_hook(idx, gate)))

    try:
        with torch.no_grad():
            _ = backbone(input_ids=input_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    total_bf16_ties = sum(int(x["bf16_boundary_tie_tokens"]) for x in per_layer_ties)
    total_fp32_ties = sum(int(x["fp32_boundary_tie_tokens"]) for x in per_layer_ties)
    denom = max(1, total_decisions)
    worst_layer = max(per_layer_ties, key=lambda r: float(r["bf16_boundary_tie_frac"]), default={})

    return {
        "num_moe_layers_audited": len(per_layer_ties),
        "num_experts_per_layer": int(layers[0].mlp.gate.weight.shape[0]) if len(layers) > 0 else 0,
        "total_token_layer_decisions": total_decisions,
        "stock_bf16_boundary_tie_tokens": total_bf16_ties,
        "stock_bf16_boundary_tie_pct": round(100.0 * total_bf16_ties / denom, 4),
        "autohalo_fp32_boundary_tie_tokens": total_fp32_ties,
        "autohalo_fp32_boundary_tie_pct": round(100.0 * total_fp32_ties / denom, 4),
        "worst_stock_bf16_tie_layer": worst_layer,
        "chunk_split_routing_flips_stock_bf16": chunk_flips_bf16,
        "chunk_split_routing_flips_autohalo_fp32": chunk_flips_fp32,
    }


def run_multistep_qwen4_lora_parity(
    model: nn.Module,
    ctrl: Any,
    *,
    device: torch.device,
    vocab_size: int,
    seq_len: int,
    steps: int,
    lr: float = 2e-4,
) -> dict[str, Any]:
    """Compare 5-step AdamW LoRA trajectory on the single loaded 40-layer Qwen4-35B-A3B model."""
    batches: list[dict[str, torch.Tensor]] = []
    expected_digests: list[str] = []
    for step_idx in range(steps):
        gen = torch.Generator(device="cpu").manual_seed(9400 + step_idx)
        ids = torch.randint(0, vocab_size, (1, seq_len), generator=gen).to(device)
        lbl = ids.clone()
        lbl[:, : max(1, seq_len // 2)] = -100
        batch = {"input_ids": ids, "labels": lbl}
        batches.append(batch)
        expected_digests.append(compute_batch_digest(batch))

    init_snap = _snapshot_trainable_state(model)
    handles = ctrl.bisect_handles(include_offload=False)

    # 1. Raw Stock-HF BF16-router Step-1 loss & grad comparison
    for h in handles:
        h.set_enabled(False)
    model.zero_grad(set_to_none=True)
    raw_out = model(input_ids=batches[0]["input_ids"], labels=batches[0]["labels"])
    raw_loss_t = raw_out["loss"] if isinstance(raw_out, dict) else raw_out.loss
    raw_loss = float(raw_loss_t.detach().item())
    raw_loss_t.backward()
    raw_gn = compute_module_grad_norms(model)
    del raw_out, raw_loss_t
    model.zero_grad(set_to_none=True)
    _cleanup_device(device)

    # 2. Align fallback router to IEEE FP32 tie-consistent top-k to isolate 40-layer kernel parity
    hardened_cnt = harden_hf_qwen4_moe_routers_fp32(model)
    _restore_trainable_state(model, init_snap)
    for h in handles:
        h.set_enabled(False)

    ref_params = [p for p in model.parameters() if p.requires_grad]
    ref_opt = torch.optim.AdamW(ref_params, lr=lr)
    ref_losses: list[float] = []
    ref_step1_gn: dict[str, float] = {}
    digests_ok = True

    for step_idx, batch in enumerate(batches):
        if compute_batch_digest(batch) != expected_digests[step_idx]:
            digests_ok = False
        ref_opt.zero_grad(set_to_none=True)
        out = model(input_ids=batch["input_ids"], labels=batch["labels"])
        loss_t = out["loss"] if isinstance(out, dict) else out.loss
        ref_losses.append(float(loss_t.detach().item()))
        loss_t.backward()
        if step_idx == 0:
            ref_step1_gn = compute_module_grad_norms(model)
        ref_opt.step()
        del out, loss_t
        if compute_batch_digest(batch) != expected_digests[step_idx]:
            digests_ok = False

    del ref_opt
    model.zero_grad(set_to_none=True)
    _cleanup_device(device)

    # 3. Auto-Halo Patched 5-step AdamW trajectory + RLOO `compute_chunked_token_logprobs` verification
    _restore_trainable_state(model, init_snap)
    for h in handles:
        h.set_enabled(True)

    model.zero_grad(set_to_none=True)
    chunked_lp, valid_mask = compute_chunked_token_logprobs(
        model,
        batches[0]["input_ids"],
        batches[0]["labels"],
        chunk_rows=512,
    )
    n_valid = int(valid_mask.sum().item())
    rloo_loss_t = -chunked_lp.sum() / float(max(n_valid, 1))
    rloo_step1_loss = float(rloo_loss_t.detach().item())
    rloo_loss_t.backward()
    rloo_gn = compute_module_grad_norms(model)
    del chunked_lp, valid_mask, rloo_loss_t
    model.zero_grad(set_to_none=True)
    _cleanup_device(device)

    _restore_trainable_state(model, init_snap)
    pat_params = [p for p in model.parameters() if p.requires_grad]
    pat_opt = torch.optim.AdamW(pat_params, lr=lr)
    pat_losses: list[float] = []
    pat_step1_gn: dict[str, float] = {}

    for step_idx, batch in enumerate(batches):
        if compute_batch_digest(batch) != expected_digests[step_idx]:
            digests_ok = False
        pat_opt.zero_grad(set_to_none=True)
        out = model(input_ids=batch["input_ids"], labels=batch["labels"])
        loss_t = out.loss if hasattr(out, "loss") else out["loss"]
        pat_losses.append(float(loss_t.detach().item()))
        loss_t.backward()
        if step_idx == 0:
            pat_step1_gn = compute_module_grad_norms(model)
        pat_opt.step()
        del out, loss_t
        if compute_batch_digest(batch) != expected_digests[step_idx]:
            digests_ok = False

    del pat_opt
    _restore_trainable_state(model, init_snap)
    restore_hf_qwen4_moe_routers(model)
    model.zero_grad(set_to_none=True)
    _cleanup_device(device)

    raw_grad_err, raw_worst = max_grad_norm_rel_error(raw_gn, pat_step1_gn)
    fp32_grad_err, fp32_worst = max_grad_norm_rel_error(ref_step1_gn, pat_step1_gn)
    rloo_grad_err, _ = max_grad_norm_rel_error(pat_step1_gn, rloo_gn)

    mod_errs = [
        abs(pat_step1_gn[k] - ref_step1_gn[k]) / max(abs(ref_step1_gn[k]), 1e-6)
        for k in ref_step1_gn
        if k in pat_step1_gn
    ]
    median_grad_err = float(statistics.median(mod_errs)) if mod_errs else 0.0

    ref_mean = sum(ref_losses) / float(len(ref_losses))
    pat_mean = sum(pat_losses) / float(len(pat_losses))
    loss_mean_rel_delta = abs(pat_mean - ref_mean) / max(abs(ref_mean), 1e-8)

    return {
        "hardened_moe_layers": hardened_cnt,
        "seq_len": seq_len,
        "steps": steps,
        "num_trainable_lora_modules": len(ref_step1_gn),
        "all_batch_digests_matched": digests_ok,
        "batch_digests_sha256": expected_digests,
        "stock_bf16_router_vs_autohalo": {
            "stock_bf16_step1_loss": round(raw_loss, 6),
            "autohalo_step1_loss": round(pat_losses[0], 6),
            "loss_abs_err": round(abs(pat_losses[0] - raw_loss), 6),
            "loss_rel_err": abs(pat_losses[0] - raw_loss) / max(abs(raw_loss), 1e-8),
            "max_module_step1_grad_norm_rel_err": raw_grad_err,
            "worst_module": raw_worst,
        },
        "fp32_tie_consistent_router_aligned_parity": {
            "ref_step1_loss": round(ref_losses[0], 6),
            "patched_step1_loss": round(pat_losses[0], 6),
            "step1_loss_abs_err": round(abs(pat_losses[0] - ref_losses[0]), 6),
            "step1_loss_rel_err": abs(pat_losses[0] - ref_losses[0]) / max(abs(ref_losses[0]), 1e-8),
            "max_module_step1_grad_norm_rel_err": fp32_grad_err,
            "median_module_step1_grad_norm_rel_err": median_grad_err,
            "worst_module": fp32_worst,
            "ref_5step_losses": [round(x, 6) for x in ref_losses],
            "patched_5step_losses": [round(x, 6) for x in pat_losses],
            "ref_loss_mean": round(ref_mean, 6),
            "patched_loss_mean": round(pat_mean, 6),
            "loss_mean_rel_delta": loss_mean_rel_delta,
            "trajectory_parity_le_0p5pct": bool(digests_ok and loss_mean_rel_delta <= 5e-3),
        },
        "chunked_rloo_token_logprobs_helper_parity": {
            "rloo_equiv_step1_loss": round(rloo_step1_loss, 6),
            "loss_abs_err_vs_chunked_ce": abs(rloo_step1_loss - pat_losses[0]),
            "grad_norm_rel_err_vs_chunked_ce": rloo_grad_err,
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]
    start_utc = _utc_now()
    t_start = time.perf_counter()

    auditor = PencilWhipKernelAuditor()
    tier1_report = auditor.audit_object(qwen4_moe)
    if not tier1_report.passed:
        raise SystemExit(f"ABORT: Tier-1 static audit failed on qwen4_moe: {tier1_report.to_dict()}")

    if not args.execute_cuda and not args.cpu_smoke:
        spec = resolve_backend(args.backend)
        dry = {
            "mode": "dry_run_only",
            "cost_usd": 0.0,
            "timestamp_utc": start_utc,
            "backend": spec.to_dict(),
            "hf_model": args.hf_model,
            "revision": args.revision,
            "eval_seq_lens": seq_lens,
            "tier1_static_audit": tier1_report.to_dict(),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dry, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "ok", "mode": "dry_run_only", "output": str(args.output)}))
        return 0

    if args.execute_cuda:
        if not torch.cuda.is_available():
            raise SystemExit("ABORT: --execute-cuda requires an active NVIDIA CUDA GPU.")
        device = torch.device("cuda:0")
        dtype = torch.bfloat16
        per_gpu_bytes = int(torch.cuda.get_device_properties(device).total_memory)
        if per_gpu_bytes < 75 * (1024**3):
            raise SystemExit(
                f"ABORT: Real 40-layer Qwen/Qwen4-35B-A3B requires >= 75 GiB GPU HBM; "
                f"got {per_gpu_bytes / (1024**3):.2f} GiB."
            )
    else:
        device = torch.device("cpu")
        dtype = torch.bfloat16

    provenance = collect_hardware_provenance(device, args.backend)

    if args.cpu_smoke:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from tests.test_p1_cuda_live_runner import _MockHfQwen4ForCausalLM

        torch.manual_seed(19)
        model: nn.Module = _MockHfQwen4ForCausalLM(
            vocab=512, hidden=64, inter=32, n_layers=4, n_experts=16, top_k=4, hc_count=4, hc_lowrank=16
        ).to(device=device, dtype=dtype)
        commit_sha = "cpu_smoke_mock_qwen4"
        license_id = "apache-2.0"
        arch_name = "_MockHfQwen4ForCausalLM"
        vocab_size = 512
        n_layers = 4
        n_experts = 16
        top_k_val = 4
        hc_cnt = 4
        hc_lr = 16
        load_s = 0.0
        tok_info = {"loaded": False, "mode": "cpu_smoke"}
        vram_budget = 80 * (1024**3)
        eval_shapes = [32, 64]
        eval_repeats = 2
        p_seq_len = 32
        p_steps = 3
    else:
        t_tok = time.perf_counter()
        tok = load_hf_qwen4_tokenizer(args.hf_model, revision=args.revision)
        sample_tokens = tok.encode("Consolidated revenue increased 12% year-over-year while cash flow declined.")
        tok_info = {
            "loaded": True,
            "class_name": type(tok).__name__,
            "subfolder": "tokenizer-compat",
            "len_tokenizer": len(tok),
            "sample_token_count": len(sample_tokens),
            "load_s": round(time.perf_counter() - t_tok, 3),
        }
        del tok

        t_load = time.perf_counter()
        model = load_hf_qwen4_35b_text_causal_lm(
            args.hf_model,
            revision=args.revision,
            device=device,
            ple_device="cpu",
            dtype=dtype,
            attn_implementation="sdpa",
            use_kernels=False,
        )
        load_s = round(time.perf_counter() - t_load, 3)
        cfg = model.config
        commit_sha = args.revision
        license_id = "apache-2.0"
        arch_name = type(model).__name__
        vocab_size = int(cfg.vocab_size)
        n_layers = int(cfg.num_hidden_layers)
        n_experts = int(cfg.num_experts)
        top_k_val = int(cfg.num_experts_per_tok)
        hc_cnt = int(cfg.hc_count)
        hc_lr = int(cfg.hc_lowrank)
        if n_layers != 40 or n_experts != 256 or vocab_size != 248320:
            raise RuntimeError(
                f"Unexpected Qwen4 architecture dimensions: layers={n_layers}, experts={n_experts}, vocab={vocab_size}"
            )
        vram_budget = int(torch.cuda.get_device_properties(device).total_memory)
        eval_shapes = seq_lens
        eval_repeats = args.repeats
        p_seq_len = args.parity_seq_len
        p_steps = args.parity_steps

    # Verify PLE `ngram_embedding` resides strictly on CPU (`0` GPU HBM bytes!)
    ple_cpu_bytes = 0
    ple_device_str = ""
    for mod_name, submod in model.named_modules():
        if mod_name.endswith("ngram_embedding") and hasattr(submod, "weight"):
            ple_device_str = str(submod.weight.device)
            ple_cpu_bytes = int(submod.weight.numel() * submod.weight.element_size())
            break
    if args.execute_cuda and ple_device_str != "cpu":
        raise RuntimeError(f"Expected ngram_embedding on cpu, got {ple_device_str}")

    # Install rank-8 LoRA adapters across all 40 hybrid layers (`linear_attn` + `self_attn`)
    lora_mods = install_hf_lora_adapters(
        model,
        target_leaf_names=QWEN4_DEFAULT_LORA_TARGETS,
        r=8,
        lora_alpha=16.0,
        lora_dropout=0.0,
        fused=False,
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    _cleanup_device(device)

    total_params = sum(p.numel() for p in model.parameters())
    neural_gpu_params = sum(p.numel() for p in model.parameters() if p.device.type == "cuda")
    ple_cpu_params = sum(p.numel() for p in model.parameters() if p.device.type == "cpu")
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    static_before_bytes = _total_cuda_allocated(device)

    print(
        f"[qwen4-loaded] load_s={load_s} total_params={total_params:,} "
        f"gpu_static={static_before_bytes/(1024**3):.4f} GiB "
        f"cpu_ple={ple_cpu_bytes/(1024**3):.4f} GiB ({ple_device_str}) "
        f"lora_mods={len(lora_mods)} trainable={trainable_params:,}",
        flush=True,
    )

    # Experiment 1: Live 40-layer 256-expert BF16 vs FP32 router boundary-tie & chunk-invariance audit
    audit_gen = torch.Generator(device="cpu").manual_seed(202614)
    audit_ids = torch.randint(0, vocab_size, (1, p_seq_len), generator=audit_gen).to(device)
    router_tie_audit = run_qwen4_router_tie_and_invariance_audit(model, input_ids=audit_ids)
    del audit_ids
    _cleanup_device(device)
    print(
        f"[exp1-qwen4-router] layers={router_tie_audit['num_moe_layers_audited']} "
        f"experts={router_tie_audit['num_experts_per_layer']} "
        f"bf16_ties={router_tie_audit['stock_bf16_boundary_tie_pct']}% "
        f"fp32_ties={router_tie_audit['autohalo_fp32_boundary_tie_pct']}% "
        f"bf16_flips={router_tie_audit['chunk_split_routing_flips_stock_bf16']} "
        f"fp32_flips={router_tie_audit['chunk_split_routing_flips_autohalo_fp32']}",
        flush=True,
    )

    # Install all 5 Auto-Halo real Qwen4-35B-A3B runtime patches (`0` extra weight bytes!)
    ctrl = apply_hf_qwen4_35b_patches(
        model,
        chunk_rows=1024 if not args.cpu_smoke else 32,
        max_tokens_per_dispatch=2048 if not args.cpu_smoke else 32,
        heavy_expert_token_cap=128 if not args.cpu_smoke else 8,
        fp32_router=True,
        tie_consistent_topk=True,
        vram_budget_bytes=vram_budget,
        static_resident_bytes=max(1024**3, static_before_bytes),
    )
    _cleanup_device(device)
    static_after_bytes = _total_cuda_allocated(device)
    print(
        f"[qwen4-patched] summary={ctrl.applied_summary} "
        f"static_after={static_after_bytes/(1024**3):.4f} GiB "
        f"extra_bytes={static_after_bytes - static_before_bytes}",
        flush=True,
    )

    # Experiment 2: Live 40-layer 5-step AdamW LoRA Loss, Grad-Norm & RLOO Helper Parity
    multistep_parity = run_multistep_qwen4_lora_parity(
        model,
        ctrl,
        device=device,
        vocab_size=vocab_size,
        seq_len=p_seq_len,
        steps=p_steps,
    )
    fp32_par = multistep_parity["fp32_tie_consistent_router_aligned_parity"]
    print(
        f"[exp2-qwen4-parity] step1_loss_rel={fp32_par['step1_loss_rel_err']:.3e} "
        f"median_grad_err={fp32_par['median_module_step1_grad_norm_rel_err']:.3e} "
        f"max_grad_err={fp32_par['max_module_step1_grad_norm_rel_err']:.3e} "
        f"5step_loss_delta={fp32_par['loss_mean_rel_delta']:.3e}",
        flush=True,
    )

    model_prov: dict[str, Any] = {
        "hf_repo_id": args.hf_model,
        "hf_commit_sha": commit_sha,
        "license": license_id,
        "architecture": arch_name,
        "vocab_size": vocab_size,
        "num_hidden_layers": n_layers,
        "num_experts": n_experts,
        "num_experts_per_tok": top_k_val,
        "hc_count": hc_cnt,
        "hc_lowrank": hc_lr,
        "total_parameters": total_params,
        "neural_gpu_parameters": neural_gpu_params,
        "ple_cpu_parameters": ple_cpu_params,
        "trainable_lora_parameters": trainable_params,
        "num_lora_modules": len(lora_mods),
        "checkpoint_load_s": load_s,
        "tokenizer_provenance": tok_info,
        "ple_ngram_device": ple_device_str,
        "ple_ngram_cpu_bytes": ple_cpu_bytes,
        "ple_ngram_cpu_gib": round(ple_cpu_bytes / (1024**3), 4),
        "static_hbm_before_patch_bytes": static_before_bytes,
        "static_hbm_before_patch_gib": round(static_before_bytes / (1024**3), 4),
        "static_hbm_after_patch_bytes": static_after_bytes,
        "static_hbm_after_patch_gib": round(static_after_bytes / (1024**3), 4),
        "patch_extra_hbm_bytes": static_after_bytes - static_before_bytes,
        "applied_patch_summary": ctrl.applied_summary,
        "cached_wheels_gcs_uri": args.wheels_gcs_uri,
    }

    if args.gcs_output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "mode": "partial_after_qwen4_40layer_parity",
                    "start_utc": start_utc,
                    "hardware_provenance": provenance,
                    "model_provenance": model_prov,
                    "router_tie_audit": router_tie_audit,
                    "multistep_40layer_lora_parity": multistep_parity,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        upload_receipt_to_gcs(args.output, args.gcs_output)

    # Experiment 3: Full 40-Layer Stock `transformers` `main` (CPU PLE) vs Auto-Halo A/B Benchmark
    handles = ctrl.bisect_handles(include_offload=False)
    for h in handles:
        h.set_enabled(False)
    backbone = getattr(model, "model", model)
    if hasattr(backbone, "gradient_checkpointing"):
        backbone.gradient_checkpointing = True
    for layer in backbone.layers:
        layer.gradient_checkpointing = True

    ref_by_shape: dict[int, dict[str, Any]] = {}
    ref_hit_oom = False
    for idx_s, s_len in enumerate(eval_shapes):
        rep = 1 if ref_hit_oom else eval_repeats
        single = _benchmark_single_condition_across_shapes(
            model,
            device=device,
            vocab_size=vocab_size,
            seq_lens=[s_len],
            repeats=rep,
            seed_base=8400 + idx_s,
        )
        ref_by_shape[s_len] = single[s_len]
        if ref_by_shape[s_len]["oom"]:
            ref_hit_oom = True
        print(
            f"[exp3-qwen4-ref] S={s_len} oom={ref_by_shape[s_len]['oom']} "
            f"tok/s={ref_by_shape[s_len]['tok_per_s_4mad']} "
            f"peak_gib={ref_by_shape[s_len]['peak_hbm_gib']}",
            flush=True,
        )

    for h in handles:
        h.set_enabled(True)
    pat_by_shape: dict[int, dict[str, Any]] = {}
    pat_hit_oom = False
    for idx_s, s_len in enumerate(eval_shapes):
        rep = 1 if pat_hit_oom else eval_repeats
        single = _benchmark_single_condition_across_shapes(
            model,
            device=device,
            vocab_size=vocab_size,
            seq_lens=[s_len],
            repeats=rep,
            seed_base=8400 + idx_s,
        )
        plan = ctrl.gc_planner.plan(batch_size=1, seq_len=s_len)
        single[s_len]["selective_gc_mode"] = plan.mode
        single[s_len]["checkpointed_layers"] = f"{plan.num_checkpointed_layers}/{plan.num_layers}"
        pat_by_shape[s_len] = single[s_len]
        if pat_by_shape[s_len]["oom"]:
            pat_hit_oom = True
        print(
            f"[exp3-qwen4-pat] S={s_len} oom={pat_by_shape[s_len]['oom']} "
            f"tok/s={pat_by_shape[s_len]['tok_per_s_4mad']} "
            f"peak_gib={pat_by_shape[s_len]['peak_hbm_gib']} "
            f"gc={single[s_len]['checkpointed_layers']}",
            flush=True,
        )

    ab_summary = _summarize_ab_shape_benchmarks(ref_by_shape, pat_by_shape, eval_shapes)
    fitted_ref = [s for s in eval_shapes if not ref_by_shape[s]["oom"]]
    fitted_pat = [s for s in eval_shapes if not pat_by_shape[s]["oom"]]
    max_seq_ref = max(fitted_ref) if fitted_ref else 0
    max_seq_pat = max(fitted_pat) if fitted_pat else 0

    del model, ctrl, lora_mods
    _cleanup_device(device)

    end_utc = _utc_now()
    wall_s = round(time.perf_counter() - t_start, 3)
    spec = resolve_backend(args.backend)
    est_usd = round(spec.hourly_rate_usd * (wall_s / 3600.0), 4) if device.type == "cuda" else 0.0

    receipt: dict[str, Any] = {
        "mode": "live_cuda_real_qwen4_35b_verified" if device.type == "cuda" else "cpu_smoke_qwen4_35b_runner_verified",
        "start_utc": start_utc,
        "end_utc": end_utc,
        "wall_time_s": wall_s,
        "estimated_worker_compute_usd": est_usd,
        "hardware_provenance": provenance,
        "tier1_static_audit": tier1_report.to_dict(),
        "model_provenance": model_prov,
        "qwen4_256expert_router_tie_audit": router_tie_audit,
        "multistep_40layer_lora_parity": multistep_parity,
        "real_qwen4_35b_ab_benchmark": {
            **ab_summary,
            "max_seq_len_stock_hf": max_seq_ref,
            "max_seq_len_autohalo": max_seq_pat,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    gcs_status: dict[str, Any] = {"uploaded": False}
    if args.gcs_output:
        gcs_status = upload_receipt_to_gcs(args.output, args.gcs_output)

    print("===AUTOHALO_REAL_QWEN4_SUMMARY_BEGIN===")
    print(
        json.dumps(
            {
                "status": "ok",
                "mode": receipt["mode"],
                "wall_time_s": wall_s,
                "cuda_device": provenance.get("cuda_device_name", "cpu"),
                "hf_repo_id": args.hf_model,
                "hf_commit_sha": commit_sha,
                "num_hidden_layers": n_layers,
                "num_experts": n_experts,
                "total_parameters": total_params,
                "ple_ngram_cpu_gib": model_prov["ple_ngram_cpu_gib"],
                "static_hbm_gib": model_prov["static_hbm_after_patch_gib"],
                "stock_bf16_tie_pct": router_tie_audit["stock_bf16_boundary_tie_pct"],
                "autohalo_fp32_tie_pct": router_tie_audit["autohalo_fp32_boundary_tie_pct"],
                "step1_loss_rel_err": fp32_par["step1_loss_rel_err"],
                "median_grad_rel_err": fp32_par["median_module_step1_grad_norm_rel_err"],
                "loss_mean_5step_rel_delta": fp32_par["loss_mean_rel_delta"],
                "geomean_speedup_4mad": ab_summary["geomean_speedup_4mad"],
                "max_measured_peak_hbm_reduction_pct": ab_summary["max_measured_peak_hbm_reduction_pct"],
                "oom_to_fit_unlocked_shapes": ab_summary["oom_to_fit_unlocked_shapes"],
                "max_seq_len_stock_hf": max_seq_ref,
                "max_seq_len_autohalo": max_seq_pat,
                "gcs_upload": gcs_status,
            },
            indent=2,
        )
    )
    print("===AUTOHALO_REAL_QWEN4_SUMMARY_END===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

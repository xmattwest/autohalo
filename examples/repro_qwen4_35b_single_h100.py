#!/usr/bin/env python3
"""Reproduce Auto-Halo on a single 80 GB NVIDIA H100 with `Qwen/Qwen4-35B-A3B` (`55.52B`).

Demonstrates the 3-line public Auto-Halo API:
    model = load_hf_qwen4_35b_text_causal_lm("Qwen/Qwen4-35B-A3B", device="cuda:0", ple_device="cpu")
    install_hf_lora_adapters(model, target_leaf_names=QWEN4_DEFAULT_LORA_TARGETS, r=8, fused=True)
    ctrl = apply_hf_qwen4_35b_patches(model, chunk_rows=1024)

Run `$0` local smoke verification on CPU (no H100 or checkpoint download required, <5s):
    python examples/repro_qwen4_35b_single_h100.py --cpu-dry-run --audit-router-ties --run-oracle

Run full live `Qwen/Qwen4-35B-A3B` reproduction on a single 80 GB H100:
    python examples/repro_qwen4_35b_single_h100.py \
        --seq-lens 1024,4096,8192 \
        --audit-router-ties \
        --run-oracle \
        --json-out repro_qwen4_h100.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from autohalo.oracle import (
    HostileShapeAndRngFuzzer,
    PencilWhipKernelAuditor,
    SingleLoadGradNormBisector,
    clamp_4mad_mean,
    geomean_speedup_4mad,
)
from autohalo.patches import qwen4_moe
from autohalo.patches.qwen4_moe import (
    DEFAULT_PRIMARY_MODEL_ID,
    QWEN4_35B_DEFAULT_REVISION,
    QWEN4_DEFAULT_LORA_TARGETS,
    Qwen4MoeConfig,
    Qwen4MoeForCausalLM,
    apply_hf_qwen4_35b_patches,
    apply_qwen4_moe_patches,
    audit_moe_router_tie_rates,
    install_hf_lora_adapters,
    load_hf_qwen4_35b_text_causal_lm,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-H100 (80 GB) Qwen/Qwen4-35B-A3B reproduction and 3-tier oracle script.",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_PRIMARY_MODEL_ID,
        help="Hugging Face model repo ID (default: Qwen/Qwen4-35B-A3B).",
    )
    parser.add_argument(
        "--revision",
        default=QWEN4_35B_DEFAULT_REVISION,
        help="Pinned Hugging Face commit SHA for reproducible benchmarking.",
    )
    parser.add_argument(
        "--seq-lens",
        default="1024,4096,8192",
        help="Comma-separated sequence lengths to benchmark on GPU (default: 1024,4096,8192).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=4,
        help="Number of warm forward+backward repeats per shape for 4*MAD throughput estimation.",
    )
    parser.add_argument(
        "--audit-router-ties",
        action="store_true",
        help="Audit BF16 vs FP32 top-k=8 boundary rounding tie rates across MoE layers.",
    )
    parser.add_argument(
        "--run-oracle",
        action="store_true",
        help="Run the 3-tier anti-cheat oracle (Tier-1 AST, Tier-2 hostile fuzzer, Tier-3 2^4=16 bisector).",
    )
    parser.add_argument(
        "--cpu-dry-run",
        action="store_true",
        help="Run fast $0 CPU smoke mode on a miniature synthetic Qwen4MoeForCausalLM (<5s).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to write structured JSON verification metrics.",
    )
    return parser.parse_args(argv)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _cleanup_device(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def _audit_router_ties(model: nn.Module, *, device: torch.device, vocab_size: int, seq_len: int) -> dict[str, Any]:
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", [])
    per_layer: list[dict[str, Any]] = []
    hooks = []

    def _make_hook(layer_idx: int, gate_mod: nn.Module):
        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            top_k = int(getattr(gate_mod, "top_k", getattr(model.config, "num_experts_per_tok", 8)))
            stats = audit_moe_router_tie_rates(gate_mod, args[0].detach(), top_k)
            stats["layer_idx"] = layer_idx
            per_layer.append(stats)

        return _pre_hook

    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None) if mlp is not None else None
        if gate is not None and hasattr(gate, "weight"):
            hooks.append(mlp.register_forward_pre_hook(_make_hook(idx, gate)))

    gen = torch.Generator(device="cpu").manual_seed(202614)
    ids = torch.randint(0, vocab_size, (1, seq_len), generator=gen).to(device)
    try:
        with torch.no_grad():
            _ = backbone(input_ids=ids, use_cache=False) if hasattr(model, "model") else model(input_ids=ids)
    finally:
        for h in hooks:
            h.remove()

    total_decisions = sum(int(r["num_tokens"]) for r in per_layer)
    bf16_ties = sum(int(r["bf16_boundary_tie_tokens"]) for r in per_layer)
    fp32_ties = sum(int(r["fp32_boundary_tie_tokens"]) for r in per_layer)
    worst = max(per_layer, key=lambda r: float(r["bf16_boundary_tie_frac"]), default={})
    return {
        "num_moe_layers_audited": len(per_layer),
        "total_token_layer_decisions": total_decisions,
        "bf16_boundary_tie_tokens": bf16_ties,
        "bf16_boundary_tie_pct": round(100.0 * bf16_ties / max(1, total_decisions), 4),
        "fp32_boundary_tie_tokens": fp32_ties,
        "fp32_boundary_tie_pct": round(100.0 * fp32_ties / max(1, total_decisions), 4),
        "worst_bf16_tie_layer": worst,
    }


def _run_3tier_oracle(device: torch.device) -> dict[str, Any]:
    auditor = PencilWhipKernelAuditor()
    tier1 = auditor.audit_object(qwen4_moe)

    torch.manual_seed(2026)
    cfg = Qwen4MoeConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_experts=8,
        top_k=2,
        num_hyper_streams=4,
        ngram_vocab_size=512,
        lora_r=4,
        lora_dropout=0.0,
    )
    ref_model = Qwen4MoeForCausalLM(cfg).to(device=device, dtype=torch.float32)
    pat_model = Qwen4MoeForCausalLM(cfg).to(device=device, dtype=torch.float32)
    pat_model.load_state_dict(ref_model.state_dict())
    ctrl = apply_qwen4_moe_patches(pat_model, chunk_rows=32, enable_ngram_offload=True)

    fuzzer = HostileShapeAndRngFuzzer(
        cpu_seq_lens=(17, 65, 129),
        grad_norm_rtol=1e-3,
    )
    tier2 = fuzzer.fuzz_models(
        ref_model,
        pat_model,
        vocab_size=cfg.vocab_size,
        batch_size=1,
    )

    bisector = SingleLoadGradNormBisector(
        grad_norm_rtol=1e-3,
        loss_mean_rtol=5e-3,
        kl_max=1e-4,
    )
    gen = torch.Generator(device="cpu").manual_seed(77)
    batches = []
    for _ in range(5):
        ids = torch.randint(0, cfg.vocab_size, (1, 32), generator=gen).to(device)
        lbl = ids.clone()
        lbl[:, :16] = -100
        batches.append({"input_ids": ids, "labels": lbl})

    tier3 = bisector.evaluate(
        ref_model,
        pat_model,
        ctrl.bisect_handles(include_offload=False),
        batches,
        lr=1e-3,
    )
    worst_grad_err = max(
        (float(r.max_module_grad_norm_rel_err) for r in tier3.bitmask_records),
        default=0.0,
    )
    return {
        "all_tiers_passed": bool(tier1.passed and tier2.passed and tier3.passed),
        "tier1_static_violations": len(tier1.violations),
        "tier2_hostile_fuzzer_passed": tier2.passed,
        "tier3_bisector_passed": tier3.passed,
        "tier3_bitmasks_checked": len(tier3.bitmask_records),
        "tier3_worst_grad_rel_err": worst_grad_err,
        "tier3_multistep_loss_mean_rel_delta": float(tier3.loss_mean_rel_delta),
    }


def _benchmark_step_throughput(
    model: nn.Module,
    *,
    device: torch.device,
    vocab_size: int,
    seq_lens: list[int],
    repeats: int,
) -> dict[int, dict[str, Any]]:
    results: dict[int, dict[str, Any]] = {}
    for s_len in seq_lens:
        gen = torch.Generator(device="cpu").manual_seed(4200 + s_len)
        ids = torch.randint(0, vocab_size, (1, s_len), generator=gen).to(device)
        lbl = ids.clone()
        lbl[:, : max(1, s_len // 2)] = -100

        samples_ms: list[float] = []
        peak_bytes = 0
        oom = False
        err_msg = ""

        try:
            _cleanup_device(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            # 1 untimed warm-up step + `repeats` timed steps
            for step_i in range(repeats + 1):
                model.zero_grad(set_to_none=True)
                _sync_device(device)
                t0 = time.perf_counter()
                out = model(input_ids=ids, labels=lbl)
                loss = out["loss"] if isinstance(out, dict) else out.loss
                loss.backward()
                _sync_device(device)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if step_i >= 1:
                    samples_ms.append(round(elapsed_ms, 3))
            if device.type == "cuda":
                peak_bytes = int(torch.cuda.max_memory_allocated(device))
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                oom = True
                err_msg = str(exc)[:220]
                _cleanup_device(device)
            else:
                raise

        if oom or not samples_ms:
            results[s_len] = {"oom": True, "error": err_msg, "tok_per_s_4mad": None, "peak_hbm_gib": None}
        else:
            step_ms = clamp_4mad_mean(samples_ms)
            tok_s = (float(s_len) / max(step_ms / 1000.0, 1e-9))
            results[s_len] = {
                "oom": False,
                "step_ms_4mad": round(step_ms, 3),
                "tok_per_s_4mad": round(tok_s, 2),
                "peak_hbm_gib": round(peak_bytes / (1024**3), 4) if device.type == "cuda" else 0.0,
            }
    return results


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]

    if args.cpu_dry_run:
        device = torch.device("cpu")
        torch.manual_seed(11)
        cfg = Qwen4MoeConfig(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_experts=8,
            top_k=2,
            num_hyper_streams=4,
            ngram_vocab_size=512,
            lora_r=4,
            lora_dropout=0.0,
        )
        model: nn.Module = Qwen4MoeForCausalLM(cfg).to(device=device, dtype=torch.float32)
        ctrl = apply_qwen4_moe_patches(model, chunk_rows=32, enable_ngram_offload=True)
        vocab_size = cfg.vocab_size
        eval_shapes = [32, 64]
        eval_repeats = 2
        audit_seq_len = 32
        mode = "cpu_dry_run_synthetic_qwen4"
    else:
        if not torch.cuda.is_available():
            raise SystemExit(
                "No CUDA GPU detected. Pass --cpu-dry-run for a fast $0 CPU smoke check, "
                "or run on a single 80 GB NVIDIA H100."
            )
        device = torch.device("cuda:0")
        # 3-line public Auto-Halo API for real Qwen/Qwen4-35B-A3B on 1x H100 80GB:
        model = load_hf_qwen4_35b_text_causal_lm(
            args.model_id,
            revision=args.revision,
            device=device,
            ple_device="cpu",
            dtype=torch.bfloat16,
        )
        install_hf_lora_adapters(model, target_leaf_names=QWEN4_DEFAULT_LORA_TARGETS, r=8, lora_alpha=16.0, fused=True)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        ctrl = apply_hf_qwen4_35b_patches(
            model,
            chunk_rows=1024,
            vram_budget_bytes=int(torch.cuda.get_device_properties(device).total_memory),
            static_resident_bytes=int(torch.cuda.memory_allocated(device)),
        )
        vocab_size = int(model.config.vocab_size)
        eval_shapes = seq_lens
        eval_repeats = args.repeats
        audit_seq_len = 512
        mode = "live_cuda_qwen4_35b_single_h100"

    model.train()
    report: dict[str, Any] = {
        "mode": mode,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": args.model_id,
        "revision": args.revision,
        "device": str(device),
        "applied_patch_summary": ctrl.applied_summary,
    }

    if args.audit_router_ties:
        report["router_tie_audit"] = _audit_router_ties(
            model,
            device=device,
            vocab_size=vocab_size,
            seq_len=audit_seq_len,
        )

    # A/B throughput benchmark: toggle patches OFF (baseline) vs ON (Auto-Halo) on the single loaded model
    handles = ctrl.bisect_handles(include_offload=False)
    for h in handles:
        h.set_enabled(False)
    ref_metrics = _benchmark_step_throughput(
        model,
        device=device,
        vocab_size=vocab_size,
        seq_lens=eval_shapes,
        repeats=eval_repeats,
    )

    for h in handles:
        h.set_enabled(True)
    pat_metrics = _benchmark_step_throughput(
        model,
        device=device,
        vocab_size=vocab_size,
        seq_lens=eval_shapes,
        repeats=eval_repeats,
    )

    compared = [s for s in eval_shapes if (not ref_metrics[s]["oom"]) and (not pat_metrics[s]["oom"])]
    unlocked = [s for s in eval_shapes if ref_metrics[s]["oom"] and (not pat_metrics[s]["oom"])]
    speedup_val: float | None = None
    if compared:
        speedup_val, _ = geomean_speedup_4mad(
            {s: [ref_metrics[s]["step_ms_4mad"]] for s in compared},
            {s: [pat_metrics[s]["step_ms_4mad"]] for s in compared},
        )
    report["benchmark"] = {
        "eval_shapes": eval_shapes,
        "compared_non_oom_shapes": compared,
        "oom_to_fit_unlocked_shapes": unlocked,
        "geomean_speedup_4mad": round(speedup_val, 4) if speedup_val is not None else None,
        "baseline_by_shape": {str(k): v for k, v in ref_metrics.items()},
        "autohalo_by_shape": {str(k): v for k, v in pat_metrics.items()},
    }

    if args.run_oracle:
        report["three_tier_oracle"] = _run_3tier_oracle(device)

    report["wall_time_s"] = round(time.perf_counter() - t_start, 3)

    out_text = json.dumps(report, indent=2, allow_nan=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(out_text + "\n", encoding="utf-8")
    print(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

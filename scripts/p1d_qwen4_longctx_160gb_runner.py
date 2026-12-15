#!/usr/bin/env python3
"""Auto-Halo Phase P1d Long-Context (`8k -> 16k -> 32k -> 64k`) `160–180 GB` Runner for `Qwen/Qwen4-35B-A3B`.

Supports BOTH:
  - `2x 80 GB` NVLink pipeline sharding (`2x H100 80GB` / `2x A100 80GB` = `160 GB`, `layers[0..19]` on
    `cuda:0` + `layers[20..39] + lm_head` on `cuda:1` + `38.15 GiB` PLE n-gram table pinned on CPU), AND
  - `1x 141–180 GB` single GPU (`1x H200 141 GB` with CPU PLE offload or `1x B200 180 GB` with optional
    `100%` HBM3e residency `offload_ple_ngram=False`).

Measures across `S in {8192, 16384, 32768, 65536}`:
  1. Stock `transformers` `main` (full `40/40` GC) vs Auto-Halo (`40/40` full GC locked via
     `respect_explicit_full_gc=True`), recording `4*MAD` `tok/s`, per-GPU peak HBM GiB, and OOM-to-fit unlocks.
  2. Safe diverse-token `FLA` / Triton autotune warm-up at `S=512` with explicit post-warmup `40/40` GC assertion.
  3. 3-step `64k` (`S=65536`) AdamW LoRA convergence proof with SHA-256 `batch_digests` and finite grad verification.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

import torch
import torch.nn as nn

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
    clamp_4mad_mean,
    compute_batch_digest,
    geomean_speedup_4mad,
)
from autohalo.patches import hf_qwen4_35b, qwen4_moe
from autohalo.patches.hf_qwen4_35b import (
    DEFAULT_PRIMARY_MODEL_ID,
    QWEN4_35B_DEFAULT_REVISION,
    QWEN4_DEFAULT_LORA_TARGETS,
    apply_hf_qwen4_35b_patches,
    install_hf_lora_adapters,
    load_hf_qwen4_35b_text_causal_lm,
    load_hf_qwen4_tokenizer,
)
from p1_cuda_live_runner import collect_hardware_provenance, upload_receipt_to_gcs


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-Halo Long-Context (8k->16k->32k->64k) Qwen/Qwen4-35B-A3B 160-180GB Runner.",
    )
    parser.add_argument("--hf-model", default=DEFAULT_PRIMARY_MODEL_ID)
    parser.add_argument("--revision", default=QWEN4_35B_DEFAULT_REVISION)
    parser.add_argument("--backend", default="gcp-vertex-spot-h100-2g")
    parser.add_argument("--seq-lens", default="8192,16384,32768,65536")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--convergence-seq-len", type=int, default=65536)
    parser.add_argument("--convergence-steps", type=int, default=3)
    parser.add_argument(
        "--ple-offload",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="PLE n-gram table placement: auto (cpu unless single GPU >= 170 GiB), cpu, or gpu.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "runs" / "p1_gpu_verify" / "p1d_qwen4_longctx_160gb_receipt.json",
    )
    parser.add_argument(
        "--gcs-out",
        "--gcs-output",
        dest="gcs_out",
        default="",
        help="Optional gs://bucket/path.json destination for receipt upload.",
    )
    parser.add_argument("--execute-cuda", action="store_true")
    parser.add_argument("--cpu-smoke", action="store_true")
    return parser.parse_args(argv)


def _sync_all_gpus(use_cuda: bool) -> None:
    if use_cuda and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


def _cleanup_all_gpus(use_cuda: bool) -> None:
    gc.collect()
    if use_cuda and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)
        torch.cuda.empty_cache()


def _reset_all_peak_stats(use_cuda: bool) -> None:
    if use_cuda and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)


def _per_gpu_allocated_gib(use_cuda: bool) -> dict[str, float]:
    if not (use_cuda and torch.cuda.is_available()):
        return {"cpu": 0.0}
    return {
        f"cuda:{i}": round(torch.cuda.memory_allocated(i) / (1024**3), 4)
        for i in range(torch.cuda.device_count())
    }


def _per_gpu_peak_gib(use_cuda: bool) -> dict[str, float]:
    if not (use_cuda and torch.cuda.is_available()):
        return {"cpu": 0.0}
    return {
        f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / (1024**3), 4)
        for i in range(torch.cuda.device_count())
    }


def _assert_all_layers_gc_enabled(model: nn.Module, *, stage_label: str) -> int:
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", [])
    n_layers = len(layers)
    n_on = sum(1 for ly in layers if bool(getattr(ly, "gradient_checkpointing", False)))
    if n_on != n_layers:
        raise RuntimeError(
            f"GC survival invariant violated at {stage_label}: {n_on}/{n_layers} layers checkpointed!"
        )
    return n_on


def _benchmark_longctx_condition(
    model: nn.Module,
    *,
    use_cuda: bool,
    input_device: torch.device,
    vocab_size: int,
    seq_lens: list[int],
    repeats: int,
    tag: str,
) -> dict[int, dict[str, Any]]:
    by_shape: dict[int, dict[str, Any]] = {}
    hit_oom = False

    for idx_s, s_len in enumerate(seq_lens):
        rep = 1 if hit_oom else repeats
        gen = torch.Generator(device="cpu").manual_seed(9100 + idx_s)
        ids = torch.randint(0, vocab_size, (1, s_len), generator=gen).to(input_device)
        lbl = ids.clone()
        lbl[:, : max(1, s_len // 2)] = -100

        samples_ms: list[float] = []
        last_loss = 0.0
        oom = False
        err_msg = ""
        peak_per_gpu: dict[str, float] = {}
        peak_total_gib: float | None = None

        try:
            _cleanup_all_gpus(use_cuda)
            _reset_all_peak_stats(use_cuda)
            for step_i in range(rep + 1):
                model.zero_grad(set_to_none=True)
                _sync_all_gpus(use_cuda)
                t0 = time.perf_counter()
                out = model(input_ids=ids, labels=lbl)
                loss = out["loss"] if isinstance(out, dict) else out.loss
                last_loss = float(loss.detach().item())
                loss.backward()
                _sync_all_gpus(use_cuda)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if step_i >= 1:
                    samples_ms.append(round(dt_ms, 3))
            peak_per_gpu = _per_gpu_peak_gib(use_cuda)
            peak_total_gib = round(sum(peak_per_gpu.values()), 4)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                oom = True
                hit_oom = True
                err_msg = str(exc)[:240]
            else:
                raise
        finally:
            del ids, lbl
            model.zero_grad(set_to_none=True)
            _cleanup_all_gpus(use_cuda)

        if oom or not samples_ms:
            by_shape[s_len] = {
                "oom": True,
                "error": err_msg,
                "step_ms_samples": [],
                "step_ms_4mad": None,
                "tok_per_s_4mad": None,
                "peak_hbm_per_gpu_gib": {},
                "peak_hbm_total_gib": None,
            }
        else:
            step_ms = clamp_4mad_mean(samples_ms)
            tok_s = float(s_len) / max(step_ms / 1000.0, 1e-9)
            by_shape[s_len] = {
                "oom": False,
                "step_ms_samples": samples_ms,
                "step_ms_4mad": round(step_ms, 3),
                "tok_per_s_4mad": round(tok_s, 2),
                "peak_hbm_per_gpu_gib": peak_per_gpu,
                "peak_hbm_total_gib": peak_total_gib,
                "last_loss": round(last_loss, 6),
            }

        print(
            f"[{tag}] S={s_len} oom={by_shape[s_len]['oom']} "
            f"tok/s={by_shape[s_len]['tok_per_s_4mad']} "
            f"peak_per_gpu={by_shape[s_len]['peak_hbm_per_gpu_gib']}",
            flush=True,
        )
    return by_shape


def _run_longctx_lora_convergence_proof(
    model: nn.Module,
    *,
    use_cuda: bool,
    input_device: torch.device,
    vocab_size: int,
    seq_len: int,
    steps: int,
    lr: float = 2e-4,
) -> dict[str, Any]:
    """Run 3-step `64k` AdamW LoRA optimization proof on a fixed long-context batch to verify convergence."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr)
    gen = torch.Generator(device="cpu").manual_seed(65536)
    ids = torch.randint(0, vocab_size, (1, seq_len), generator=gen).to(input_device)
    lbl = ids.clone()
    lbl[:, : max(1, seq_len // 2)] = -100
    digest = compute_batch_digest({"input_ids": ids, "labels": lbl})

    step_records: list[dict[str, Any]] = []
    _cleanup_all_gpus(use_cuda)
    _reset_all_peak_stats(use_cuda)

    for step_idx in range(steps):
        opt.zero_grad(set_to_none=True)
        _sync_all_gpus(use_cuda)
        t0 = time.perf_counter()
        out = model(input_ids=ids, labels=lbl)
        loss_t = out["loss"] if isinstance(out, dict) else out.loss
        loss_val = float(loss_t.detach().item())
        loss_t.backward()

        grad_sq = 0.0
        all_finite = math.isfinite(loss_val)
        for p in trainable:
            if p.grad is not None:
                if not bool(torch.isfinite(p.grad).all().item()):
                    all_finite = False
                grad_sq += float(p.grad.detach().float().pow(2).sum().item())
        grad_l2 = math.sqrt(grad_sq)
        opt.step()
        _sync_all_gpus(use_cuda)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        step_records.append(
            {
                "step": step_idx + 1,
                "loss": round(loss_val, 6),
                "grad_l2_norm": round(grad_l2, 6),
                "step_ms": round(dt_ms, 2),
                "all_finite": all_finite,
            }
        )
        print(
            f"[conv-64k] step={step_idx + 1}/{steps} S={seq_len} loss={loss_val:.6f} "
            f"grad_l2={grad_l2:.4f} ms={dt_ms:.1f}",
            flush=True,
        )

    peak_per_gpu = _per_gpu_peak_gib(use_cuda)
    del opt, ids, lbl
    model.zero_grad(set_to_none=True)
    _cleanup_all_gpus(use_cuda)

    losses = [r["loss"] for r in step_records]
    return {
        "seq_len": seq_len,
        "steps": steps,
        "batch_digest_sha256": digest,
        "all_steps_finite": all(bool(r["all_finite"]) for r in step_records),
        "loss_decreased": bool(len(losses) >= 2 and losses[-1] < losses[0]),
        "step_records": step_records,
        "peak_hbm_per_gpu_gib": peak_per_gpu,
        "peak_hbm_total_gib": round(sum(peak_per_gpu.values()), 4),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]
    start_utc = _utc_now()
    t_start = time.perf_counter()

    auditor = PencilWhipKernelAuditor()
    tier1_q4 = auditor.audit_object(qwen4_moe)
    tier1_hf = auditor.audit_object(hf_qwen4_35b)
    if not (tier1_q4.passed and tier1_hf.passed):
        raise SystemExit(
            f"ABORT: Tier-1 static audit failed: qwen4_moe={tier1_q4.to_dict()}, hf_qwen4_35b={tier1_hf.to_dict()}"
        )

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
            "tier1_static_audit": tier1_q4.to_dict(),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dry, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"status": "ok", "mode": "dry_run_only", "output": str(args.output)}, allow_nan=False))
        return 0

    use_cuda = bool(args.execute_cuda)
    if use_cuda:
        if not torch.cuda.is_available():
            raise SystemExit("ABORT: --execute-cuda requires active NVIDIA CUDA GPU(s).")
        n_gpus = torch.cuda.device_count()
        total_vram_bytes = sum(int(torch.cuda.get_device_properties(i).total_memory) for i in range(n_gpus))
        per_gpu_gib = [round(torch.cuda.get_device_properties(i).total_memory / (1024**3), 3) for i in range(n_gpus)]
        if total_vram_bytes < 135 * (1024**3):
            raise SystemExit(
                f"ABORT: Long-context 16k-64k runner requires >= 135 GiB total VRAM; "
                f"got {total_vram_bytes / (1024**3):.2f} GiB across {n_gpus} GPU(s)."
            )
        input_device = torch.device("cuda:0")
        dtype = torch.bfloat16
    else:
        n_gpus = 0
        total_vram_bytes = 160 * (1024**3)
        per_gpu_gib = []
        input_device = torch.device("cpu")
        dtype = torch.bfloat16

    provenance = collect_hardware_provenance(input_device, args.backend)
    provenance["total_cuda_vram_gib"] = round(total_vram_bytes / (1024**3), 3) if use_cuda else 0.0
    provenance["per_gpu_vram_gib"] = per_gpu_gib

    if args.cpu_smoke:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from tests.test_p1_cuda_live_runner import _MockHfQwen4ForCausalLM

        torch.manual_seed(31)
        model: nn.Module = _MockHfQwen4ForCausalLM(
            vocab=512, hidden=64, inter=32, n_layers=4, n_experts=16, top_k=4, hc_count=4, hc_lowrank=16
        ).to(device=input_device, dtype=torch.float32)
        vocab_size = 512
        eval_shapes = [32, 64]
        eval_repeats = 2
        conv_seq_len = 64
        conv_steps = 3
        warmup_seq_len = 32
        offload_ple = True
        sharding_mode = "cpu_smoke_mock"
        load_s = 0.0
    else:
        if args.ple_offload == "cpu":
            offload_ple = True
        elif args.ple_offload == "gpu":
            offload_ple = False
        else:
            # Auto: keep PLE on GPU only on 1x 180GB B200; pin to CPU on 2x 80GB (160GB) / 1x H200 (141GB)
            offload_ple = not (n_gpus == 1 and per_gpu_gib[0] >= 170.0)

        multi_gpu = n_gpus >= 2
        sharding_mode = "balanced_2gpu" if multi_gpu else "single_gpu"
        t_load = time.perf_counter()
        _ = load_hf_qwen4_tokenizer(args.hf_model, revision=args.revision)
        model = load_hf_qwen4_35b_text_causal_lm(
            args.hf_model,
            revision=args.revision,
            device="auto" if multi_gpu else "cuda:0",
            ple_device="cpu",
            offload_ple_ngram=offload_ple,
            device_map="balanced_2gpu" if multi_gpu else None,
            multi_gpu=multi_gpu,
            dtype=dtype,
            attn_implementation="sdpa",
            experts_implementation="eager",
            use_kernels=False,
        )
        load_s = round(time.perf_counter() - t_load, 3)
        vocab_size = int(model.config.vocab_size)
        eval_shapes = seq_lens
        eval_repeats = args.repeats
        conv_seq_len = args.convergence_seq_len
        conv_steps = args.convergence_steps
        warmup_seq_len = 512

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
    for ly in model.model.layers:
        ly.gradient_checkpointing = True
    model.train()
    _cleanup_all_gpus(use_cuda)

    static_before_per_gpu = _per_gpu_allocated_gib(use_cuda)
    static_before_total_bytes = int(sum(static_before_per_gpu.values()) * (1024**3))

    ctrl = apply_hf_qwen4_35b_patches(
        model,
        chunk_rows=1024 if not args.cpu_smoke else 32,
        max_tokens_per_dispatch=2048 if not args.cpu_smoke else 32,
        heavy_expert_token_cap=128 if not args.cpu_smoke else 8,
        fp32_router=True,
        tie_consistent_topk=True,
        enable_pinned_ple_staging=offload_ple,
        vram_budget_bytes=total_vram_bytes,
        static_resident_bytes=max(1024**3, static_before_total_bytes),
        min_planning_seq_len=2048,
        respect_explicit_full_gc=True,
    )
    _cleanup_all_gpus(use_cuda)
    static_after_per_gpu = _per_gpu_allocated_gib(use_cuda)

    # Safe diverse-token FLA/Triton autotune warm-up (`torch.arange`, NEVER `torch.full`!) + GC survival assertion
    warm_ids = (torch.arange(warmup_seq_len, dtype=torch.long) % vocab_size).unsqueeze(0).to(input_device)
    warm_lbl = warm_ids.clone()
    warm_lbl[:, : max(1, warmup_seq_len // 2)] = -100
    model.zero_grad(set_to_none=True)
    w_out = model(input_ids=warm_ids, labels=warm_lbl)
    w_loss = w_out["loss"] if isinstance(w_out, dict) else w_out.loss
    w_loss.backward()
    print(
        f"[p1d-warmup] S={warmup_seq_len} fwd+bwd PASSED! loss={float(w_loss.detach().cpu().item()):.4f} "
        f"per_gpu_peak={_per_gpu_peak_gib(use_cuda)}",
        flush=True,
    )
    del warm_ids, warm_lbl, w_out, w_loss
    model.zero_grad(set_to_none=True)
    _cleanup_all_gpus(use_cuda)
    gc_layers_after_warmup = _assert_all_layers_gc_enabled(model, stage_label="post_warmup_512")

    # 1. Stock `transformers` baseline across `eval_shapes` (`40/40` GC kept ON!)
    handles = ctrl.bisect_handles(include_offload=False)
    for h in handles:
        h.set_enabled(False)
    for ly in model.model.layers:
        ly.gradient_checkpointing = True
    ref_by_shape = _benchmark_longctx_condition(
        model,
        use_cuda=use_cuda,
        input_device=input_device,
        vocab_size=vocab_size,
        seq_lens=eval_shapes,
        repeats=eval_repeats,
        tag="p1d-ref",
    )

    # 2. Auto-Halo patched stack across `eval_shapes` (`40/40` GC locked!)
    for h in handles:
        h.set_enabled(True)
    for ly in model.model.layers:
        ly.gradient_checkpointing = True
    pat_by_shape = _benchmark_longctx_condition(
        model,
        use_cuda=use_cuda,
        input_device=input_device,
        vocab_size=vocab_size,
        seq_lens=eval_shapes,
        repeats=eval_repeats,
        tag="p1d-pat",
    )
    gc_layers_after_sweep = _assert_all_layers_gc_enabled(model, stage_label="post_ab_sweep")

    # 3. 3-step `64k` LoRA convergence proof (falls back to largest fitted shape if `conv_seq_len` OOMed)
    fitted_pat = [s for s in eval_shapes if not pat_by_shape[s]["oom"]]
    fitted_ref = [s for s in eval_shapes if not ref_by_shape[s]["oom"]]
    target_conv_s = conv_seq_len if (conv_seq_len in fitted_pat or args.cpu_smoke) else (max(fitted_pat) if fitted_pat else 0)
    convergence_proof: dict[str, Any] = {"skipped": True}
    if target_conv_s > 0:
        convergence_proof = _run_longctx_lora_convergence_proof(
            model,
            use_cuda=use_cuda,
            input_device=input_device,
            vocab_size=vocab_size,
            seq_len=target_conv_s,
            steps=conv_steps,
        )

    compared = [s for s in eval_shapes if (not ref_by_shape[s]["oom"]) and (not pat_by_shape[s]["oom"])]
    unlocked = [s for s in eval_shapes if ref_by_shape[s]["oom"] and (not pat_by_shape[s]["oom"])]
    geomean_speedup: float | None = None
    if compared:
        geomean_speedup, _ = geomean_speedup_4mad(
            {s: ref_by_shape[s]["step_ms_samples"] for s in compared},
            {s: pat_by_shape[s]["step_ms_samples"] for s in compared},
        )

    end_utc = _utc_now()
    wall_s = round(time.perf_counter() - t_start, 3)
    spec = resolve_backend(args.backend)
    est_usd = round(spec.hourly_rate_usd * (wall_s / 3600.0), 4) if use_cuda else 0.0

    receipt: dict[str, Any] = {
        "mode": "live_cuda_qwen4_longctx_160gb_verified" if use_cuda else "cpu_smoke_qwen4_longctx_verified",
        "start_utc": start_utc,
        "end_utc": end_utc,
        "wall_time_s": wall_s,
        "estimated_worker_compute_usd": est_usd,
        "hardware_provenance": provenance,
        "tier1_static_audit": tier1_q4.to_dict(),
        "placement": {
            "hf_repo_id": args.hf_model,
            "hf_commit_sha": args.revision,
            "sharding_mode": sharding_mode,
            "offload_ple_ngram_to_cpu": offload_ple,
            "checkpoint_load_s": load_s,
            "num_lora_modules": len(lora_mods),
            "static_hbm_before_per_gpu_gib": static_before_per_gpu,
            "static_hbm_after_per_gpu_gib": static_after_per_gpu,
            "gc_layers_after_warmup": gc_layers_after_warmup,
            "gc_layers_after_sweep": gc_layers_after_sweep,
            "bridge_info": getattr(model, "_autohalo_bridge_info", {}),
            "applied_patch_summary": ctrl.applied_summary,
        },
        "longctx_ab_benchmark": {
            "eval_shapes": eval_shapes,
            "compared_non_oom_shapes": compared,
            "oom_to_fit_unlocked_shapes": unlocked,
            "geomean_speedup_4mad": round(geomean_speedup, 4) if geomean_speedup is not None else None,
            "max_seq_len_stock_hf": max(fitted_ref) if fitted_ref else 0,
            "max_seq_len_autohalo": max(fitted_pat) if fitted_pat else 0,
            "stock_hf_by_shape": {str(k): v for k, v in ref_by_shape.items()},
            "autohalo_by_shape": {str(k): v for k, v in pat_by_shape.items()},
        },
        "longctx_lora_convergence_proof": convergence_proof,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    gcs_status: dict[str, Any] = {"uploaded": False}
    if args.gcs_out:
        gcs_status = upload_receipt_to_gcs(args.output, args.gcs_out)

    print("===AUTOHALO_P1D_LONGCTX_SUMMARY_BEGIN===")
    print(
        json.dumps(
            {
                "status": "ok",
                "mode": receipt["mode"],
                "sharding_mode": sharding_mode,
                "max_seq_len_stock_hf": receipt["longctx_ab_benchmark"]["max_seq_len_stock_hf"],
                "max_seq_len_autohalo": receipt["longctx_ab_benchmark"]["max_seq_len_autohalo"],
                "oom_to_fit_unlocked_shapes": unlocked,
                "geomean_speedup_4mad": receipt["longctx_ab_benchmark"]["geomean_speedup_4mad"],
                "convergence_seq_len": convergence_proof.get("seq_len"),
                "convergence_loss_decreased": convergence_proof.get("loss_decreased"),
                "gcs_upload": gcs_status,
            },
            indent=2,
            allow_nan=False,
        )
    )
    print("===AUTOHALO_P1D_LONGCTX_SUMMARY_END===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

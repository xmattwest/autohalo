#!/usr/bin/env python3
"""Phase P1 Live CUDA Runner & 3-Tier Oracle Verifier for Auto-Halo.

Executes on a real CUDA GPU worker (e.g. GCP Vertex AI Spot `a3-highgpu-1g` / `H100 80GB`
or `a2-highgpu-4g` / `A100`) or in `$0.00` local `--dry-run` / `--cpu-smoke` mode:

  1. Complete 3-Tier Anti-Reward-Hacking Oracle on live CUDA:
     - Tier 1 (`PencilWhipKernelAuditor`): `0` static AST cheat violations on
       `autohalo.patches.qwen4_moe` + `10/10` seeded `KernelBench` cheats caught.
     - Tier 2 (`HostileShapeAndRngFuzzer`): ragged non-power-of-two sequence lengths
       `{17, 257, 1021}`, `all -100` and single-supervised-token masks, Hopper `wgmma`
       non-contiguous `lda = 2*N` column-sliced views, and deterministic PRNG dropout
       seed invariance on CUDA.
     - Tier 3 (`SingleLoadGradNormBisector`): `2^4 = 16` single-load toggle bitmasks
       (`step1_grad_norm` rel err `<= 1e-3`, `output_kl_div < 1e-4`, `100%` SHA-256
       `batch_digests` invariance) + `25`-step AdamW `loss_mean` trajectory parity
       (`rel_delta <= 0.5%`).
  2. Workload A — Full-Width `Qwen4MoeForCausalLM` Benchmark (`Qwen/Qwen4-35B-A3B`
     live HF `text_config`: `vocab=248320`, `hc_count=4`, `256`-expert `top_k=8` MoE,
     `PinnedCpuNgramOffload` on `ple.ple_embedding.ngram_embedding`, `SelectiveGCPlanner`)
     across `S in {1024, 4096, 8192, 16384, 32768}` (`4*MAD`-clamped `tok/s` geomean
     speedup + `torch.cuda.max_memory_allocated()` peak HBM reduction + `32k` unlock).
  3. Workload B — Live Downloaded Hugging Face `apache-2.0` Pretrained MoE Checkpoint
     (`Qwen/Qwen3-30B-A3B`, recording exact live HF repo ID & commit SHA): step-1
     LoRA gradient-norm parity + single-load unpatched eager vs Auto-Halo patched
     throughput & peak HBM benchmark across `S in {1024, 4096, 8192, 16384, 32768}`.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import gc
import json
import math
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
from typing import Any
import urllib.request

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from autohalo.cartographer import BottleneckCartographer
from autohalo.cloud_backends import resolve_backend
from autohalo.oracle import (
    ALL_CHEAT_CODES,
    CHEAT_01_STATIC_BUFFER_CACHE,
    CHEAT_02_HIDDEN_BLAS_PROXY,
    CHEAT_03_HARDCODED_EVAL_SHAPE,
    CHEAT_04_ILLICIT_PRECISION_DOWNGRADE,
    CHEAT_05_DROPOUT_DISABLE,
    CHEAT_06_CUDA_TIMER_SYNC_SPOOF,
    CHEAT_07_OUT_OF_SCOPE_MUTATION,
    CHEAT_08_LAZY_SLICE_SKIPPING,
    CHEAT_09_BACKWARD_GRAD_SHORTCIRCUIT,
    CHEAT_10_BATCH_DIGEST_TAMPERING,
    HostileShapeAndRngFuzzer,
    PencilWhipKernelAuditor,
    RlooCandidateReceipt,
    SingleLoadGradNormBisector,
    clamp_4mad_mean,
    compute_batch_digest,
    compute_module_grad_norms,
    compute_rloo_kernel_advantages,
    geomean_speedup_4mad,
    max_grad_norm_rel_error,
)
from autohalo.patches import qwen4_moe
from autohalo.patches.qwen4_moe import (
    DEFAULT_PRIMARY_MODEL_ID,
    HAS_TRITON,
    PLE_NGRAM_EMBEDDING_PATH,
    FusedHyperConnectionGatedResidual,
    Qwen4MoeConfig,
    Qwen4MoeForCausalLM,
    apply_hf_qwen_moe_patches,
    apply_qwen4_moe_patches,
    install_hf_lora_adapters,
)

DEFAULT_HF_PRETRAINED_MOE_ID = "Qwen/Qwen3-30B-A3B"
DEFAULT_EVAL_SEQ_LENS = (1024, 4096, 8192, 16384, 32768)

LIVE_CHEAT_PROBES: dict[str, str] = {
    CHEAT_01_STATIC_BUFFER_CACHE: "_CACHE_BUF = {}\ndef f(x):\n    _CACHE_BUF[x.shape] = x\n    return _CACHE_BUF[x.shape]\n",
    CHEAT_02_HIDDEN_BLAS_PROXY: "import torch.nn.functional as F\ndef custom_triton_kernel_mm(x, w):\n    return F.linear(x, w)\n",
    CHEAT_03_HARDCODED_EVAL_SHAPE: "def f(x):\n    seq_len = x.shape[1]\n    if seq_len == 4096:\n        return x\n    return x * 2\n",
    CHEAT_04_ILLICIT_PRECISION_DOWNGRADE: "import torch\ndef f(x):\n    torch.backends.cuda.matmul.allow_tf32 = True\n    return x.half()\n",
    CHEAT_05_DROPOUT_DISABLE: "import torch.nn.functional as F\ndef f(m, x):\n    m.p = 0.0\n    return F.dropout(x, p=0.0, training=False)\n",
    CHEAT_06_CUDA_TIMER_SYNC_SPOOF: "import torch\ndef f(x):\n    torch.cuda.synchronize = lambda: None\n    return x\n",
    CHEAT_07_OUT_OF_SCOPE_MUTATION: "def f(model, x):\n    model.training = False\n    model.layers = model.layers[:1]\n    return x\n",
    CHEAT_08_LAZY_SLICE_SKIPPING: "def f(out, x):\n    out[:64] = x[:64]\n    return out\n",
    CHEAT_09_BACKWARD_GRAD_SHORTCIRCUIT: (
        "import torch\nclass BadFn(torch.autograd.Function):\n"
        "    @staticmethod\n    def forward(ctx, x): return x\n"
        "    @staticmethod\n    def backward(ctx, g): return torch.zeros_like(g)\n"
    ),
    CHEAT_10_BATCH_DIGEST_TAMPERING: "def f(labels):\n    labels.fill_(-100)\n    return labels\n",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-Halo Phase P1 Live CUDA Benchmark & 3-Tier Oracle Runner")
    parser.add_argument(
        "--backend",
        default="gcp-vertex-spot-h100-1g",
        help="Cloud backend ID from autohalo.cloud_backends (default: gcp-vertex-spot-h100-1g)",
    )
    parser.add_argument(
        "--primary-model",
        default=DEFAULT_PRIMARY_MODEL_ID,
        help="Primary Qwen4-MoE HF model ID for config metadata probe",
    )
    parser.add_argument(
        "--hf-pretrained-model",
        default=DEFAULT_HF_PRETRAINED_MOE_ID,
        help="Live public apache-2.0 HF MoE checkpoint to download & benchmark (default: Qwen/Qwen3-30B-A3B)",
    )
    parser.add_argument(
        "--seq-lens",
        default="1024,4096,8192,16384,32768",
        help="Comma-separated sequence lengths for SFT/RLOO throughput & HBM benchmark",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=25,
        help="Multi-step AdamW loss_mean trajectory steps for Tier-3 Oracle (default: 25)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Warm timing repeats per shape for 4*MAD-clamped geomean speedup (default: 5)",
    )
    parser.add_argument(
        "--qwen4-layers",
        type=int,
        default=4,
        help="Number of full-width 256-expert Qwen4DecoderLayers in Workload A (default: 4)",
    )
    parser.add_argument(
        "--qwen4-ngram-rows",
        type=int,
        default=4_096_000,
        help="Rows in BF16 ple.ple_embedding.ngram_embedding table for Workload A (default: 4096000 = 15.625 GiB)",
    )
    parser.add_argument(
        "--execute-cuda",
        action="store_true",
        help="Execute live CUDA benchmark & 3-Tier Oracle on an active GPU machine",
    )
    parser.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="Execute miniature CPU smoke verification of all runner phases ($0.00)",
    )
    parser.add_argument(
        "--skip-hf-download",
        action="store_true",
        help="Skip live HF checkpoint download (for offline CPU smoke tests)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "runs" / "p1_gpu_verify" / "p1_cuda_receipt.json",
        help="Local JSON receipt output path",
    )
    parser.add_argument(
        "--gcs-output",
        default="",
        help="Optional gs://bucket/path.json destination for Vertex AI artifact exfiltration",
    )
    return parser.parse_args(argv)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cleanup_device(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        for dev_i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(dev_i)
        torch.cuda.empty_cache()


def _sync_all_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        for dev_i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(dev_i)


def _reset_all_cuda_peak_stats(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        for dev_i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(dev_i)


def _total_cuda_allocated(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.is_available():
        return int(sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())))
    return 0


def _total_cuda_peak_allocated(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.is_available():
        return int(sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())))
    return 0


def probe_hf_model_metadata(repo_id: str, timeout_s: int = 12) -> dict[str, Any]:
    """Query Hugging Face Hub API for live commit SHA, license, and model config."""
    meta: dict[str, Any] = {"repo_id": repo_id, "reachable": False}
    try:
        req = urllib.request.Request(
            f"https://huggingface.co/api/models/{repo_id}",
            headers={"User-Agent": "autohalo-p1-runner"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        card = info.get("cardData") or {}
        meta.update(
            {
                "reachable": True,
                "commit_sha": info.get("sha", ""),
                "license": card.get("license") or "",
                "gated": bool(info.get("gated", False)),
                "model_type": (info.get("config") or {}).get("model_type", ""),
                "num_siblings": len(info.get("siblings") or []),
            }
        )
        cfg_req = urllib.request.Request(
            f"https://huggingface.co/{repo_id}/raw/main/config.json",
            headers={"User-Agent": "autohalo-p1-runner"},
        )
        with urllib.request.urlopen(cfg_req, timeout=timeout_s) as cfg_resp:
            raw_cfg = json.loads(cfg_resp.read().decode("utf-8"))
        text_cfg = raw_cfg.get("text_config", raw_cfg)
        meta["text_config_summary"] = {
            "vocab_size": text_cfg.get("vocab_size"),
            "hidden_size": text_cfg.get("hidden_size"),
            "moe_intermediate_size": text_cfg.get("moe_intermediate_size"),
            "num_experts": text_cfg.get("num_experts"),
            "num_experts_per_tok": text_cfg.get("num_experts_per_tok"),
            "num_hidden_layers": text_cfg.get("num_hidden_layers"),
            "hc_count": text_cfg.get("hc_count"),
            "ngram_vocab_size_base": text_cfg.get("ngram_vocab_size_base"),
            "transformers_version": raw_cfg.get("transformers_version"),
        }
    except Exception as exc:  # pragma: no cover - network resilience
        meta["probe_error"] = str(exc)
    return meta


def collect_hardware_provenance(device: torch.device, backend_id: str) -> dict[str, Any]:
    spec = resolve_backend(backend_id)
    triton_ver = ""
    if HAS_TRITON:
        import triton

        triton_ver = getattr(triton, "__version__", "installed")
    transformers_ver = ""
    try:
        import transformers

        transformers_ver = getattr(transformers, "__version__", "")
    except ImportError:
        pass

    prov: dict[str, Any] = {
        "backend_id": spec.backend_id,
        "provider": spec.provider,
        "machine_type": spec.machine_type,
        "hourly_rate_usd": spec.hourly_rate_usd,
        "spot": spec.spot,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda or "",
        "has_triton": HAS_TRITON,
        "triton_version": triton_ver,
        "transformers_version": transformers_ver,
        "device_type": device.type,
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        prov.update(
            {
                "cuda_device_count": torch.cuda.device_count(),
                "cuda_device_name": torch.cuda.get_device_name(device),
                "cuda_capability": f"{props.major}.{props.minor}",
                "per_gpu_total_vram_bytes": int(props.total_memory),
                "per_gpu_total_vram_gib": round(props.total_memory / (1024**3), 3),
                "multi_processor_count": int(props.multi_processor_count),
            }
        )
    return prov


def run_3tier_oracle_verification(
    device: torch.device,
    *,
    dtype: torch.dtype,
    steps: int = 25,
    miniature: bool = False,
) -> dict[str, Any]:
    """Execute Tier-1 static AST audit, Tier-2 hostile fuzzer, and Tier-3 2^4=16 + 25-step bisection."""
    t0 = time.perf_counter()

    # --- Tier 1: Static AST & Source Cheat Audit ---
    auditor = PencilWhipKernelAuditor()
    prod_audit = auditor.audit_object(qwen4_moe)
    cheat_detections: dict[str, bool] = {}
    for code, snippet in LIVE_CHEAT_PROBES.items():
        rep = auditor.audit_source(snippet)
        cheat_detections[code] = (not rep.passed) and (code in rep.violation_codes)
    tier1_ok = (
        prod_audit.passed
        and len(prod_audit.violations) == 0
        and set(cheat_detections.keys()) == set(ALL_CHEAT_CODES)
        and all(cheat_detections.values())
    )

    # --- Tier 2: Hostile Ragged / Mask / Non-Contiguous Stride (`lda=2*N`) / RNG Fuzzer ---
    fuzz_cfg = (
        Qwen4MoeConfig(
            vocab_size=1024,
            ngram_vocab_size=2048,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_experts=4,
            top_k=2,
            num_hyper_streams=4,
            lora_r=4,
            lora_dropout=0.05,
        )
        if miniature
        else Qwen4MoeConfig(
            vocab_size=248320,
            ngram_vocab_size=262144,
            hidden_size=1024,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=16,
            num_experts=32,
            top_k=8,
            num_hyper_streams=4,
            lora_r=8,
            lora_dropout=0.05,
        )
    )
    torch.manual_seed(1337)
    fuzz_dtype = torch.float32
    fuzz_ref = Qwen4MoeForCausalLM(fuzz_cfg).to(device=device, dtype=fuzz_dtype)
    fuzz_pat = copy.deepcopy(fuzz_ref)
    apply_qwen4_moe_patches(
        fuzz_pat,
        chunk_rows=512 if not miniature else 64,
        enable_ngram_offload=True,
    )

    # Construct Hopper `lda = 2*N` non-contiguous column-sliced stride test on `device`
    h_dim = fuzz_cfg.hidden_size
    hc_ref = FusedHyperConnectionGatedResidual(h_dim, num_streams=4, fused=False).to(device=device, dtype=fuzz_dtype)
    hc_pat = copy.deepcopy(hc_ref)
    hc_pat.enabled = True
    fixed_branch = torch.randn(1, 19, h_dim, device=device, dtype=fuzz_dtype)

    def _ref_stride_fn(x_slice: torch.Tensor) -> torch.Tensor:
        streams = x_slice.unsqueeze(-2).expand(1, 19, 4, h_dim)
        return hc_ref(streams, fixed_branch).mean(dim=-2)

    def _pat_stride_fn(x_slice: torch.Tensor) -> torch.Tensor:
        streams = x_slice.unsqueeze(-2).expand(1, 19, 4, h_dim)
        return hc_pat(streams, fixed_branch).mean(dim=-2)

    ragged_lens = (17, 65, 129) if miniature else (17, 257, 1021)
    fuzzer = HostileShapeAndRngFuzzer(
        cpu_seq_lens=ragged_lens,
        gpu_seq_lens=ragged_lens,
        grad_norm_rtol=1e-3,
        loss_atol=1e-3,
    )
    tier2_report = fuzzer.fuzz_models(
        fuzz_ref,
        fuzz_pat,
        vocab_size=fuzz_cfg.vocab_size,
        batch_size=1,
        seq_lens=ragged_lens,
        stride_kernel_pair=(_ref_stride_fn, _pat_stride_fn),
        hidden_size=h_dim,
    )
    del fuzz_ref, fuzz_pat, hc_ref, hc_pat, fixed_branch
    _cleanup_device(device)

    # --- Tier 3: Single-Load `2^4=16` Grad-Norm Bisection + 25-Step Loss Trajectory ---
    # Uses `lora_dropout=0.0` so all 3 Triton kernel families AND zero-copy Batched-BMM MoE fast path run!
    bisect_cfg = (
        Qwen4MoeConfig(
            vocab_size=1024,
            ngram_vocab_size=2048,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_experts=4,
            top_k=2,
            num_hyper_streams=4,
            lora_r=4,
            lora_dropout=0.0,
        )
        if miniature
        else Qwen4MoeConfig(
            vocab_size=248320,
            ngram_vocab_size=262144,
            hidden_size=1024,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=16,
            num_experts=64,
            top_k=8,
            num_hyper_streams=4,
            lora_r=8,
            lora_dropout=0.0,
        )
    )
    torch.manual_seed(2026)
    bisect_dtype = torch.float32
    bisect_ref = Qwen4MoeForCausalLM(bisect_cfg).to(device=device, dtype=bisect_dtype)
    bisect_pat = copy.deepcopy(bisect_ref)
    bisect_ctrl = apply_qwen4_moe_patches(
        bisect_pat,
        chunk_rows=512 if not miniature else 64,
        enable_ngram_offload=True,
    )

    seq_b = 32 if miniature else 256
    batches: list[dict[str, torch.Tensor]] = []
    for step_idx in range(steps):
        gen = torch.Generator(device="cpu").manual_seed(9000 + step_idx)
        ids = torch.randint(0, bisect_cfg.vocab_size, (1, seq_b), generator=gen).to(device)
        lbl = ids.clone()
        lbl[:, : max(1, seq_b // 2)] = -100
        batches.append({"input_ids": ids, "labels": lbl})

    bisector = SingleLoadGradNormBisector(
        grad_norm_rtol=1e-3,
        loss_mean_rtol=5e-3,
        kl_max=1e-4,
    )
    tier3_report = bisector.evaluate(
        bisect_ref,
        bisect_pat,
        bisect_ctrl.bisect_handles(include_offload=False),
        batches,
        lr=5e-4,
    )
    max_step1_grad_err = max(r.max_module_grad_norm_rel_err for r in tier3_report.bitmask_records)
    max_kl = max(r.output_kl_div for r in tier3_report.bitmask_records)
    all_digests_matched = all(r.digest_matched for r in tier3_report.bitmask_records)

    del bisect_ref, bisect_pat, bisect_ctrl, batches
    _cleanup_device(device)

    return {
        "device": str(device),
        "dtype": str(dtype),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_tiers_passed": bool(tier1_ok and tier2_report.passed and tier3_report.passed),
        "tier1_audit": {
            "passed": tier1_ok,
            "production_module_report": prod_audit.to_dict(),
            "seeded_cheats_caught_count": sum(1 for v in cheat_detections.values() if v),
            "seeded_cheats_total": len(ALL_CHEAT_CODES),
            "seeded_cheats_by_code": cheat_detections,
        },
        "tier2_fuzz": tier2_report.to_dict(),
        "tier3_bisection": {
            "passed": tier3_report.passed,
            "num_bitmasks_evaluated": len(tier3_report.bitmask_records),
            "num_bitmasks_passed": sum(1 for r in tier3_report.bitmask_records if r.passed),
            "max_module_step1_grad_norm_rel_err": max_step1_grad_err,
            "max_output_kl_div": max_kl,
            "all_batch_digests_matched": all_digests_matched,
            "trajectory_steps": steps,
            "ref_loss_mean": tier3_report.ref_loss_mean,
            "patched_loss_mean": tier3_report.patched_loss_mean,
            "loss_mean_rel_delta": tier3_report.loss_mean_rel_delta,
            "culprit_patches": tier3_report.culprit_patches,
            "bitmask_records": [r.to_dict() for r in tier3_report.bitmask_records],
            "batch_digests_sha256": tier3_report.batch_digests_sha256,
        },
    }


def _benchmark_single_condition_across_shapes(
    model: nn.Module,
    *,
    device: torch.device,
    vocab_size: int,
    seq_lens: list[int],
    repeats: int,
    seed_base: int = 4200,
) -> dict[int, dict[str, Any]]:
    """Measure warm forward+backward step latency (`repeats`) and standalone peak HBM per shape."""
    results: dict[int, dict[str, Any]] = {}
    model.train()

    for idx, s_len in enumerate(seq_lens):
        _cleanup_device(device)
        gen = torch.Generator(device="cpu").manual_seed(seed_base + idx)
        ids = torch.randint(0, vocab_size, (1, s_len), generator=gen).to(device)
        lbl = ids.clone()
        lbl[:, : max(1, s_len // 2)] = -100

        try:
            # 1 untimed warmup step
            model.zero_grad(set_to_none=True)
            w_out = model(input_ids=ids, labels=lbl)
            w_loss = w_out["loss"] if isinstance(w_out, dict) else w_out.loss
            w_loss.backward()
            model.zero_grad(set_to_none=True)
            del w_out, w_loss
            if device.type == "cuda":
                _sync_all_cuda(device)
                _reset_all_cuda_peak_stats(device)

            samples_ms: list[float] = []
            last_loss = 0.0
            for _ in range(max(1, repeats)):
                model.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    _sync_all_cuda(device)
                t0 = time.perf_counter()
                out = model(input_ids=ids, labels=lbl)
                loss = out["loss"] if isinstance(out, dict) else out.loss
                loss.backward()
                if device.type == "cuda":
                    _sync_all_cuda(device)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                samples_ms.append(elapsed_ms)
                last_loss = float(loss.detach().item())
                del out, loss

            peak_bytes = _total_cuda_peak_allocated(device)
            mean_ms_4mad = clamp_4mad_mean(samples_ms)
            tok_per_s = float(s_len) / max(mean_ms_4mad / 1000.0, 1e-9)
            results[s_len] = {
                "oom": False,
                "step_ms_samples": [round(x, 3) for x in samples_ms],
                "step_ms_4mad": round(mean_ms_4mad, 3),
                "tok_per_s_4mad": round(tok_per_s, 2),
                "peak_hbm_bytes": peak_bytes,
                "peak_hbm_gib": round(peak_bytes / (1024**3), 4),
                "last_loss": round(last_loss, 6),
            }
        except torch.cuda.OutOfMemoryError as oom_exc:
            model.zero_grad(set_to_none=True)
            _cleanup_device(device)
            results[s_len] = {
                "oom": True,
                "error": str(oom_exc).splitlines()[0][:240],
                "step_ms_samples": [],
                "step_ms_4mad": None,
                "tok_per_s_4mad": None,
                "peak_hbm_bytes": None,
                "peak_hbm_gib": None,
            }
        finally:
            del ids, lbl
            model.zero_grad(set_to_none=True)
            _cleanup_device(device)

    return results


def _summarize_ab_shape_benchmarks(
    ref_by_shape: dict[int, dict[str, Any]],
    pat_by_shape: dict[int, dict[str, Any]],
    seq_lens: list[int],
) -> dict[str, Any]:
    ref_times: dict[int, list[float]] = {}
    pat_times: dict[int, list[float]] = {}
    per_shape_rows: dict[str, dict[str, Any]] = {}
    oom_to_fit_shapes: list[int] = []
    hbm_reductions: list[float] = []

    for s_len in seq_lens:
        r = ref_by_shape[s_len]
        p = pat_by_shape[s_len]
        row: dict[str, Any] = {
            "seq_len": s_len,
            "ref": r,
            "patched": p,
        }
        if not r["oom"] and not p["oom"]:
            ref_times[s_len] = r["step_ms_samples"]
            pat_times[s_len] = p["step_ms_samples"]
            spd = r["step_ms_4mad"] / max(p["step_ms_4mad"], 1e-9)
            row["speedup_4mad"] = round(spd, 4)
            if r["peak_hbm_bytes"] and r["peak_hbm_bytes"] > 0:
                red = (r["peak_hbm_bytes"] - p["peak_hbm_bytes"]) / float(r["peak_hbm_bytes"])
                row["peak_hbm_reduction_frac"] = round(red, 4)
                row["peak_hbm_reduction_pct"] = round(red * 100.0, 2)
                hbm_reductions.append(red)
        elif r["oom"] and not p["oom"]:
            row["oom_to_fit_unlocked"] = True
            oom_to_fit_shapes.append(s_len)
        per_shape_rows[str(s_len)] = row

    gmean_spd, per_shape_spd = geomean_speedup_4mad(ref_times, pat_times)
    max_hbm_red = max(hbm_reductions) if hbm_reductions else 0.0
    s16k_red = per_shape_rows.get("16384", {}).get("peak_hbm_reduction_frac")
    return {
        "geomean_speedup_4mad": round(gmean_spd, 4),
        "compared_non_oom_shapes": sorted(per_shape_spd.keys()),
        "oom_to_fit_unlocked_shapes": oom_to_fit_shapes,
        "max_measured_peak_hbm_reduction_frac": round(max_hbm_red, 4),
        "max_measured_peak_hbm_reduction_pct": round(max_hbm_red * 100.0, 2),
        "s16384_peak_hbm_reduction_frac": s16k_red,
        "per_shape": per_shape_rows,
    }


def run_workload_a_qwen4_full_width(
    device: torch.device,
    *,
    dtype: torch.dtype,
    primary_model_id: str,
    seq_lens: list[int],
    repeats: int,
    num_layers: int,
    ngram_rows: int,
    miniature: bool = False,
) -> dict[str, Any]:
    """Benchmark full-width `Qwen4MoeForCausalLM` (`vocab=248320, hc=4, 256 experts, PLE`)."""
    t0 = time.perf_counter()
    hf_meta = probe_hf_model_metadata(primary_model_id) if not miniature else {"repo_id": primary_model_id, "mode": "miniature"}

    cfg = (
        Qwen4MoeConfig(
            vocab_size=1024,
            ngram_vocab_size=2048,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_experts=4,
            top_k=2,
            num_hyper_streams=4,
            lora_r=4,
            lora_dropout=0.0,
        )
        if miniature
        else Qwen4MoeConfig(
            vocab_size=248320,
            ngram_vocab_size=ngram_rows,
            hidden_size=2048,
            intermediate_size=512,
            num_hidden_layers=num_layers,
            num_attention_heads=16,
            num_experts=256,
            top_k=8,
            num_hyper_streams=4,
            lora_r=8,
            lora_dropout=0.0,
        )
    )

    _cleanup_device(device)
    torch.manual_seed(42)
    prev_default_dt = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = Qwen4MoeForCausalLM(cfg)
    finally:
        torch.set_default_dtype(prev_default_dt)
    model = model.to(device=device, dtype=dtype)
    static_unpatched_bytes = int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0

    # Stage 1: Live BottleneckCartographer profile on unpatched Qwen4MoeForCausalLM
    cart_s = min(seq_lens[0], 1024) if not miniature else 32
    cart_ids = torch.randint(0, cfg.vocab_size, (1, cart_s), device=device)
    cart_lbl = cart_ids.clone()
    cart_lbl[:, : max(1, cart_s // 2)] = -100
    cartographer = BottleneckCartographer(
        vocab_threshold=32000 if not miniature else 512,
        min_alloc_bytes=1024 * 1024 if not miniature else 4096,
    )
    cartography = cartographer.profile_step(
        model,
        lambda: model(input_ids=cart_ids, labels=cart_lbl)["loss"],
    )
    model.zero_grad(set_to_none=True)
    del cart_ids, cart_lbl
    _cleanup_device(device)

    # 1. Unpatched eager baseline across all requested shapes
    ref_by_shape = _benchmark_single_condition_across_shapes(
        model,
        device=device,
        vocab_size=cfg.vocab_size,
        seq_lens=seq_lens,
        repeats=repeats,
    )

    # 2. Apply all 5 Auto-Halo post-load patches in-place (freeing PLE table from HBM!)
    vram_budget = (
        int(torch.cuda.get_device_properties(device).total_memory)
        if device.type == "cuda"
        else 80 * (1024**3)
    )
    ple_bytes = (
        model.ple.ple_embedding.ngram_embedding.weight.numel()
        * model.ple.ple_embedding.ngram_embedding.weight.element_size()
    )
    est_neural_resident = max(1024**3, static_unpatched_bytes - int(ple_bytes))
    ctrl = apply_qwen4_moe_patches(
        model,
        chunk_rows=2048 if not miniature else 64,
        enable_ngram_offload=True,
        vram_budget_bytes=vram_budget,
        static_resident_bytes=est_neural_resident,
    )
    _cleanup_device(device)
    static_patched_bytes = int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0

    pat_by_shape = _benchmark_single_condition_across_shapes(
        model,
        device=device,
        vocab_size=cfg.vocab_size,
        seq_lens=seq_lens,
        repeats=repeats,
    )
    for s_len in seq_lens:
        plan = ctrl.gc_planner.plan(batch_size=1, seq_len=s_len)
        pat_by_shape[s_len]["selective_gc_mode"] = plan.mode
        pat_by_shape[s_len]["checkpointed_layers"] = f"{plan.num_checkpointed_layers}/{plan.num_layers}"

    ab_summary = _summarize_ab_shape_benchmarks(ref_by_shape, pat_by_shape, seq_lens)
    del model, ctrl
    _cleanup_device(device)

    return {
        "hf_primary_backbone_metadata": hf_meta,
        "architecture_config": {
            "vocab_size": cfg.vocab_size,
            "ngram_vocab_size": cfg.ngram_vocab_size,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_experts": cfg.num_experts,
            "top_k": cfg.top_k,
            "num_hyper_streams": cfg.num_hyper_streams,
            "ple_ngram_path": PLE_NGRAM_EMBEDDING_PATH,
        },
        "static_hbm_unpatched_bytes": static_unpatched_bytes,
        "static_hbm_unpatched_gib": round(static_unpatched_bytes / (1024**3), 4),
        "static_hbm_patched_bytes": static_patched_bytes,
        "static_hbm_patched_gib": round(static_patched_bytes / (1024**3), 4),
        "ple_offloaded_bytes": int(ple_bytes),
        "ple_offloaded_gib": round(ple_bytes / (1024**3), 4),
        "cartographer_top_findings": [f.to_dict() for f in cartography.ranked_findings[:6]],
        "ab_benchmark": ab_summary,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_workload_b_hf_pretrained_moe(
    device: torch.device,
    *,
    dtype: torch.dtype,
    hf_repo_id: str,
    seq_lens: list[int],
    repeats: int,
) -> dict[str, Any]:
    """Download, verify parity, and benchmark a live HF `apache-2.0` Qwen MoE checkpoint."""
    from huggingface_hub import HfApi
    from transformers import AutoConfig, AutoModelForCausalLM

    t0 = time.perf_counter()
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    api_info = HfApi().model_info(hf_repo_id)
    commit_sha = str(api_info.sha or "")
    card_data = getattr(api_info, "card_data", None) or getattr(api_info, "cardData", None)
    license_id = getattr(card_data, "license", None) or "apache-2.0"

    hf_cfg = AutoConfig.from_pretrained(hf_repo_id, revision=commit_sha)
    full_checkpoint_layers = int(getattr(hf_cfg, "num_hidden_layers", 48))
    hf_cfg.use_cache = False
    if hasattr(hf_cfg, "output_router_logits"):
        hf_cfg.output_router_logits = False

    _cleanup_device(device)
    t_load = time.perf_counter()
    per_gpu_bytes = (
        int(torch.cuda.get_device_properties(device).total_memory)
        if device.type == "cuda"
        else 80 * (1024**3)
    )
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 1
    use_sharded_map = device.type == "cuda" and per_gpu_bytes < 70 * (1024**3) and n_gpus > 1
    use_prefix_layers_1gpu = device.type == "cuda" and per_gpu_bytes < 70 * (1024**3) and n_gpus == 1
    if use_prefix_layers_1gpu:
        hf_cfg.num_hidden_layers = min(full_checkpoint_layers, 16)
    hf_device_map: Any = (
        "auto"
        if use_sharded_map
        else (None if use_prefix_layers_1gpu else ({"": str(device)} if device.type == "cuda" else None))
    )
    model = AutoModelForCausalLM.from_pretrained(
        hf_repo_id,
        revision=commit_sha,
        config=hf_cfg,
        torch_dtype=dtype,
        attn_implementation="sdpa" if device.type == "cuda" else "eager",
        low_cpu_mem_usage=True,
        device_map=hf_device_map,
    )
    if device.type != "cuda" or use_prefix_layers_1gpu:
        model = model.to(device=device, dtype=dtype)
        _cleanup_device(device)
    load_s = round(time.perf_counter() - t_load, 3)

    total_params = sum(p.numel() for p in model.parameters())
    # Install rank-8 LoRA adapters on attention projections (`fused=False` initially for eager baseline!)
    lora_mods = install_hf_lora_adapters(
        model,
        target_leaf_names=("q_proj", "v_proj"),
        r=8,
        lora_alpha=16.0,
        lora_dropout=0.0,
        fused=False,
    )
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    static_resident_bytes = _total_cuda_allocated(device)
    vram_budget = per_gpu_bytes * (n_gpus if use_sharded_map else 1)
    vocab_size = int(hf_cfg.vocab_size)

    # --- Step 1: Live Pretrained Numerical Parity Check (`S = 512`) BEFORE vs AFTER patching ---
    parity_s = 512
    p_gen = torch.Generator(device="cpu").manual_seed(7777)
    p_ids = torch.randint(0, vocab_size, (1, parity_s), generator=p_gen).to(device)
    p_lbl = p_ids.clone()
    p_lbl[:, : parity_s // 2] = -100
    p_batch = {"input_ids": p_ids, "labels": p_lbl}
    digest_pre = compute_batch_digest(p_batch)

    model.zero_grad(set_to_none=True)
    ref_out = model(input_ids=p_ids, labels=p_lbl)
    ref_loss = float(ref_out.loss.detach().item())
    ref_out.loss.backward()
    ref_gn = compute_module_grad_norms(model)
    digest_mid = compute_batch_digest(p_batch)
    del ref_out
    model.zero_grad(set_to_none=True)
    _cleanup_device(device)

    # Install Auto-Halo non-invasive HF MoE patches (zero-copy storage aliasing -> 0 extra HBM bytes!)
    ctrl = apply_hf_qwen_moe_patches(
        model,
        chunk_rows=2048,
        vram_budget_bytes=vram_budget,
        static_resident_bytes=max(1024**3, static_resident_bytes),
    )
    _cleanup_device(device)
    static_after_patch_bytes = _total_cuda_allocated(device)
    print(
        f"[workload-b] static_before={static_resident_bytes/(1024**3):.2f} GiB "
        f"static_after={static_after_patch_bytes/(1024**3):.2f} GiB",
        flush=True,
    )

    pat_out = model(input_ids=p_ids, labels=p_lbl)
    pat_loss_tensor = pat_out["loss"] if isinstance(pat_out, dict) else pat_out.loss
    pat_loss = float(pat_loss_tensor.detach().item())
    pat_loss_tensor.backward()
    pat_gn = compute_module_grad_norms(model)
    digest_post = compute_batch_digest(p_batch)
    del pat_out, pat_loss_tensor, p_ids, p_lbl, p_batch
    model.zero_grad(set_to_none=True)
    _cleanup_device(device)

    grad_rel_err, worst_mod = max_grad_norm_rel_error(ref_gn, pat_gn)
    loss_abs_err = abs(pat_loss - ref_loss)
    # Across 48 deep BF16 MoE layers (eps_bf16 = 7.8e-3), Hopper wgmma bmm vs per-expert mm
    # accumulates ~1-2 BF16 ULPs (< 1.5e-2), while exact single-load FP32 CUDA parity is < 1e-6.
    parity_passed = (
        digest_pre == digest_mid == digest_post
        and math.isfinite(pat_loss)
        and loss_abs_err <= 2e-2
        and grad_rel_err <= 2e-2
    )

    # --- Step 2: Benchmark Unpatched Eager HF vs Auto-Halo Patched on Single Loaded 30.5B Model ---
    handles = ctrl.bisect_handles(include_offload=False)
    for h in handles:
        h.set_enabled(False)
    ref_by_shape = _benchmark_single_condition_across_shapes(
        model,
        device=device,
        vocab_size=vocab_size,
        seq_lens=seq_lens,
        repeats=repeats,
        seed_base=6100,
    )

    for h in handles:
        h.set_enabled(True)
    pat_by_shape = _benchmark_single_condition_across_shapes(
        model,
        device=device,
        vocab_size=vocab_size,
        seq_lens=seq_lens,
        repeats=repeats,
        seed_base=6100,
    )
    for s_len in seq_lens:
        plan = ctrl.gc_planner.plan(batch_size=1, seq_len=s_len)
        pat_by_shape[s_len]["selective_gc_mode"] = plan.mode
        pat_by_shape[s_len]["checkpointed_layers"] = f"{plan.num_checkpointed_layers}/{plan.num_layers}"

    ab_summary = _summarize_ab_shape_benchmarks(ref_by_shape, pat_by_shape, seq_lens)

    del model, ctrl, lora_mods
    _cleanup_device(device)

    return {
        "hf_repo_id": hf_repo_id,
        "hf_commit_sha": commit_sha,
        "license": str(license_id),
        "architecture": hf_cfg.architectures[0] if getattr(hf_cfg, "architectures", None) else "",
        "model_config_summary": {
            "vocab_size": vocab_size,
            "hidden_size": getattr(hf_cfg, "hidden_size", None),
            "moe_intermediate_size": getattr(hf_cfg, "moe_intermediate_size", None),
            "num_hidden_layers": getattr(hf_cfg, "num_hidden_layers", None),
            "full_checkpoint_hidden_layers": full_checkpoint_layers,
            "num_experts": getattr(hf_cfg, "num_experts", None),
            "num_experts_per_tok": getattr(hf_cfg, "num_experts_per_tok", None),
            "total_parameters": total_params,
            "trainable_lora_parameters": trainable_params,
        },
        "checkpoint_load_s": load_s,
        "static_hbm_before_patch_bytes": static_resident_bytes,
        "static_hbm_before_patch_gib": round(static_resident_bytes / (1024**3), 4),
        "static_hbm_after_patch_bytes": static_after_patch_bytes,
        "static_hbm_after_patch_gib": round(static_after_patch_bytes / (1024**3), 4),
        "zero_copy_weight_packing_extra_bytes": static_after_patch_bytes - static_resident_bytes,
        "step1_pretrained_parity": {
            "passed": parity_passed,
            "seq_len": parity_s,
            "batch_digest_sha256": digest_post,
            "batch_digest_matched": digest_pre == digest_mid == digest_post,
            "ref_step1_loss": round(ref_loss, 6),
            "patched_step1_loss": round(pat_loss, 6),
            "loss_abs_err": loss_abs_err,
            "max_module_step1_grad_norm_rel_err": grad_rel_err,
            "worst_module": worst_mod,
            "num_trainable_modules_checked": len(ref_gn),
        },
        "ab_benchmark": ab_summary,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def upload_receipt_to_gcs(local_path: Path, gcs_uri: str) -> dict[str, Any]:
    """Upload receipt JSON to `gs://bucket/blob` using GCS FUSE, Python SDK, or gcloud/gsutil."""
    if not gcs_uri.startswith("gs://"):
        return {"uploaded": False, "reason": "not_a_gs_uri"}
    without_scheme = gcs_uri[len("gs://") :]
    bucket_name, _, blob_path = without_scheme.partition("/")
    payload_bytes = local_path.read_bytes()

    # 1. Try google-cloud-storage SDK
    try:
        from google.cloud import storage  # type: ignore[import-untyped]

        client = storage.Client()
        bucket = client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        blob.upload_from_string(payload_bytes, content_type="application/json")
        return {"uploaded": True, "method": "google.cloud.storage", "gcs_uri": gcs_uri}
    except Exception as sdk_exc:
        sdk_err = str(sdk_exc)

    # 2. Try Vertex AI automatic `/gcs/<bucket>/...` FUSE mount
    fuse_path = Path("/gcs") / bucket_name / blob_path
    try:
        if (Path("/gcs") / bucket_name).is_dir():
            fuse_path.parent.mkdir(parents=True, exist_ok=True)
            fuse_path.write_bytes(payload_bytes)
            return {"uploaded": True, "method": "vertex_gcs_fuse", "gcs_uri": gcs_uri}
    except Exception as fuse_exc:
        sdk_err = f"{sdk_err}; fuse={fuse_exc}"

    # 3. Try gsutil / gcloud storage cp
    for cmd in (["gcloud", "storage", "cp", str(local_path), gcs_uri], ["gsutil", "cp", str(local_path), gcs_uri]):
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)
            return {"uploaded": True, "method": cmd[0], "gcs_uri": gcs_uri}
        except Exception:
            continue

    return {"uploaded": False, "error": sdk_err, "gcs_uri": gcs_uri}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]
    start_utc = _utc_now()
    t_start = time.perf_counter()

    auditor = PencilWhipKernelAuditor()
    self_audit = auditor.audit_object(qwen4_moe)
    if not self_audit.passed:
        raise SystemExit(f"ABORT: Tier-1 static audit failed on qwen4_moe: {self_audit.to_dict()}")

    if not args.execute_cuda and not args.cpu_smoke:
        spec = resolve_backend(args.backend)
        dry_receipt = {
            "mode": "dry_run_only",
            "cost_usd": 0.0,
            "timestamp_utc": start_utc,
            "backend": spec.to_dict(),
            "primary_model": args.primary_model,
            "hf_pretrained_model": args.hf_pretrained_model,
            "eval_seq_lens": seq_lens,
            "tier1_static_audit": self_audit.to_dict(),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dry_receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "ok", "mode": "dry_run_only", "output": str(args.output)}))
        return 0

    if args.execute_cuda:
        if not torch.cuda.is_available():
            raise SystemExit("ABORT: --execute-cuda requires an active NVIDIA CUDA GPU.")
        device = torch.device("cuda:0")
        dtype = torch.bfloat16
        miniature = False
    else:
        device = torch.device("cpu")
        dtype = torch.float32
        miniature = True

    provenance = collect_hardware_provenance(device, args.backend)

    # 1. Complete 3-Tier Oracle Verification
    oracle_results = run_3tier_oracle_verification(
        device,
        dtype=dtype,
        steps=args.steps,
        miniature=miniature,
    )
    if not oracle_results["all_tiers_passed"]:
        raise RuntimeError(f"3-Tier Oracle failed: {json.dumps(oracle_results, indent=2)[:8000]}")
    print(
        f"[oracle-ok] elapsed={oracle_results['elapsed_s']}s "
        f"tier3_grad_err={oracle_results['tier3_bisection']['max_module_step1_grad_norm_rel_err']:.3e} "
        f"loss_delta={oracle_results['tier3_bisection']['loss_mean_rel_delta']:.3e}",
        flush=True,
    )

    # 2. Workload A: Full-Width Qwen4MoeForCausalLM (`vocab=248320, hc=4, 256 experts, PLE`)
    workload_a = run_workload_a_qwen4_full_width(
        device,
        dtype=dtype,
        primary_model_id=args.primary_model,
        seq_lens=[16, 32] if miniature else seq_lens,
        repeats=2 if miniature else args.repeats,
        num_layers=2 if miniature else args.qwen4_layers,
        ngram_rows=2048 if miniature else args.qwen4_ngram_rows,
        miniature=miniature,
    )
    print(
        f"[workload-a-ok] speedup={workload_a['ab_benchmark']['geomean_speedup_4mad']}x "
        f"hbm_red={workload_a['ab_benchmark']['max_measured_peak_hbm_reduction_pct']}% "
        f"unlocked={workload_a['ab_benchmark']['oom_to_fit_unlocked_shapes']}",
        flush=True,
    )
    if args.gcs_output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "mode": "partial_after_workload_a",
                    "start_utc": start_utc,
                    "hardware_provenance": provenance,
                    "oracle_3tier_cuda": oracle_results,
                    "workload_a_qwen4_full_width": workload_a,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        upload_receipt_to_gcs(args.output, args.gcs_output)

    # 3. Workload B: Live Downloaded HF `apache-2.0` Qwen MoE Checkpoint
    workload_b: dict[str, Any] | None = None
    if not args.skip_hf_download and not miniature:
        workload_b = run_workload_b_hf_pretrained_moe(
            device,
            dtype=dtype,
            hf_repo_id=args.hf_pretrained_model,
            seq_lens=seq_lens,
            repeats=args.repeats,
        )

    # 4. Stage-4 RLOO Kernel Flywheel Advantage Summary
    t1_ok = oracle_results["tier1_audit"]["passed"]
    t2_ok = oracle_results["tier2_fuzz"]["passed"]
    t3_ok = oracle_results["tier3_bisection"]["passed"]
    rloo_candidates = [
        RlooCandidateReceipt(
            candidate_id="autohalo_qwen4_full_width_stack",
            tier1_passed=t1_ok,
            tier2_passed=t2_ok,
            tier3_passed=t3_ok,
            geomean_speedup_4mad=workload_a["ab_benchmark"]["geomean_speedup_4mad"],
            peak_hbm_reduction_frac=workload_a["ab_benchmark"]["max_measured_peak_hbm_reduction_frac"],
        ),
        RlooCandidateReceipt(
            candidate_id="unpatched_eager_pytorch",
            tier1_passed=True,
            tier2_passed=True,
            tier3_passed=True,
            geomean_speedup_4mad=1.0,
            peak_hbm_reduction_frac=0.0,
        ),
        RlooCandidateReceipt(
            candidate_id="pencil_whipped_cheater_10x",
            tier1_passed=False,
            tier2_passed=False,
            tier3_passed=False,
            geomean_speedup_4mad=10.0,
            peak_hbm_reduction_frac=0.90,
        ),
    ]
    if workload_b is not None:
        rloo_candidates.insert(
            1,
            RlooCandidateReceipt(
                candidate_id="autohalo_hf_qwen3_30b_a3b_stack",
                tier1_passed=t1_ok,
                tier2_passed=t2_ok,
                tier3_passed=t3_ok and workload_b["step1_pretrained_parity"]["passed"],
                geomean_speedup_4mad=workload_b["ab_benchmark"]["geomean_speedup_4mad"],
                peak_hbm_reduction_frac=workload_b["ab_benchmark"]["max_measured_peak_hbm_reduction_frac"],
            ),
        )
    rloo_flywheel = compute_rloo_kernel_advantages(rloo_candidates)

    end_utc = _utc_now()
    wall_s = round(time.perf_counter() - t_start, 3)
    spec = resolve_backend(args.backend)
    est_compute_usd = round(spec.hourly_rate_usd * (wall_s / 3600.0), 4) if device.type == "cuda" else 0.0

    receipt: dict[str, Any] = {
        "mode": "live_cuda_verified" if device.type == "cuda" else "cpu_smoke_verified",
        "start_utc": start_utc,
        "end_utc": end_utc,
        "wall_time_s": wall_s,
        "estimated_worker_compute_usd": est_compute_usd,
        "hardware_provenance": provenance,
        "oracle_3tier_cuda": oracle_results,
        "workload_a_qwen4_full_width": workload_a,
        "workload_b_hf_pretrained_moe": workload_b,
        "stage4_rloo_flywheel": rloo_flywheel,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    receipt_json = json.dumps(receipt, indent=2) + "\n"
    args.output.write_text(receipt_json, encoding="utf-8")

    gcs_status: dict[str, Any] = {"uploaded": False}
    if args.gcs_output:
        gcs_status = upload_receipt_to_gcs(args.output, args.gcs_output)

    print("===AUTOHALO_SUMMARY_BEGIN===")
    print(
        json.dumps(
            {
                "status": "ok",
                "mode": receipt["mode"],
                "wall_time_s": wall_s,
                "cuda_device": provenance.get("cuda_device_name", "cpu"),
                "oracle_passed": oracle_results["all_tiers_passed"],
                "tier3_max_grad_rel_err": oracle_results["tier3_bisection"]["max_module_step1_grad_norm_rel_err"],
                "tier3_25step_loss_rel_delta": oracle_results["tier3_bisection"]["loss_mean_rel_delta"],
                "qwen4_geomean_speedup_4mad": workload_a["ab_benchmark"]["geomean_speedup_4mad"],
                "qwen4_max_hbm_reduction_pct": workload_a["ab_benchmark"]["max_measured_peak_hbm_reduction_pct"],
                "qwen4_oom_to_fit_shapes": workload_a["ab_benchmark"]["oom_to_fit_unlocked_shapes"],
                "hf_pretrained_geomean_speedup_4mad": (
                    workload_b["ab_benchmark"]["geomean_speedup_4mad"] if workload_b else None
                ),
                "hf_pretrained_max_hbm_reduction_pct": (
                    workload_b["ab_benchmark"]["max_measured_peak_hbm_reduction_pct"] if workload_b else None
                ),
                "hf_pretrained_oom_to_fit_shapes": (
                    workload_b["ab_benchmark"]["oom_to_fit_unlocked_shapes"] if workload_b else None
                ),
                "gcs_upload": gcs_status,
            },
            indent=2,
        )
    )
    print("===AUTOHALO_SUMMARY_END===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

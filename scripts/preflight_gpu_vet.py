#!/usr/bin/env python3
"""CLI entrypoint for Auto-Halo's permanent `$0.00` Pre-Launch GPU Vetter.

Enforces 3 mandatory pre-submit gates before any paid cloud GPU job launches:
  1. Post-Warmup Gradient-Checkpointing Survival Check (`[1, 128]` warm-up + `[1, 1024]` step)
  2. Analytical Peak HBM Budget (`<= 92%` of target GPU VRAM)
  3. Strict JSON & Checkpoint Serialization + optional worker script AST trap scan

Exits `0` if and only if all 3 gates pass; exits `1` otherwise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from autohalo.cloud_backends import resolve_backend
from autohalo.patches.qwen4_moe import DEFAULT_PRIMARY_MODEL_ID
from autohalo.preflight_vet import run_preflight_gpu_vet


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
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
    parser.add_argument(
        "--max-seq-len",
        "--seq-len",
        dest="max_seq_len",
        type=int,
        default=4096,
        help="Maximum sequence length per training/RLOO micro-batch.",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=1,
        help="Training micro-batch size per GPU.",
    )
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=1024,
        help="SupervisedChunkedCrossEntropy / Softcap CE chunk row size.",
    )
    parser.add_argument(
        "--no-chunked-ce",
        action="store_true",
        help="Model unchunked full [B, S, V] FP32 logit CE (for testing OOM detection).",
    )
    parser.add_argument(
        "--num-uncheckpointed-layers",
        type=int,
        default=0,
        help="Number of layers left uncheckpointed (default: 0 = full GC).",
    )
    parser.add_argument(
        "--max-utilization",
        type=float,
        default=0.92,
        help="Maximum allowed analytical peak HBM utilization fraction (default: 0.92).",
    )
    parser.add_argument(
        "--script",
        type=Path,
        default=None,
        help="Optional worker script path to statically audit for GPU pod-killer traps.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.vram_gib > 0.0:
        vram_gib = float(args.vram_gib)
    elif args.vram_gb > 0.0:
        vram_gib = round(float(args.vram_gb) * 0.9897, 3)
    elif args.backend:
        spec = resolve_backend(args.backend)
        per_gpu_gb = float(spec.total_vram_gb) / float(max(int(spec.gpu_count), 1))
        # Convert advertised GB to usable GiB (~98.97% on NVIDIA datacenter GPUs, e.g. 80 GB -> 79.18 GiB)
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


if __name__ == "__main__":
    raise SystemExit(main())

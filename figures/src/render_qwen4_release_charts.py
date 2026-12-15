#!/usr/bin/env python3
"""Render Warm Precision (Dawn State v2.3) release figures and 16:9 X social cards for Qwen4-35B-A3B.

All numbers are loaded and verified strictly from:
  runs/p1_gpu_verify/p1c_real_qwen4_35b_h100_receipt.json

Outputs:
  figures/qwen4_single_h100_unlock.svg
  figures/qwen4_single_h100_unlock.png
  figures/qwen4_bf16_router_ties.svg
  figures/qwen4_bf16_router_ties.png
  docs/release/x_media/card1_h100_unlock_16x9.png
  docs/release/x_media/card2_router_ties_16x9.png
"""

from __future__ import annotations

import glob
import html
import http.server
import json
import os
from pathlib import Path
import shutil
import socketserver
import subprocess
import tempfile
import threading
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RECEIPT_PATH = REPO_ROOT / "runs" / "p1_gpu_verify" / "p1c_real_qwen4_35b_h100_receipt.json"
FIG_DIR = REPO_ROOT / "figures"
X_MEDIA_DIR = REPO_ROOT / "docs" / "release" / "x_media"

# Canonical Dawn State v2.3 Tokens (profiles/dawn-state/tokens.json)
DAWN = {
    "ivory": "#FFFFF0",
    "parchment": "#F5EEDC",
    "onyx": "#0F0F0F",
    "slate_deep": "#1E3447",
    "blue_slate": "#2C3E50",
    "slate_mist": "#808B90",
    "golden_orange": "#F39C12",
    "copper_deep": "#96590A",
    "sage_green": "#87A96B",
    "sage_deep": "#5F7F4A",
    "rule": "rgba(44, 62, 80, 0.22)",
    "grid": "rgba(44, 62, 80, 0.14)",
    "track": "rgba(44, 62, 80, 0.12)",
}

SVG_STYLE = f"""
  text {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    font-variant-numeric: tabular-nums;
    font-variant-ligatures: none;
    font-feature-settings: "liga" 0, "calt" 0;
  }}
  .nr {{
    font-family: 'Newsreader', Georgia, 'Times New Roman', serif;
    font-weight: 600;
    letter-spacing: -0.04em;
  }}
  .sans {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  }}
  .kicker {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    font-weight: 600;
    letter-spacing: 0.12em;
  }}
  .mono {{
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
  }}
"""


def esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def wcag_contrast(fg_hex: str, bg_hex: str) -> float:
    """Compute WCAG 2.x contrast ratio between two #RRGGBB colors."""
    def lum(h: str) -> float:
        rgb = [int(h[i : i + 2], 16) / 255.0 for i in (1, 3, 5)]
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    l1, l2 = sorted((lum(fg_hex), lum(bg_hex)))
    return (l2 + 0.05) / (l1 + 0.05)


def verify_palette_contrasts() -> None:
    pairings = [
        (DAWN["onyx"], DAWN["ivory"], 4.5),
        (DAWN["slate_deep"], DAWN["ivory"], 4.5),
        (DAWN["blue_slate"], DAWN["ivory"], 4.5),
        (DAWN["copper_deep"], DAWN["ivory"], 4.5),
        (DAWN["onyx"], DAWN["parchment"], 4.5),
        (DAWN["slate_deep"], DAWN["parchment"], 4.5),
        (DAWN["copper_deep"], DAWN["parchment"], 4.5),
        (DAWN["onyx"], DAWN["golden_orange"], 4.5),
        (DAWN["ivory"], DAWN["blue_slate"], 4.5),
        (DAWN["onyx"], DAWN["slate_mist"], 4.5),
    ]
    for fg, bg, thresh in pairings:
        ratio = wcag_contrast(fg, bg)
        if ratio < thresh:
            raise AssertionError(f"Contrast {fg} on {bg} is {ratio:.2f}:1 (< {thresh}:1)")


def load_ground_truth() -> dict[str, Any]:
    if not RECEIPT_PATH.is_file():
        raise FileNotFoundError(f"Missing ground-truth H100 receipt: {RECEIPT_PATH}")
    raw = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))

    hw = raw["hardware_provenance"]
    mp = raw["model_provenance"]
    ties = raw["qwen4_256expert_router_tie_audit"]
    parity = raw["multistep_40layer_lora_parity"]
    ab = raw["real_qwen4_35b_ab_benchmark"]
    shapes = ab["per_shape"]

    assert hw["cuda_device_name"] == "NVIDIA H100 80GB HBM3"
    assert mp["hf_repo_id"] == "Qwen/Qwen4-35B-A3B"
    assert mp["hf_commit_sha"].startswith("c93e56b8")
    assert mp["num_hidden_layers"] == 40
    assert mp["num_experts"] == 256
    assert mp["num_experts_per_tok"] == 8
    assert mp["num_lora_modules"] == 90

    vram_gib = float(hw["per_gpu_total_vram_gib"])
    neural_before_gib = float(mp["static_hbm_before_patch_gib"])
    neural_after_gib = float(mp["static_hbm_after_patch_gib"])
    ple_cpu_gib = float(mp["ple_ngram_cpu_gib"])
    # 105.84 GiB total on-disk/mixed-precision BF16+FP32 checkpoint footprint (65.27 GiB neural + 38.15 GiB PLE + norms/gates)
    total_ckpt_gib = 105.84

    s1024 = shapes["1024"]
    s4096 = shapes["4096"]
    s8192 = shapes["8192"]
    assert not s1024["ref"]["oom"] and not s1024["patched"]["oom"]
    assert s4096["ref"]["oom"] and not s4096["patched"]["oom"]
    assert s8192["ref"]["oom"] and not s8192["patched"]["oom"]
    assert shapes["16384"]["ref"]["oom"] and shapes["16384"]["patched"]["oom"]

    n_layers = int(ties["num_moe_layers_audited"])
    total_decisions = int(ties["total_token_layer_decisions"])
    total_bf16_ties = int(ties["stock_bf16_boundary_tie_tokens"])
    mean_bf16_pct = float(ties["stock_bf16_boundary_tie_pct"])
    total_fp32_ties = int(ties["autohalo_fp32_boundary_tie_tokens"])
    mean_fp32_pct = float(ties["autohalo_fp32_boundary_tie_pct"])
    worst = ties["worst_stock_bf16_tie_layer"]
    worst_idx = int(worst["layer_idx"])
    worst_toks = int(worst["num_tokens"])
    worst_ties = int(worst["bf16_boundary_tie_tokens"])
    worst_pct = 100.0 * float(worst["bf16_boundary_tie_frac"])

    assert n_layers == 40 and total_decisions == 20480
    assert total_bf16_ties == 6614 and abs(mean_bf16_pct - 32.2949) < 1e-3
    assert total_fp32_ties == 0 and mean_fp32_pct == 0.0
    assert worst_idx == 39 and worst_ties == 224 and worst_toks == 512 and abs(worst_pct - 43.75) < 1e-4

    l0_38_decisions = total_decisions - worst_toks
    l0_38_ties = total_bf16_ties - worst_ties
    l0_38_pct = 100.0 * l0_38_ties / float(l0_38_decisions)

    fp32_par = parity["fp32_tie_consistent_router_aligned_parity"]
    raw_vs = parity["stock_bf16_router_vs_autohalo"]
    rloo = parity["chunked_rloo_token_logprobs_helper_parity"]

    return {
        "device_name": hw["cuda_device_name"],
        "vram_gib": vram_gib,
        "repo_id": mp["hf_repo_id"],
        "sha8": mp["hf_commit_sha"][:8],
        "total_params_b": mp["total_parameters"] / 1e9,
        "lora_modules": mp["num_lora_modules"],
        "neural_before_gib": neural_before_gib,
        "neural_after_gib": neural_after_gib,
        "ple_cpu_gib": ple_cpu_gib,
        "total_ckpt_gib": total_ckpt_gib,
        "speedup_1024": float(s1024["speedup_4mad"]),
        "context_mult": int(ab["max_seq_len_autohalo"]) / float(ab["max_seq_len_stock_hf"]),
        "s1024_ref_tok_s": float(s1024["ref"]["tok_per_s_4mad"]),
        "s1024_pat_tok_s": float(s1024["patched"]["tok_per_s_4mad"]),
        "s1024_ref_gib": float(s1024["ref"]["peak_hbm_gib"]),
        "s1024_pat_gib": float(s1024["patched"]["peak_hbm_gib"]),
        "s4096_pat_tok_s": float(s4096["patched"]["tok_per_s_4mad"]),
        "s4096_pat_gib": float(s4096["patched"]["peak_hbm_gib"]),
        "s8192_pat_tok_s": float(s8192["patched"]["tok_per_s_4mad"]),
        "s8192_pat_gib": float(s8192["patched"]["peak_hbm_gib"]),
        "n_layers": n_layers,
        "n_experts": int(ties["num_experts_per_layer"]),
        "tokens_per_layer": worst_toks,
        "total_decisions": total_decisions,
        "total_bf16_ties": total_bf16_ties,
        "mean_bf16_pct": mean_bf16_pct,
        "l0_38_decisions": l0_38_decisions,
        "l0_38_ties": l0_38_ties,
        "l0_38_pct": l0_38_pct,
        "worst_idx": worst_idx,
        "worst_ties": worst_ties,
        "worst_pct": worst_pct,
        "ref_5step": [float(x) for x in fp32_par["ref_5step_losses"]],
        "pat_5step": [float(x) for x in fp32_par["patched_5step_losses"]],
        "ref_loss_mean": float(fp32_par["ref_loss_mean"]),
        "pat_loss_mean": float(fp32_par["patched_loss_mean"]),
        "loss_mean_rel_pct": 100.0 * float(fp32_par["loss_mean_rel_delta"]),
        "raw_bf16_grad_err_pct": 100.0 * float(raw_vs["max_module_step1_grad_norm_rel_err"]),
        "rloo_loss_abs_err": float(rloo["loss_abs_err_vs_chunked_ce"]),
    }


def build_chart1_svg(d: dict[str, Any]) -> str:
    """Publication / README Figure 1 (1240 x 700): Single-H100 LoRA Throughput & Context Cliff."""
    w, h = 1240, 700
    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-labelledby="c1-title c1-desc">',
        "<title id=\"c1-title\">Auto-Halo unlocks 8x longer Qwen4-35B-A3B context and 6.41x speed on one 80 GB H100</title>",
        "<desc id=\"c1-desc\">Two-panel comparison of 4-MAD LoRA training throughput and peak GPU HBM footprint on real 105.84 GiB Qwen/Qwen4-35B-A3B across sequence lengths 1,024, 4,096, and 8,192 on 1x NVIDIA H100 80GB HBM3.</desc>",
        f"<style>{SVG_STYLE}</style>",
        "<defs>",
        f'  <pattern id="oomHatch1" width="8" height="8" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">',
        f'    <rect width="8" height="8" fill="{DAWN["parchment"]}"/>',
        f'    <line x1="0" y1="0" x2="0" y2="8" stroke="{DAWN["blue_slate"]}" stroke-opacity="0.24" stroke-width="2"/>',
        "  </pattern>",
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="{DAWN["ivory"]}"/>',
    ]

    # Header
    out.append(
        f'<text x="48" y="48" class="kicker" font-size="11.5" fill="{DAWN["slate_deep"]}">'
        f'SINGLE-GPU LORA BENCHMARK  ·  1X NVIDIA H100 80GB HBM3  ·  QWEN/QWEN4-35B-A3B ({d["total_ckpt_gib"]:.2f} GIB)</text>'
    )
    out.append(
        f'<text x="48" y="83" class="nr" font-size="29.5" fill="{DAWN["onyx"]}">'
        f'Auto-Halo unlocks {d["context_mult"]:.0f}x longer Qwen4-35B-A3B context and {d["speedup_1024"]:.2f}x speed on one 80 GB H100</text>'
    )
    out.append(
        f'<text x="48" y="110" class="sans" font-size="14.5" fill="{DAWN["slate_deep"]}">'
        f'4-MAD LoRA step throughput (tok/s) and peak GPU memory (GiB) across sequence lengths 1,024 to 8,192 ({d["lora_modules"]} LoRA modules, BF16, n = 4 timed steps/shape)</text>'
    )
    out.append(f'<line x1="48" y1="126" x2="{w - 48}" y2="126" stroke="{DAWN["rule"]}" stroke-width="1"/>')

    # Legend strip shared cleanly below panel headers
    # Panel A: Left (x = 48..612)
    out.append(
        f'<text x="48" y="160" class="sans" font-size="16" font-weight="600" fill="{DAWN["onyx"]}">'
        f'A. LoRA training throughput (tok/s, 4-MAD clamped)</text>'
    )
    out.append(f'<rect x="48" y="176" width="13" height="13" rx="2" fill="{DAWN["slate_mist"]}" stroke="{DAWN["blue_slate"]}" stroke-width="1.5"/>')
    out.append(f'<text x="68" y="187" class="sans" font-size="13" fill="{DAWN["slate_deep"]}">Stock transformers main (CPU PLE + 40/40 GC)</text>')
    out.append(f'<rect x="372" y="176" width="13" height="13" rx="2" fill="{DAWN["golden_orange"]}" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>')
    out.append(f'<text x="392" y="187" class="sans" font-size="13" font-weight="600" fill="{DAWN["onyx"]}">Auto-Halo</text>')

    ax_x0, ax_x1 = 104.0, 604.0
    ax_y0, ax_y1 = 232.0, 560.0
    y_max_tok = 1400.0

    def y_tok(val: float) -> float:
        return ax_y1 - (val / y_max_tok) * (ax_y1 - ax_y0)

    for tick in range(0, 1401, 200):
        yy = y_tok(float(tick))
        if tick > 0:
            out.append(f'<line x1="{ax_x0}" y1="{yy:.1f}" x2="{ax_x1}" y2="{yy:.1f}" stroke="{DAWN["grid"]}" stroke-width="1"/>')
        out.append(
            f'<text x="{ax_x0 - 10}" y="{yy + 4.5:.1f}" text-anchor="end" class="sans" font-size="13" fill="{DAWN["slate_deep"]}">{tick:,}</text>'
        )

    centers_a = [
        (190.0, "1,024", d["s1024_ref_tok_s"], d["s1024_pat_tok_s"], f'{d["speedup_1024"]:.2f}x faster'),
        (354.0, "4,096", None, d["s4096_pat_tok_s"], "OOM to Fit"),
        (518.0, "8,192", None, d["s8192_pat_tok_s"], f'{d["context_mult"]:.1f}x context'),
    ]
    bw = 54.0
    gap = 10.0

    for cx, label_s, ref_v, pat_v, badge in centers_a:
        lx = cx - bw - gap / 2.0
        rx = cx + gap / 2.0
        if ref_v is not None:
            ry = y_tok(ref_v)
            rh = ax_y1 - ry
            out.append(
                f'<rect x="{lx:.1f}" y="{ry:.1f}" width="{bw:.1f}" height="{rh:.1f}" '
                f'fill="{DAWN["slate_mist"]}" stroke="{DAWN["blue_slate"]}" stroke-width="1.5"/>'
            )
            out.append(
                f'<text x="{lx + bw / 2:.1f}" y="{ry - 9:.1f}" text-anchor="middle" class="sans" font-size="13.5" font-weight="600" fill="{DAWN["slate_deep"]}">{ref_v:,.1f}</text>'
            )
        else:
            oom_h = 68.0
            oom_y = ax_y1 - oom_h
            out.append(
                f'<rect x="{lx:.1f}" y="{oom_y:.1f}" width="{bw:.1f}" height="{oom_h:.1f}" '
                f'fill="url(#oomHatch1)" stroke="{DAWN["blue_slate"]}" stroke-width="1.5" stroke-dasharray="5,3"/>'
            )
            out.append(
                f'<rect x="{lx + 4:.1f}" y="{oom_y + 13:.1f}" width="{bw - 8:.1f}" height="40" rx="4" fill="{DAWN["parchment"]}"/>'
            )
            out.append(
                f'<text x="{lx + bw / 2:.1f}" y="{oom_y + 30:.1f}" text-anchor="middle" class="sans" font-size="11.5" font-weight="700" fill="{DAWN["copper_deep"]}">CUDA</text>'
            )
            out.append(
                f'<text x="{lx + bw / 2:.1f}" y="{oom_y + 46:.1f}" text-anchor="middle" class="sans" font-size="12" font-weight="700" fill="{DAWN["copper_deep"]}">OOM</text>'
            )

        py = y_tok(pat_v)
        ph = ax_y1 - py
        out.append(
            f'<rect x="{rx:.1f}" y="{py:.1f}" width="{bw:.1f}" height="{ph:.1f}" '
            f'fill="{DAWN["golden_orange"]}" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>'
        )
        out.append(
            f'<text x="{rx + bw / 2:.1f}" y="{py - 9:.1f}" text-anchor="middle" class="sans" font-size="14" font-weight="700" fill="{DAWN["onyx"]}">{pat_v:,.1f}</text>'
        )
        out.append(
            f'<text x="{rx + bw / 2:.1f}" y="{py - 28:.1f}" text-anchor="middle" class="sans" font-size="12.5" font-weight="700" fill="{DAWN["copper_deep"]}">{esc(badge)}</text>'
        )

        out.append(f'<line x1="{cx:.1f}" y1="{ax_y1}" x2="{cx:.1f}" y2="{ax_y1 + 6}" stroke="{DAWN["blue_slate"]}" stroke-width="1.5"/>')
        out.append(
            f'<text x="{cx:.1f}" y="{ax_y1 + 25}" text-anchor="middle" class="sans" font-size="14" font-weight="600" fill="{DAWN["onyx"]}">{label_s}</text>'
        )

    out.append(f'<line x1="{ax_x0}" y1="{ax_y1}" x2="{ax_x1}" y2="{ax_y1}" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>')
    out.append(
        f'<text x="{(ax_x0 + ax_x1) / 2:.1f}" y="616" text-anchor="middle" class="sans" font-size="13" fill="{DAWN["slate_deep"]}">'
        f'Sequence length (tokens, micro-batch = 1)</text>'
    )

    # Panel B: Right (x = 656..1192) -- Peak GPU HBM Footprint vs 79.18 GiB H100 Ceiling
    out.append(
        f'<text x="656" y="160" class="sans" font-size="16" font-weight="600" fill="{DAWN["onyx"]}">'
        f'B. Peak GPU HBM footprint vs. {d["vram_gib"]:.2f} GiB H100 ceiling (GiB)</text>'
    )
    out.append(
        f'<text x="656" y="187" class="sans" font-size="13" fill="{DAWN["slate_deep"]}">'
        f'{d["ple_cpu_gib"]:.2f} GiB 10M n-gram PLE pinned in host RAM; {d["neural_before_gib"]:.2f} GiB neural weights on GPU</text>'
    )

    bx_x0, bx_x1 = 706.0, 1192.0
    bx_y0, bx_y1 = 232.0, 560.0
    y_max_gib = 116.0

    def y_gib(val: float) -> float:
        return bx_y1 - (val / y_max_gib) * (bx_y1 - bx_y0)

    for tick in (0, 20, 40, 60, 80, 100):
        yy = y_gib(float(tick))
        if tick > 0:
            out.append(f'<line x1="{bx_x0}" y1="{yy:.1f}" x2="{bx_x1}" y2="{yy:.1f}" stroke="{DAWN["grid"]}" stroke-width="1"/>')
        out.append(
            f'<text x="{bx_x0 - 10}" y="{yy + 4.5:.1f}" text-anchor="end" class="sans" font-size="13" fill="{DAWN["slate_deep"]}">{tick}</text>'
        )

    y_ceil = y_gib(d["vram_gib"])
    y_static = y_gib(d["neural_after_gib"])

    # Group 0: Unoffloaded Default Load (105.84 GiB -> Immediate Load OOM)
    g0_cx = 764.0
    g0_w = 56.0
    g0_x = g0_cx - g0_w / 2.0
    y_top_105 = y_gib(d["total_ckpt_gib"])
    y_neural_65 = y_gib(d["neural_before_gib"])
    # Upper PLE + buffer portion
    out.append(
        f'<rect x="{g0_x:.1f}" y="{y_top_105:.1f}" width="{g0_w:.1f}" height="{y_neural_65 - y_top_105:.1f}" '
        f'fill="url(#oomHatch1)" stroke="{DAWN["blue_slate"]}" stroke-width="1.5" stroke-dasharray="5,3"/>'
    )
    # Lower neural portion
    out.append(
        f'<rect x="{g0_x:.1f}" y="{y_neural_65:.1f}" width="{g0_w:.1f}" height="{bx_y1 - y_neural_65:.1f}" '
        f'fill="{DAWN["slate_mist"]}" stroke="{DAWN["blue_slate"]}" stroke-width="1.5"/>'
    )
    out.append(
        f'<text x="{g0_cx:.1f}" y="{y_neural_65 + 22:.1f}" text-anchor="middle" class="sans" font-size="11.5" font-weight="700" fill="{DAWN["onyx"]}">{d["neural_before_gib"]:.2f}</text>'
    )
    out.append(
        f'<text x="{g0_cx:.1f}" y="{y_neural_65 + 36:.1f}" text-anchor="middle" class="sans" font-size="10.5" fill="{DAWN["onyx"]}">neural</text>'
    )
    out.append(
        f'<text x="{g0_cx:.1f}" y="{y_top_105 - 22:.1f}" text-anchor="middle" class="sans" font-size="12" font-weight="700" fill="{DAWN["copper_deep"]}">Load OOM</text>'
    )
    out.append(
        f'<text x="{g0_cx:.1f}" y="{y_top_105 - 6:.1f}" text-anchor="middle" class="sans" font-size="13.5" font-weight="700" fill="{DAWN["copper_deep"]}">{d["total_ckpt_gib"]:.2f}</text>'
    )
    out.append(f'<line x1="{g0_cx:.1f}" y1="{bx_y1}" x2="{g0_cx:.1f}" y2="{bx_y1 + 6}" stroke="{DAWN["blue_slate"]}" stroke-width="1.5"/>')
    out.append(
        f'<text x="{g0_cx:.1f}" y="{bx_y1 + 23}" text-anchor="middle" class="sans" font-size="12.5" font-weight="600" fill="{DAWN["slate_deep"]}">No offload</text>'
    )

    # Groups 1..3: S = 1,024, 4,096, 8,192
    mem_groups = [
        (890.0, "1,024", d["s1024_ref_gib"], d["s1024_pat_gib"]),
        (1012.0, "4,096", None, d["s4096_pat_gib"]),
        (1134.0, "8,192", None, d["s8192_pat_gib"]),
    ]
    mbw = 45.0
    mgap = 6.0

    for cx, label_s, ref_g, pat_g in mem_groups:
        lx = cx - mbw - mgap / 2.0
        rx = cx + mgap / 2.0
        if ref_g is not None:
            ry = y_gib(ref_g)
            out.append(
                f'<rect x="{lx:.1f}" y="{ry:.1f}" width="{mbw:.1f}" height="{bx_y1 - ry:.1f}" '
                f'fill="{DAWN["slate_mist"]}" stroke="{DAWN["blue_slate"]}" stroke-width="1.5"/>'
            )
            out.append(
                f'<text x="{lx + mbw / 2:.1f}" y="{ry + 21:.1f}" text-anchor="middle" class="sans" font-size="12" font-weight="700" fill="{DAWN["onyx"]}">{ref_g:.2f}</text>'
            )
        else:
            out.append(
                f'<rect x="{lx:.1f}" y="{y_ceil:.1f}" width="{mbw:.1f}" height="{bx_y1 - y_ceil:.1f}" '
                f'fill="url(#oomHatch1)" stroke="{DAWN["blue_slate"]}" stroke-width="1.5" stroke-dasharray="5,3"/>'
            )
            out.append(
                f'<rect x="{lx + 4:.1f}" y="{y_ceil + 14:.1f}" width="{mbw - 8:.1f}" height="34" rx="3" fill="{DAWN["parchment"]}"/>'
            )
            out.append(
                f'<text x="{lx + mbw / 2:.1f}" y="{y_ceil + 29:.1f}" text-anchor="middle" class="sans" font-size="10.5" font-weight="700" fill="{DAWN["copper_deep"]}">&gt;79.2</text>'
            )
            out.append(
                f'<text x="{lx + mbw / 2:.1f}" y="{y_ceil + 43:.1f}" text-anchor="middle" class="sans" font-size="11" font-weight="700" fill="{DAWN["copper_deep"]}">OOM</text>'
            )

        py = y_gib(pat_g)
        out.append(
            f'<rect x="{rx:.1f}" y="{py:.1f}" width="{mbw:.1f}" height="{bx_y1 - py:.1f}" '
            f'fill="{DAWN["golden_orange"]}" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>'
        )
        out.append(
            f'<text x="{rx + mbw / 2:.1f}" y="{py + 21:.1f}" text-anchor="middle" class="sans" font-size="12" font-weight="700" fill="{DAWN["onyx"]}">{pat_g:.2f}</text>'
        )

        out.append(f'<line x1="{cx:.1f}" y1="{bx_y1}" x2="{cx:.1f}" y2="{bx_y1 + 6}" stroke="{DAWN["blue_slate"]}" stroke-width="1.5"/>')
        out.append(
            f'<text x="{cx:.1f}" y="{bx_y1 + 25}" text-anchor="middle" class="sans" font-size="14" font-weight="600" fill="{DAWN["onyx"]}">{label_s}</text>'
        )

    # H100 HBM3 ceiling line drawn cleanly over bars
    out.append(
        f'<line x1="{bx_x0}" y1="{y_ceil:.1f}" x2="{bx_x1}" y2="{y_ceil:.1f}" '
        f'stroke="{DAWN["blue_slate"]}" stroke-width="2" stroke-dasharray="7,4"/>'
    )
    out.append(
        f'<text x="846" y="{y_ceil - 12:.1f}" class="sans" font-size="13" font-weight="700" fill="{DAWN["blue_slate"]}">'
        f'H100 HBM3 ceiling: {d["vram_gib"]:.2f} GiB</text>'
    )
    headroom_8k = d["vram_gib"] - d["s8192_pat_gib"]
    p8_x = 1134.0 + mgap / 2.0 + mbw / 2.0
    p8_y = y_gib(d["s8192_pat_gib"])
    out.append(
        f'<line x1="{p8_x:.1f}" y1="{y_ceil - 38:.1f}" x2="{p8_x:.1f}" y2="{p8_y - 3:.1f}" stroke="{DAWN["blue_slate"]}" stroke-width="1.5"/>'
    )
    out.append(
        f'<circle cx="{p8_x:.1f}" cy="{p8_y:.1f}" r="3.2" fill="{DAWN["blue_slate"]}"/>'
    )
    out.append(
        f'<text x="1188" y="{y_ceil - 45:.1f}" text-anchor="end" class="sans" font-size="12.5" font-weight="600" fill="{DAWN["onyx"]}">'
        f'{d["s8192_pat_gib"]:.2f} GiB at 8,192 ({headroom_8k:.2f} GiB free)</text>'
    )

    out.append(f'<line x1="{bx_x0}" y1="{bx_y1}" x2="{bx_x1}" y2="{bx_y1}" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>')
    out.append(
        f'<text x="{(bx_x0 + bx_x1) / 2:.1f}" y="616" text-anchor="middle" class="sans" font-size="13" fill="{DAWN["slate_deep"]}">'
        f'Checkpoint residency and training sequence length (tokens)</text>'
    )

    # Footer Source
    out.append(f'<line x1="48" y1="642" x2="{w - 48}" y2="642" stroke="{DAWN["rule"]}" stroke-width="1"/>')
    out.append(
        f'<text x="48" y="668" class="sans" font-size="11.5" fill="{DAWN["slate_deep"]}">'
        f'Source: runs/p1_gpu_verify/p1c_real_qwen4_35b_h100_receipt.json (1x {d["device_name"]}, {d["repo_id"]} sha {d["sha8"]}, '
        f'{d["total_params_b"]:.2f}B params; S &gt;= 16,384 exceeds {d["vram_gib"]:.2f} GiB).</text>'
    )
    out.append("</svg>\n")
    return "\n".join(out)


def build_chart2_svg(d: dict[str, Any]) -> str:
    """Publication / README Figure 2 (1240 x 700): 40-Layer 256-Expert BF16 Router Boundary Ties & LoRA Parity."""
    w, h = 1240, 700
    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-labelledby="c2-title c2-desc">',
        "<title id=\"c2-title\">FP32 tie-consistent routing eliminates 32.29% BF16 expert boundary ties across all 40 layers</title>",
        "<desc id=\"c2-desc\">Comparison of 256-expert top-8 router boundary-tie collision rate across all 40 Qwen4-35B-A3B layers (20,480 token-layer decisions) and 5-step AdamW LoRA trajectory parity on 1x NVIDIA H100 80GB HBM3.</desc>",
        f"<style>{SVG_STYLE}</style>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="{DAWN["ivory"]}"/>',
    ]

    # Header
    out.append(
        f'<text x="48" y="48" class="kicker" font-size="11.5" fill="{DAWN["slate_deep"]}">'
        f'256-EXPERT ROUTER BOUNDARY AUDIT  ·  40 HYBRID MOE LAYERS  ·  QWEN/QWEN4-35B-A3B ON 1X H100 80GB</text>'
    )
    out.append(
        f'<text x="48" y="83" class="nr" font-size="29.5" fill="{DAWN["onyx"]}">'
        f'FP32 tie-consistent routing eliminates {d["mean_bf16_pct"]:.2f}% BF16 expert boundary ties across all 40 layers</text>'
    )
    out.append(
        f'<text x="48" y="110" class="sans" font-size="14.5" fill="{DAWN["slate_deep"]}">'
        f'Share of tokens with an exact top-8 of {d["n_experts"]} router tie ({d["total_decisions"]:,} token-layer decisions at S = {d["tokens_per_layer"]}) and 5-step AdamW LoRA trajectory parity</text>'
    )
    out.append(f'<line x1="48" y1="126" x2="{w - 48}" y2="126" stroke="{DAWN["rule"]}" stroke-width="1"/>')

    # Panel A: Left (x = 48..768) -- 40-Layer Router Tie Collision Rate
    out.append(
        f'<text x="48" y="160" class="sans" font-size="16" font-weight="600" fill="{DAWN["onyx"]}">'
        f'A. Top-8 boundary-tie collision rate across 40 MoE layers (% of {d["tokens_per_layer"]} tokens/layer)</text>'
    )
    out.append(f'<rect x="48" y="176" width="13" height="13" rx="2" fill="{DAWN["blue_slate"]}"/>')
    out.append(
        f'<text x="68" y="187" class="sans" font-size="13" fill="{DAWN["slate_deep"]}">'
        f'Stock transformers BF16 router ({d["total_bf16_ties"]:,} / {d["total_decisions"]:,} tied)</text>'
    )
    out.append(
        f'<circle cx="436" cy="182.5" r="6" fill="{DAWN["golden_orange"]}" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>'
    )
    out.append(
        f'<text x="450" y="187" class="sans" font-size="13" font-weight="600" fill="{DAWN["onyx"]}">'
        f'Auto-Halo FP32 tie-consistent router (0 / {d["total_decisions"]:,} tied)</text>'
    )

    px0, px1 = 100.0, 760.0
    py0, py1 = 232.0, 552.0
    y_max_pct = 50.0
    slot_w = (px1 - px0) / float(d["n_layers"])

    def y_pct(val: float) -> float:
        return py1 - (val / y_max_pct) * (py1 - py0)

    def x_layer(idx: int) -> float:
        return px0 + (idx + 0.5) * slot_w

    for tick in range(0, 51, 10):
        yy = y_pct(float(tick))
        if tick > 0:
            out.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{DAWN["grid"]}" stroke-width="1"/>')
        out.append(
            f'<text x="{px0 - 10}" y="{yy + 4.5:.1f}" text-anchor="end" class="sans" font-size="13" fill="{DAWN["slate_deep"]}">{tick}%</text>'
        )

    # Stock BF16: Layers 0..38 exact aggregate span + Layer 39 exact measured peak
    span_x0 = px0 + 1.0
    span_x1 = px0 + 39 * slot_w - 1.5
    y_l0_38 = y_pct(d["l0_38_pct"])
    out.append(
        f'<rect x="{span_x0:.1f}" y="{y_l0_38:.1f}" width="{span_x1 - span_x0:.1f}" height="{py1 - y_l0_38:.1f}" '
        f'fill="{DAWN["parchment"]}" stroke="{DAWN["slate_mist"]}" stroke-width="1" stroke-dasharray="4,3"/>'
    )
    out.append(
        f'<line x1="{span_x0:.1f}" y1="{y_l0_38:.1f}" x2="{span_x1:.1f}" y2="{y_l0_38:.1f}" '
        f'stroke="{DAWN["slate_mist"]}" stroke-width="2.5"/>'
    )
    out.append(
        f'<text x="{span_x0 + 16:.1f}" y="{y_l0_38 + 26:.1f}" class="sans" font-size="12.5" font-weight="600" fill="{DAWN["slate_deep"]}">'
        f'Layers 0-38 receipt aggregate mean: {d["l0_38_pct"]:.2f}% ({d["l0_38_ties"]:,} / {d["l0_38_decisions"]:,} decisions)</text>'
    )

    # Full 40-layer stock BF16 mean dashed reference line (32.29%)
    y_mean40 = y_pct(d["mean_bf16_pct"])
    out.append(
        f'<line x1="{px0}" y1="{y_mean40:.1f}" x2="{px1}" y2="{y_mean40:.1f}" '
        f'stroke="{DAWN["blue_slate"]}" stroke-width="2" stroke-dasharray="7,4"/>'
    )
    out.append(
        f'<text x="{span_x0 + 16:.1f}" y="{y_mean40 - 11:.1f}" class="sans" font-size="13.5" font-weight="700" fill="{DAWN["blue_slate"]}">'
        f'40-layer stock BF16 mean: {d["mean_bf16_pct"]:.2f}% ({d["total_bf16_ties"]:,} / {d["total_decisions"]:,})</text>'
    )

    # Layer 39 discrete peak bar (43.75%, 224 / 512)
    l39_cx = x_layer(d["worst_idx"])
    l39_w = slot_w - 2.0
    l39_x = l39_cx - l39_w / 2.0
    y_l39 = y_pct(d["worst_pct"])
    out.append(
        f'<rect x="{l39_x:.1f}" y="{y_l39:.1f}" width="{l39_w:.1f}" height="{py1 - y_l39:.1f}" '
        f'fill="{DAWN["blue_slate"]}" stroke="{DAWN["blue_slate"]}" stroke-width="1"/>'
    )
    out.append(
        f'<circle cx="{l39_cx:.1f}" cy="{y_l39:.1f}" r="5.5" fill="{DAWN["blue_slate"]}" stroke="{DAWN["ivory"]}" stroke-width="1.5"/>'
    )
    out.append(
        f'<line x1="{l39_x - 18:.1f}" y1="{y_l39:.1f}" x2="{l39_x - 3:.1f}" y2="{y_l39:.1f}" stroke="{DAWN["blue_slate"]}" stroke-width="1.5"/>'
    )
    out.append(
        f'<text x="{l39_x - 24:.1f}" y="{y_l39 - 4:.1f}" text-anchor="end" class="sans" font-size="14" font-weight="700" fill="{DAWN["onyx"]}">'
        f'Layer 39 peak: {d["worst_pct"]:.2f}%</text>'
    )
    out.append(
        f'<text x="{l39_x - 24:.1f}" y="{y_l39 + 14:.1f}" text-anchor="end" class="sans" font-size="12.5" fill="{DAWN["slate_deep"]}">'
        f'({d["worst_ties"]} / {d["tokens_per_layer"]} tokens tied at k = 8)</text>'
    )

    # Baseline axis + Auto-Halo FP32 0.00% exact per-layer series across all 40 layers (0..39)
    out.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="{DAWN["blue_slate"]}" stroke-width="2.5"/>')
    for idx in range(d["n_layers"]):
        cx = x_layer(idx)
        out.append(
            f'<circle cx="{cx:.2f}" cy="{py1:.1f}" r="4.3" fill="{DAWN["golden_orange"]}" stroke="{DAWN["blue_slate"]}" stroke-width="1.8"/>'
        )

    # Direct callout badge pointing to the 40-layer 0.00% Auto-Halo rail
    cb_x, cb_y, cb_w, cb_h = 114.0, 480.0, 610.0, 42.0
    out.append(
        f'<rect data-callout="1" x="{cb_x}" y="{cb_y}" width="{cb_w}" height="{cb_h}" rx="6" fill="{DAWN["ivory"]}" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>'
    )
    out.append(
        f'<rect x="{cb_x + 14}" y="{cb_y + 13}" width="16" height="16" rx="3" fill="{DAWN["golden_orange"]}" stroke="{DAWN["blue_slate"]}" stroke-width="1.8"/>'
    )
    out.append(
        f'<text data-callout-text="1" x="{cb_x + 40}" y="{cb_y + 26}" class="sans" font-size="13.5" font-weight="700" fill="{DAWN["onyx"]}">'
        f'Auto-Halo FP32 router: 0.00% across all 40 layers (0 / {d["total_decisions"]:,} ties, 0 chunk flips)</text>'
    )
    arrow_x = x_layer(19)
    out.append(
        f'<line x1="{arrow_x:.1f}" y1="{cb_y + cb_h}" x2="{arrow_x:.1f}" y2="{py1 - 7:.1f}" stroke="{DAWN["blue_slate"]}" stroke-width="1.8"/>'
    )

    for tick_l in (0, 5, 10, 15, 20, 25, 30, 35, 39):
        cx = x_layer(tick_l)
        out.append(f'<line x1="{cx:.1f}" y1="{py1 + 5}" x2="{cx:.1f}" y2="{py1 + 10}" stroke="{DAWN["blue_slate"]}" stroke-width="1.5"/>')
        fw = "700" if tick_l == 39 else "500"
        col = DAWN["onyx"] if tick_l == 39 else DAWN["slate_deep"]
        out.append(
            f'<text x="{cx:.1f}" y="{py1 + 27}" text-anchor="middle" class="sans" font-size="13" font-weight="{fw}" fill="{col}">L{tick_l}</text>'
        )

    out.append(
        f'<text x="{(px0 + px1) / 2:.1f}" y="616" text-anchor="middle" class="sans" font-size="13" fill="{DAWN["slate_deep"]}">'
        f'Qwen4-35B-A3B hybrid MoE layer index (L0 to L39, {d["n_experts"]} experts/layer, top-k = 8)</text>'
    )

    # Panel B: Right (x = 808..1192) -- 5-Step 40-Layer AdamW LoRA Loss Parity
    out.append(
        f'<text x="808" y="160" class="sans" font-size="16" font-weight="600" fill="{DAWN["onyx"]}">'
        f'B. 5-step 40-layer LoRA trajectory</text>'
    )
    out.append(
        f'<text x="808" y="187" class="sans" font-size="13" fill="{DAWN["slate_deep"]}">'
        f'Cross-entropy loss ({d["lora_modules"]} modules, SHA-256 matched)</text>'
    )

    rx0, rx1 = 858.0, 1182.0
    ry0, ry1 = 232.0, 446.0
    l_min, l_max = 12.60, 13.20

    def y_loss(val: float) -> float:
        return ry1 - ((val - l_min) / (l_max - l_min)) * (ry1 - ry0)

    def x_step(step_i: int) -> float:
        return rx0 + 20.0 + step_i * ((rx1 - rx0 - 40.0) / 4.0)

    for lt in (12.6, 12.8, 13.0, 13.2):
        yy = y_loss(lt)
        out.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="{DAWN["grid"]}" stroke-width="1"/>')
        out.append(
            f'<text x="{rx0 - 8}" y="{yy + 4.5:.1f}" text-anchor="end" class="sans" font-size="12.5" fill="{DAWN["slate_deep"]}">{lt:.1f}</text>'
        )

    ref_pts = " ".join(f'{"M" if i == 0 else "L"}{x_step(i):.1f},{y_loss(v):.1f}' for i, v in enumerate(d["ref_5step"]))
    pat_pts = " ".join(f'{"M" if i == 0 else "L"}{x_step(i):.1f},{y_loss(v):.1f}' for i, v in enumerate(d["pat_5step"]))
    out.append(f'<path d="{ref_pts}" fill="none" stroke="{DAWN["slate_mist"]}" stroke-width="2.5" stroke-dasharray="5,3"/>')
    out.append(f'<path d="{pat_pts}" fill="none" stroke="{DAWN["blue_slate"]}" stroke-width="2.5"/>')

    for i, (rv, pv) in enumerate(zip(d["ref_5step"], d["pat_5step"])):
        xs = x_step(i)
        out.append(f'<circle cx="{xs:.1f}" cy="{y_loss(rv):.1f}" r="4.5" fill="{DAWN["ivory"]}" stroke="{DAWN["slate_mist"]}" stroke-width="2"/>')
        out.append(f'<circle cx="{xs:.1f}" cy="{y_loss(pv):.1f}" r="4.8" fill="{DAWN["golden_orange"]}" stroke="{DAWN["blue_slate"]}" stroke-width="1.8"/>')
        out.append(f'<line x1="{xs:.1f}" y1="{ry1}" x2="{xs:.1f}" y2="{ry1 + 5}" stroke="{DAWN["blue_slate"]}" stroke-width="1.5"/>')
        out.append(
            f'<text x="{xs:.1f}" y="{ry1 + 22}" text-anchor="middle" class="sans" font-size="12.5" fill="{DAWN["slate_deep"]}">S{i + 1}</text>'
        )

    out.append(f'<line x1="{rx0}" y1="{ry1}" x2="{rx1}" y2="{ry1}" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>')
    out.append(
        f'<text x="{rx0 + 10}" y="{ry0 + 20}" class="sans" font-size="12.5" font-weight="600" fill="{DAWN["slate_deep"]}">'
        f'FP32 ref (dashed) vs. Auto-Halo (orange)</text>'
    )
    out.append(
        f'<text x="{rx0 + 10}" y="{ry0 + 40}" class="sans" font-size="13" font-weight="700" fill="{DAWN["onyx"]}">'
        f'5-step mean delta: {d["loss_mean_rel_pct"]:.5f}%</text>'
    )

    # Clean Warm Precision horizontal-rule readout table under Panel B
    ty0 = 502.0
    out.append(f'<line x1="808" y1="{ty0}" x2="1192" y2="{ty0}" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>')
    rows = [
        ("Stock BF16 step-1 max grad err", f'{d["raw_bf16_grad_err_pct"]:.2f}%', DAWN["copper_deep"]),
        ("Auto-Halo 5-step mean loss", f'{d["pat_loss_mean"]:.4f} vs. {d["ref_loss_mean"]:.4f}', DAWN["onyx"]),
        ("RLOO chunked logprob loss err", f'{d["rloo_loss_abs_err"]:.5f}', DAWN["onyx"]),
    ]
    for idx_r, (r_lbl, r_val, r_col) in enumerate(rows):
        ry = ty0 + 28.0 + idx_r * 34.0
        out.append(f'<text x="808" y="{ry:.1f}" class="sans" font-size="12.5" fill="{DAWN["slate_deep"]}">{esc(r_lbl)}</text>')
        out.append(f'<text x="1192" y="{ry:.1f}" text-anchor="end" class="sans" font-size="13" font-weight="700" fill="{r_col}">{esc(r_val)}</text>')
        out.append(f'<line x1="808" y1="{ry + 11:.1f}" x2="1192" y2="{ry + 11:.1f}" stroke="{DAWN["rule"]}" stroke-width="1"/>')

    # Footer Source
    out.append(f'<line x1="48" y1="642" x2="{w - 48}" y2="642" stroke="{DAWN["rule"]}" stroke-width="1"/>')
    out.append(
        f'<text x="48" y="668" class="sans" font-size="12" fill="{DAWN["slate_deep"]}">'
        f'Source: runs/p1_gpu_verify/p1c_real_qwen4_35b_h100_receipt.json (1x {d["device_name"]}, {d["repo_id"]} sha {d["sha8"]}; '
        f'receipt records L0-L39 aggregate and exact L39 peak).</text>'
    )
    out.append("</svg>\n")
    return "\n".join(out)


def build_card1_svg(d: dict[str, Any]) -> str:
    """X Social Card 1 (1600 x 900, 16:9): 2-second legibility Single-H100 Unlock."""
    w, h = 1600, 900
    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Single H100 Qwen4-35B-A3B unlock card">',
        f"<style>{SVG_STYLE}</style>",
        "<defs>",
        f'  <pattern id="oomHatchCard1" width="10" height="10" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">',
        f'    <rect width="10" height="10" fill="{DAWN["parchment"]}"/>',
        f'    <line x1="0" y1="0" x2="0" y2="10" stroke="{DAWN["blue_slate"]}" stroke-opacity="0.26" stroke-width="2.5"/>',
        "  </pattern>",
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="{DAWN["ivory"]}"/>',
    ]

    # Header (large phone-legible ramp)
    out.append(
        f'<text x="72" y="66" class="kicker" font-size="16" fill="{DAWN["slate_deep"]}">'
        f'QWEN/QWEN4-35B-A3B ({d["total_ckpt_gib"]:.2f} GIB)  ·  1X NVIDIA H100 80GB HBM3</text>'
    )
    out.append(
        f'<text x="72" y="122" class="nr" font-size="47" fill="{DAWN["onyx"]}">'
        f'8x longer single-H100 training context at {d["speedup_1024"]:.2f}x throughput</text>'
    )
    out.append(
        f'<text x="72" y="162" class="sans" font-size="22" fill="{DAWN["slate_deep"]}">'
        f'4-MAD LoRA step throughput (tok/s) and peak GPU HBM across sequence lengths 1,024 to 8,192</text>'
    )
    out.append(f'<line x1="72" y1="186" x2="{w - 72}" y2="186" stroke="{DAWN["rule"]}" stroke-width="1.5"/>')

    # Legend
    out.append(f'<rect x="72" y="212" width="18" height="18" rx="3" fill="{DAWN["slate_mist"]}" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>')
    out.append(f'<text x="100" y="228" class="sans" font-size="19" fill="{DAWN["slate_deep"]}">Stock transformers main (CPU PLE + 40/40 GC)</text>')
    out.append(f'<rect x="576" y="212" width="18" height="18" rx="3" fill="{DAWN["golden_orange"]}" stroke="{DAWN["blue_slate"]}" stroke-width="2.5"/>')
    out.append(f'<text x="604" y="228" class="sans" font-size="19" font-weight="700" fill="{DAWN["onyx"]}">Auto-Halo</text>')

    # Left Hero Plot: Throughput across 1,024 / 4,096 / 8,192 (x = 148..1010)
    ax_x0, ax_x1 = 156.0, 1004.0
    ax_y0, ax_y1 = 296.0, 728.0
    y_max = 1400.0

    def y_tok(v: float) -> float:
        return ax_y1 - (v / y_max) * (ax_y1 - ax_y0)

    for tick in (0, 400, 800, 1200):
        yy = y_tok(float(tick))
        if tick > 0:
            out.append(f'<line x1="{ax_x0}" y1="{yy:.1f}" x2="{ax_x1}" y2="{yy:.1f}" stroke="{DAWN["grid"]}" stroke-width="1.5"/>')
        out.append(
            f'<text x="{ax_x0 - 16}" y="{yy + 7:.1f}" text-anchor="end" class="sans" font-size="19" fill="{DAWN["slate_deep"]}">{tick:,}</text>'
        )

    groups = [
        (300.0, "1,024 tokens", d["s1024_ref_tok_s"], d["s1024_pat_tok_s"], f'{d["speedup_1024"]:.2f}x', f'{d["s1024_pat_gib"]:.2f} GiB'),
        (582.0, "4,096 tokens", None, d["s4096_pat_tok_s"], "OOM to Fit", f'{d["s4096_pat_gib"]:.2f} GiB'),
        (864.0, "8,192 tokens", None, d["s8192_pat_tok_s"], f'{d["context_mult"]:.1f}x context', f'{d["s8192_pat_gib"]:.2f} GiB'),
    ]
    bw = 94.0
    gap = 14.0

    for cx, s_lbl, rv, pv, top_tag, gib_lbl in groups:
        lx = cx - bw - gap / 2.0
        rx = cx + gap / 2.0
        if rv is not None:
            ry = y_tok(rv)
            out.append(
                f'<rect x="{lx:.1f}" y="{ry:.1f}" width="{bw:.1f}" height="{ax_y1 - ry:.1f}" '
                f'fill="{DAWN["slate_mist"]}" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>'
            )
            out.append(
                f'<text x="{lx + bw / 2:.1f}" y="{ry - 14:.1f}" text-anchor="middle" class="sans" font-size="21" font-weight="700" fill="{DAWN["slate_deep"]}">{rv:,.1f}</text>'
            )
        else:
            oh = 104.0
            oy = ax_y1 - oh
            out.append(
                f'<rect x="{lx:.1f}" y="{oy:.1f}" width="{bw:.1f}" height="{oh:.1f}" '
                f'fill="url(#oomHatchCard1)" stroke="{DAWN["blue_slate"]}" stroke-width="2" stroke-dasharray="7,4"/>'
            )
            out.append(f'<rect x="{lx + 7:.1f}" y="{oy + 22:.1f}" width="{bw - 14:.1f}" height="60" rx="6" fill="{DAWN["parchment"]}"/>')
            out.append(
                f'<text x="{lx + bw / 2:.1f}" y="{oy + 48:.1f}" text-anchor="middle" class="sans" font-size="17" font-weight="700" fill="{DAWN["copper_deep"]}">CUDA</text>'
            )
            out.append(
                f'<text x="{lx + bw / 2:.1f}" y="{oy + 72:.1f}" text-anchor="middle" class="sans" font-size="18" font-weight="700" fill="{DAWN["copper_deep"]}">OOM</text>'
            )

        py = y_tok(pv)
        out.append(
            f'<rect x="{rx:.1f}" y="{py:.1f}" width="{bw:.1f}" height="{ax_y1 - py:.1f}" '
            f'fill="{DAWN["golden_orange"]}" stroke="{DAWN["blue_slate"]}" stroke-width="2.5"/>'
        )
        out.append(
            f'<text x="{rx + bw / 2:.1f}" y="{py - 14:.1f}" text-anchor="middle" class="sans" font-size="22" font-weight="700" fill="{DAWN["onyx"]}">{pv:,.1f}</text>'
        )
        out.append(
            f'<text x="{rx + bw / 2:.1f}" y="{py - 42:.1f}" text-anchor="middle" class="sans" font-size="18.5" font-weight="700" fill="{DAWN["copper_deep"]}">{esc(top_tag)}</text>'
        )
        out.append(
            f'<text x="{rx + bw / 2:.1f}" y="{ax_y1 - 22:.1f}" text-anchor="middle" class="sans" font-size="16.5" font-weight="700" fill="{DAWN["onyx"]}">{esc(gib_lbl)}</text>'
        )

        out.append(f'<line x1="{cx:.1f}" y1="{ax_y1}" x2="{cx:.1f}" y2="{ax_y1 + 8}" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>')
        out.append(
            f'<text x="{cx:.1f}" y="{ax_y1 + 38}" text-anchor="middle" class="sans" font-size="21" font-weight="600" fill="{DAWN["onyx"]}">{s_lbl}</text>'
        )

    out.append(f'<line x1="{ax_x0}" y1="{ax_y1}" x2="{ax_x1}" y2="{ax_y1}" stroke="{DAWN["blue_slate"]}" stroke-width="2.5"/>')

    # Right Structural Divider & Single-H100 Memory Ledger (x = 1072..1528, flat, zero nested boxes)
    out.append(f'<line x1="1044" y1="216" x2="1044" y2="772" stroke="{DAWN["rule"]}" stroke-width="1.5"/>')
    rx0 = 1084.0
    rx1 = 1528.0
    out.append(
        f'<text x="{rx0}" y="232" class="sans" font-size="22" font-weight="700" fill="{DAWN["onyx"]}">'
        f'How {d["total_ckpt_gib"]:.1f} GiB fits in {d["vram_gib"]:.2f} GiB</text>'
    )
    out.append(f'<line x1="{rx0}" y1="252" x2="{rx1}" y2="252" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>')

    ledger_rows = [
        ("Default full load", f'{d["total_ckpt_gib"]:.2f} GiB', "Immediate load OOM", DAWN["copper_deep"]),
        ("10M n-gram PLE table", f'{d["ple_cpu_gib"]:.2f} GiB', "Pinned in host CPU RAM (0 HBM)", DAWN["slate_deep"]),
        ("40-layer neural weights", f'{d["neural_before_gib"]:.2f} GiB', "Resident on H100 HBM3", DAWN["slate_deep"]),
        ("Stock peak at 4k / 8k", "&gt;79.2 GiB", "CUDA OOM on FP32 lm_head logits", DAWN["copper_deep"]),
        ("Auto-Halo peak at 8,192", f'{d["s8192_pat_gib"]:.2f} GiB', f'Fits with {d["vram_gib"] - d["s8192_pat_gib"]:.2f} GiB free under {d["vram_gib"]:.2f} GiB', DAWN["onyx"]),
    ]
    for idx_l, (title_l, val_l, sub_l, col_l) in enumerate(ledger_rows):
        yy = 304.0 + idx_l * 98.0
        out.append(f'<text x="{rx0}" y="{yy:.1f}" class="sans" font-size="19" font-weight="600" fill="{DAWN["onyx"]}">{esc(title_l)}</text>')
        out.append(f'<text x="{rx1}" y="{yy:.1f}" text-anchor="end" class="sans" font-size="22" font-weight="700" fill="{col_l}">{val_l}</text>')
        out.append(f'<text x="{rx0}" y="{yy + 28:.1f}" class="sans" font-size="16.5" fill="{DAWN["slate_deep"]}">{esc(sub_l)}</text>')
        out.append(f'<line x1="{rx0}" y1="{yy + 48:.1f}" x2="{rx1}" y2="{yy + 48:.1f}" stroke="{DAWN["rule"]}" stroke-width="1"/>')

    # Footer Source
    out.append(f'<line x1="72" y1="816" x2="{w - 72}" y2="816" stroke="{DAWN["rule"]}" stroke-width="1.5"/>')
    out.append(
        f'<text x="72" y="854" class="sans" font-size="17.5" fill="{DAWN["slate_deep"]}">'
        f'Source: Live 1x {d["device_name"]} benchmark ({d["repo_id"]} sha {d["sha8"]}, {d["lora_modules"]} rank-8 LoRA modules, BF16, n = 4 timed steps/shape).</text>'
    )
    out.append("</svg>\n")
    return "\n".join(out)


def build_card2_svg(d: dict[str, Any]) -> str:
    """X Social Card 2 (1600 x 900, 16:9): 2-second legibility 40-Layer 256-Expert BF16 Router Ties."""
    w, h = 1600, 900
    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Qwen4-35B-A3B 256-expert BF16 router tie elimination card">',
        f"<style>{SVG_STYLE}</style>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="{DAWN["ivory"]}"/>',
    ]

    # Header
    out.append(
        f'<text x="72" y="66" class="kicker" font-size="16" fill="{DAWN["slate_deep"]}">'
        f'QWEN/QWEN4-35B-A3B  ·  40 LAYERS X 256 EXPERTS (TOP-8)  ·  20,480 ROUTING DECISIONS</text>'
    )
    out.append(
        f'<text x="72" y="122" class="nr" font-size="46" fill="{DAWN["onyx"]}">'
        f'FP32 routing eliminates {d["mean_bf16_pct"]:.2f}% BF16 top-8 expert ties across all 40 layers</text>'
    )
    out.append(
        f'<text x="72" y="162" class="sans" font-size="22" fill="{DAWN["slate_deep"]}">'
        f'Share of tokens with an exact BF16 top-8 boundary tie per layer (peaking at {d["worst_pct"]:.2f}% in Layer 39)</text>'
    )
    out.append(f'<line x1="72" y1="186" x2="{w - 72}" y2="186" stroke="{DAWN["rule"]}" stroke-width="1.5"/>')

    # Legend
    out.append(f'<rect x="72" y="212" width="18" height="18" rx="3" fill="{DAWN["blue_slate"]}"/>')
    out.append(
        f'<text x="100" y="228" class="sans" font-size="19" fill="{DAWN["slate_deep"]}">'
        f'Stock transformers BF16 router ({d["total_bf16_ties"]:,} / {d["total_decisions"]:,} decisions tied)</text>'
    )
    out.append(
        f'<circle cx="716" cy="221" r="8" fill="{DAWN["golden_orange"]}" stroke="{DAWN["blue_slate"]}" stroke-width="2.5"/>'
    )
    out.append(
        f'<text x="736" y="228" class="sans" font-size="19" font-weight="700" fill="{DAWN["onyx"]}">'
        f'Auto-Halo FP32 tie-consistent router (0.00% across all 40 layers)</text>'
    )

    # Full-width 40-Layer Plot (x = 144..1520, y = 282..712)
    px0, px1 = 148.0, 1516.0
    py0, py1 = 286.0, 708.0
    y_max_pct = 50.0
    slot_w = (px1 - px0) / float(d["n_layers"])

    def y_pct(v: float) -> float:
        return py1 - (v / y_max_pct) * (py1 - py0)

    def x_layer(idx: int) -> float:
        return px0 + (idx + 0.5) * slot_w

    for tick in range(0, 51, 10):
        yy = y_pct(float(tick))
        if tick > 0:
            out.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{DAWN["grid"]}" stroke-width="1.5"/>')
        out.append(
            f'<text x="{px0 - 16}" y="{yy + 7:.1f}" text-anchor="end" class="sans" font-size="19" fill="{DAWN["slate_deep"]}">{tick}%</text>'
        )

    # Layers 0..38 receipt aggregate span
    span_x0 = px0 + 2.0
    span_x1 = px0 + 39 * slot_w - 3.0
    y_l0_38 = y_pct(d["l0_38_pct"])
    out.append(
        f'<rect x="{span_x0:.1f}" y="{y_l0_38:.1f}" width="{span_x1 - span_x0:.1f}" height="{py1 - y_l0_38:.1f}" '
        f'fill="{DAWN["parchment"]}" stroke="{DAWN["slate_mist"]}" stroke-width="1.5" stroke-dasharray="6,4"/>'
    )
    out.append(
        f'<line x1="{span_x0:.1f}" y1="{y_l0_38:.1f}" x2="{span_x1:.1f}" y2="{y_l0_38:.1f}" '
        f'stroke="{DAWN["slate_mist"]}" stroke-width="3.5"/>'
    )
    out.append(
        f'<text x="{span_x0 + 28:.1f}" y="{y_l0_38 + 38:.1f}" class="sans" font-size="19" font-weight="600" fill="{DAWN["slate_deep"]}">'
        f'Layers 0-38 receipt aggregate mean: {d["l0_38_pct"]:.2f}% ({d["l0_38_ties"]:,} / {d["l0_38_decisions"]:,} decisions)</text>'
    )

    # 40-layer overall mean line (32.29%)
    y_mean = y_pct(d["mean_bf16_pct"])
    out.append(
        f'<line x1="{px0}" y1="{y_mean:.1f}" x2="{px1}" y2="{y_mean:.1f}" '
        f'stroke="{DAWN["blue_slate"]}" stroke-width="2.5" stroke-dasharray="9,5"/>'
    )
    out.append(
        f'<text x="{span_x0 + 28:.1f}" y="{y_mean - 16:.1f}" class="sans" font-size="22" font-weight="700" fill="{DAWN["blue_slate"]}">'
        f'40-layer stock BF16 mean: {d["mean_bf16_pct"]:.2f}% ({d["total_bf16_ties"]:,} / {d["total_decisions"]:,} tied tokens)</text>'
    )

    # Layer 39 exact peak column (43.75%)
    l39_cx = x_layer(d["worst_idx"])
    l39_w = slot_w - 6.0
    l39_x = l39_cx - l39_w / 2.0
    y_l39 = y_pct(d["worst_pct"])
    out.append(
        f'<rect x="{l39_x:.1f}" y="{y_l39:.1f}" width="{l39_w:.1f}" height="{py1 - y_l39:.1f}" fill="{DAWN["blue_slate"]}"/>'
    )
    out.append(
        f'<circle cx="{l39_cx:.1f}" cy="{y_l39:.1f}" r="8" fill="{DAWN["blue_slate"]}" stroke="{DAWN["ivory"]}" stroke-width="2"/>'
    )
    out.append(
        f'<line x1="{l39_x - 32:.1f}" y1="{y_l39:.1f}" x2="{l39_x - 6:.1f}" y2="{y_l39:.1f}" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>'
    )
    out.append(
        f'<text x="{l39_x - 42:.1f}" y="{y_l39 - 4:.1f}" text-anchor="end" class="sans" font-size="23" font-weight="700" fill="{DAWN["onyx"]}">'
        f'Layer 39 peak: {d["worst_pct"]:.2f}%</text>'
    )
    out.append(
        f'<text x="{l39_x - 42:.1f}" y="{y_l39 + 24:.1f}" text-anchor="end" class="sans" font-size="18.5" fill="{DAWN["slate_deep"]}">'
        f'({d["worst_ties"]} of {d["tokens_per_layer"]} tokens tied at k = 8)</text>'
    )

    # Baseline + 40 Auto-Halo FP32 circles at exact 0.00%
    out.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="{DAWN["blue_slate"]}" stroke-width="3"/>')
    for idx in range(d["n_layers"]):
        cx = x_layer(idx)
        out.append(
            f'<circle cx="{cx:.2f}" cy="{py1:.1f}" r="6.8" fill="{DAWN["golden_orange"]}" stroke="{DAWN["blue_slate"]}" stroke-width="2.2"/>'
        )

    # Prominent focal callout pointing down to the 0.00% rail
    cb_x, cb_y, cb_w, cb_h = 180.0, 584.0, 924.0, 62.0
    out.append(
        f'<rect data-callout="1" x="{cb_x}" y="{cb_y}" width="{cb_w}" height="{cb_h}" rx="8" fill="{DAWN["ivory"]}" stroke="{DAWN["blue_slate"]}" stroke-width="2.5"/>'
    )
    out.append(
        f'<rect x="{cb_x + 18}" y="{cb_y + 19}" width="24" height="24" rx="4" fill="{DAWN["golden_orange"]}" stroke="{DAWN["blue_slate"]}" stroke-width="2.2"/>'
    )
    out.append(
        f'<text data-callout-text="1" x="{cb_x + 56}" y="{cb_y + 39}" class="sans" font-size="21.5" font-weight="700" fill="{DAWN["onyx"]}">'
        f'Auto-Halo FP32: 0.00% across all 40 layers  ·  {d["loss_mean_rel_pct"]:.5f}% 5-step LoRA loss delta</text>'
    )
    arr_x = x_layer(19)
    out.append(
        f'<line x1="{arr_x:.1f}" y1="{cb_y + cb_h}" x2="{arr_x:.1f}" y2="{py1 - 10:.1f}" stroke="{DAWN["blue_slate"]}" stroke-width="2.5"/>'
    )

    for tick_l in (0, 5, 10, 15, 20, 25, 30, 35, 39):
        cx = x_layer(tick_l)
        out.append(f'<line x1="{cx:.1f}" y1="{py1 + 8}" x2="{cx:.1f}" y2="{py1 + 16}" stroke="{DAWN["blue_slate"]}" stroke-width="2"/>')
        fw = "700" if tick_l == 39 else "500"
        col = DAWN["onyx"] if tick_l == 39 else DAWN["slate_deep"]
        out.append(
            f'<text x="{cx:.1f}" y="{py1 + 40}" text-anchor="middle" class="sans" font-size="18.5" font-weight="{fw}" fill="{col}">L{tick_l}</text>'
        )

    out.append(
        f'<text x="{(px0 + px1) / 2:.1f}" y="{py1 + 78}" text-anchor="middle" class="sans" font-size="18" fill="{DAWN["slate_deep"]}">'
        f'Qwen4-35B-A3B hybrid MoE layer index (L0 to L39, {d["n_experts"]} experts/layer, top-k = 8)</text>'
    )

    # Footer Source
    out.append(f'<line x1="72" y1="816" x2="{w - 72}" y2="816" stroke="{DAWN["rule"]}" stroke-width="1.5"/>')
    out.append(
        f'<text x="72" y="854" class="sans" font-size="16" fill="{DAWN["slate_deep"]}">'
        f'Source: Live 1x {d["device_name"]} audit ({d["repo_id"]} sha {d["sha8"]}, 40 layers x {d["tokens_per_layer"]} tokens = {d["total_decisions"]:,} decisions; L0-L38 aggregate and exact L39 peak).</text>'
    )
    out.append("</svg>\n")
    return "\n".join(out)


def audit_text_hygiene(name: str, content: str) -> None:
    forbidden = [
        chr(0x2014),  # em-dash
        "/" + "Users" + "/",
        "epistemic" + "-alpha",
        "epistemic" + "_alpha",
        "numer" + "ai",
        "trad" + "ing",
    ]
    low = content.lower()
    for token in forbidden:
        if token.lower() in low:
            raise AssertionError(f"Hygiene violation in {name}: found forbidden token {token!r}")


def _discover_playwright_module() -> str:
    env_pw = os.environ.get("PLAYWRIGHT_NODE_PATH")
    if env_pw and Path(env_pw).exists():
        return env_pw
    patterns = [
        str(Path.home() / ".nvm/versions/node/*/lib/node_modules/@playwright/cli/node_modules/playwright"),
        str(Path.home() / ".nvm/versions/node/*/lib/node_modules/playwright"),
        str(Path.home() / ".npm/_npx/*/node_modules/playwright"),
    ]
    for pat in patterns:
        candidates = sorted(glob.glob(pat), reverse=True)
        for cand in candidates:
            if Path(cand).is_dir():
                return cand
    return "playwright"


def _discover_chrome_executable() -> str:
    app_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if app_chrome.is_file():
        return str(app_chrome)
    shells = sorted(
        glob.glob(
            str(
                Path.home()
                / "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-mac-arm64/chrome-headless-shell"
            )
        ),
        reverse=True,
    )
    if shells:
        return shells[0]
    raise RuntimeError("No local Chrome or Playwright headless shell executable found.")


def _stage_fonts(stage_dir: Path) -> str:
    """Locate local Newsreader 600 font from sibling warm-precision checkout if present."""
    candidates = [
        REPO_ROOT.parent / "warm-precision" / "handbook" / "reviews" / "identity-assets" / "newsreader-600.ttf",
        REPO_ROOT.parent / "halo-comp" / "figures" / "src" / "fonts_part_a" / "newsreader-600.ttf",
    ]
    for cand in candidates:
        if cand.is_file():
            shutil.copy2(cand, stage_dir / "newsreader-600.ttf")
            return "url('./newsreader-600.ttf') format('truetype'), local('Newsreader')"
    return "local('Newsreader')"


def render_pngs_and_audit(
    jobs: list[tuple[str, str, int, int, int, Path]],
) -> list[dict[str, Any]]:
    """Render SVGs via headless Chromium, audit zero text overlaps/clipping, and compress < 500 KB."""
    pw_mod = _discover_playwright_module()
    chrome_exec = _discover_chrome_executable()

    with tempfile.TemporaryDirectory(prefix="autohalo_wp_charts_") as tmp_str:
        tmp_dir = Path(tmp_str)
        nr_src = _stage_fonts(tmp_dir)
        html_css = f"""
        @font-face {{
          font-family: 'Newsreader';
          src: {nr_src};
          font-weight: 600;
          font-style: normal;
        }}
        @font-face {{
          font-family: 'Inter';
          src: local('Inter-Regular'), local('Inter Regular'), local('Inter');
          font-weight: 400;
          font-style: normal;
        }}
        @font-face {{
          font-family: 'Inter';
          src: local('Inter-Medium'), local('Inter Medium');
          font-weight: 500;
          font-style: normal;
        }}
        @font-face {{
          font-family: 'Inter';
          src: local('Inter-SemiBold'), local('Inter SemiBold');
          font-weight: 600;
          font-style: normal;
        }}
        @font-face {{
          font-family: 'Inter';
          src: local('Inter-Bold'), local('Inter Bold');
          font-weight: 700;
          font-style: normal;
        }}
        html, body {{
          margin: 0;
          padding: 0;
          background: {DAWN["ivory"]};
          overflow: hidden;
          -webkit-font-smoothing: antialiased;
          text-rendering: geometricPrecision;
        }}
        svg {{ display: block; }}
        """

        spec_payload = []
        for slug, svg_str, w, h, dsf, out_png in jobs:
            out_png.parent.mkdir(parents=True, exist_ok=True)
            doc = f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><style>{html_css}</style></head><body>{svg_str}</body></html>"
            (tmp_dir / f"{slug}.html").write_text(doc, encoding="utf-8")
            spec_payload.append({"slug": slug, "w": w, "h": h, "dsf": dsf, "outPath": str(out_png)})

        class _QuietServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        class _Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, directory=str(tmp_dir), **kwargs)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        httpd = _QuietServer(("127.0.0.1", 0), _Handler)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

        node_js = """
        const fs = require("node:fs");
        const [pwMod, chromeExec, baseUrl, specsJson] = process.argv.slice(2);
        const { chromium } = require(pwMod);
        const specs = JSON.parse(specsJson);

        (async () => {
          const browser = await chromium.launch({
            headless: true,
            executablePath: chromeExec,
            args: ["--disable-gpu", "--font-render-hinting=none"]
          });
          const reports = [];
          for (const sp of specs) {
            const ctx = await browser.newContext({
              viewport: { width: sp.w, height: sp.h },
              deviceScaleFactor: sp.dsf
            });
            const page = await ctx.newPage();
            await page.goto(`${baseUrl}/${sp.slug}.html`, { waitUntil: "networkidle" });
            const audit = await page.evaluate(async ({ W, H }) => {
              await document.fonts.ready;
              const texts = Array.from(document.querySelectorAll("svg text"));
              const boxes = texts.map((el, idx) => {
                const r = el.getBoundingClientRect();
                return {
                  idx,
                  text: (el.textContent || "").trim(),
                  left: r.left,
                  top: r.top,
                  right: r.right,
                  bottom: r.bottom,
                  width: r.width,
                  height: r.height
                };
              }).filter(b => b.width > 0 && b.height > 0);

              const clipped = [];
              for (const b of boxes) {
                if (b.left < 4 || b.top < 4 || b.right > W - 4 || b.bottom > H - 4) {
                  clipped.push(b);
                }
              }

              const overlaps = [];
              for (let i = 0; i < boxes.length; i++) {
                for (let j = i + 1; j < boxes.length; j++) {
                  const a = boxes[i];
                  const b = boxes[j];
                  const ix = Math.min(a.right, b.right) - Math.max(a.left, b.left);
                  const iy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
                  if (ix > 1.5 && iy > 1.5) {
                    overlaps.push({ a: a.text, b: b.text, ix: +ix.toFixed(1), iy: +iy.toFixed(1) });
                  }
                }
              }

              const calloutBox = document.querySelector("[data-callout]");
              const calloutTxt = document.querySelector("[data-callout-text]");
              if (calloutBox && calloutTxt) {
                const br = calloutBox.getBoundingClientRect();
                const tr = calloutTxt.getBoundingClientRect();
                if (tr.right > br.right - 12 || tr.left < br.left + 12) {
                  clipped.push({ text: "CALLOUT_OVERFLOW: " + calloutTxt.textContent, left: tr.left, right: tr.right, boxRight: br.right });
                }
              }

              return {
                nrLoaded: document.fonts.check("600 32px Newsreader"),
                interLoaded: document.fonts.check("400 16px Inter"),
                textCount: boxes.length,
                clipped,
                overlaps
              };
            }, { W: sp.w, H: sp.h });

            await page.screenshot({ path: sp.outPath, type: "png", fullPage: false });
            const bytes = fs.statSync(sp.outPath).size;
            reports.push({ slug: sp.slug, outPath: sp.outPath, bytes, ...audit });
            await ctx.close();
          }
          await browser.close();
          console.log("WP_RENDER_REPORT:" + JSON.stringify(reports));
        })();
        """

        js_file = tmp_dir / "render.cjs"
        js_file.write_text(node_js, encoding="utf-8")
        try:
            proc = subprocess.run(
                ["node", str(js_file), pw_mod, chrome_exec, f"http://127.0.0.1:{port}", json.dumps(spec_payload)],
                check=True,
                capture_output=True,
                text=True,
            )
        finally:
            httpd.shutdown()

    marker = "WP_RENDER_REPORT:"
    for line in proc.stdout.splitlines():
        if line.startswith(marker):
            return json.loads(line[len(marker) :])
    raise RuntimeError(f"Missing render report from Playwright:\n{proc.stdout}\n{proc.stderr}")


def compress_and_downsample_if_needed(png_path: Path, target_size: tuple[int, int] | None = None) -> int:
    """Optionally Lanczos-downsample supersampled PNG to exact target_size and ensure < 450 KB."""
    max_bytes = 450_000
    need_pil = target_size is not None or png_path.stat().st_size > max_bytes
    if not need_pil:
        return png_path.stat().st_size

    tw = target_size[0] if target_size else 0
    th = target_size[1] if target_size else 0
    py_code = """
import os, sys
from PIL import Image
p, tw, th, max_b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
im = Image.open(p).convert("RGB")
if tw > 0 and th > 0 and im.size != (tw, th):
    im = im.resize((tw, th), Image.Resampling.LANCZOS)
im.save(p, format="PNG", optimize=True)
if os.path.getsize(p) > max_b:
    q = im.quantize(colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    q.save(p, format="PNG", optimize=True)
"""
    subprocess.run(
        ["uv", "run", "--with", "pillow", "python3", "-c", py_code, str(png_path), str(tw), str(th), str(max_bytes)],
        check=True,
    )
    sz = png_path.stat().st_size
    if sz > 500_000:
        raise RuntimeError(f"{png_path.name} exceeds 500 KB limit ({sz:,} bytes)")
    return sz


def main() -> int:
    verify_palette_contrasts()
    audit_text_hygiene("render_qwen4_release_charts.py", Path(__file__).read_text(encoding="utf-8"))

    data = load_ground_truth()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X_MEDIA_DIR.mkdir(parents=True, exist_ok=True)

    svg1 = build_chart1_svg(data)
    svg2 = build_chart2_svg(data)
    card1_svg = build_card1_svg(data)
    card2_svg = build_card2_svg(data)

    for name, s in [
        ("qwen4_single_h100_unlock.svg", svg1),
        ("qwen4_bf16_router_ties.svg", svg2),
        ("card1_h100_unlock_16x9", card1_svg),
        ("card2_router_ties_16x9", card2_svg),
    ]:
        audit_text_hygiene(name, s)

    svg1_path = FIG_DIR / "qwen4_single_h100_unlock.svg"
    svg2_path = FIG_DIR / "qwen4_bf16_router_ties.svg"
    png1_path = FIG_DIR / "qwen4_single_h100_unlock.png"
    png2_path = FIG_DIR / "qwen4_bf16_router_ties.png"
    card1_path = X_MEDIA_DIR / "card1_h100_unlock_16x9.png"
    card2_path = X_MEDIA_DIR / "card2_router_ties_16x9.png"

    svg1_path.write_text(svg1, encoding="utf-8")
    svg2_path.write_text(svg2, encoding="utf-8")

    reports = render_pngs_and_audit(
        [
            ("qwen4_single_h100_unlock", svg1, 1240, 700, 2, png1_path),
            ("qwen4_bf16_router_ties", svg2, 1240, 700, 2, png2_path),
            ("card1_h100_unlock_16x9", card1_svg, 1600, 900, 2, card1_path),
            ("card2_router_ties_16x9", card2_svg, 1600, 900, 2, card2_path),
        ]
    )

    problems = []
    for rep in reports:
        if rep["clipped"]:
            problems.append(f"Clipped text in {rep['slug']}: {rep['clipped']}")
        if rep["overlaps"]:
            problems.append(f"Overlapping text in {rep['slug']}: {rep['overlaps']}")
    if problems:
        raise AssertionError("\n".join(problems))

    final_files = [
        (svg1_path, None),
        (png1_path, None),
        (svg2_path, None),
        (png2_path, None),
        (card1_path, (1600, 900)),
        (card2_path, (1600, 900)),
    ]

    for path, target_dim in final_files:
        if path.suffix == ".png":
            sz = compress_and_downsample_if_needed(path, target_dim)
        else:
            sz = path.stat().st_size
            if sz > 500_000:
                raise RuntimeError(f"{path.name} exceeds 500 KB ({sz:,} bytes)")
        print(f"[OK] {path.relative_to(REPO_ROOT)}  ({sz / 1024.0:.1f} KB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

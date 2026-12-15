"""Unit tests for Auto-Halo's permanent `$0.00` Pre-Launch GPU Vetter (`preflight_vet.py`)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from autohalo.patches.inkling2_loop import INKLING2_DEFAULT_MODEL_ID
from autohalo.patches.qwen4_moe import DEFAULT_PRIMARY_MODEL_ID, SelectiveGCPlanner
from autohalo.preflight_vet import (
    evaluate_analytical_peak_hbm_budget,
    run_post_warmup_gc_survival_check,
    run_preflight_gpu_vet,
    scan_worker_script_for_gpu_traps,
    to_json_safe,
    validate_json_and_checkpoint_gate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_selective_gc_planner_preserves_explicit_full_gc_on_short_warmup() -> None:
    """Regression test for `#80`: a `[1, 128]`/`[1, 256]` warm-up must NEVER disable explicit full GC."""
    layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(40)])
    for layer in layers:
        layer.gradient_checkpointing = True  # type: ignore[attr-defined]

    planner = SelectiveGCPlanner(
        vram_budget_bytes=79 * (1024**3),
        static_resident_bytes=65 * (1024**3),
        num_layers=40,
        hidden_size=2048,
        num_streams=4,
    )
    assert planner.respect_explicit_full_gc is True
    assert planner.min_planning_seq_len == 2048

    plan_128 = planner.apply_to_layers(layers, batch_size=1, seq_len=128)
    assert plan_128.num_checkpointed_layers == 40
    assert all(bool(getattr(ly, "gradient_checkpointing", False)) for ly in layers)

    plan_256 = planner.apply_to_layers(layers, batch_size=1, seq_len=256)
    assert plan_256.num_checkpointed_layers == 40
    assert all(bool(getattr(ly, "gradient_checkpointing", False)) for ly in layers)


@pytest.mark.parametrize("arch", ["qwen4_moe", "inkling2_loop"])
def test_gate1_gc_survival_passes_default_and_catches_unsafe_planner(arch: str) -> None:
    ok_rep = run_post_warmup_gc_survival_check(arch=arch, warmup_seq_len=128, step_seq_len=1024)
    assert ok_rep.passed is True, ok_rep.reason
    assert ok_rep.gc_on_after_patch == ok_rep.num_layers
    assert ok_rep.gc_on_after_warmup == ok_rep.num_layers
    assert ok_rep.gc_on_after_step == ok_rep.num_layers
    assert ok_rep.gc_on_after_rloo_helper == ok_rep.num_layers
    assert ok_rep.finite_loss is True
    assert ok_rep.nonzero_lora_grads > 0

    # Proving the vetter genuinely catches `#80` when both guards are disabled on a tiny 2-layer model
    bad_rep = run_post_warmup_gc_survival_check(
        arch=arch,
        warmup_seq_len=128,
        step_seq_len=1024,
        respect_explicit_full_gc=False,
        min_planning_seq_len=0,
    )
    assert bad_rep.passed is False
    assert bad_rep.gc_on_after_warmup == 0


def test_gate2_analytical_hbm_budget_passes_valid_and_rejects_oom_configs() -> None:
    # Qwen4-35B-A3B on 1x H100 80GB (79.179 GiB): S=4096 with chunked CE + full GC passes; S=16384 fails
    q4_4k = evaluate_analytical_peak_hbm_budget(
        DEFAULT_PRIMARY_MODEL_ID,
        vram_gib=79.179,
        max_seq_len=4096,
        micro_batch_size=1,
        use_chunked_ce=True,
    )
    assert q4_4k.passed is True, q4_4k.reason
    assert q4_4k.utilization_ratio <= 0.92

    q4_16k = evaluate_analytical_peak_hbm_budget(
        DEFAULT_PRIMARY_MODEL_ID,
        vram_gib=79.179,
        max_seq_len=16384,
        micro_batch_size=1,
        use_chunked_ce=True,
    )
    assert q4_16k.passed is False
    assert q4_16k.utilization_ratio > 0.92

    # Inkling-2-Mini (52.8 GiB static) on 1x H100 80GB: S=4096 and S=8192 with chunked CE pass; unchunked or S=16384 fails
    ink_4k = evaluate_analytical_peak_hbm_budget(
        INKLING2_DEFAULT_MODEL_ID,
        vram_gib=79.179,
        max_seq_len=4096,
        micro_batch_size=1,
        use_chunked_ce=True,
    )
    assert ink_4k.passed is True, ink_4k.reason

    ink_8k = evaluate_analytical_peak_hbm_budget(
        INKLING2_DEFAULT_MODEL_ID,
        vram_gib=79.179,
        max_seq_len=8192,
        micro_batch_size=1,
        use_chunked_ce=True,
    )
    assert ink_8k.passed is True, ink_8k.reason

    ink_8k_unchunked = evaluate_analytical_peak_hbm_budget(
        INKLING2_DEFAULT_MODEL_ID,
        vram_gib=79.179,
        max_seq_len=8192,
        micro_batch_size=1,
        use_chunked_ce=False,
    )
    assert ink_8k_unchunked.passed is False

    ink_16k = evaluate_analytical_peak_hbm_budget(
        INKLING2_DEFAULT_MODEL_ID,
        vram_gib=79.179,
        max_seq_len=16384,
        micro_batch_size=1,
        use_chunked_ce=True,
    )
    assert ink_16k.passed is False


def test_gate3_json_serialization_and_script_trap_detection(tmp_path: Path) -> None:
    ok_gate = validate_json_and_checkpoint_gate()
    assert ok_gate.passed is True
    assert ok_gate.json_roundtrip_ok is True

    # Non-finite NaN must fail strict JSON gate
    nan_gate = validate_json_and_checkpoint_gate(sample_payload={"loss": float("nan")})
    assert nan_gate.passed is False
    assert nan_gate.json_roundtrip_ok is False

    # Identical-token MoE warm-up trap (`#79`) must be caught statically
    bad_script = tmp_path / "bad_worker.py"
    bad_script.write_text(
        "import torch\nwarm_ids = torch.full((1, 256), 16, dtype=torch.long)\n",
        encoding="utf-8",
    )
    traps = scan_worker_script_for_gpu_traps(bad_script)
    assert any(t["code"] == "TRAP_IDENTICAL_TOKEN_MOE_WARMUP" for t in traps)

    bad_gate = validate_json_and_checkpoint_gate(script_path=bad_script)
    assert bad_gate.passed is False

    # Clean diverse-token warm-up script passes
    good_script = tmp_path / "good_worker.py"
    good_script.write_text(
        "import torch\nwarm_ids = (torch.arange(256, dtype=torch.long) + 16).unsqueeze(0)\n",
        encoding="utf-8",
    )
    good_gate = validate_json_and_checkpoint_gate(script_path=good_script)
    assert good_gate.passed is True

    # Verify `to_json_safe` converts Path and 0-d torch.Tensor cleanly
    converted = to_json_safe({"p": Path("runs/test.json"), "t": torch.tensor(3.5)})
    assert converted == {"p": "runs/test.json", "t": 3.5}


def test_preflight_gpu_vet_cli_exit_codes_and_remote_launch_wiring() -> None:
    vet_cli = REPO_ROOT / "scripts" / "preflight_gpu_vet.py"
    for model_id in (DEFAULT_PRIMARY_MODEL_ID, INKLING2_DEFAULT_MODEL_ID):
        proc = subprocess.run(
            [
                sys.executable,
                str(vet_cli),
                "--model",
                model_id,
                "--backend",
                "gcp-vertex-spot-h100-1g",
                "--max-seq-len",
                "4096",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        assert payload["passed"] is True
        assert payload["gc_survival"]["passed"] is True
        assert payload["hbm_budget"]["passed"] is True
        assert payload["json_and_script"]["passed"] is True

    # Impossible 32k context on 80 GB H100 must exit non-zero
    fail_proc = subprocess.run(
        [
            sys.executable,
            str(vet_cli),
            "--model",
            INKLING2_DEFAULT_MODEL_ID,
            "--vram-gib",
            "79.179",
            "--max-seq-len",
            "32768",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_proc.returncode == 1
    fail_payload = json.loads(fail_proc.stdout)
    assert fail_payload["passed"] is False
    assert fail_payload["hbm_budget"]["passed"] is False

    # Verify `remote_launch.sh` wires `preflight_gpu_vet.py` before dispatch
    launcher_txt = (REPO_ROOT / "scripts" / "remote_launch.sh").read_text(encoding="utf-8")
    assert "preflight_gpu_vet.py" in launcher_txt

    # Programmatic orchestrator sanity
    rep = run_preflight_gpu_vet(model_id=INKLING2_DEFAULT_MODEL_ID, vram_gib=79.179, max_seq_len=4096)
    assert rep.passed is True

"""Unit tests for 2-GPU 160 GB pipeline sharding, 180 GB full-resident mode, and 64k long-context runner."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

from autohalo.patches.hf_qwen4_35b import (
    QWEN4_DEFAULT_LORA_TARGETS,
    apply_hf_qwen4_35b_patches,
    build_qwen4_balanced_2gpu_device_map,
    build_qwen4_cpu_ple_device_map,
    compute_chunked_token_logprobs,
    install_hf_lora_adapters,
    install_qwen4_pipeline_device_bridges,
)
from autohalo.preflight_vet import evaluate_analytical_peak_hbm_budget, run_preflight_gpu_vet

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_balanced_2gpu_and_full_b200_device_maps() -> None:
    cfg = SimpleNamespace(
        num_hidden_layers=40,
        ple_layer_ids=[2],
        layer_types=["linear_attention" if (i + 1) % 4 else "indexed_attention" for i in range(40)],
    )

    # 1. Balanced 2-GPU (160 GB) with CPU PLE offload
    dmap_2gpu = build_qwen4_balanced_2gpu_device_map(cfg, devices=("cuda:0", "cuda:1"), ple_device="cpu")
    assert dmap_2gpu["model.embed_tokens"] == "cuda:0"
    assert dmap_2gpu["model.rotary_emb"] == "cuda:0"
    assert dmap_2gpu["model.layers.0"] == "cuda:0"
    assert dmap_2gpu["model.layers.1.ple.ple_embedding.ngram_embedding"] == "cpu"
    assert dmap_2gpu["model.layers.1.linear_attn"] == "cuda:0"
    assert dmap_2gpu["model.layers.19"] == "cuda:0"
    assert dmap_2gpu["model.layers.20"] == "cuda:1"
    assert dmap_2gpu["model.layers.39"] == "cuda:1"
    assert dmap_2gpu["model.hyper_connection_mixer"] == "cuda:1"
    assert dmap_2gpu["lm_head"] == "cuda:1"

    # 2. Single 180 GB B200 full-HBM3e residency (`ple_device="cuda:0"`)
    dmap_b200 = build_qwen4_cpu_ple_device_map(cfg, target_device="cuda:0", ple_device="cuda:0")
    assert dmap_b200["model.layers.1"] == "cuda:0"
    assert all(v == "cuda:0" for v in dmap_b200.values())


def test_two_virtual_device_pipeline_bridge_zero_mismatches_and_exact_autograd() -> None:
    """Deterministic CPU two-virtual-device simulator proving zero cross-device mismatches.

    Simulates `embed_tokens + layers[0..1]` on virtual `cuda:0` and `layers[2..3] +
    hyper_connection_mixer + lm_head` on virtual `cuda:1` (with `ngram_embedding` on `cpu`).
    Every tensor entering a module is tagged with its current virtual device; if any tensor
    (`hidden_states`, `position_embeddings`, `attention_mask`, `conv_mask`, `ple_input_ids`)
    arrives on the wrong virtual device, the layer raises `RuntimeError` immediately!
    """
    tests_dir = str(REPO_ROOT / "tests")
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_p1_cuda_live_runner import _MockHfQwen4ForCausalLM

    torch.manual_seed(160)
    model = _MockHfQwen4ForCausalLM(
        vocab=256,
        hidden=32,
        inter=16,
        n_layers=4,
        n_experts=8,
        top_k=2,
        hc_count=4,
        hc_lowrank=8,
    ).to(torch.float32)

    install_hf_lora_adapters(model, target_leaf_names=QWEN4_DEFAULT_LORA_TARGETS, r=4, fused=True)
    for ly in model.model.layers:
        ly.gradient_checkpointing = True
    ctrl = apply_hf_qwen4_35b_patches(
        model,
        chunk_rows=16,
        max_tokens_per_dispatch=32,
        heavy_expert_token_cap=4,
        vram_budget_bytes=160 * (1024**3),
        static_resident_bytes=65 * (1024**3),
        respect_explicit_full_gc=True,
    )
    model.train()

    stage_of: dict[str, str] = {
        "model.embed_tokens": "v_cuda:0",
        "model.layers.0": "v_cuda:0",
        "model.layers.1": "v_cuda:0",
        "model.layers.2": "v_cuda:1",
        "model.layers.3": "v_cuda:1",
        "model.hyper_connection_mixer": "v_cuda:1",
        "lm_head": "v_cuda:1",
    }
    tensor_vdev: dict[int, str] = {}
    transitions: list[tuple[str, str, str]] = []

    def _tag_tree(obj: Any, dst_vdev: str, mod_name: str) -> Any:
        if isinstance(obj, torch.Tensor):
            prev = tensor_vdev.get(id(obj), "v_cuda:0")
            if prev != dst_vdev:
                transitions.append((mod_name, prev, dst_vdev))
            # Differentiable identity copy simulating cross-GPU `.to(dst)`
            moved = obj.clone() if obj.is_floating_point() else obj
            tensor_vdev[id(moved)] = dst_vdev
            return moved
        if isinstance(obj, tuple):
            return tuple(_tag_tree(x, dst_vdev, mod_name) for x in obj)
        if isinstance(obj, list):
            return [_tag_tree(x, dst_vdev, mod_name) for x in obj]
        if isinstance(obj, dict):
            return {k: _tag_tree(v, dst_vdev, mod_name) for k, v in obj.items()}
        return obj

    def _virtual_bridge(mod_name: str, _dev: torch.device, args: tuple[Any, ...], kwargs: dict[str, Any]):
        dst = stage_of[mod_name]
        return _tag_tree(args, dst, mod_name), _tag_tree(kwargs, dst, mod_name)

    bridge_info = install_qwen4_pipeline_device_bridges(
        model,
        force_install=True,
        transform_fn=_virtual_bridge,
    )
    assert bridge_info["installed"] is True
    assert "model.layers.2" in bridge_info["bridged_modules"]
    assert "model.hyper_connection_mixer" in bridge_info["bridged_modules"]

    # Register strict post-bridge device assertions on every layer boundary
    checked_layers: list[str] = []
    assert_handles = []
    for idx, ly in enumerate(model.model.layers):
        m_name = f"model.layers.{idx}"
        expected = stage_of[m_name]

        def _make_checker(name: str, exp_dev: str):
            def _check(_m: nn.Module, args: tuple[Any, ...]) -> None:
                for a in args:
                    if isinstance(a, torch.Tensor):
                        actual = tensor_vdev.get(id(a))
                        if actual != exp_dev:
                            raise RuntimeError(
                                f"Expected all tensors on {exp_dev} at {name}, found {actual}"
                            )
                checked_layers.append(name)

            return _check

        assert_handles.append(ly.register_forward_pre_hook(_make_checker(m_name, expected)))

    # Tag outputs of each layer with that layer's stage virtual device
    for idx, ly in enumerate(model.model.layers):
        out_dev = stage_of[f"model.layers.{idx}"]

        def _make_out_tag(dev_label: str):
            def _tag_out(_m: nn.Module, _inp: Any, out: Any) -> None:
                if isinstance(out, torch.Tensor):
                    tensor_vdev[id(out)] = dev_label

            return _tag_out

        assert_handles.append(ly.register_forward_hook(_make_out_tag(out_dev)))

    try:
        ids = torch.randint(0, 256, (1, 32))
        lbl = ids.clone()
        lbl[:, :16] = -100
        tensor_vdev[id(ids)] = "v_cuda:0"

        out = model(input_ids=ids, labels=lbl)
        assert out.loss is not None and torch.isfinite(out.loss)
        out.loss.backward()

        # Verify stage-0 -> stage-1 boundary crossing happened cleanly at layers[2] with 0 errors
        assert checked_layers == ["model.layers.0", "model.layers.1", "model.layers.2", "model.layers.3"]
        assert any(m == "model.layers.2" and src == "v_cuda:0" and dst == "v_cuda:1" for m, src, dst in transitions)

        # Verify gradients flowed cleanly across the virtual boundary back into stage-0 LoRA adapters!
        stage0_grads = [
            p.grad for n, p in model.named_parameters() if p.requires_grad and "layers.0." in n and p.grad is not None
        ]
        stage1_grads = [
            p.grad for n, p in model.named_parameters() if p.requires_grad and "layers.3." in n and p.grad is not None
        ]
        assert len(stage0_grads) > 0 and all(float(g.abs().max().item()) > 0.0 for g in stage0_grads)
        assert len(stage1_grads) > 0 and all(float(g.abs().max().item()) > 0.0 for g in stage1_grads)

        # Also verify chunked RLOO logprobs helper works across the 2-stage bridge
        model.zero_grad(set_to_none=True)
        lp, mask = compute_chunked_token_logprobs(model, ids, lbl, chunk_rows=16)
        (-lp[mask].mean()).backward()
        assert all(bool(ly.gradient_checkpointing) for ly in model.model.layers)
        assert ctrl.applied_summary["grouped_moe_layers"] == 4
    finally:
        for h in assert_handles:
            h.remove()


def test_p1d_longctx_160gb_runner_cpu_smoke_and_64k_autohalo_vet(tmp_path: Path) -> None:
    runner = REPO_ROOT / "scripts" / "p1d_qwen4_longctx_160gb_runner.py"
    out_json = tmp_path / "p1d_smoke.json"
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
    assert "===AUTOHALO_P1D_LONGCTX_SUMMARY_BEGIN===" in proc.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mode"] == "cpu_smoke_qwen4_longctx_verified"
    assert data["placement"]["gc_layers_after_warmup"] == 4
    assert data["placement"]["gc_layers_after_sweep"] == 4
    assert data["longctx_lora_convergence_proof"]["all_steps_finite"] is True
    assert data["longctx_lora_convergence_proof"]["loss_decreased"] is True

    # Verify analytical HBM budget at 32k and 64k on 160 GB (2x 80 GB) passes <= 92% ceiling
    b32 = evaluate_analytical_peak_hbm_budget("Qwen/Qwen4-35B-A3B", vram_gib=158.352, max_seq_len=32768)
    b64 = evaluate_analytical_peak_hbm_budget("Qwen/Qwen4-35B-A3B", vram_gib=158.352, max_seq_len=65536)
    assert b32.passed is True and b32.utilization_ratio < 0.70
    assert b64.passed is True and b64.utilization_ratio <= 0.92

    vet_rep = run_preflight_gpu_vet(
        model_id="Qwen/Qwen4-35B-A3B",
        vram_gib=158.352,
        max_seq_len=65536,
        script_path=runner,
    )
    assert vet_rep.passed is True
    assert vet_rep.json_and_script.script_traps == []


def test_saved_p1d_qwen4_longctx_160gb_receipt_integrity() -> None:
    """Verify the saved live `2x NVIDIA A100 80GB` (`160 GB`) `Qwen/Qwen4-35B-A3B` receipt."""
    receipt_path = REPO_ROOT / "runs" / "p1_gpu_verify" / "p1d_qwen4_longctx_160gb_receipt.json"
    assert receipt_path.exists(), f"Missing live P1d receipt: {receipt_path}"
    assert receipt_path.stat().st_size < 2 * 1024 * 1024

    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert data["mode"] == "live_cuda_qwen4_longctx_160gb_verified"
    assert data["tier1_static_audit"]["passed"] is True
    assert data["tier1_static_audit"]["violation_codes"] == []

    hw = data["hardware_provenance"]
    assert hw["cuda_available"] is True
    assert hw["cuda_device_count"] == 2
    assert hw["has_triton"] is True
    assert hw["total_cuda_vram_gib"] >= 158.0

    pl = data["placement"]
    assert pl["hf_repo_id"] == "Qwen/Qwen4-35B-A3B"
    assert pl["sharding_mode"] == "balanced_2gpu"
    assert pl["offload_ple_ngram_to_cpu"] is True
    assert pl["gc_layers_after_warmup"] == 40
    assert pl["gc_layers_after_sweep"] == 40
    assert pl["bridge_info"]["installed"] is True
    assert pl["bridge_info"]["unique_devices"] == ["cuda:0", "cuda:1"]

    ab = data["longctx_ab_benchmark"]
    assert ab["max_seq_len_stock_hf"] == 8192
    assert ab["max_seq_len_autohalo"] >= 32768
    assert ab["geomean_speedup_4mad"] >= 1.35
    assert 16384 in ab["oom_to_fit_unlocked_shapes"]
    assert 32768 in ab["oom_to_fit_unlocked_shapes"]
    assert ab["stock_hf_by_shape"]["16384"]["oom"] is True
    assert ab["stock_hf_by_shape"]["32768"]["oom"] is True
    assert ab["autohalo_by_shape"]["16384"]["oom"] is False
    assert ab["autohalo_by_shape"]["32768"]["oom"] is False
    assert ab["autohalo_by_shape"]["8192"]["peak_hbm_total_gib"] < ab["stock_hf_by_shape"]["8192"]["peak_hbm_total_gib"]

    conv = data["longctx_lora_convergence_proof"]
    assert conv["seq_len"] == 32768
    assert conv["steps"] == 3
    assert conv["all_steps_finite"] is True
    assert conv["loss_decreased"] is True
    assert len(conv["step_records"]) == 3
    assert conv["step_records"][-1]["loss"] < conv["step_records"][0]["loss"]

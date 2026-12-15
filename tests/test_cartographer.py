"""Unit tests for Stage-1 `BottleneckCartographer`."""

from __future__ import annotations

import torch

from autohalo.cartographer import BottleneckCartographer
from autohalo.patches.qwen4_moe import (
    Qwen4MoeConfig,
    Qwen4MoeForCausalLM,
    apply_qwen4_moe_patches,
)


def test_cartographer_profiles_live_unpatched_qwen4_moe() -> None:
    torch.manual_seed(19)
    cfg = Qwen4MoeConfig(
        vocab_size=2048,
        ngram_vocab_size=8192,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_experts=4,
        top_k=2,
        lora_r=4,
    )
    model = Qwen4MoeForCausalLM(cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    ids = torch.randint(0, cfg.vocab_size, (2, 48))
    labels = ids.clone()
    labels[:, :12] = -100

    cartographer = BottleneckCartographer(
        vocab_threshold=1024,
        min_alloc_bytes=16 * 1024,
        launch_burst_threshold=4,
    )
    report = cartographer.profile_step(
        model,
        lambda: model(input_ids=ids, labels=labels)["loss"],
        optimizer=opt,
    )

    assert len(report.ranked_findings) >= 4
    assert len(report.peak_allocations) >= 2
    assert len(report.copy_transpose_events) >= 1
    assert len(report.expert_loop_sites) >= 1
    assert len(report.launch_count_hotspots) >= 1

    recommended = {f.recommended_patch for f in report.ranked_findings}
    assert "SupervisedChunkedCrossEntropy" in recommended
    assert "PinnedCpuNgramOffload" in recommended
    assert "GroupedExpertMoEDispatch" in recommended
    assert "FusedInplaceLoraLinear" in recommended


def test_cartographer_ranks_32gb_fp32_logit_trace_and_clears_patched_ast() -> None:
    cartographer = BottleneckCartographer(vocab_threshold=32000)

    # Synthetic H200/B200 trace representing [32768, 248320] FP32 logit materialization (~32.55 GB)
    synthetic_events = [
        {
            "key": "aten::linear",
            "count": 1,
            "self_device_time_total": 41200.0,
            "self_device_memory_usage": 32768 * 248320 * 4,
            "input_shapes": [[32768, 3584], [248320, 3584]],
        },
        {
            "key": "aten::copy_",
            "count": 128,
            "self_device_time_total": 9400.0,
            "self_device_memory_usage": 256 * 1024 * 1024,
            "input_shapes": [[1, 32768, 4, 3584]],
        },
        {
            "key": "aten::_foreach_addcdiv_",
            "count": 64,
            "self_device_time_total": 1800.0,
        },
    ]
    rep = cartographer.ingest_profiler_events(synthetic_events)
    assert rep.max_single_tensor_bytes == 32768 * 248320 * 4
    assert rep.ranked_findings[0].recommended_patch == "SupervisedChunkedCrossEntropy"
    assert any(f.category == "copy_transpose_overhead" for f in rep.copy_transpose_events)
    assert any(f.category == "lora_optimizer_launch_explosion" for f in rep.launch_count_hotspots)

    # After applying patches, unfused LoRA & Python expert loop AST warnings clear
    cfg = Qwen4MoeConfig(vocab_size=512, ngram_vocab_size=512, hidden_size=32, intermediate_size=64)
    patched = Qwen4MoeForCausalLM(cfg)
    apply_qwen4_moe_patches(patched, enable_ngram_offload=True)
    post_findings = cartographer.inspect_module_ast(patched)
    post_categories = {f.category for f in post_findings}
    assert "python_loop_expert_dispatch" not in post_categories
    assert "lora_optimizer_launch_explosion" not in post_categories

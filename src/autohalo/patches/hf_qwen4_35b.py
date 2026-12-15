"""Public Hugging Face `Qwen/Qwen4-35B-A3B` Loader, Multi-GPU Sharding & Patch Module.

Supports:
  - Single `80 GB` / `141 GB` GPU with CPU PLE n-gram offload (`38.15 GiB` pinned on CPU).
  - Single `180 GB` B200 100% HBM3e-resident (`offload_ple_ngram=False`, `105.84 GiB` in VRAM).
  - Balanced 2-GPU `160 GB` (`2x H100 80GB` / `2x A100 80GB`) NVLink pipeline sharding
    (`device_map="balanced_2gpu"` or `multi_gpu=True`) unlocking `16k / 32k / 64k` LoRA training.
"""

from __future__ import annotations

from autohalo.patches.qwen4_moe import (
    DEFAULT_PRIMARY_MODEL_ID,
    QWEN4_35B_DEFAULT_REVISION,
    QWEN4_DEFAULT_LORA_TARGETS,
    FusedInplaceLoraLinear,
    FusedQwen4LowRankHyperConnection,
    GroupedQwen4PrepackedMoEDispatch,
    PatchedCausalLMOutput,
    Qwen4PatchController,
    Qwen4PinnedCpuNgramGather,
    SelectiveGCPlanner,
    SupervisedChunkedCrossEntropy,
    apply_hf_qwen4_35b_patches,
    audit_moe_router_tie_rates,
    build_qwen4_balanced_2gpu_device_map,
    build_qwen4_cpu_ple_device_map,
    compute_chunked_token_logprobs,
    compute_moe_router_topk,
    harden_hf_qwen4_moe_routers_fp32,
    install_hf_lora_adapters,
    install_qwen4_pipeline_device_bridges,
    load_hf_qwen4_35b_text_causal_lm,
    load_hf_qwen4_tokenizer,
    restore_hf_qwen4_moe_routers,
)

__all__ = [
    "DEFAULT_PRIMARY_MODEL_ID",
    "QWEN4_35B_DEFAULT_REVISION",
    "QWEN4_DEFAULT_LORA_TARGETS",
    "FusedInplaceLoraLinear",
    "FusedQwen4LowRankHyperConnection",
    "GroupedQwen4PrepackedMoEDispatch",
    "PatchedCausalLMOutput",
    "Qwen4PatchController",
    "Qwen4PinnedCpuNgramGather",
    "SelectiveGCPlanner",
    "SupervisedChunkedCrossEntropy",
    "apply_hf_qwen4_35b_patches",
    "audit_moe_router_tie_rates",
    "build_qwen4_balanced_2gpu_device_map",
    "build_qwen4_cpu_ple_device_map",
    "compute_chunked_token_logprobs",
    "compute_moe_router_topk",
    "harden_hf_qwen4_moe_routers_fp32",
    "install_hf_lora_adapters",
    "install_qwen4_pipeline_device_bridges",
    "load_hf_qwen4_35b_text_causal_lm",
    "load_hf_qwen4_tokenizer",
    "restore_hf_qwen4_moe_routers",
]

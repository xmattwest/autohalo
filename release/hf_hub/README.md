---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
library_name: transformers
tags:
  - qwen4
  - triton
  - kernels
  - moe
  - single-h100
  - memory-optimization
---

# Auto-Halo: Single-H100 Triton Kernels & 3-Tier Oracle for `Qwen/Qwen4-35B-A3B`

**Auto-Halo** (`xmattwest/autohalo-qwen4-kernels`) is a non-invasive post-load Triton kernel, memory-placement, and 3-tier anti-cheat verification package that makes the full **`55.52B`-parameter (`105.84 GiB`) `Qwen/Qwen4-35B-A3B`** checkpoint trainable on a **single `80 GB` NVIDIA H100** up to **`8,192` tokens** at **`6.41x` higher throughput** than stock `transformers`, while eliminating **`32.29%` (`6,614 / 20,480`) `BF16` `256`-expert router boundary ties**.

All patches apply **in-place after `from_pretrained()`** with **`100%` identical `state_dict()` keys** and zero checkpoint conversion.

---

## Verified Live GPU Results (`1x NVIDIA H100 80GB HBM3` & `1x A100 40GB`)

### 1. Real 40-Layer `Qwen/Qwen4-35B-A3B` (`sha=c93e56b8`, `55.52B` params) on `1x H100 80GB`

| Configuration | `S=1024` (`tok/s` / Peak HBM) | `S=4096` (`tok/s` / Peak HBM) | `S=8192` (`tok/s` / Peak HBM) | Max Context (`1x H100 80GB`) | `256`-Expert `k=8` Ties |
| :--- | :--- | :--- | :--- | :---: | :---: |
| Stock `transformers` `main` (CPU PLE + full GC) | `160.70 tok/s` (`69.34 GiB`) | **OOM** (`+3.79 GiB` logits) | **OOM** (`+7.58 GiB` logits) | `1,024` | `32.29%` (`6,614 / 20,480`, Layer 39: `43.75%`) |
| **Auto-Halo Patched** | **`1,030.70 tok/s` (`6.41x`)** (`70.09 GiB`) | **`1,219.60 tok/s`** (`69.60 GiB`) | **`1,162.09 tok/s`** (`73.66 GiB`) | **`8,192` (`8.0x` unlock)** | **`0.00%` (`0 / 20,480`)** |

- **Static HBM placement:** `35.04B` neural weights (`65.30 GiB`) on `cuda:0` + `20.48B` 10M n-gram PLE table (`38.15 GiB`) pinned strictly in host CPU RAM (`0` GPU HBM bytes; `36.88%` static HBM reduction vs `103.42 GiB` full-BF16 residency).
- **Multi-step optimization parity (`S=512`, `90` hybrid LoRA modules across `GatedDeltaNet` + `QSA` attention):** `100%` SHA-256 `batch_digests` match, **5-step AdamW `loss_mean` relative delta `8.656e-6` (`0.000866%`)**, and `compute_chunked_token_logprobs` RLOO helper matches `SupervisedChunkedCrossEntropy` to `0.0` loss diff (`0.00772` grad-norm rel diff).
- **2-GPU `160 GB` (`2x A100-SXM4-80GB`) Long-Context Pipeline (`device_map="balanced_2gpu"`):** **`1.41x` faster & `-23.4%` (`-23.51 GiB`) peak HBM** at `S=8192` (`cuda:1` `62.21 -> 38.47 GiB`, `-38.2%`), and **`4.0x` multi-GPU OOM-to-fit unlock (`8,192 -> 32,768` tokens, `32x` over stock 1-GPU `1k`)** fitting `16k` at `569.1 tok/s` (`89.04 GiB`) and **`32k` (`32,768` tokens) at `472.4 tok/s` in `114.78 GiB`** (`57.39 GiB/GPU`) with live 3-step `32k` AdamW LoRA convergence (`12.9069 -> 12.8127 -> 12.7560`).

![Single-H100 Qwen4-35B-A3B Throughput and Context Unlock](figures/qwen4_single_h100_unlock.png)

![Qwen4-35B-A3B 256-Expert BF16 Router Boundary Ties](figures/qwen4_bf16_router_ties.png)

### 2. Real 48-Layer `Qwen/Qwen3-30B-A3B` (`sha=ad44e777`, `30.54B` params) on `1x H100 80GB`

- **`3.04x` `4*MAD` geometric-mean speedup** across `S in {1024, 4096, 8192}` (`9.45x` at `S=1024`: `181.71 -> 1,717.97 tok/s`).
- **`19.52%` (`-14.59 GiB`) peak HBM reduction** at `S=8192` (`74.73 -> 60.14 GiB`).
- **`5.0x` single-GPU context unlock (`8,192 -> 40,960` full native `max_position_embeddings` in `69.24 GiB`)**.
- **`11.11% -> 0.00%`** `128`-expert `BF16` boundary ties and **`3,320 -> 0`** chunk-split routing flips; 5-step AdamW `loss_mean` delta **`8.916e-5` (`0.0089%`)**.

### 3. Complete 3-Tier CUDA Anti-Cheat Oracle (`1x A100-SXM4-40GB`, `FP32` Exactness)

- **Tier-1 `PencilWhipKernelAuditor`:** `0` violations across production patches; `10/10` seeded `KernelBench` reward-hacking cheats detected.
- **Tier-2 `HostileShapeAndRngFuzzer`:** `7/7` CUDA stress tests passed (ragged `{17, 257, 1021}` max `grad_rel_err = 5.64e-7`, non-contiguous `lda = 2*N` `4.63e-8`, `all -100` finite `0.0`, deterministic RNG `0.0`).
- **Tier-3 `SingleLoadGradNormBisector`:** `16/16` (`2^4`) single-load toggle bitmasks passed on `vocab=248,320`: worst per-module `step1_grad_norm` rel err **`4.792e-7 <= 1e-3`**, max `KL = 5.126e-8 < 1e-4`, 25-step `loss_mean` rel delta **`9.086e-9`**.

---

## 3-Line Quickstart (`Qwen/Qwen4-35B-A3B` on `1x H100 80GB`)

```bash
pip install "autohalo[cuda]"
```

```python
import torch
from autohalo.patches.qwen4_moe import (
    QWEN4_DEFAULT_LORA_TARGETS,
    apply_hf_qwen4_35b_patches,
    compute_chunked_token_logprobs,
    install_hf_lora_adapters,
    load_hf_qwen4_35b_text_causal_lm,
    load_hf_qwen4_tokenizer,
)

tok = load_hf_qwen4_tokenizer("Qwen/Qwen4-35B-A3B")
model = load_hf_qwen4_35b_text_causal_lm("Qwen/Qwen4-35B-A3B", device="cuda:0", ple_device="cpu", dtype=torch.bfloat16)
install_hf_lora_adapters(model, target_leaf_names=QWEN4_DEFAULT_LORA_TARGETS, r=8, lora_alpha=16.0, fused=True)
model.enable_input_require_grads()
ctrl = apply_hf_qwen4_35b_patches(
    model,
    chunk_rows=1024,
    vram_budget_bytes=int(torch.cuda.get_device_properties(0).total_memory),
    static_resident_bytes=int(torch.cuda.memory_allocated(0)),
)
# Train SFT or RLOO up to S=8192 in <=73.7 GiB peak HBM:
token_logprobs, valid_mask = compute_chunked_token_logprobs(model, input_ids, labels, chunk_rows=1024)
```

Also includes **`autohalo.patches.inkling2_loop`** for recurrent-depth **`thinkingmachines/Inkling-2-Mini`** (`30.0 * tanh(x / 30.0)` softcapped chunked CE, `0-CoT` single-forward readout, and recurrent `MessageGate` LoRA targeting) plus **`autohalo-vet`** (`$0` pre-launch GC survival + `<= 92%` HBM budget + AST trap vetter).

---

## License & Citation

Released under **Apache-2.0**. Source repository & full verification receipts: `https://github.com/xmattwest/autohalo`.

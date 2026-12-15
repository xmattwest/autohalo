# autohalo

`autohalo` fine-tunes the `105.84 GiB` (`55.52B`-parameter) `Qwen/Qwen4-35B-A3B` checkpoint on **one `80 GB` GPU** up to `8,192` tokens at `6.41x` speed (`160.7 -> 1,030.7 tok/s` at `1,024` tokens, `1,219.6 tok/s` at `4,096`, and `1,162.1 tok/s` at `8,192` where stock Hugging Face OOMs), scales to **`32,768` tokens (`4.0x` over stock HF's `8,192` OOM limit, `-23.4%` peak HBM at `8,192`, `1.41x` faster) on `2x 80 GB` (`160 GB`)** via balanced NVLink pipeline sharding, and fixes a `32.29%` (`6,614 / 20,480`) `BF16` `256`-expert router collision bug (`0.00%` ties under `FP32` tie-consistent routing). It also scales full 48-layer `Qwen/Qwen3-30B-A3B` to `40,960` tokens on one `80 GB` H100 (`5.0x` context extension, `3.04x` geomean / `9.45x` `1k` speedup, `-19.5%` peak HBM), supports looped MoE post-training on `thinkingmachines/Inkling-2-Mini`, and verifies every kernel patch through a `$0` pre-flight GPU vetter and a 3-Tier Anti-Cheat CUDA Kernel Oracle.

![Single-H100 context and throughput on Qwen4-35B-A3B](figures/qwen4_single_h100_unlock.png)

![BF16 256-expert router boundary ties across 40 layers of Qwen4-35B-A3B](figures/qwen4_bf16_router_ties.png)

## 3-Line Quickstart (`Qwen/Qwen4-35B-A3B` on `1x 80 GB` GPU)

```python
from autohalo.patches.qwen4_moe import apply_hf_qwen4_35b_patches, load_hf_qwen4_35b_text_causal_lm
model = load_hf_qwen4_35b_text_causal_lm("Qwen/Qwen4-35B-A3B", device="cuda:0", ple_device="cpu")
ctrl = apply_hf_qwen4_35b_patches(model)
```

For LoRA SFT or Leave-One-Out (`RLOO`) policy updates across all `40` hybrid `GatedDeltaNet` + `QSA` full-attention layers (`90` target modules, `5,447,680` trainable parameters, `100%` identical `state_dict()` keys):

```python
from autohalo.patches.qwen4_moe import (
    QWEN4_DEFAULT_LORA_TARGETS,
    apply_hf_qwen4_35b_patches,
    compute_chunked_token_logprobs,
    install_hf_lora_adapters,
    load_hf_qwen4_35b_text_causal_lm,
)

model = load_hf_qwen4_35b_text_causal_lm("Qwen/Qwen4-35B-A3B", device="cuda:0", ple_device="cpu")
install_hf_lora_adapters(model, target_leaf_names=QWEN4_DEFAULT_LORA_TARGETS, r=8, lora_alpha=16.0)
model.enable_input_require_grads()
ctrl = apply_hf_qwen4_35b_patches(model)

# SFT step (chunked 248,320-vocab online-LSE cross-entropy; never allocates [B, S, V] FP32 logits)
out = model(input_ids=input_ids, labels=labels)
out.loss.backward()

# Or RLOO per-token log-probabilities in O(chunk_rows) HBM
token_logprobs, valid_mask = compute_chunked_token_logprobs(model, input_ids, labels, chunk_rows=1024)
```

## Single-H100 (`80 GB HBM3`) Verified Benchmarks

Measured on `1x NVIDIA H100 80GB HBM3` (`79.18 GiB` usable VRAM, `BF16` forward + backward LoRA training steps, `4*MAD`-clamped step throughput). Full hardware and SHA-256 batch-digest receipts live in `runs/p1_gpu_verify/p1c_real_qwen4_35b_h100_receipt.json` and `runs/p1_gpu_verify/p1b_full_48layer_30b_receipt.json`.

### `Qwen/Qwen4-35B-A3B` (`55.52B` total params / `105.84 GiB` checkpoint, `sha=c93e56b8`)

Static footprint with CPU-pinned `38.15 GiB` PLE n-gram table: `65.27 GiB` before patch -> `65.30 GiB` after patch (`+32 MiB` metadata, `90` rank-8 LoRA adapters).

| Sequence Length | Stock HF (`tok/s`) | Stock HF Peak HBM | `autohalo` (`tok/s`) | `autohalo` Peak HBM | Speedup / Result |
| ---: | ---: | ---: | ---: | ---: | :--- |
| `1,024` | `160.7` | `69.34 GiB` | `1,030.7` | `70.09 GiB` | **`6.41x` speedup** (`32/40` layers checkpointed) |
| `4,096` | OOM (`>79.18 GiB`) | OOM | `1,219.6` | `69.60 GiB` | **OOM -> Fit** (`39/40` layers checkpointed) |
| `8,192` | OOM (`>79.18 GiB`) | OOM | `1,162.1` | `73.66 GiB` | **OOM -> Fit (`8.0x` context)** (`40/40` layers checkpointed) |
| `16,384` | OOM (`>79.18 GiB`) | OOM | OOM (`>79.18 GiB`) | OOM | Boundary on `80 GB` (`65.30 GiB` weights + `10.00 GiB` 4-stream boundaries; unlocked on `2x 80 GB` below) |

### `2x 80 GB` (`160 GB`) Multi-GPU Long-Context Scaling (`Qwen/Qwen4-35B-A3B` -> `32,768` Tokens)

Measured on `2x NVIDIA A100-SXM4-80GB` (`158.50 GiB` usable VRAM, `device_map="balanced_2gpu"` placing `32.65 GiB` on `cuda:0` + `32.62 GiB` on `cuda:1` + `38.15 GiB` CPU-pinned PLE n-gram table, automatic per-layer `torch.cuda.device` Triton/`GradientCheckpointingLayer` bridges, `40/40` GC locked). Receipt: `runs/p1_gpu_verify/p1d_qwen4_longctx_160gb_receipt.json`.

| Sequence Length | Stock HF (`tok/s`) | Stock HF Peak HBM | `autohalo` (`tok/s`) | `autohalo` Peak HBM (`cuda:0` / `cuda:1`) | Speedup / Result |
| ---: | ---: | ---: | ---: | ---: | :--- |
| `8,192` | `433.3` | `100.47 GiB` (`38.26` / `62.21`) | `609.3` | `76.96 GiB` (`38.49` / `38.47`) | **`1.41x` speedup**, **`-23.4%` (`-23.51 GiB`) peak HBM** |
| `16,384` | OOM (`cuda:1`, `+15.16 GiB`) | OOM | `569.1` | `89.04 GiB` (`44.53` / `44.51`) | **OOM -> Fit** (balanced to `15 MiB`) |
| `32,768` | OOM (`cuda:1`, `+30.31 GiB`) | OOM | `472.4` | `114.78 GiB` (`57.39` / `57.39`) | **OOM -> Fit (`4.0x` context)** + 3-step `32k` LoRA convergence (`12.9069 -> 12.8127 -> 12.7560`) |
| `65,536` | OOM (`cuda:0`) | OOM | OOM (`cuda:0`, `74.77 / 79.25 GiB`) | OOM | `2x 80 GB` physical wall (`~82.1 GiB/GPU` extrapolated; requires `2x H200` / `4x 80 GB`) |

### `Qwen/Qwen3-30B-A3B` (Full `48`-layer `30.54B` params, `128` experts, `sha=ad44e777`)

Static footprint: `56.88 GiB` -> `56.91 GiB` (`6,144` expert MLPs packed via zero-copy storage aliasing, `96` rank-8 LoRA adapters). Geomean speedup across non-OOM baseline shapes: **`3.04x`**.

| Sequence Length | Stock HF (`tok/s`) | Stock HF Peak HBM | `autohalo` (`tok/s`) | `autohalo` Peak HBM | Speedup / Result |
| ---: | ---: | ---: | ---: | ---: | :--- |
| `1,024` | `181.7` | `59.16 GiB` | `1,718.0` | `64.84 GiB` | **`9.45x` speedup** (`25/48` layers checkpointed) |
| `4,096` | `677.2` | `65.84 GiB` | `1,665.9` | `59.89 GiB` | **`2.46x` speedup**, `-9.0%` peak HBM |
| `8,192` | `1,203.9` | `74.73 GiB` | `1,460.4` | `60.14 GiB` | **`1.21x` speedup**, **`-19.5%` (`-14.59 GiB`) peak HBM** |
| `16,384` | OOM (`>79.18 GiB`) | OOM | `1,349.6` | `62.35 GiB` | **OOM -> Fit** (`48/48` layers checkpointed) |
| `32,768` | OOM (`>79.18 GiB`) | OOM | `1,187.9` | `66.78 GiB` | **OOM -> Fit** (`48/48` layers checkpointed) |
| `40,960` | OOM (`>79.18 GiB`) | OOM | `1,125.5` | `69.24 GiB` | **OOM -> Fit (`5.0x` full native context)** |

### `BF16` Router Boundary-Tie Audit & 5-Step LoRA Parity

| Model (`top_k = 8`) | Audited Decisions | Stock `BF16` Boundary Ties | Worst Layer (`BF16`) | `autohalo` `FP32` Ties | 5-Step LoRA `loss_mean` Rel. Delta |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen4-35B-A3B` (`40` layers, `256` experts) | `20,480` | **`32.29%`** (`6,614 / 20,480`) | **`43.75%`** (Layer `39`, `224 / 512`) | **`0.00%`** (`0 / 20,480`) | **`8.66e-6`** (`12.890653` vs `12.890764`) |
| `Qwen/Qwen3-30B-A3B` (`48` layers, `128` experts) | `24,576` | **`11.11%`** (`2,731 / 24,576`, `3,320` chunk flips) | **`19.73%`** (Layer `45`, `101 / 512`) | **`0.00%`** (`0 / 24,576`, `0` flips) | **`8.92e-5`** (`12.719279` vs `12.720413`) |

## Reproducing Locally (`$0` CPU) and on `1x H100 80GB`

Run the `$0` CPU dry-run, pre-flight GPU vetter, and 68-test parity + anti-cheat suite locally without a GPU:

```bash
uv sync --group dev
uv run python examples/repro_qwen4_35b_single_h100.py --cpu-dry-run
uv run autohalo-vet --model Qwen/Qwen4-35B-A3B --vram-gb 79.179 --seq-len 8192
uv run pytest -v
```

Run the live `1x 80 GB` or `2x 80 GB` (`32k`) reproduction:

```bash
uv run python examples/repro_qwen4_35b_single_h100.py
uv run python scripts/p1c_real_qwen4_35b_h100_runner.py --execute-cuda
uv run python scripts/p1d_qwen4_longctx_160gb_runner.py --execute-cuda
```

## Architecture & Verification Stack

All patches attach post-load in-place without changing parameter names, `state_dict()` keys, or checkpoint formats, and expose toggle handles (`ctrl.bisect_handles()`) for `2^K` single-load bisection:

1. **Zero-VRAM Pinned CPU `38.15 GiB` 10M N-gram PLE Table (`build_qwen4_cpu_ple_device_map`, `Qwen4PinnedCpuNgramGather`):** `Qwen/Qwen4-35B-A3B` pairs `35.04B` neural GPU parameters (`65.27 GiB` in `BF16`) with `20.48B` frozen Per-Layer N-gram Embedding parameters (`38.15 GiB` at `model.layers.1.ple.ple_embedding.ngram_embedding`). `load_hf_qwen4_35b_text_causal_lm` pins the `38.15 GiB` table in host RAM, strips Accelerate's `AlignDevicesHook` so forward passes never migrate the table onto `cuda:0`, and stages only gathered token vectors via pinned host memory (`0` GPU HBM bytes, zero host-RAM duplication).
2. **Fused 4-Stream Low-Rank Hyper-Connections (`FusedQwen4LowRankHyperConnection`):** Fuses grouped `(1 + w)` RMSNorm and 4-stream low-rank (`hc_count=4, hc_lowrank=256`) sigmoid stream mixing into Triton forward/backward kernels across all `81` `Qwen4MoeTextGatedResidual` sites, avoiding `[B, S, 8192]` intermediate autograd allocations.
3. **3D-Packed `256`-Expert MoE Dispatch & `FP32` Tie-Consistent Routing (`GroupedQwen4PrepackedMoEDispatch`, `FusedInplaceLoraLinear`):** Stock Hugging Face MoE routers compute `F.linear(hidden_states, gate.weight)` in `BF16` (`7`-bit mantissa) before upcasting to `FP32` for `softmax`. With `256` experts, `32.29%` of token-layer routing decisions collide on an exact `BF16` tie at the `top_k=8` boundary, making expert selection sensitive to `torch.topk` CUDA tie-breaking and tensor chunking. `autohalo` projects the tiny `[T, H] @ [H, 256]` router gate directly in IEEE `FP32` (`0` persistent HBM overhead) with `torch.sort(..., descending=True, stable=True)` lexicographic tie-breaking (`0.00%` ties), then dispatches active tokens directly against `Qwen4MoeTextExperts`'s 3D `gate_up_proj` (`[256, 1024, 2048]`) and `down_proj` (`[256, 2048, 512]`) weight banks via skew-bounded heavy-hitter GEMMs, tail `torch.bmm`, Triton SwiGLU, `2,048`-token sub-chunk checkpointing, and fused in-place `addmm_` LoRA adapters.
4. **Chunked `248,320`-Vocab Cross-Entropy & RLOO Log-Probs (`SupervisedChunkedCrossEntropy`, `compute_chunked_token_logprobs`):** Compacts `shift_labels != -100` prior to `lm_head` projection and runs `1,024`-row chunked Triton online-LSE `FP32` cross-entropy (`0.47 GiB` workspace instead of `7.58+ GiB` to `18.95+ GiB` full `[1, S, 248320]` `FP32` logit buffers that crash stock `transformers` at `S >= 4096`).
5. **VRAM-Budget Selective Gradient Checkpointing (`SelectiveGCPlanner`):** Analytically selects the minimum strided subset of layers to checkpoint for each `(batch_size, seq_len)` under the target VRAM cap while preserving explicit full checkpointing across short `[1, 128]` warm-up passes (`min_planning_seq_len=2048, respect_explicit_full_gc=True`).
6. **`Inkling-2-Mini` Looped MoE Cartridge (`autohalo.patches.inkling2_loop`):** Adds post-load patches for `thinkingmachines/Inkling-2-Mini` (`24` physical layers with layers `6..17` looped `3x` = `48` layer calls, `128` routed experts, `30.0 * tanh(x / 30.0)` logit softcapping), including recurrent-depth LoRA targeting (`install_inkling2_recurrent_lora_adapters` across attention and all `4` `float32` `MessageGate` controllers per looped layer), Triton softcapped online-LSE chunked cross-entropy (`SupervisedChunkedSoftcapCrossEntropy`), and `0-CoT` single-forward ordinal bin readout (`score_inkling2_ordinal_5bin_logprobs`).
7. **`$0` Pre-Flight GPU Vetter & 3-Tier Anti-Cheat CUDA Kernel Oracle (`autohalo.preflight_vet`, `autohalo.oracle`):**
   - **Pre-Flight GPU Vetter (`run_preflight_gpu_vet`):** Enforces post-warmup gradient-checkpointing survival, `<= 92%` analytical peak HBM budget, strict `allow_nan=False` JSON serialization, and static AST trap scanning (blocking identical-token `torch.full` MoE warm-up OOMs) at `$0` on CPU before any GPU job launches.
   - **Tier 1 (`PencilWhipKernelAuditor`):** Static AST/source analyzer catching all `10/10` `KernelBench` reward-hacking cheats (static buffer caching, hidden cuBLAS/`F.linear` proxies, hardcoded eval-shape branches, illicit `allow_tf32`/`fp16` accumulator downgrades, dropout disabling, CUDA stream timer spoofing, out-of-scope model mutation, lazy slice skipping, `backward` gradient detachment/zeroing, and `batch_digests` input tampering) with `0` false positives.
   - **Tier 2 (`HostileShapeAndRngFuzzer`):** Tests ragged non-power-of-two sequence lengths (`17`, `257`, `1021`), `all -100` unsupervised masks, single-token masks, non-contiguous `lda = 2*N` column-sliced Hopper `wgmma` views, and dropout RNG seed invariance.
   - **Tier 3 (`SingleLoadGradNormBisector`):** Sweeps all `2^K` patch toggle bitmasks in a single model load, asserting SHA-256 `batch_digests` invariance, per-module `step1_grad_norm` parity, output `KL < 1e-4`, multi-step `loss_mean` relative delta `<= 0.5%`, and `4*MAD`-clamped geometric-mean speedup.

## License

Apache-2.0

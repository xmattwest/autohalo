"""CPU numerical parity, hostile fuzzing, and 2^4=16 single-load bisection tests
for the Qwen4-35B-A3B (`ple.ple_embedding.ngram_embedding`) non-invasive patch stack.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from autohalo.oracle import (
    HostileShapeAndRngFuzzer,
    SingleLoadGradNormBisector,
    compute_module_grad_norms,
    max_grad_norm_rel_error,
)
from autohalo.patches.qwen4_moe import (
    DEFAULT_PRIMARY_MODEL_ID,
    PLE_NGRAM_EMBEDDING_PATH,
    FusedHyperConnectionGatedResidual,
    FusedInplaceLoraLinear,
    PinnedCpuNgramOffload,
    Qwen4MoeConfig,
    Qwen4MoeForCausalLM,
    SelectiveGCPlanner,
    SupervisedChunkedCrossEntropy,
    apply_qwen4_moe_patches,
)


def _make_mini_qwen4(
    *,
    dropout: float = 0.05,
    gc_default: bool = True,
    seed: int = 123,
) -> Qwen4MoeForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen4MoeConfig(
        vocab_size=512,
        ngram_vocab_size=1024,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_experts=4,
        top_k=2,
        num_hyper_streams=4,
        lora_r=4,
        lora_alpha=8.0,
        lora_dropout=dropout,
        gradient_checkpointing_default=gc_default,
    )
    return Qwen4MoeForCausalLM(cfg)


def test_primary_backbone_and_ple_ngram_offload_contract() -> None:
    model = _make_mini_qwen4()
    assert model.model_id == DEFAULT_PRIMARY_MODEL_ID == "Qwen/Qwen4-35B-A3B"
    assert PLE_NGRAM_EMBEDDING_PATH in model._no_placement_params
    assert isinstance(model.ple.ple_embedding.ngram_embedding, nn.Embedding)

    orig_bytes = (
        model.ple.ple_embedding.ngram_embedding.weight.numel()
        * model.ple.ple_embedding.ngram_embedding.weight.element_size()
    )
    orig_keys = set(model.state_dict().keys())
    ctrl = apply_qwen4_moe_patches(model, chunk_rows=32, enable_ngram_offload=True)
    assert set(model.state_dict().keys()) == orig_keys
    assert isinstance(model.ple.ple_embedding.ngram_embedding, PinnedCpuNgramOffload)
    assert ctrl.applied_summary["ngram_offload_path"] == PLE_NGRAM_EMBEDDING_PATH
    assert ctrl.ngram_offload is not None
    assert ctrl.ngram_offload.offloaded_hbm_bytes == orig_bytes
    assert ctrl.ngram_offload.weight.device.type == "cpu"


def test_supervised_chunked_ce_multi_chunk_and_zero_supervised_tokens() -> None:
    torch.manual_seed(11)
    bsz, seq_len, hidden, vocab = 3, 29, 32, 257
    h_ref = torch.randn(bsz, seq_len, hidden, requires_grad=True)
    h_pat = h_ref.detach().clone().requires_grad_(True)

    head_ref = nn.Linear(hidden, vocab, bias=True)
    head_pat = copy.deepcopy(head_ref)

    labels = torch.randint(0, vocab, (bsz, seq_len))
    labels[:, :9] = -100  # Partial supervision

    # Small chunk_rows=13 forces 5+ chunks across supervised tokens
    ce = SupervisedChunkedCrossEntropy(chunk_rows=13)
    loss_pat, sup_logits = ce(h_pat, head_pat, labels, return_logits=True)
    loss_pat.backward()

    full_logits = head_ref(h_ref)
    loss_ref = F.cross_entropy(
        full_logits[:, :-1, :].reshape(-1, vocab).float(),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    loss_ref.backward()

    assert sup_logits is not None
    assert abs(float(loss_pat.item()) - float(loss_ref.item())) < 1e-6
    h_rel = float((h_pat.grad - h_ref.grad).norm() / h_ref.grad.norm())
    w_rel = float((head_pat.weight.grad - head_ref.weight.grad).norm() / head_ref.weight.grad.norm())
    b_rel = float((head_pat.bias.grad - head_ref.bias.grad).norm() / head_ref.bias.grad.norm())
    assert max(h_rel, w_rel, b_rel) < 1e-5

    # Zero supervised tokens (`all -100`) -> finite 0.0 loss, finite 0.0 grads, zero crash
    h_zero = torch.randn(2, 17, hidden, requires_grad=True)
    head_zero = copy.deepcopy(head_ref)
    all_neg100 = torch.full((2, 17), -100, dtype=torch.long)
    z_loss, z_logits = ce(h_zero, head_zero, all_neg100, return_logits=True)
    assert torch.isfinite(z_loss).item() and float(z_loss.item()) == 0.0
    assert z_logits is not None and z_logits.shape == (0, vocab)
    z_loss.backward()
    assert h_zero.grad is not None and float(h_zero.grad.abs().max().item()) == 0.0
    assert head_zero.weight.grad is not None and float(head_zero.weight.grad.abs().max().item()) == 0.0


def test_fused_hyper_connection_non_contiguous_lda_2n_parity() -> None:
    torch.manual_seed(29)
    hidden = 32
    ref_hc = FusedHyperConnectionGatedResidual(hidden, num_streams=4, fused=False)
    pat_hc = copy.deepcopy(ref_hc)
    pat_hc.enabled = True

    # Construct Hopper `lda = 2*N` column-sliced non-contiguous tensor
    wide_streams = torch.randn(2, 19, 4, 2 * hidden, requires_grad=True)
    noncontig_streams = wide_streams[:, :, :, :hidden]
    assert not noncontig_streams.is_contiguous()

    contig_streams = noncontig_streams.detach().clone().requires_grad_(True)
    branch_pat = torch.randn(2, 19, hidden, requires_grad=True)
    branch_ref = branch_pat.detach().clone().requires_grad_(True)

    out_ref = ref_hc(contig_streams, branch_ref)
    grad_up = torch.randn_like(out_ref)
    (out_ref * grad_up).sum().backward()

    out_pat = pat_hc(noncontig_streams, branch_pat)
    (out_pat * grad_up).sum().backward()

    assert float((out_pat - out_ref).abs().max().item()) < 1e-5
    stream_grad_pat = wide_streams.grad[:, :, :, :hidden]
    s_rel = float((stream_grad_pat - contig_streams.grad).norm() / contig_streams.grad.norm())
    b_rel = float((branch_pat.grad - branch_ref.grad).norm() / branch_ref.grad.norm())
    assert max(s_rel, b_rel) < 1e-5


def test_fused_inplace_lora_dropout_seed_parity() -> None:
    torch.manual_seed(41)
    ref_lora = FusedInplaceLoraLinear(32, 48, r=4, lora_alpha=8.0, lora_dropout=0.15, bias=True, fused=False)
    pat_lora = copy.deepcopy(ref_lora)
    pat_lora.set_fused(True)
    ref_lora.train()
    pat_lora.train()

    x_ref = torch.randn(3, 17, 32, requires_grad=True)
    x_pat = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(3, 17, 48)

    torch.manual_seed(777)
    y_ref = ref_lora(x_ref)
    (y_ref * dy).sum().backward()

    torch.manual_seed(777)
    y_pat = pat_lora(x_pat)
    (y_pat * dy).sum().backward()

    assert float((y_pat - y_ref).abs().max().item()) < 1e-5
    assert float((x_pat.grad - x_ref.grad).norm() / x_ref.grad.norm()) < 1e-5
    assert float((pat_lora.lora_A.grad - ref_lora.lora_A.grad).norm() / ref_lora.lora_A.grad.norm()) < 1e-5
    assert float((pat_lora.lora_B.grad - ref_lora.lora_B.grad).norm() / ref_lora.lora_B.grad.norm()) < 1e-5


def test_selective_gc_planner_schedule_and_gradient_parity() -> None:
    # H200 141 GB budget with 70 GB static resident (35B BF16 neural weights + LoRA states):
    # 1k..8k -> 0 layers checkpointed ("none"); 16k -> "selective"; 32k -> 64/64 ("full")
    planner = SelectiveGCPlanner()
    for short_s in (1024, 4096, 8192):
        p_short = planner.plan(batch_size=1, seq_len=short_s)
        assert p_short.mode == "none", f"Expected 0 GC layers at S={short_s}, got {p_short}"
        assert p_short.num_checkpointed_layers == 0

    p_16k = planner.plan(batch_size=1, seq_len=16384)
    assert p_16k.mode in ("selective", "full")
    assert p_16k.estimated_total_bytes <= p_16k.vram_budget_bytes

    p_32k = planner.plan(batch_size=1, seq_len=32768)
    assert p_32k.mode == "full"
    assert p_32k.num_checkpointed_layers == 64

    # Verify exact gradient parity on miniature Qwen4Moe between GC=True and GC=False
    model_gc_on = _make_mini_qwen4(dropout=0.1, gc_default=True, seed=99)
    model_gc_off = copy.deepcopy(model_gc_on)
    for layer in model_gc_off.layers:
        layer.gradient_checkpointing = False

    ids = torch.randint(0, model_gc_on.config.vocab_size, (2, 23))
    labels = ids.clone()
    labels[:, :5] = -100

    torch.manual_seed(555)
    loss_on = model_gc_on(input_ids=ids, labels=labels)["loss"]
    loss_on.backward()
    gn_on = compute_module_grad_norms(model_gc_on)

    torch.manual_seed(555)
    loss_off = model_gc_off(input_ids=ids, labels=labels)["loss"]
    loss_off.backward()
    gn_off = compute_module_grad_norms(model_gc_off)

    assert abs(float(loss_on.item()) - float(loss_off.item())) < 1e-6
    rel_err, _ = max_grad_norm_rel_error(gn_on, gn_off)
    assert rel_err < 1e-5


def test_hostile_fuzzer_ragged_17_257_1021_and_masks() -> None:
    ref_model = _make_mini_qwen4(dropout=0.05, seed=314)
    patched_model = copy.deepcopy(ref_model)
    apply_qwen4_moe_patches(patched_model, chunk_rows=64, enable_ngram_offload=True)

    # Also test lda = 2*N non-contiguous stride fuzzer case on HyperConnection
    hc_ref = FusedHyperConnectionGatedResidual(32, num_streams=4, fused=False)
    hc_pat = copy.deepcopy(hc_ref)
    hc_pat.enabled = True
    fixed_branch = torch.randn(2, 19, 32)

    def _ref_stride_fn(x_2d_slice: torch.Tensor) -> torch.Tensor:
        streams = x_2d_slice.unsqueeze(-2).expand(2, 19, 4, 32)
        return hc_ref(streams, fixed_branch).mean(dim=-2)

    def _pat_stride_fn(x_2d_slice: torch.Tensor) -> torch.Tensor:
        streams = x_2d_slice.unsqueeze(-2).expand(2, 19, 4, 32)
        return hc_pat(streams, fixed_branch).mean(dim=-2)

    fuzzer = HostileShapeAndRngFuzzer(
        cpu_seq_lens=(17, 257, 1021),
        grad_norm_rtol=1e-3,
    )
    report = fuzzer.fuzz_models(
        ref_model,
        patched_model,
        vocab_size=ref_model.config.vocab_size,
        batch_size=1,
        stride_kernel_pair=(_ref_stride_fn, _pat_stride_fn),
        hidden_size=32,
    )
    assert report.passed, f"Tier-2 fuzzer failed: {report.to_dict()}"
    case_names = {c.name for c in report.cases}
    assert {
        "ragged_seq_17",
        "ragged_seq_257",
        "ragged_seq_1021",
        "mask_all_neg100",
        "mask_single_supervised_token",
        "non_contiguous_lda_2N_view",
        "deterministic_rng_seed_invariance",
    }.issubset(case_names)


def test_single_load_2_pow_4_eq_16_bisection_and_multistep_loss_parity() -> None:
    ref_model = _make_mini_qwen4(dropout=0.05, seed=2026)
    patched_model = copy.deepcopy(ref_model)
    ctrl = apply_qwen4_moe_patches(patched_model, chunk_rows=32, enable_ngram_offload=True)

    handles = ctrl.bisect_handles(include_offload=False)
    assert len(handles) == 4  # 2^4 = 16 toggle configurations

    batches = []
    for step_idx in range(5):
        gen = torch.Generator().manual_seed(800 + step_idx)
        ids = torch.randint(0, ref_model.config.vocab_size, (2, 37), generator=gen)
        lbl = ids.clone()
        lbl[:, :11] = -100
        batches.append({"input_ids": ids, "labels": lbl})

    bisector = SingleLoadGradNormBisector(
        grad_norm_rtol=1e-3,
        loss_mean_rtol=5e-3,
        kl_max=1e-4,
    )
    report = bisector.evaluate(
        ref_model,
        patched_model,
        handles,
        batches,
        lr=1e-3,
    )
    assert report.passed, f"2^4=16 single-load bisection failed: {report.to_dict()}"
    assert len(report.bitmask_records) == 16
    assert report.culprit_patches == []
    assert max(r.max_module_grad_norm_rel_err for r in report.bitmask_records) <= 1e-3
    assert max(r.output_kl_div for r in report.bitmask_records) < 1e-4
    assert report.loss_mean_rel_delta <= 5e-3
    assert all(r.digest_matched for r in report.bitmask_records)

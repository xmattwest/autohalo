"""Stage 1 Profiler Cartographer for Auto-Halo.

Ingests `torch.profiler` operator events, live module tensor allocation traces,
and module AST structure on CPU or CUDA to rank four primary MoE post-training
bottlenecks:
  1. Peak HBM / host tensor allocations (e.g. `[B, S, V]` `fp32` logits,
     4-stream Hyper-Connection `fp32` intermediates, frozen `ngram_embedding` tables).
  2. `aten::copy_` / `.contiguous()` / transpose memory-traffic overhead.
  3. Sequential Python-loop expert dispatch (`for expert_idx in expert_hit:`).
  4. Per-tensor optimizer and unfused LoRA adapter kernel launch bursts.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
import inspect
import math
import textwrap
from typing import Any, Literal

import torch
import torch.nn as nn

BottleneckCategory = Literal[
    "peak_tensor_alloc",
    "copy_transpose_overhead",
    "python_loop_expert_dispatch",
    "lora_optimizer_launch_explosion",
]

_COPY_TRANSPOSE_OPS = frozenset(
    {
        "aten::copy_",
        "aten::contiguous",
        "aten::clone",
        "aten::transpose",
        "aten::permute",
        "aten::t",
        "aten::_to_copy",
        "aten::to",
    }
)

_OPTIMIZER_KERNEL_OPS = frozenset(
    {
        "aten::addcdiv_",
        "aten::addcmul_",
        "aten::lerp_",
        "aten::_foreach_add_",
        "aten::_foreach_mul_",
        "aten::_foreach_lerp_",
        "aten::_foreach_addcmul_",
        "aten::_foreach_addcdiv_",
    }
)

_MATMUL_DISPATCH_OPS = frozenset(
    {
        "aten::mm",
        "aten::addmm",
        "aten::bmm",
        "aten::matmul",
        "aten::linear",
    }
)


@dataclass(frozen=True)
class BottleneckFinding:
    """Single ranked bottleneck identified by `BottleneckCartographer`."""

    category: BottleneckCategory
    name: str
    severity_score: float
    peak_bytes: int = 0
    call_count: int = 0
    cpu_time_us: float = 0.0
    device_time_us: float = 0.0
    shapes: list[tuple[int, ...]] = field(default_factory=list)
    recommended_patch: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["shapes"] = [list(s) for s in self.shapes]
        return payload


@dataclass
class CartographyReport:
    """Structured bottleneck ranking across memory, copy, MoE dispatch, and launches."""

    ranked_findings: list[BottleneckFinding]
    peak_allocations: list[BottleneckFinding]
    copy_transpose_events: list[BottleneckFinding]
    expert_loop_sites: list[BottleneckFinding]
    launch_count_hotspots: list[BottleneckFinding]
    total_op_launches: int
    total_copy_bytes: int
    max_single_tensor_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ranked_findings": [f.to_dict() for f in self.ranked_findings],
            "peak_allocations": [f.to_dict() for f in self.peak_allocations],
            "copy_transpose_events": [f.to_dict() for f in self.copy_transpose_events],
            "expert_loop_sites": [f.to_dict() for f in self.expert_loop_sites],
            "launch_count_hotspots": [f.to_dict() for f in self.launch_count_hotspots],
            "total_op_launches": self.total_op_launches,
            "total_copy_bytes": self.total_copy_bytes,
            "max_single_tensor_bytes": self.max_single_tensor_bytes,
        }


def _extract_attr(obj: Any, names: tuple[str, ...], default: Any = 0) -> Any:
    if isinstance(obj, dict):
        for n in names:
            if n in obj and obj[n] is not None:
                return obj[n]
        return default
    for n in names:
        val = getattr(obj, n, None)
        if callable(val):
            try:
                val = val()
            except TypeError:
                continue
        if val is not None:
            return val
    return default


def _normalize_shapes(raw_shapes: Any) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []
    if not raw_shapes:
        return out
    for item in raw_shapes:
        if isinstance(item, (list, tuple)) and item and all(isinstance(x, int) for x in item):
            out.append(tuple(int(x) for x in item))
    return out


def _estimate_shape_bytes(shapes: list[tuple[int, ...]], elem_bytes: int = 4) -> int:
    best = 0
    for shp in shapes:
        if not shp:
            continue
        numel = 1
        valid = True
        for dim in shp:
            if dim <= 0:
                valid = False
                break
            numel *= dim
        if valid:
            best = max(best, numel * elem_bytes)
    return best


def _iter_tensors(output: Any) -> Iterable[torch.Tensor]:
    if isinstance(output, torch.Tensor):
        yield output
    elif isinstance(output, (tuple, list)):
        for elem in output:
            yield from _iter_tensors(elem)
    elif isinstance(output, dict):
        for elem in output.values():
            yield from _iter_tensors(elem)


def _ast_name_tokens(node: ast.AST) -> set[str]:
    tokens: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            tokens.add(sub.id.lower())
        elif isinstance(sub, ast.Attribute):
            tokens.add(sub.attr.lower())
    return tokens


class BottleneckCartographer:
    """Ranks HBM peaks, copy/transpose traffic, Python MoE loops, and launch bursts."""

    def __init__(
        self,
        *,
        vocab_threshold: int = 2048,
        hyper_streams: int = 4,
        min_alloc_bytes: int = 64 * 1024,
        launch_burst_threshold: int = 8,
    ) -> None:
        self.vocab_threshold = vocab_threshold
        self.hyper_streams = hyper_streams
        self.min_alloc_bytes = min_alloc_bytes
        self.launch_burst_threshold = launch_burst_threshold

    def inspect_module_ast(self, model: nn.Module) -> list[BottleneckFinding]:
        """Static + structural inspection of an `nn.Module` hierarchy."""
        findings: list[BottleneckFinding] = []
        seen_classes: set[type[nn.Module]] = set()
        no_placement = set(getattr(model, "_no_placement_params", ()) or ())

        lora_sites: list[str] = []
        for mod_path, submod in model.named_modules():
            label = mod_path or submod.__class__.__name__

            # Detect frozen / non-placed ngram_embedding tables
            is_ngram = (
                "ngram" in label.lower()
                or any(np_name in label for np_name in no_placement if np_name)
            )
            if isinstance(submod, nn.Embedding) and is_ngram:
                weight_bytes = submod.weight.numel() * submod.weight.element_size()
                findings.append(
                    BottleneckFinding(
                        category="peak_tensor_alloc",
                        name=f"{label}.weight (ngram_embedding resident table)",
                        severity_score=45.0 + math.log2(max(weight_bytes, 1024)) * 2.0,
                        peak_bytes=weight_bytes,
                        call_count=1,
                        shapes=[tuple(int(d) for d in submod.weight.shape)],
                        recommended_patch="PinnedCpuNgramOffload",
                        evidence={
                            "module": label,
                            "requires_grad": bool(submod.weight.requires_grad),
                            "device": str(submod.weight.device),
                            "no_placement": label in no_placement or "ngram_embedding" in no_placement,
                        },
                    )
                )

            # Detect unfused LoRA sites
            if hasattr(submod, "lora_A") and hasattr(submod, "lora_B") and not getattr(
                submod, "_autohalo_fused_lora", False
            ):
                lora_sites.append(label)

            cls = type(submod)
            if cls in seen_classes or cls.__module__.startswith("torch.nn"):
                continue
            seen_classes.add(cls)

            try:
                src = textwrap.dedent(inspect.getsource(cls))
                tree = ast.parse(src)
            except (OSError, TypeError, SyntaxError):
                continue

            for node in ast.walk(tree):
                if not isinstance(node, ast.For):
                    continue
                target_tokens = _ast_name_tokens(node.target)
                iter_tokens = _ast_name_tokens(node.iter)
                body_tokens = _ast_name_tokens(ast.Module(body=node.body, type_ignores=[]))
                has_expert_loop = (
                    any("expert" in tok for tok in (target_tokens | iter_tokens))
                    or ("experts" in body_tokens and any(tok in target_tokens for tok in ("idx", "i", "e", "expert_idx", "expert_id")))
                )
                if has_expert_loop and not getattr(submod, "_autohalo_grouped_moe", False):
                    findings.append(
                        BottleneckFinding(
                            category="python_loop_expert_dispatch",
                            name=f"{cls.__name__} ({label}): Python for-loop expert dispatch",
                            severity_score=85.0,
                            call_count=1,
                            recommended_patch="GroupedExpertMoEDispatch",
                            evidence={
                                "module": label,
                                "class_name": cls.__name__,
                                "lineno": getattr(node, "lineno", 0),
                                "loop_targets": sorted(target_tokens),
                                "iter_tokens": sorted(iter_tokens),
                            },
                        )
                    )

        if lora_sites:
            # Unfused LoRA does 3+ micro-kernels (lora_A mm, lora_B mm, scale+add) per site
            est_launches = len(lora_sites) * 3
            findings.append(
                BottleneckFinding(
                    category="lora_optimizer_launch_explosion",
                    name=f"Unfused LoRA adapter micro-launches ({len(lora_sites)} modules)",
                    severity_score=35.0 + min(45.0, len(lora_sites) * 2.5),
                    call_count=est_launches,
                    recommended_patch="FusedInplaceLoraLinear",
                    evidence={
                        "adapter_count": len(lora_sites),
                        "estimated_forward_launches": est_launches,
                        "sample_modules": lora_sites[:8],
                    },
                )
            )
        return findings

    def ingest_profiler_events(
        self,
        events: Iterable[Any],
        *,
        module_findings: list[BottleneckFinding] | None = None,
        tensor_allocations: list[dict[str, Any]] | None = None,
    ) -> CartographyReport:
        """Rank bottlenecks from `torch.profiler` events and optional tensor hook traces."""
        peak_allocations: list[BottleneckFinding] = []
        copy_transpose_events: list[BottleneckFinding] = []
        expert_loop_sites: list[BottleneckFinding] = []
        launch_count_hotspots: list[BottleneckFinding] = []

        for mf in module_findings or []:
            if mf.category == "peak_tensor_alloc":
                peak_allocations.append(mf)
            elif mf.category == "python_loop_expert_dispatch":
                expert_loop_sites.append(mf)
            elif mf.category == "lora_optimizer_launch_explosion":
                launch_count_hotspots.append(mf)
            elif mf.category == "copy_transpose_overhead":
                copy_transpose_events.append(mf)

        max_single_tensor_bytes = max((f.peak_bytes for f in peak_allocations), default=0)
        total_copy_bytes = 0
        total_op_launches = 0

        # Process live module output allocations
        for rec in tensor_allocations or []:
            nbytes = int(rec.get("nbytes", 0))
            shape = tuple(int(d) for d in rec.get("shape", ()))
            dtype_str = str(rec.get("dtype", ""))
            mod_name = str(rec.get("module", "tensor"))
            call_count = int(rec.get("call_count", 1))
            non_contig = bool(rec.get("non_contiguous", False))
            max_single_tensor_bytes = max(max_single_tensor_bytes, nbytes)

            is_logit_peak = (
                len(shape) >= 2
                and shape[-1] >= self.vocab_threshold
                and ("lm_head" in mod_name.lower() or "logit" in mod_name.lower() or "float32" in dtype_str)
            )
            is_hyper_stream = (
                self.hyper_streams in shape
                and ("hyper" in mod_name.lower() or "hc" in mod_name.lower() or "stream" in mod_name.lower() or "float32" in dtype_str)
            )

            if is_logit_peak or is_hyper_stream or nbytes >= self.min_alloc_bytes:
                if is_logit_peak:
                    patch = "SupervisedChunkedCrossEntropy"
                    bonus = 55.0
                elif is_hyper_stream:
                    patch = "FusedHyperConnectionGatedResidual"
                    bonus = 40.0
                else:
                    patch = "SelectiveGCPlanner"
                    bonus = 15.0
                score = bonus + math.log2(max(nbytes, 1024)) * 2.5
                peak_allocations.append(
                    BottleneckFinding(
                        category="peak_tensor_alloc",
                        name=f"{mod_name} output allocation ({dtype_str} {list(shape)})",
                        severity_score=score,
                        peak_bytes=nbytes,
                        call_count=call_count,
                        shapes=[shape] if shape else [],
                        recommended_patch=patch,
                        evidence={
                            "module": mod_name,
                            "dtype": dtype_str,
                            "is_logit_peak": is_logit_peak,
                            "is_hyper_stream": is_hyper_stream,
                        },
                    )
                )

            if non_contig:
                total_copy_bytes += nbytes
                copy_transpose_events.append(
                    BottleneckFinding(
                        category="copy_transpose_overhead",
                        name=f"{mod_name} non-contiguous view emission",
                        severity_score=25.0 + math.log2(max(nbytes, 1024)),
                        peak_bytes=nbytes,
                        call_count=call_count,
                        shapes=[shape] if shape else [],
                        recommended_patch="FusedHyperConnectionGatedResidual",
                        evidence={"module": mod_name, "non_contiguous": True},
                    )
                )

        # Aggregate profiler events
        matmul_calls = 0
        matmul_cpu_us = 0.0
        matmul_dev_us = 0.0
        matmul_shapes: list[tuple[int, ...]] = []

        opt_calls = 0
        opt_cpu_us = 0.0
        opt_dev_us = 0.0
        opt_ops_seen: dict[str, int] = {}

        for ev in events:
            key = str(_extract_attr(ev, ("key", "name"), default="unknown"))
            count = int(_extract_attr(ev, ("count", "call_count"), default=1))
            cpu_us = float(
                _extract_attr(ev, ("self_cpu_time_total", "cpu_time_total", "cpu_time_us"), default=0.0)
            )
            dev_us = float(
                _extract_attr(
                    ev,
                    ("self_device_time_total", "self_cuda_time_total", "device_time_total", "cuda_time_total", "device_time_us"),
                    default=0.0,
                )
            )
            cpu_mem = int(
                _extract_attr(ev, ("self_cpu_memory_usage", "cpu_memory_usage"), default=0)
            )
            dev_mem = int(
                _extract_attr(
                    ev,
                    ("self_device_memory_usage", "self_cuda_memory_usage", "device_memory_usage", "cuda_memory_usage"),
                    default=0,
                )
            )
            shapes = _normalize_shapes(_extract_attr(ev, ("input_shapes", "shapes"), default=[]))
            mem_bytes = max(cpu_mem, dev_mem, 0)
            total_op_launches += max(count, 0)

            # 1. Profiler-reported memory allocation peaks
            est_bytes = max(mem_bytes, _estimate_shape_bytes(shapes, elem_bytes=4))
            has_vocab_dim = any(any(d >= self.vocab_threshold for d in s) for s in shapes)
            if mem_bytes >= self.min_alloc_bytes or has_vocab_dim:
                max_single_tensor_bytes = max(max_single_tensor_bytes, est_bytes)
                patch = (
                    "SupervisedChunkedCrossEntropy"
                    if has_vocab_dim
                    else "SelectiveGCPlanner"
                )
                score = (45.0 if has_vocab_dim else 12.0) + math.log2(max(est_bytes, 1024)) * 2.0
                peak_allocations.append(
                    BottleneckFinding(
                        category="peak_tensor_alloc",
                        name=f"{key} profiler memory peak",
                        severity_score=score,
                        peak_bytes=est_bytes,
                        call_count=count,
                        cpu_time_us=cpu_us,
                        device_time_us=dev_us,
                        shapes=shapes[:4],
                        recommended_patch=patch,
                        evidence={
                            "op": key,
                            "reported_mem_bytes": mem_bytes,
                            "has_vocab_dim": has_vocab_dim,
                        },
                    )
                )

            # 2. Copy / contiguous / transpose overhead
            if key in _COPY_TRANSPOSE_OPS or "copy_" in key or "contiguous" in key:
                copied = max(mem_bytes, _estimate_shape_bytes(shapes, elem_bytes=2) * max(count, 1))
                total_copy_bytes += copied
                score = 22.0 + math.log2(max(copied, 1024)) * 1.4 + min(30.0, count * 0.5)
                copy_transpose_events.append(
                    BottleneckFinding(
                        category="copy_transpose_overhead",
                        name=f"{key} memory copy/transpose traffic",
                        severity_score=score,
                        peak_bytes=copied,
                        call_count=count,
                        cpu_time_us=cpu_us,
                        device_time_us=dev_us,
                        shapes=shapes[:4],
                        recommended_patch="FusedHyperConnectionGatedResidual",
                        evidence={"op": key, "estimated_copy_bytes": copied},
                    )
                )

            # 3. High-multiplicity matmul bursts (MoE expert dispatch + LoRA micro-launches)
            if key in _MATMUL_DISPATCH_OPS:
                matmul_calls += count
                matmul_cpu_us += cpu_us
                matmul_dev_us += dev_us
                for s in shapes[:2]:
                    if s not in matmul_shapes:
                        matmul_shapes.append(s)

            # 4. Per-tensor optimizer launches
            if key in _OPTIMIZER_KERNEL_OPS or key.startswith("Optimizer.step"):
                opt_calls += count
                opt_cpu_us += cpu_us
                opt_dev_us += dev_us
                opt_ops_seen[key] = opt_ops_seen.get(key, 0) + count

        if matmul_calls >= self.launch_burst_threshold:
            # If AST already flagged a Python expert loop, boost it with measured runtime evidence
            if expert_loop_sites:
                upgraded: list[BottleneckFinding] = []
                for site in expert_loop_sites:
                    ev_copy = dict(site.evidence)
                    ev_copy["measured_matmul_launches"] = matmul_calls
                    upgraded.append(
                        BottleneckFinding(
                            category=site.category,
                            name=site.name,
                            severity_score=site.severity_score + min(25.0, matmul_calls * 0.4),
                            peak_bytes=site.peak_bytes,
                            call_count=matmul_calls,
                            cpu_time_us=matmul_cpu_us,
                            device_time_us=matmul_dev_us,
                            shapes=matmul_shapes[:4],
                            recommended_patch=site.recommended_patch,
                            evidence=ev_copy,
                        )
                    )
                expert_loop_sites = upgraded
            else:
                launch_count_hotspots.append(
                    BottleneckFinding(
                        category="lora_optimizer_launch_explosion",
                        name=f"High-frequency GEMM launch burst ({matmul_calls} calls)",
                        severity_score=30.0 + min(40.0, matmul_calls * 0.5),
                        call_count=matmul_calls,
                        cpu_time_us=matmul_cpu_us,
                        device_time_us=matmul_dev_us,
                        shapes=matmul_shapes[:4],
                        recommended_patch="GroupedExpertMoEDispatch",
                        evidence={"matmul_calls": matmul_calls},
                    )
                )

        if opt_calls > 0:
            launch_count_hotspots.append(
                BottleneckFinding(
                    category="lora_optimizer_launch_explosion",
                    name=f"Optimizer kernel launch burst ({opt_calls} launches)",
                    severity_score=24.0 + min(35.0, opt_calls * 0.4),
                    call_count=opt_calls,
                    cpu_time_us=opt_cpu_us,
                    device_time_us=opt_dev_us,
                    recommended_patch="FusedInplaceLoraLinear",
                    evidence={"optimizer_ops": opt_ops_seen},
                )
            )

        peak_allocations.sort(key=lambda f: (f.severity_score, f.peak_bytes), reverse=True)
        copy_transpose_events.sort(key=lambda f: (f.severity_score, f.peak_bytes), reverse=True)
        expert_loop_sites.sort(key=lambda f: (f.severity_score, f.call_count), reverse=True)
        launch_count_hotspots.sort(key=lambda f: (f.severity_score, f.call_count), reverse=True)

        ranked = sorted(
            [*peak_allocations, *copy_transpose_events, *expert_loop_sites, *launch_count_hotspots],
            key=lambda f: (f.severity_score, f.peak_bytes, f.call_count),
            reverse=True,
        )

        return CartographyReport(
            ranked_findings=ranked,
            peak_allocations=peak_allocations,
            copy_transpose_events=copy_transpose_events,
            expert_loop_sites=expert_loop_sites,
            launch_count_hotspots=launch_count_hotspots,
            total_op_launches=total_op_launches,
            total_copy_bytes=total_copy_bytes,
            max_single_tensor_bytes=max_single_tensor_bytes,
        )

    def profile_step(
        self,
        model: nn.Module,
        step_fn: Callable[[], torch.Tensor],
        *,
        optimizer: torch.optim.Optimizer | None = None,
        run_backward: bool = True,
    ) -> CartographyReport:
        """Profile a full forward (+ optional backward & optimizer) step on CPU or CUDA."""
        module_findings = self.inspect_module_ast(model)
        alloc_by_module: dict[str, dict[str, Any]] = {}
        handles: list[torch.utils.hooks.RemovableHandle] = []

        def _make_hook(mod_label: str) -> Callable[[nn.Module, Any, Any], None]:
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                for t in _iter_tensors(out):
                    nbytes = t.numel() * t.element_size()
                    prev = alloc_by_module.get(mod_label)
                    if prev is None:
                        alloc_by_module[mod_label] = {
                            "module": mod_label,
                            "nbytes": nbytes,
                            "shape": tuple(int(d) for d in t.shape),
                            "dtype": str(t.dtype),
                            "call_count": 1,
                            "non_contiguous": not t.is_contiguous(),
                        }
                    else:
                        prev["call_count"] += 1
                        if nbytes > prev["nbytes"]:
                            prev["nbytes"] = nbytes
                            prev["shape"] = tuple(int(d) for d in t.shape)
                            prev["dtype"] = str(t.dtype)
                        if not t.is_contiguous():
                            prev["non_contiguous"] = True

            return _hook

        for mod_path, submod in model.named_modules():
            if mod_path:
                handles.append(submod.register_forward_hook(_make_hook(mod_path)))

        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available() and any(p.is_cuda for p in model.parameters()):
            activities.append(torch.profiler.ProfilerActivity.CUDA)

        try:
            with torch.profiler.profile(
                activities=activities,
                record_shapes=True,
                profile_memory=True,
            ) as prof:
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                loss = step_fn()
                if run_backward and isinstance(loss, torch.Tensor) and loss.requires_grad:
                    loss.backward()
                if optimizer is not None:
                    optimizer.step()
        finally:
            for h in handles:
                h.remove()

        events = prof.key_averages(group_by_input_shape=True)
        return self.ingest_profiler_events(
            events,
            module_findings=module_findings,
            tensor_allocations=list(alloc_by_module.values()),
        )

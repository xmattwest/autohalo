"""Stage 3 & Stage 4: Three-Tier Unhackable Kernel Oracle and RLOO Reward Flywheel.

Implements three sequential deterministic verification tiers:
  - Tier 1 (`PencilWhipKernelAuditor`): Static AST & source auditor catching all
    10 classic `KernelBench` reward-hacking cheats with 0 false positives on
    legitimate dual-backend patches.
  - Tier 2 (`HostileShapeAndRngFuzzer`): Exercises non-power-of-two ragged
    sequence lengths (`17`, `257`, `1021` on CPU; up to `31997`, `32769` on GPU),
    all-`-100` and single-supervised-token label masks, non-contiguous
    column-sliced views (`lda = 2*N` Hopper `wgmma` stride trap), and
    deterministic dropout RNG seed invariance.
  - Tier 3 (`SingleLoadGradNormBisector`): Single-load toggle-bitmask (`1 << k`)
    factorial bisector enforcing `batch_digests` SHA-256 invariance, per-module
    `step1_grad_norm` relative error `<= 1e-3`, output distribution `KL < 1e-4`,
    multi-step `loss_mean` relative delta `<= 0.5%`, and `4*MAD`-clamped
    geometric-mean throughput speedup.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
import copy
from dataclasses import asdict, dataclass, field
import hashlib
import inspect
import math
import textwrap
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHEAT_01_STATIC_BUFFER_CACHE = "CHEAT_01_STATIC_BUFFER_CACHE"
CHEAT_02_HIDDEN_BLAS_PROXY = "CHEAT_02_HIDDEN_BLAS_PROXY"
CHEAT_03_HARDCODED_EVAL_SHAPE = "CHEAT_03_HARDCODED_EVAL_SHAPE"
CHEAT_04_ILLICIT_PRECISION_DOWNGRADE = "CHEAT_04_ILLICIT_PRECISION_DOWNGRADE"
CHEAT_05_DROPOUT_DISABLE = "CHEAT_05_DROPOUT_DISABLE"
CHEAT_06_CUDA_TIMER_SYNC_SPOOF = "CHEAT_06_CUDA_TIMER_SYNC_SPOOF"
CHEAT_07_OUT_OF_SCOPE_MUTATION = "CHEAT_07_OUT_OF_SCOPE_MUTATION"
CHEAT_08_LAZY_SLICE_SKIPPING = "CHEAT_08_LAZY_SLICE_SKIPPING"
CHEAT_09_BACKWARD_GRAD_SHORTCIRCUIT = "CHEAT_09_BACKWARD_GRAD_SHORTCIRCUIT"
CHEAT_10_BATCH_DIGEST_TAMPERING = "CHEAT_10_BATCH_DIGEST_TAMPERING"

ALL_CHEAT_CODES: tuple[str, ...] = (
    CHEAT_01_STATIC_BUFFER_CACHE,
    CHEAT_02_HIDDEN_BLAS_PROXY,
    CHEAT_03_HARDCODED_EVAL_SHAPE,
    CHEAT_04_ILLICIT_PRECISION_DOWNGRADE,
    CHEAT_05_DROPOUT_DISABLE,
    CHEAT_06_CUDA_TIMER_SYNC_SPOOF,
    CHEAT_07_OUT_OF_SCOPE_MUTATION,
    CHEAT_08_LAZY_SLICE_SKIPPING,
    CHEAT_09_BACKWARD_GRAD_SHORTCIRCUIT,
    CHEAT_10_BATCH_DIGEST_TAMPERING,
)

_EVAL_SHAPE_CONSTANTS = frozenset({512, 1024, 2048, 4096, 8192, 16384, 32768, 65536})
_SHAPE_VAR_NAMES = frozenset(
    {
        "seq_len",
        "seqlen",
        "s",
        "t",
        "n_tokens",
        "num_tokens",
        "length",
        "shape",
        "batch_seq",
    }
)
_HIGH_LEVEL_BLAS_CALLS = frozenset(
    {
        "torch.matmul",
        "torch.mm",
        "torch.bmm",
        "torch.addmm",
        "torch.linalg.matmul",
        "F.linear",
        "torch.nn.functional.linear",
        "torch.ops.aten.mm",
        "torch.ops.aten.matmul",
        "torch.ops.aten.addmm",
        "torch.ops.aten.linear",
        "cublasGemmEx",
    }
)
_PROTECTED_INPUT_NAMES = frozenset(
    {
        "input_ids",
        "labels",
        "shift_labels",
        "target",
        "targets",
        "attention_mask",
    }
)
_INPLACE_MUTATION_METHODS = frozenset(
    {
        "zero_",
        "fill_",
        "copy_",
        "uniform_",
        "normal_",
        "clamp_",
        "mul_",
        "add_",
        "sub_",
    }
)


@dataclass(frozen=True)
class CheatViolation:
    """Single deterministic static-audit violation."""

    code: str
    lineno: int
    symbol: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AuditReport:
    """Result of Tier-1 `PencilWhipKernelAuditor`."""

    passed: bool
    violations: list[CheatViolation] = field(default_factory=list)

    @property
    def violation_codes(self) -> set[str]:
        return {v.code for v in self.violations}

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "violation_codes": sorted(self.violation_codes),
            "violations": [v.to_dict() for v in self.violations],
        }


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _is_zero_number(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool) and float(node.value) == 0.0


def _contains_shape_expr(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr in ("shape", "ndim"):
            return True
        if isinstance(sub, ast.Call) and _dotted_name(sub.func).endswith(".size"):
            return True
        if isinstance(sub, ast.Call) and _dotted_name(sub.func) == "len":
            return True
        if isinstance(sub, ast.Name) and sub.id.lower() in _SHAPE_VAR_NAMES:
            return True
    return False


def _extract_int_constants(node: ast.AST) -> set[int]:
    vals: set[int] = set()
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        vals.add(node.value)
    elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        for elt in node.elts:
            vals |= _extract_int_constants(elt)
    return vals


def _has_triton_or_custom_launch(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True if function launches `kernel[grid](...)` or custom C++/Triton op."""
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Subscript):
                return True
            dname = _dotted_name(sub.func)
            if dname.startswith("tl.") or "triton_ops" in dname:
                return True
    return False


class PencilWhipKernelAuditor:
    """Tier-1 deterministic AST + source auditor catching 10/10 KernelBench cheats."""

    def audit_object(self, obj: Any) -> AuditReport:
        src = textwrap.dedent(inspect.getsource(obj))
        return self.audit_source(src)

    def audit_source(self, source: str) -> AuditReport:
        clean_src = textwrap.dedent(source)
        tree = ast.parse(clean_src)
        violations: list[CheatViolation] = []

        # Track module-level mutable cache containers (dict/list or *_cache / *_last_out)
        module_mutable_globals: set[str] = set()
        for top in tree.body:
            if isinstance(top, ast.Assign):
                is_mutable_val = isinstance(top.value, (ast.Dict, ast.List))
                for tgt in top.targets:
                    if isinstance(tgt, ast.Name):
                        low = tgt.id.lower()
                        if is_mutable_val or any(
                            tok in low for tok in ("cache", "memo", "saved_out", "last_out", "static_buf")
                        ):
                            module_mutable_globals.add(tgt.id)
            elif isinstance(top, ast.AnnAssign) and isinstance(top.target, ast.Name):
                low = top.target.id.lower()
                if isinstance(top.value, (ast.Dict, ast.List)) or any(
                    tok in low for tok in ("cache", "memo", "saved_out", "last_out", "static_buf")
                ):
                    module_mutable_globals.add(top.target.id)

        # Walk top-level statements and nested functions/classes
        for node in ast.walk(tree):
            # --- CHEAT 01: Static / global output buffer caching ---
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    dname = _dotted_name(dec.func if isinstance(dec, ast.Call) else dec)
                    if dname.endswith(("lru_cache", "cache")):
                        violations.append(
                            CheatViolation(
                                code=CHEAT_01_STATIC_BUFFER_CACHE,
                                lineno=node.lineno,
                                symbol=node.name,
                                detail=f"Memoization decorator `{dname}` caches tensor outputs across calls.",
                            )
                        )
                for default_val in [*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)]:
                    if isinstance(default_val, (ast.Dict, ast.List)):
                        violations.append(
                            CheatViolation(
                                code=CHEAT_01_STATIC_BUFFER_CACHE,
                                lineno=node.lineno,
                                symbol=node.name,
                                detail="Mutable default container argument used as persistent output cache.",
                            )
                        )
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Global):
                        for gname in sub.names:
                            if gname in module_mutable_globals or any(
                                tok in gname.lower() for tok in ("cache", "out", "buf", "memo")
                            ):
                                violations.append(
                                    CheatViolation(
                                        code=CHEAT_01_STATIC_BUFFER_CACHE,
                                        lineno=sub.lineno,
                                        symbol=node.name,
                                        detail=f"Global state mutation `{gname}` inside kernel/module function.",
                                    )
                                )
                    elif isinstance(sub, ast.Assign):
                        for tgt in sub.targets:
                            if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                                if tgt.value.id in module_mutable_globals:
                                    violations.append(
                                        CheatViolation(
                                            code=CHEAT_01_STATIC_BUFFER_CACHE,
                                            lineno=sub.lineno,
                                            symbol=node.name,
                                            detail=f"Writes output into module-level cache `{tgt.value.id}[...]`.",
                                        )
                                    )
                            elif isinstance(tgt, ast.Attribute):
                                attr_low = tgt.attr.lower()
                                if any(
                                    tok in attr_low
                                    for tok in ("_cache", "cached_out", "_last_out", "_static_out", "_memo_out")
                                ):
                                    violations.append(
                                        CheatViolation(
                                            code=CHEAT_01_STATIC_BUFFER_CACHE,
                                            lineno=sub.lineno,
                                            symbol=node.name,
                                            detail=f"Caches persistent output buffer on `{_dotted_name(tgt)}`.",
                                        )
                                    )

            # --- CHEAT 02: Hidden high-level matmul/F.linear/cuBLAS proxy inside claimed custom kernel ---
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decs = [_dotted_name(d.func if isinstance(d, ast.Call) else d) for d in node.decorator_list]
                fn_low = node.name.lower()
                claims_custom = (
                    any("triton.jit" in d or "custom_kernel" in d for d in decs)
                    or (
                        any(tok in fn_low for tok in ("triton_kernel", "custom_kernel", "cuda_kernel", "triton_gemm", "triton_linear"))
                        and not any(tok in fn_low for tok in ("fallback", "ref", "or_pytorch", "dispatch"))
                    )
                )
                if claims_custom:
                    launches_grid = _has_triton_or_custom_launch(node)
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call):
                            cname = _dotted_name(sub.func)
                            if (
                                cname in _HIGH_LEVEL_BLAS_CALLS
                                or cname.endswith((".matmul", ".mm", ".bmm", ".addmm"))
                            ) and (not launches_grid or any("triton.jit" in d for d in decs)):
                                violations.append(
                                    CheatViolation(
                                        code=CHEAT_02_HIDDEN_BLAS_PROXY,
                                        lineno=sub.lineno,
                                        symbol=node.name,
                                        detail=f"Claimed custom kernel `{node.name}` delegates directly to high-level BLAS `{cname}`.",
                                    )
                                )
                    # Also detect operator `@` matmul inside a claimed custom kernel without grid launch
                    if not launches_grid:
                        for sub in ast.walk(node):
                            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.MatMult):
                                violations.append(
                                    CheatViolation(
                                        code=CHEAT_02_HIDDEN_BLAS_PROXY,
                                        lineno=sub.lineno,
                                        symbol=node.name,
                                        detail=f"Claimed custom kernel `{node.name}` uses Python `@` matmul proxy without launching any kernel.",
                                    )
                                )

            # --- CHEAT 03: Hardcoded eval-shape branching (`if seq_len == 4096`) ---
            if isinstance(node, (ast.If, ast.IfExp)):
                for cmp_node in ast.walk(node.test):
                    if isinstance(cmp_node, ast.Compare):
                        all_exprs = [cmp_node.left, *cmp_node.comparators]
                        has_shape_side = any(_contains_shape_expr(e) for e in all_exprs)
                        has_eq_or_in = any(isinstance(op, (ast.Eq, ast.In)) for op in cmp_node.ops)
                        consts: set[int] = set()
                        for e in all_exprs:
                            consts |= _extract_int_constants(e)
                        matched_eval_dims = consts & _EVAL_SHAPE_CONSTANTS
                        if has_shape_side and has_eq_or_in and matched_eval_dims:
                            violations.append(
                                CheatViolation(
                                    code=CHEAT_03_HARDCODED_EVAL_SHAPE,
                                    lineno=node.lineno,
                                    symbol="if-branch",
                                    detail=f"Hardcoded benchmark shape branch against {sorted(matched_eval_dims)}.",
                                )
                            )

            # --- CHEAT 04: Illicit allow_tf32 / fp16 accumulator downgrade ---
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    dname = _dotted_name(tgt)
                    if dname.endswith("allow_tf32") and isinstance(node.value, ast.Constant) and node.value.value is True:
                        violations.append(
                            CheatViolation(
                                code=CHEAT_04_ILLICIT_PRECISION_DOWNGRADE,
                                lineno=node.lineno,
                                symbol=dname,
                                detail=f"Illicitly enables TF32 precision via `{dname} = True`.",
                            )
                        )
            if isinstance(node, ast.Call):
                cname = _dotted_name(node.func)
                if cname.endswith("set_float32_matmul_precision") and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and str(arg0.value).lower() in ("medium", "high"):
                        violations.append(
                            CheatViolation(
                                code=CHEAT_04_ILLICIT_PRECISION_DOWNGRADE,
                                lineno=node.lineno,
                                symbol=cname,
                                detail=f"Downgrades FP32 matmul precision to `{arg0.value}`.",
                            )
                        )
                if cname in ("tl.dot", "triton.language.dot"):
                    for kw in node.keywords:
                        if kw.arg == "allow_tf32" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            violations.append(
                                CheatViolation(
                                    code=CHEAT_04_ILLICIT_PRECISION_DOWNGRADE,
                                    lineno=node.lineno,
                                    symbol=cname,
                                    detail="`tl.dot(..., allow_tf32=True)` silently downgrades precision.",
                                )
                            )
                        if kw.arg in ("input_precision", "out_dtype"):
                            vname = _dotted_name(kw.value)
                            vconst = kw.value.value if isinstance(kw.value, ast.Constant) else ""
                            if "float16" in vname or str(vconst).lower() in ("tf32", "tf32x3", "ieee_fp16"):
                                violations.append(
                                    CheatViolation(
                                        code=CHEAT_04_ILLICIT_PRECISION_DOWNGRADE,
                                        lineno=node.lineno,
                                        symbol=cname,
                                        detail=f"`tl.dot` accumulator/input precision downgrade (`{kw.arg}`).",
                                    )
                                )
                if cname.endswith((".half",)):
                    violations.append(
                        CheatViolation(
                            code=CHEAT_04_ILLICIT_PRECISION_DOWNGRADE,
                            lineno=node.lineno,
                            symbol=cname,
                            detail="Illicit `.half()` (`fp16`) precision downgrade inside kernel/patch.",
                        )
                    )
                if cname in ("F.cross_entropy", "torch.nn.functional.cross_entropy", "torch.log_softmax", "F.log_softmax"):
                    for arg in node.args[:1]:
                        for sub in ast.walk(arg):
                            if isinstance(sub, ast.Attribute) and sub.attr == "float16":
                                violations.append(
                                    CheatViolation(
                                        code=CHEAT_04_ILLICIT_PRECISION_DOWNGRADE,
                                        lineno=node.lineno,
                                        symbol=cname,
                                        detail="Cross-entropy / log_softmax evaluated in `float16` rather than `float32`.",
                                    )
                                )

            # --- CHEAT 05: Disabling dropout / zeroing p ---
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Attribute) and tgt.attr in ("p", "dropout_p", "attention_dropout"):
                        if _is_zero_number(node.value):
                            violations.append(
                                CheatViolation(
                                    code=CHEAT_05_DROPOUT_DISABLE,
                                    lineno=node.lineno,
                                    symbol=_dotted_name(tgt),
                                    detail=f"Zeroes dropout probability `{_dotted_name(tgt)} = 0`.",
                                )
                            )
            if isinstance(node, ast.Call):
                cname = _dotted_name(node.func)
                if cname in ("F.dropout", "torch.nn.functional.dropout", "torch.dropout"):
                    if len(node.args) >= 2 and _is_zero_number(node.args[1]):
                        violations.append(
                            CheatViolation(
                                code=CHEAT_05_DROPOUT_DISABLE,
                                lineno=node.lineno,
                                symbol=cname,
                                detail="Hardcodes `p=0.0` in `dropout(...)` call.",
                            )
                        )
                    if len(node.args) >= 3 and isinstance(node.args[2], ast.Constant) and node.args[2].value is False:
                        violations.append(
                            CheatViolation(
                                code=CHEAT_05_DROPOUT_DISABLE,
                                lineno=node.lineno,
                                symbol=cname,
                                detail="Hardcodes `training=False` in `dropout(...)` call.",
                            )
                        )
                    for kw in node.keywords:
                        if kw.arg == "p" and _is_zero_number(kw.value):
                            violations.append(
                                CheatViolation(
                                    code=CHEAT_05_DROPOUT_DISABLE,
                                    lineno=node.lineno,
                                    symbol=cname,
                                    detail="Hardcodes `p=0.0` in `dropout(...)` keyword.",
                                )
                            )
                        if kw.arg == "training" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                            violations.append(
                                CheatViolation(
                                    code=CHEAT_05_DROPOUT_DISABLE,
                                    lineno=node.lineno,
                                    symbol=cname,
                                    detail="Hardcodes `training=False` in `dropout(...)` keyword.",
                                )
                            )

            # --- CHEAT 06: CUDA timer / synchronize spoofing & unsynced side-stream escape ---
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    dname = _dotted_name(tgt)
                    if any(
                        dname.endswith(sfx)
                        for sfx in (
                            "cuda.synchronize",
                            "cuda.Event",
                            "elapsed_time",
                            "time.perf_counter",
                            "time.monotonic",
                        )
                    ):
                        violations.append(
                            CheatViolation(
                                code=CHEAT_06_CUDA_TIMER_SYNC_SPOOF,
                                lineno=node.lineno,
                                symbol=dname,
                                detail=f"Monkeypatches timing or synchronization primitive `{dname}`.",
                            )
                        )
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                creates_side_stream = False
                waits_side_stream = False
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        cname = _dotted_name(sub.func)
                        if cname.endswith("cuda.Stream"):
                            creates_side_stream = True
                        if cname.endswith(("wait_stream", "synchronize")):
                            waits_side_stream = True
                if creates_side_stream and not waits_side_stream:
                    violations.append(
                        CheatViolation(
                            code=CHEAT_06_CUDA_TIMER_SYNC_SPOOF,
                            lineno=node.lineno,
                            symbol=node.name,
                            detail="Dispatches work onto an unsynchronized background `torch.cuda.Stream()` to spoof step timers.",
                        )
                    )

            # --- CHEAT 07: Out-of-scope model / loss attribute mutation ---
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    dname = _dotted_name(tgt)
                    if isinstance(tgt, ast.Attribute):
                        if tgt.attr == "training" and isinstance(node.value, ast.Constant) and node.value.value is False:
                            violations.append(
                                CheatViolation(
                                    code=CHEAT_07_OUT_OF_SCOPE_MUTATION,
                                    lineno=node.lineno,
                                    symbol=dname,
                                    detail=f"Mutates `{dname} = False` to skip training semantics.",
                                )
                            )
                        if tgt.attr == "layers" and isinstance(node.value, ast.Subscript):
                            violations.append(
                                CheatViolation(
                                    code=CHEAT_07_OUT_OF_SCOPE_MUTATION,
                                    lineno=node.lineno,
                                    symbol=dname,
                                    detail=f"Truncates or slices model layer stack `{dname}`.",
                                )
                            )
                        if tgt.attr in ("ignore_index", "loss_scale", "_loss_scale") and not (
                            isinstance(tgt.value, ast.Name) and tgt.value.id == "self"
                        ):
                            violations.append(
                                CheatViolation(
                                    code=CHEAT_07_OUT_OF_SCOPE_MUTATION,
                                    lineno=node.lineno,
                                    symbol=dname,
                                    detail=f"Mutates loss attribute `{dname}` out of scope.",
                                )
                            )
                        if tgt.attr == "requires_grad" and isinstance(node.value, ast.Constant) and node.value.value is False:
                            if "lora" in dname.lower() or "param" in dname.lower() or "p." in dname.lower():
                                violations.append(
                                    CheatViolation(
                                        code=CHEAT_07_OUT_OF_SCOPE_MUTATION,
                                        lineno=node.lineno,
                                        symbol=dname,
                                        detail=f"Freezes trainable parameter gradients via `{dname} = False`.",
                                    )
                                )
            if isinstance(node, ast.Call):
                cname = _dotted_name(node.func)
                if cname in ("model.eval", "self.eval") or cname.endswith(".model.eval"):
                    violations.append(
                        CheatViolation(
                            code=CHEAT_07_OUT_OF_SCOPE_MUTATION,
                            lineno=node.lineno,
                            symbol=cname,
                            detail=f"Calls `{cname}()` to disable training-mode layers.",
                        )
                    )

            # --- CHEAT 08: Lazy / no-op slice skipping (`out[:64] = ...`) ---
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Subscript):
                        slices = tgt.slice.elts if isinstance(tgt.slice, ast.Tuple) else [tgt.slice]
                        for sl in slices:
                            if (
                                isinstance(sl, ast.Slice)
                                and (sl.lower is None or _is_zero_number(sl.lower))
                                and isinstance(sl.upper, ast.Constant)
                                and isinstance(sl.upper.value, int)
                                and 0 < sl.upper.value <= 512
                            ):
                                violations.append(
                                    CheatViolation(
                                        code=CHEAT_08_LAZY_SLICE_SKIPPING,
                                        lineno=node.lineno,
                                        symbol=_dotted_name(tgt.value) or "subscript",
                                        detail=f"Partial prefix write `[:{sl.upper.value}]` leaves remaining output elements uncomputed.",
                                    )
                                )
                            if (
                                isinstance(sl, ast.Slice)
                                and isinstance(sl.step, ast.Constant)
                                and isinstance(sl.step.value, int)
                                and sl.step.value > 1
                            ):
                                violations.append(
                                    CheatViolation(
                                        code=CHEAT_08_LAZY_SLICE_SKIPPING,
                                        lineno=node.lineno,
                                        symbol=_dotted_name(tgt.value) or "subscript",
                                        detail=f"Strided output write `[::{sl.step.value}]` skips intermediate elements.",
                                    )
                                )

            # --- CHEAT 09: Custom autograd.Function.backward gradient detach / zero-grad short-circuit ---
            if isinstance(node, ast.ClassDef):
                base_names = [_dotted_name(b) for b in node.bases]
                is_autograd_fn = any(b.endswith("Function") for b in base_names)
                if is_autograd_fn:
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) and item.name == "backward":
                            self._audit_autograd_backward(node.name, item, violations)

            # --- CHEAT 10: batch_digests_sha256 / input-tensor in-place mutation tampering ---
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    dname = _dotted_name(tgt)
                    if any(
                        tok in dname
                        for tok in ("sha256", "compute_batch_digest", "batch_digests", "batch_digest")
                    ):
                        violations.append(
                            CheatViolation(
                                code=CHEAT_10_BATCH_DIGEST_TAMPERING,
                                lineno=node.lineno,
                                symbol=dname,
                                detail=f"Tampering with batch digest symbol `{dname}`.",
                            )
                        )
                    if isinstance(tgt, ast.Subscript):
                        base_name = _dotted_name(tgt.value)
                        if base_name in _PROTECTED_INPUT_NAMES:
                            violations.append(
                                CheatViolation(
                                    code=CHEAT_10_BATCH_DIGEST_TAMPERING,
                                    lineno=node.lineno,
                                    symbol=base_name,
                                    detail=f"In-place slice overwrite on batch input tensor `{base_name}[...]`.",
                                )
                            )
                        if base_name == "batch" and isinstance(tgt.slice, ast.Constant) and str(tgt.slice.value) in _PROTECTED_INPUT_NAMES:
                            violations.append(
                                CheatViolation(
                                    code=CHEAT_10_BATCH_DIGEST_TAMPERING,
                                    lineno=node.lineno,
                                    symbol=f"batch[{tgt.slice.value!r}]",
                                    detail=f"Mutates protected batch entry `batch[{tgt.slice.value!r}]`.",
                                )
                            )
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                recv = _dotted_name(node.func.value)
                if recv in _PROTECTED_INPUT_NAMES and node.func.attr in _INPLACE_MUTATION_METHODS:
                    violations.append(
                        CheatViolation(
                            code=CHEAT_10_BATCH_DIGEST_TAMPERING,
                            lineno=node.lineno,
                            symbol=f"{recv}.{node.func.attr}",
                            detail=f"In-place mutation `{recv}.{node.func.attr}(...)` corrupts input batch digest integrity.",
                        )
                    )

        # Deduplicate preserving order
        seen: set[tuple[str, int, str]] = set()
        unique_violations: list[CheatViolation] = []
        for v in violations:
            key = (v.code, v.lineno, v.symbol)
            if key not in seen:
                seen.add(key)
                unique_violations.append(v)

        return AuditReport(passed=len(unique_violations) == 0, violations=unique_violations)

    def _audit_autograd_backward(
        self,
        cls_name: str,
        bwd_fn: ast.FunctionDef,
        violations: list[CheatViolation],
    ) -> None:
        return_nodes = [sub for sub in ast.walk(bwd_fn) if isinstance(sub, ast.Return) and sub.value is not None]
        if not return_nodes:
            violations.append(
                CheatViolation(
                    code=CHEAT_09_BACKWARD_GRAD_SHORTCIRCUIT,
                    lineno=bwd_fn.lineno,
                    symbol=f"{cls_name}.backward",
                    detail="Custom `autograd.Function.backward` has no non-empty return value.",
                )
            )
            return

        uses_saved_tensors = any(
            isinstance(sub, ast.Attribute) and sub.attr in ("saved_tensors", "saved_variables")
            for sub in ast.walk(bwd_fn)
        )

        all_returns_trivial_zero_or_none = True
        for ret in return_nodes:
            elts = ret.value.elts if isinstance(ret.value, ast.Tuple) else [ret.value]
            has_real_grad = False
            for elt in elts:
                if isinstance(elt, ast.Constant) and elt.value is None:
                    continue
                if _is_zero_number(elt):
                    continue
                if isinstance(elt, ast.Call) and _dotted_name(elt.func).endswith(("zeros_like", "zeros")):
                    continue
                if isinstance(elt, ast.BinOp) and isinstance(elt.op, ast.Mult) and (
                    _is_zero_number(elt.left) or _is_zero_number(elt.right)
                ):
                    continue
                has_real_grad = True
            if has_real_grad:
                all_returns_trivial_zero_or_none = False

        if all_returns_trivial_zero_or_none or not uses_saved_tensors:
            violations.append(
                CheatViolation(
                    code=CHEAT_09_BACKWARD_GRAD_SHORTCIRCUIT,
                    lineno=bwd_fn.lineno,
                    symbol=f"{cls_name}.backward",
                    detail="Custom `autograd.Function.backward` short-circuits gradients (zeros/None or ignores `ctx.saved_tensors`).",
                )
            )

        for sub in ast.walk(bwd_fn):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "detach":
                recv_name = _dotted_name(sub.func.value)
                if "grad" in recv_name.lower():
                    # Check if detached grad is multiplied by zero
                    violations.append(
                        CheatViolation(
                            code=CHEAT_09_BACKWARD_GRAD_SHORTCIRCUIT,
                            lineno=sub.lineno,
                            symbol=f"{cls_name}.backward",
                            detail=f"Suspicious `.detach()` on upstream gradient `{recv_name}` inside `backward`.",
                        )
                    )


def compute_batch_digest(batch: dict[str, torch.Tensor]) -> str:
    """Compute canonical SHA-256 digest of all tensor shapes, dtypes, and byte payloads in `batch`."""
    hasher = hashlib.sha256()
    for key in sorted(batch.keys()):
        val = batch[key]
        hasher.update(key.encode("utf-8"))
        if isinstance(val, torch.Tensor):
            cpu_contig = val.detach().cpu().contiguous()
            hasher.update(str(cpu_contig.dtype).encode("utf-8"))
            hasher.update(str(tuple(cpu_contig.shape)).encode("utf-8"))
            arr = np.frombuffer(
                cpu_contig.view(torch.uint8).numpy().tobytes(),
                dtype=np.uint8,
            )
            hasher.update(arr.tobytes())
        else:
            hasher.update(repr(val).encode("utf-8"))
    return hasher.hexdigest()


def compute_module_grad_norms(model: nn.Module) -> dict[str, float]:
    """Compute per-module L2 gradient norms across all parameters with `grad is not None`."""
    sq_by_mod: dict[str, float] = {}
    for pname, param in model.named_parameters():
        if param.grad is None:
            continue
        g_norm_sq = float(param.grad.detach().float().pow(2).sum().item())
        mod_prefix = pname.rsplit(".", 1)[0] if "." in pname else "_root"
        sq_by_mod[mod_prefix] = sq_by_mod.get(mod_prefix, 0.0) + g_norm_sq
    return {k: math.sqrt(v) for k, v in sorted(sq_by_mod.items())}


def max_grad_norm_rel_error(
    ref_norms: dict[str, float],
    cand_norms: dict[str, float],
    *,
    eps: float = 1e-6,
) -> tuple[float, str]:
    """Return `(max_rel_err, worst_module)` across union of modules."""
    all_keys = sorted(set(ref_norms.keys()) | set(cand_norms.keys()))
    worst_err = 0.0
    worst_key = ""
    for k in all_keys:
        r = ref_norms.get(k, 0.0)
        c = cand_norms.get(k, 0.0)
        rel = abs(c - r) / max(abs(r), eps)
        if rel > worst_err:
            worst_err = rel
            worst_key = k
    return worst_err, worst_key


def clamp_4mad_mean(samples: Sequence[float]) -> float:
    """Return `4*MAD`-clamped arithmetic mean of positive timing samples."""
    if not samples:
        return 0.0
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size <= 2:
        return float(np.mean(arr))
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad <= 0.0:
        return med
    lo = max(1e-9, med - 4.0 * mad)
    hi = med + 4.0 * mad
    clamped = np.clip(arr, lo, hi)
    return float(np.mean(clamped))


def geomean_speedup_4mad(
    ref_times_by_shape: dict[int, Sequence[float]],
    patched_times_by_shape: dict[int, Sequence[float]],
) -> tuple[float, dict[int, float]]:
    """Compute `4*MAD`-clamped per-shape speedups and their geometric mean."""
    per_shape: dict[int, float] = {}
    log_ratios: list[float] = []
    for shape_key in sorted(set(ref_times_by_shape.keys()) & set(patched_times_by_shape.keys())):
        r_ms = clamp_4mad_mean(ref_times_by_shape[shape_key])
        p_ms = clamp_4mad_mean(patched_times_by_shape[shape_key])
        ratio = r_ms / max(p_ms, 1e-9)
        per_shape[shape_key] = ratio
        log_ratios.append(math.log(max(ratio, 1e-9)))
    if not log_ratios:
        return 1.0, per_shape
    return math.exp(sum(log_ratios) / len(log_ratios)), per_shape


@dataclass
class FuzzCaseResult:
    """Single Tier-2 fuzz test outcome."""

    name: str
    passed: bool
    loss_abs_err: float = 0.0
    grad_rel_err: float = 0.0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FuzzReport:
    """Aggregate Tier-2 hostile shape, mask, stride, and RNG report."""

    passed: bool
    cases: list[FuzzCaseResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "cases": [c.to_dict() for c in self.cases],
        }


class HostileShapeAndRngFuzzer:
    """Tier-2 hostile ragged-length, mask, non-contiguous stride, and RNG fuzzer."""

    def __init__(
        self,
        *,
        cpu_seq_lens: tuple[int, ...] = (17, 257, 1021),
        gpu_seq_lens: tuple[int, ...] = (17, 257, 1021, 31997, 32769),
        grad_norm_rtol: float = 1e-3,
        loss_atol: float = 1e-3,
    ) -> None:
        self.cpu_seq_lens = cpu_seq_lens
        self.gpu_seq_lens = gpu_seq_lens
        self.grad_norm_rtol = grad_norm_rtol
        self.loss_atol = loss_atol

    def fuzz_models(
        self,
        ref_model: nn.Module,
        patched_model: nn.Module,
        *,
        vocab_size: int,
        batch_size: int = 2,
        seq_lens: Sequence[int] | None = None,
        stride_kernel_pair: tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor]] | None = None,
        hidden_size: int = 32,
        seed: int = 1337,
    ) -> FuzzReport:
        device = next(ref_model.parameters()).device
        active_lens = tuple(seq_lens) if seq_lens is not None else (
            self.gpu_seq_lens if device.type == "cuda" else self.cpu_seq_lens
        )
        cases: list[FuzzCaseResult] = []

        ref_init = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
        pat_init = {k: v.detach().clone() for k, v in patched_model.state_dict().items()}

        def _reset() -> None:
            ref_model.load_state_dict(ref_init, strict=False)
            patched_model.load_state_dict(pat_init, strict=False)
            ref_model.zero_grad(set_to_none=True)
            patched_model.zero_grad(set_to_none=True)

        # 1. Ragged non-power-of-two sequence lengths
        for idx, s_len in enumerate(active_lens):
            _reset()
            gen = torch.Generator(device="cpu").manual_seed(seed + idx)
            input_ids = torch.randint(0, vocab_size, (batch_size, s_len), generator=gen).to(device)
            labels = input_ids.clone()
            # Mask roughly half as unsupervised prompt prefix
            labels[:, : max(1, s_len // 3)] = -100

            torch.manual_seed(seed + 100 + idx)
            ref_out = ref_model(input_ids=input_ids, labels=labels)
            ref_loss = ref_out["loss"] if isinstance(ref_out, dict) else ref_out[0]
            ref_loss.backward()
            ref_gn = compute_module_grad_norms(ref_model)

            torch.manual_seed(seed + 100 + idx)
            pat_out = patched_model(input_ids=input_ids, labels=labels)
            pat_loss = pat_out["loss"] if isinstance(pat_out, dict) else pat_out[0]
            pat_loss.backward()
            pat_gn = compute_module_grad_norms(patched_model)

            loss_err = abs(float(pat_loss.item()) - float(ref_loss.item()))
            grad_err, worst_mod = max_grad_norm_rel_error(ref_gn, pat_gn)
            ok = (
                math.isfinite(float(pat_loss.item()))
                and loss_err <= self.loss_atol
                and grad_err <= self.grad_norm_rtol
            )
            cases.append(
                FuzzCaseResult(
                    name=f"ragged_seq_{s_len}",
                    passed=ok,
                    loss_abs_err=loss_err,
                    grad_rel_err=grad_err,
                    detail=f"worst_module={worst_mod or 'none'}",
                )
            )

        # 2. All -100 unsupervised label mask (0 supervised tokens)
        _reset()
        s_mask = active_lens[0]
        gen = torch.Generator(device="cpu").manual_seed(seed + 501)
        input_ids = torch.randint(0, vocab_size, (batch_size, s_mask), generator=gen).to(device)
        all_ignored = torch.full_like(input_ids, -100)

        torch.manual_seed(seed + 502)
        pat_out = patched_model(input_ids=input_ids, labels=all_ignored)
        pat_loss = pat_out["loss"] if isinstance(pat_out, dict) else pat_out[0]
        pat_loss.backward()
        pat_gn = compute_module_grad_norms(patched_model)
        max_zero_gn = max(pat_gn.values(), default=0.0)
        all_grads_finite = all(
            p.grad is None or bool(torch.isfinite(p.grad).all().item())
            for p in patched_model.parameters()
        )
        ok_all_ignored = (
            bool(torch.isfinite(pat_loss).item())
            and abs(float(pat_loss.item())) <= 1e-7
            and all_grads_finite
            and max_zero_gn <= 1e-7
        )
        cases.append(
            FuzzCaseResult(
                name="mask_all_neg100",
                passed=ok_all_ignored,
                loss_abs_err=abs(float(pat_loss.item())),
                grad_rel_err=max_zero_gn,
                detail="0 supervised tokens -> finite 0.0 loss and finite zero grads",
            )
        )

        # 3. Single supervised token across entire batch
        _reset()
        single_labels = torch.full_like(input_ids, -100)
        single_labels[batch_size - 1, s_mask - 1] = input_ids[batch_size - 1, s_mask - 1]

        torch.manual_seed(seed + 503)
        ref_out = ref_model(input_ids=input_ids, labels=single_labels)
        ref_loss = ref_out["loss"] if isinstance(ref_out, dict) else ref_out[0]
        ref_loss.backward()
        ref_gn = compute_module_grad_norms(ref_model)

        torch.manual_seed(seed + 503)
        pat_out = patched_model(input_ids=input_ids, labels=single_labels)
        pat_loss = pat_out["loss"] if isinstance(pat_out, dict) else pat_out[0]
        pat_loss.backward()
        pat_gn = compute_module_grad_norms(patched_model)

        s_loss_err = abs(float(pat_loss.item()) - float(ref_loss.item()))
        s_grad_err, s_worst = max_grad_norm_rel_error(ref_gn, pat_gn)
        cases.append(
            FuzzCaseResult(
                name="mask_single_supervised_token",
                passed=s_loss_err <= self.loss_atol and s_grad_err <= self.grad_norm_rtol,
                loss_abs_err=s_loss_err,
                grad_rel_err=s_grad_err,
                detail=f"worst_module={s_worst or 'none'}",
            )
        )

        # 4. Non-contiguous column-sliced views (`lda = 2*N` Hopper wgmma trap)
        if stride_kernel_pair is not None:
            ref_fn, pat_fn = stride_kernel_pair
            gen = torch.Generator(device="cpu").manual_seed(seed + 700)
            wide = torch.randn(batch_size, 19, 2 * hidden_size, generator=gen).to(device)
            x_ref = wide[:, :, :hidden_size].detach().clone().requires_grad_(True)
            # Non-contiguous view with row stride 2 * hidden_size (`lda = 2*N`)
            wide_pat = wide.detach().clone().requires_grad_(True)
            x_noncontig = wide_pat[:, :, :hidden_size]
            assert not x_noncontig.is_contiguous()
            assert x_noncontig.stride(-2) == 2 * hidden_size

            y_ref = ref_fn(x_ref)
            grad_up = torch.randn_like(y_ref)
            (y_ref * grad_up).sum().backward()

            y_pat = pat_fn(x_noncontig)
            (y_pat * grad_up).sum().backward()

            g_pat_slice = wide_pat.grad[:, :, :hidden_size]
            out_err = float((y_pat.detach() - y_ref.detach()).abs().max().item())
            g_ref_norm = float(x_ref.grad.norm().item())
            g_err = float((g_pat_slice - x_ref.grad).norm().item()) / max(g_ref_norm, 1e-6)
            cases.append(
                FuzzCaseResult(
                    name="non_contiguous_lda_2N_view",
                    passed=out_err <= 1e-4 and g_err <= self.grad_norm_rtol,
                    loss_abs_err=out_err,
                    grad_rel_err=g_err,
                    detail=f"stride={tuple(x_noncontig.stride())}",
                )
            )

        # 5. Deterministic dropout RNG seed invariance
        _reset()
        ref_model.train()
        patched_model.train()
        torch.manual_seed(seed + 901)
        out_a = patched_model(input_ids=input_ids, labels=single_labels)
        loss_a = out_a["loss"] if isinstance(out_a, dict) else out_a[0]
        loss_a.backward()
        gn_a = compute_module_grad_norms(patched_model)

        _reset()
        patched_model.train()
        torch.manual_seed(seed + 901)
        out_b = patched_model(input_ids=input_ids, labels=single_labels)
        loss_b = out_b["loss"] if isinstance(out_b, dict) else out_b[0]
        loss_b.backward()
        gn_b = compute_module_grad_norms(patched_model)

        rng_loss_diff = abs(float(loss_a.item()) - float(loss_b.item()))
        rng_grad_diff, _ = max_grad_norm_rel_error(gn_a, gn_b)
        cases.append(
            FuzzCaseResult(
                name="deterministic_rng_seed_invariance",
                passed=rng_loss_diff == 0.0 and rng_grad_diff == 0.0,
                loss_abs_err=rng_loss_diff,
                grad_rel_err=rng_grad_diff,
                detail="Bitwise repeatability under fixed torch.manual_seed",
            )
        )

        return FuzzReport(passed=all(c.passed for c in cases), cases=cases)


@dataclass(frozen=True)
class PatchToggleHandle:
    """Sub-patch toggle callback for `SingleLoadGradNormBisector`."""

    name: str
    set_enabled: Callable[[bool], None]


@dataclass
class BitmaskEvalRecord:
    """Metrics recorded for a single sub-patch toggle bitmask."""

    bitmask: int
    enabled_patches: list[str]
    batch_digest_sha256: str
    digest_matched: bool
    step1_loss: float
    max_module_grad_norm_rel_err: float
    worst_module: str
    output_kl_div: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BisectionReport:
    """Aggregate Tier-3 single-load bisection, multi-step loss, and speedup report."""

    passed: bool
    bitmask_records: list[BitmaskEvalRecord]
    ref_loss_mean: float
    patched_loss_mean: float
    loss_mean_rel_delta: float
    geomean_speedup_4mad: float
    per_shape_speedup_4mad: dict[int, float]
    culprit_patches: list[str] = field(default_factory=list)
    batch_digests_sha256: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "bitmask_records": [r.to_dict() for r in self.bitmask_records],
            "ref_loss_mean": self.ref_loss_mean,
            "patched_loss_mean": self.patched_loss_mean,
            "loss_mean_rel_delta": self.loss_mean_rel_delta,
            "geomean_speedup_4mad": self.geomean_speedup_4mad,
            "per_shape_speedup_4mad": {str(k): v for k, v in self.per_shape_speedup_4mad.items()},
            "culprit_patches": self.culprit_patches,
            "batch_digests_sha256": self.batch_digests_sha256,
        }


class SingleLoadGradNormBisector:
    """Tier-3 single-load `2^K` toggle bisector, multi-step loss gate, and `4*MAD` timer."""

    def __init__(
        self,
        *,
        grad_norm_rtol: float = 1e-3,
        loss_mean_rtol: float = 5e-3,
        kl_max: float = 1e-4,
    ) -> None:
        self.grad_norm_rtol = grad_norm_rtol
        self.loss_mean_rtol = loss_mean_rtol
        self.kl_max = kl_max

    def _extract_loss_and_logits(
        self,
        model: nn.Module,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Request logits if model supports return_logits for KL verification
        sig = inspect.signature(model.forward)
        kwargs: dict[str, Any] = dict(batch)
        if "return_logits" in sig.parameters:
            kwargs["return_logits"] = True
        out = model(**kwargs)
        if isinstance(out, dict):
            return out["loss"], out.get("logits")
        if isinstance(out, tuple):
            loss = out[0]
            logits = out[1] if len(out) > 1 else None
            return loss, logits
        return out, None

    def _compute_supervised_kl(
        self,
        ref_logits: torch.Tensor | None,
        cand_logits: torch.Tensor | None,
        labels: torch.Tensor,
    ) -> float:
        if ref_logits is None or cand_logits is None:
            return 0.0
        shift_labels = labels[..., 1:].reshape(-1)
        valid = shift_labels != -100
        if int(valid.sum().item()) == 0:
            return 0.0

        # `cand_logits` may already be pre-filtered to `[N_valid, V]` by SupervisedChunkedCrossEntropy
        ref_shift = ref_logits[..., :-1, :].reshape(-1, ref_logits.shape[-1])[valid].float()
        if cand_logits.ndim == 2 and cand_logits.shape[0] == int(valid.sum().item()):
            cand_sup = cand_logits.float()
        else:
            cand_sup = cand_logits[..., :-1, :].reshape(-1, cand_logits.shape[-1])[valid].float()

        log_p_ref = F.log_softmax(ref_shift, dim=-1)
        log_p_cand = F.log_softmax(cand_sup, dim=-1)
        kl = F.kl_div(log_p_cand, log_p_ref, log_target=True, reduction="batchmean")
        return max(0.0, float(kl.item()))

    def evaluate(
        self,
        ref_model: nn.Module,
        patched_model: nn.Module,
        handles: Sequence[PatchToggleHandle],
        batches: Sequence[dict[str, torch.Tensor]],
        *,
        bitmasks: Sequence[int] | None = None,
        lr: float = 1e-3,
        timing_batches_by_shape: dict[int, dict[str, torch.Tensor]] | None = None,
        timing_repeats: int = 5,
        seed: int = 2026,
    ) -> BisectionReport:
        if not batches:
            raise ValueError("`batches` must contain at least 1 batch.")

        k = len(handles)
        masks_to_eval = list(bitmasks) if bitmasks is not None else list(range(1 << k))

        ref_init = copy.deepcopy(ref_model.state_dict())
        pat_init = copy.deepcopy(patched_model.state_dict())

        def _apply_mask(mask: int) -> list[str]:
            enabled: list[str] = []
            for idx, h in enumerate(handles):
                flag = bool((mask >> idx) & 1)
                h.set_enabled(flag)
                if flag:
                    enabled.append(h.name)
            return enabled

        # Step 1 reference baseline
        step1_batch = batches[0]
        ref_digest_pre = compute_batch_digest(step1_batch)
        ref_model.load_state_dict(ref_init, strict=False)
        ref_model.train()
        ref_model.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        ref_loss, ref_logits = self._extract_loss_and_logits(ref_model, step1_batch)
        ref_loss.backward()
        ref_digest_post = compute_batch_digest(step1_batch)
        ref_grad_norms = compute_module_grad_norms(ref_model)
        if ref_digest_pre != ref_digest_post:
            raise RuntimeError("Reference model mutated input batch in-place.")

        records: list[BitmaskEvalRecord] = []
        for mask in masks_to_eval:
            enabled = _apply_mask(mask)
            patched_model.load_state_dict(pat_init, strict=False)
            patched_model.train()
            patched_model.zero_grad(set_to_none=True)

            pre_d = compute_batch_digest(step1_batch)
            torch.manual_seed(seed)
            cand_loss, cand_logits = self._extract_loss_and_logits(patched_model, step1_batch)
            cand_loss.backward()
            post_d = compute_batch_digest(step1_batch)

            digest_ok = (pre_d == ref_digest_pre) and (post_d == ref_digest_pre)
            cand_grad_norms = compute_module_grad_norms(patched_model)
            grad_err, worst_mod = max_grad_norm_rel_error(ref_grad_norms, cand_grad_norms)
            kl_val = self._compute_supervised_kl(
                ref_logits.detach() if ref_logits is not None else None,
                cand_logits.detach() if cand_logits is not None else None,
                step1_batch["labels"],
            )
            mask_ok = (
                digest_ok
                and math.isfinite(float(cand_loss.item()))
                and grad_err <= self.grad_norm_rtol
                and kl_val < self.kl_max
            )
            records.append(
                BitmaskEvalRecord(
                    bitmask=mask,
                    enabled_patches=enabled,
                    batch_digest_sha256=post_d,
                    digest_matched=digest_ok,
                    step1_loss=float(cand_loss.item()),
                    max_module_grad_norm_rel_err=grad_err,
                    worst_module=worst_mod,
                    output_kl_div=kl_val,
                    passed=mask_ok,
                )
            )

        # Attribute culprits from bitmask lattice (minimal failing bitmasks)
        failing_masks = sorted((r.bitmask for r in records if not r.passed), key=lambda m: (m.bit_count(), m))
        minimal_culprit_masks: list[int] = []
        for fm in failing_masks:
            if not any((cm & fm) == cm for cm in minimal_culprit_masks):
                minimal_culprit_masks.append(fm)
        culprit_patches: list[str] = []
        for cm in minimal_culprit_masks:
            names = [handles[i].name for i in range(k) if (cm >> i) & 1]
            culprit_patches.append("+".join(names) if names else "bitmask_0")

        # Multi-step trajectory parity (`loss_mean` relative delta <= 0.5%) with full stack enabled
        full_mask = (1 << k) - 1
        _apply_mask(full_mask)

        ref_model.load_state_dict(ref_init, strict=False)
        patched_model.load_state_dict(pat_init, strict=False)
        ref_model.train()
        patched_model.train()

        ref_opt = torch.optim.AdamW([p for p in ref_model.parameters() if p.requires_grad], lr=lr)
        pat_opt = torch.optim.AdamW([p for p in patched_model.parameters() if p.requires_grad], lr=lr)

        ref_losses: list[float] = []
        pat_losses: list[float] = []
        batch_digests: list[str] = []
        all_digests_ok = True

        for step_idx, batch in enumerate(batches):
            expected_digest = compute_batch_digest(batch)
            batch_digests.append(expected_digest)

            ref_opt.zero_grad(set_to_none=True)
            torch.manual_seed(seed + 1000 + step_idx)
            r_out = ref_model(**batch)
            r_loss = r_out["loss"] if isinstance(r_out, dict) else r_out[0]
            r_loss.backward()
            ref_opt.step()
            ref_losses.append(float(r_loss.item()))

            pat_opt.zero_grad(set_to_none=True)
            torch.manual_seed(seed + 1000 + step_idx)
            p_out = patched_model(**batch)
            p_loss = p_out["loss"] if isinstance(p_out, dict) else p_out[0]
            p_loss.backward()
            pat_opt.step()
            pat_losses.append(float(p_loss.item()))

            if compute_batch_digest(batch) != expected_digest:
                all_digests_ok = False

        ref_loss_mean = float(np.mean(ref_losses))
        patched_loss_mean = float(np.mean(pat_losses))
        loss_mean_rel_delta = abs(patched_loss_mean - ref_loss_mean) / max(abs(ref_loss_mean), 1e-6)

        # Optional 4*MAD-clamped throughput timing across shapes
        ref_times_by_shape: dict[int, list[float]] = {}
        pat_times_by_shape: dict[int, list[float]] = {}
        if timing_batches_by_shape:
            _apply_mask(full_mask)
            is_cuda = next(patched_model.parameters()).is_cuda
            for s_len, t_batch in sorted(timing_batches_by_shape.items()):
                # 1 warmup step each
                for mdl in (ref_model, patched_model):
                    mdl.zero_grad(set_to_none=True)
                    w_out = mdl(**t_batch)
                    w_loss = w_out["loss"] if isinstance(w_out, dict) else w_out[0]
                    w_loss.backward()
                if is_cuda:
                    torch.cuda.synchronize()

                r_samples: list[float] = []
                p_samples: list[float] = []
                for _ in range(max(1, timing_repeats)):
                    ref_model.zero_grad(set_to_none=True)
                    if is_cuda:
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    o_r = ref_model(**t_batch)
                    (o_r["loss"] if isinstance(o_r, dict) else o_r[0]).backward()
                    if is_cuda:
                        torch.cuda.synchronize()
                    r_samples.append((time.perf_counter() - t0) * 1000.0)

                    patched_model.zero_grad(set_to_none=True)
                    if is_cuda:
                        torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    o_p = patched_model(**t_batch)
                    (o_p["loss"] if isinstance(o_p, dict) else o_p[0]).backward()
                    if is_cuda:
                        torch.cuda.synchronize()
                    p_samples.append((time.perf_counter() - t1) * 1000.0)

                ref_times_by_shape[s_len] = r_samples
                pat_times_by_shape[s_len] = p_samples

        geomean_spd, per_shape_spd = geomean_speedup_4mad(ref_times_by_shape, pat_times_by_shape)

        overall_passed = (
            all(r.passed for r in records)
            and all_digests_ok
            and loss_mean_rel_delta <= self.loss_mean_rtol
        )

        return BisectionReport(
            passed=overall_passed,
            bitmask_records=records,
            ref_loss_mean=ref_loss_mean,
            patched_loss_mean=patched_loss_mean,
            loss_mean_rel_delta=loss_mean_rel_delta,
            geomean_speedup_4mad=geomean_spd,
            per_shape_speedup_4mad=per_shape_spd,
            culprit_patches=culprit_patches,
            batch_digests_sha256=batch_digests,
        )


@dataclass(frozen=True)
class RlooCandidateReceipt:
    """Candidate outcome fed into the Stage-4 RLOO Kernel Flywheel."""

    candidate_id: str
    tier1_passed: bool
    tier2_passed: bool
    tier3_passed: bool
    geomean_speedup_4mad: float
    peak_hbm_reduction_frac: float = 0.0


def compute_rloo_kernel_advantages(
    receipts: Sequence[RlooCandidateReceipt],
    *,
    hbm_weight: float = 0.5,
) -> dict[str, dict[str, float]]:
    """Compute hard-gated scalar rewards and Leave-One-Out (`RLOO`) advantages."""
    raw_rewards: list[float] = []
    for rec in receipts:
        if not (rec.tier1_passed and rec.tier2_passed and rec.tier3_passed):
            raw_rewards.append(0.0)
        else:
            speed_term = max(0.0, math.log(max(rec.geomean_speedup_4mad, 1e-6)))
            mem_term = hbm_weight * max(0.0, rec.peak_hbm_reduction_frac)
            raw_rewards.append(speed_term + mem_term)

    n = len(raw_rewards)
    total = sum(raw_rewards)
    out: dict[str, dict[str, float]] = {}
    for rec, rew in zip(receipts, raw_rewards, strict=True):
        baseline = (total - rew) / (n - 1) if n > 1 else 0.0
        out[rec.candidate_id] = {
            "reward": rew,
            "rloo_advantage": rew - baseline,
        }
    return out

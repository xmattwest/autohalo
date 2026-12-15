"""Smoke tests for the open-source single-H100 reproduction example & public hygiene."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repro_qwen4_example_cpu_dry_run(tmp_path: Path) -> None:
    script = REPO_ROOT / "examples" / "repro_qwen4_35b_single_h100.py"
    out_json = tmp_path / "repro_dry_run.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--cpu-dry-run",
            "--audit-router-ties",
            "--run-oracle",
            "--json-out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["mode"] == "cpu_dry_run_synthetic_qwen4"
    assert payload["router_tie_audit"]["num_moe_layers_audited"] == 2
    assert payload["three_tier_oracle"]["all_tiers_passed"] is True
    assert payload["three_tier_oracle"]["tier1_static_violations"] == 0
    assert payload["three_tier_oracle"]["tier3_bitmasks_checked"] == 16
    assert payload["benchmark"]["compared_non_oom_shapes"] == [32, 64]


def test_public_oss_release_hygiene() -> None:
    """Verify zero internal project/trading strings or local home paths across ALL tracked files (`git ls-files`)."""
    forbidden_tokens = (
        "epistemic" + "-alpha",
        "num" + "erai",
        "ib" + "kr",
        "data" + "bento",
        "/" + "Users" + "/" + "m13",
        "/" + "home" + "/" + "ubuntu",
    )
    git_ls = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files"],
        capture_output=True,
        text=True,
        check=False,
    )
    if git_ls.returncode == 0 and git_ls.stdout.strip():
        files = [REPO_ROOT / line for line in git_ls.stdout.splitlines() if line.strip()]
    else:
        scan_roots = [
            REPO_ROOT / "src",
            REPO_ROOT / "scripts",
            REPO_ROOT / "examples",
            REPO_ROOT / "tests",
            REPO_ROOT / "release",
            REPO_ROOT / "docs",
            REPO_ROOT / "config",
            REPO_ROOT / "runs",
            REPO_ROOT / "figures",
            REPO_ROOT / "README.md",
            REPO_ROOT / "STORY.md",
            REPO_ROOT / "pyproject.toml",
        ]
        files = []
        for root in scan_roots:
            if root.is_file():
                files.append(root)
            elif root.is_dir():
                files.extend(sorted(p for p in root.rglob("*") if p.is_file()))

    for fpath in files:
        if not fpath.is_file() or "__pycache__" in fpath.parts or fpath.suffix == ".pyc" or fpath.name == ".DS_Store":
            continue
        try:
            txt = fpath.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        low = txt.lower()
        for tok in forbidden_tokens:
            assert tok.lower() not in low, f"Forbidden string `{tok}` found in {fpath.relative_to(REPO_ROOT)}"

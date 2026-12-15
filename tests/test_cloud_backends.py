from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from autohalo.cloud_backends import (
    BACKEND_SPECS,
    build_dispatch_command_preview,
    build_vertex_custom_job_config,
    resolve_backend,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_all_four_cloud_providers_registered() -> None:
    providers = {s.provider for s in BACKEND_SPECS.values()}
    assert providers == {"gcp-vertex", "azure-vm", "lambda-cloud", "runpod"}


def test_qwen4_ngram_offload_auto_threshold() -> None:
    # 160 GB+ targets fit Qwen4-35B-A3B (~113.65 GB BF16) natively in HBM
    assert not resolve_backend("gcp-vertex-spot-a100-4g").requires_ngram_offload("Qwen/Qwen4-35B-A3B")
    assert not resolve_backend("gcp-vertex-spot-h100-2g").requires_ngram_offload("Qwen/Qwen4-35B-A3B")
    assert not resolve_backend("gcp-vertex-rtx-pro-6000-2g").requires_ngram_offload("Qwen/Qwen4-35B-A3B")
    assert not resolve_backend("azure-eastus2-h100-2g").requires_ngram_offload("Qwen/Qwen4-35B-A3B")
    assert not resolve_backend("B200").requires_ngram_offload("Qwen/Qwen4-35B-A3B")

    # < 155 GB targets automatically engage PinnedCpuNgramOffload
    assert resolve_backend("gcp-vertex-spot-a100-2g").requires_ngram_offload("Qwen/Qwen4-35B-A3B")
    assert resolve_backend("gcp-vertex-spot-h100-1g").requires_ngram_offload("Qwen/Qwen4-35B-A3B")
    assert resolve_backend("azure-eastus2-h100-1g").requires_ngram_offload("Qwen/Qwen4-35B-A3B")
    assert resolve_backend("H200").requires_ngram_offload("Qwen/Qwen4-35B-A3B")


def test_vertex_custom_job_enforces_hard_timeout_and_spot() -> None:
    spec = resolve_backend("gcp-vertex-spot-a100-4g")
    cfg = build_vertex_custom_job_config(
        spec,
        job_name="ah-p1-test",
        container_uri="us-docker.pkg.dev/test/pytorch:latest",
        args=["--execute-gpu"],
        lifetime_s=5400,
    )
    assert cfg["jobSpec"]["scheduling"]["timeout"] == "5400s"
    assert cfg["jobSpec"]["scheduling"]["strategy"] == "SPOT"
    assert cfg["jobSpec"]["scheduling"]["restartJobOnWorkerRestart"] is False
    wp = cfg["jobSpec"]["workerPoolSpecs"][0]["machineSpec"]
    assert wp["machineType"] == "a2-highgpu-4g"
    assert wp["acceleratorType"] == "NVIDIA_TESLA_A100"
    assert wp["acceleratorCount"] == 4


@pytest.mark.parametrize(
    "backend",
    [
        "gcp-vertex-spot-a100-4g",
        "gcp-vertex-spot-h100-1g",
        "gcp-vertex-rtx-pro-6000-2g",
        "azure-eastus2-h100-2g",
        "lambda-h100-1g",
        "B200",
        "H200",
    ],
)
def test_remote_launch_dry_run_across_backends(backend: str) -> None:
    proc = subprocess.run(
        [str(REPO_ROOT / "scripts" / "remote_launch.sh"), "--backend", backend],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "$0.00 SPENT - NO JOB LAUNCHED" in proc.stdout
    json_start = proc.stdout.index("{")
    json_end = proc.stdout.rindex("}") + 1
    payload = json.loads(proc.stdout[json_start:json_end])
    assert payload["within_budget"] is True
    assert float(payload["worst_case_usd"]) > 0.0
    assert payload["dispatch_command_preview"]


def test_dispatch_command_previews() -> None:
    v_cmd = build_dispatch_command_preview(
        resolve_backend("gcp-vertex-spot-h100-1g"),
        job_name="ah-test",
        model_id="Qwen/Qwen4-35B-A3B",
        lifetime_s=3600,
        ngram_offload=True,
    )
    assert "gcloud ai custom-jobs create" in v_cmd
    assert "timeout=3600s" in v_cmd
    assert "strategy=SPOT" in v_cmd

    az_cmd = build_dispatch_command_preview(
        resolve_backend("azure-eastus2-h100-1g"),
        job_name="ah-az-test",
        model_id="Qwen/Qwen4-35B-A3B",
        lifetime_s=3600,
        ngram_offload=True,
    )
    assert "az vm create" in az_cmd
    assert "--priority Spot" in az_cmd
    assert "west_project=autohalo" in az_cmd

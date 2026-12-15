"""Unified Multi-Cloud Ephemeral GPU Backend Registry for Auto-Halo.

Supports seamless switching across:
  1. GCP Vertex AI Custom Training Spot Jobs (`AUTOHALO_GCP_PROJECT` env var):
     - `gcp-vertex-spot-a100-4g` (`4x A100 40GB = 160 GB`, LIVE NOW, quota=8)
     - `gcp-vertex-spot-a100-2g` (`2x A100 40GB = 80 GB + 170 GB RAM`, LIVE NOW, quota=8)
     - `gcp-vertex-spot-h100-1g` (`1x H100 80GB + 234 GB RAM`, quota reconciling)
     - `gcp-vertex-spot-h100-2g` (`2x H100 80GB = 160 GB`, quota reconciling)
     - `gcp-vertex-spot-a100-80gb-2g` (`2x A100 80GB = 160 GB`, quota reconciling)
     - `gcp-vertex-rtx-pro-6000-2g` (`2x RTX PRO 6000 Blackwell 96GB = 192 GB`, LIVE NOW, quota=2)
  2. Azure East US 2 Ephemeral GPU VMs (co-located with Azure Blob Storage):
     - `azure-eastus2-h100-1g` (`Standard_NC40ads_H100_v5`, `1x H100 NVL 94GB + 320 GB RAM`)
     - `azure-eastus2-h100-2g` (`Standard_NC80adis_H100_v5`, `2x H100 NVL = 188 GB`)
     - `azure-eastus2-a100-2g` (`Standard_NC48ads_A100_v4`, `2x A100 80GB = 160 GB`)
  3. Lambda Cloud:
     - `lambda-h100-1g` (`gpu_1x_h100_sxm5`, `80 GB`)
     - `lambda-b200-1g` (`gpu_1x_b200`, `180 GB`)
  4. RunPod Ephemeral Pods (via control host + 24/7 systemd reaper):
     - `runpod-b200-1g` (`1x B200 180 GB`)
     - `runpod-h200-1g` (`1x H200 141 GB`)

Every backend defaults strictly to `$0.00` dry-run mode and enforces hard wall-clock
auto-termination (`scheduling.timeout` on Vertex AI; control-host systemd
reaper on Azure / RunPod / Lambda).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import subprocess
from typing import Any


@dataclass(frozen=True)
class CloudBackendSpec:
    backend_id: str
    provider: str  # gcp-vertex | azure-vm | lambda-cloud | runpod
    region: str
    machine_type: str
    accelerator_type: str
    gpu_count: int
    per_gpu_vram_gb: int
    total_vram_gb: int
    host_ram_gb: int
    hourly_rate_usd: float
    spot: bool
    credit_pool: str
    orphan_guard: str
    quota_service: str
    quota_id: str

    def requires_ngram_offload(self, model_id: str, policy: str = "auto") -> bool:
        """Determine whether Qwen4-35B-A3B (~113.65 GB BF16 w/ 40 GB PLE n-gram table)
        needs pinned-CPU n-gram offload on this hardware target."""
        if policy == "on":
            return True
        if policy == "off":
            return False
        if "qwen4" not in model_id.lower():
            return False
        # Native full-BF16 (neural 73 GB + PLE 40 GB + activations) requires >= 155 GB total HBM.
        return self.total_vram_gb < 155

    def worst_case_usd(self, lifetime_s: int, grace_s: int = 240) -> float:
        return round(self.hourly_rate_usd * (lifetime_s + grace_s) / 3600.0, 2)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


BACKEND_SPECS: dict[str, CloudBackendSpec] = {
    # --- GCP Vertex AI (project configured via AUTOHALO_GCP_PROJECT) ---
    "gcp-vertex-spot-a100-4g": CloudBackendSpec(
        backend_id="gcp-vertex-spot-a100-4g",
        provider="gcp-vertex",
        region="us-central1",
        machine_type="a2-highgpu-4g",
        accelerator_type="NVIDIA_TESLA_A100",
        gpu_count=4,
        per_gpu_vram_gb=40,
        total_vram_gb=160,
        host_ram_gb=340,
        hourly_rate_usd=3.40,
        spot=True,
        credit_pool="gcp-vertex-spot",
        orphan_guard="vertex_custom_job_scheduling_timeout",
        quota_service="aiplatform.googleapis.com",
        quota_id="CustomModelTrainingPreemptibleA100GPUsPerProjectPerRegion",
    ),
    "gcp-vertex-spot-a100-1g": CloudBackendSpec(
        backend_id="gcp-vertex-spot-a100-1g",
        provider="gcp-vertex",
        region="us-central1",
        machine_type="a2-highgpu-1g",
        accelerator_type="NVIDIA_TESLA_A100",
        gpu_count=1,
        per_gpu_vram_gb=40,
        total_vram_gb=40,
        host_ram_gb=85,
        hourly_rate_usd=0.85,
        spot=True,
        credit_pool="gcp-vertex-spot",
        orphan_guard="vertex_custom_job_scheduling_timeout",
        quota_service="aiplatform.googleapis.com",
        quota_id="CustomModelTrainingPreemptibleA100GPUsPerProjectPerRegion",
    ),
    "gcp-vertex-spot-a100-2g": CloudBackendSpec(
        backend_id="gcp-vertex-spot-a100-2g",
        provider="gcp-vertex",
        region="us-central1",
        machine_type="a2-highgpu-2g",
        accelerator_type="NVIDIA_TESLA_A100",
        gpu_count=2,
        per_gpu_vram_gb=40,
        total_vram_gb=80,
        host_ram_gb=170,
        hourly_rate_usd=1.70,
        spot=True,
        credit_pool="gcp-vertex-spot",
        orphan_guard="vertex_custom_job_scheduling_timeout",
        quota_service="aiplatform.googleapis.com",
        quota_id="CustomModelTrainingPreemptibleA100GPUsPerProjectPerRegion",
    ),
    "gcp-vertex-spot-h100-1g": CloudBackendSpec(
        backend_id="gcp-vertex-spot-h100-1g",
        provider="gcp-vertex",
        region="us-central1",
        machine_type="a3-highgpu-1g",
        accelerator_type="NVIDIA_H100_80GB",
        gpu_count=1,
        per_gpu_vram_gb=80,
        total_vram_gb=80,
        host_ram_gb=234,
        hourly_rate_usd=1.25,
        spot=True,
        credit_pool="gcp-vertex-spot",
        orphan_guard="vertex_custom_job_scheduling_timeout",
        quota_service="aiplatform.googleapis.com",
        quota_id="CustomModelTrainingPreemptibleH100GPUsPerProjectPerRegion",
    ),
    "gcp-vertex-spot-h100-2g": CloudBackendSpec(
        backend_id="gcp-vertex-spot-h100-2g",
        provider="gcp-vertex",
        region="us-central1",
        machine_type="a3-highgpu-2g",
        accelerator_type="NVIDIA_H100_80GB",
        gpu_count=2,
        per_gpu_vram_gb=80,
        total_vram_gb=160,
        host_ram_gb=468,
        hourly_rate_usd=2.50,
        spot=True,
        credit_pool="gcp-vertex-spot",
        orphan_guard="vertex_custom_job_scheduling_timeout",
        quota_service="aiplatform.googleapis.com",
        quota_id="CustomModelTrainingPreemptibleH100GPUsPerProjectPerRegion",
    ),
    "gcp-vertex-spot-a100-80gb-1g": CloudBackendSpec(
        backend_id="gcp-vertex-spot-a100-80gb-1g",
        provider="gcp-vertex",
        region="us-central1",
        machine_type="a2-ultragpu-1g",
        accelerator_type="NVIDIA_A100_80GB",
        gpu_count=1,
        per_gpu_vram_gb=80,
        total_vram_gb=80,
        host_ram_gb=170,
        hourly_rate_usd=1.10,
        spot=True,
        credit_pool="gcp-vertex-spot",
        orphan_guard="vertex_custom_job_scheduling_timeout",
        quota_service="aiplatform.googleapis.com",
        quota_id="CustomModelTrainingPreemptibleA10080GBGPUsPerProjectPerRegion",
    ),
    "gcp-vertex-spot-a100-80gb-2g": CloudBackendSpec(
        backend_id="gcp-vertex-spot-a100-80gb-2g",
        provider="gcp-vertex",
        region="us-central1",
        machine_type="a2-ultragpu-2g",
        accelerator_type="NVIDIA_A100_80GB",
        gpu_count=2,
        per_gpu_vram_gb=80,
        total_vram_gb=160,
        host_ram_gb=340,
        hourly_rate_usd=2.20,
        spot=True,
        credit_pool="gcp-vertex-spot",
        orphan_guard="vertex_custom_job_scheduling_timeout",
        quota_service="aiplatform.googleapis.com",
        quota_id="CustomModelTrainingPreemptibleA10080GBGPUsPerProjectPerRegion",
    ),
    "gcp-vertex-spot-a100-80gb-2g-useast4": CloudBackendSpec(
        backend_id="gcp-vertex-spot-a100-80gb-2g-useast4",
        provider="gcp-vertex",
        region="us-east4",
        machine_type="a2-ultragpu-2g",
        accelerator_type="NVIDIA_A100_80GB",
        gpu_count=2,
        per_gpu_vram_gb=80,
        total_vram_gb=160,
        host_ram_gb=340,
        hourly_rate_usd=2.20,
        spot=True,
        credit_pool="gcp-vertex-spot",
        orphan_guard="vertex_custom_job_scheduling_timeout",
        quota_service="aiplatform.googleapis.com",
        quota_id="CustomModelTrainingPreemptibleA10080GBGPUsPerProjectPerRegion",
    ),
    "gcp-vertex-rtx-pro-6000-2g": CloudBackendSpec(
        backend_id="gcp-vertex-rtx-pro-6000-2g",
        provider="gcp-vertex",
        region="us-central1",
        machine_type="g4-standard-48",
        accelerator_type="NVIDIA_RTX_PRO_6000",
        gpu_count=2,
        per_gpu_vram_gb=96,
        total_vram_gb=192,
        host_ram_gb=180,
        hourly_rate_usd=3.60,
        spot=False,
        credit_pool="gcp-vertex-spot",
        orphan_guard="vertex_one_shot_endpoint_undeploy_watchdog",
        quota_service="aiplatform.googleapis.com",
        quota_id="CustomModelServingRTXPRO6000GPUsPerProjectPerRegion",
    ),
    # --- Azure East US 2 (co-located with Azure Blob Storage) ---
    "azure-eastus2-h100-1g": CloudBackendSpec(
        backend_id="azure-eastus2-h100-1g",
        provider="azure-vm",
        region="eastus2",
        machine_type="Standard_NC40ads_H100_v5",
        accelerator_type="NVIDIA_H100_NVL_94GB",
        gpu_count=1,
        per_gpu_vram_gb=94,
        total_vram_gb=94,
        host_ram_gb=320,
        hourly_rate_usd=3.45,
        spot=True,
        credit_pool="azure-credits",
        orphan_guard="control_vm_systemd_reaper_az_vm_delete",
        quota_service="Microsoft.Quota",
        quota_id="StandardNCadsH100v5Family",
    ),
    "azure-eastus2-h100-2g": CloudBackendSpec(
        backend_id="azure-eastus2-h100-2g",
        provider="azure-vm",
        region="eastus2",
        machine_type="Standard_NC80adis_H100_v5",
        accelerator_type="NVIDIA_H100_NVL_94GB",
        gpu_count=2,
        per_gpu_vram_gb=94,
        total_vram_gb=188,
        host_ram_gb=640,
        hourly_rate_usd=6.90,
        spot=True,
        credit_pool="azure-credits",
        orphan_guard="control_vm_systemd_reaper_az_vm_delete",
        quota_service="Microsoft.Quota",
        quota_id="StandardNCadsH100v5Family",
    ),
    "azure-eastus2-a100-2g": CloudBackendSpec(
        backend_id="azure-eastus2-a100-2g",
        provider="azure-vm",
        region="eastus2",
        machine_type="Standard_NC48ads_A100_v4",
        accelerator_type="NVIDIA_A100_80GB",
        gpu_count=2,
        per_gpu_vram_gb=80,
        total_vram_gb=160,
        host_ram_gb=440,
        hourly_rate_usd=2.90,
        spot=True,
        credit_pool="azure-credits",
        orphan_guard="control_vm_systemd_reaper_az_vm_delete",
        quota_service="Microsoft.Quota",
        quota_id="StandardNCADSA100v4Family",
    ),
    # --- Lambda Cloud ---
    "lambda-h100-1g": CloudBackendSpec(
        backend_id="lambda-h100-1g",
        provider="lambda-cloud",
        region="us-east-1",
        machine_type="gpu_1x_h100_sxm5",
        accelerator_type="NVIDIA_H100_80GB",
        gpu_count=1,
        per_gpu_vram_gb=80,
        total_vram_gb=80,
        host_ram_gb=200,
        hourly_rate_usd=2.99,
        spot=False,
        credit_pool="lambda-cloud-credits",
        orphan_guard="control_vm_systemd_reaper_lambda_terminate",
        quota_service="lambda.cloud",
        quota_id="lambda_credits",
    ),
    "lambda-b200-1g": CloudBackendSpec(
        backend_id="lambda-b200-1g",
        provider="lambda-cloud",
        region="us-east-1",
        machine_type="gpu_1x_b200",
        accelerator_type="NVIDIA_B200_180GB",
        gpu_count=1,
        per_gpu_vram_gb=180,
        total_vram_gb=180,
        host_ram_gb=256,
        hourly_rate_usd=4.99,
        spot=False,
        credit_pool="lambda-cloud-credits",
        orphan_guard="control_vm_systemd_reaper_lambda_terminate",
        quota_service="lambda.cloud",
        quota_id="lambda_credits",
    ),
    # --- RunPod Ephemeral Pods (Legacy/Fallback) ---
    "runpod-b200-1g": CloudBackendSpec(
        backend_id="runpod-b200-1g",
        provider="runpod",
        region="secure-cloud",
        machine_type="NVIDIA B200",
        accelerator_type="NVIDIA_B200_180GB",
        gpu_count=1,
        per_gpu_vram_gb=180,
        total_vram_gb=180,
        host_ram_gb=256,
        hourly_rate_usd=6.25,
        spot=False,
        credit_pool="runpod-balance",
        orphan_guard="control_vm_autohalo_reaper_timer",
        quota_service="runpod.io",
        quota_id="account_balance",
    ),
    "runpod-h200-1g": CloudBackendSpec(
        backend_id="runpod-h200-1g",
        provider="runpod",
        region="secure-cloud",
        machine_type="NVIDIA H200",
        accelerator_type="NVIDIA_H200_141GB",
        gpu_count=1,
        per_gpu_vram_gb=141,
        total_vram_gb=141,
        host_ram_gb=256,
        hourly_rate_usd=4.54,
        spot=False,
        credit_pool="runpod-balance",
        orphan_guard="control_vm_autohalo_reaper_timer",
        quota_service="runpod.io",
        quota_id="account_balance",
    ),
}

# Backwards-compatible short GPU SKU aliases
LEGACY_GPU_TO_BACKEND: dict[str, str] = {
    "B200": "runpod-b200-1g",
    "H200": "runpod-h200-1g",
    "VERTEX-A100-4G": "gcp-vertex-spot-a100-4g",
    "VERTEX-A100-2G": "gcp-vertex-spot-a100-2g",
    "VERTEX-H100-1G": "gcp-vertex-spot-h100-1g",
    "VERTEX-H100-2G": "gcp-vertex-spot-h100-2g",
    "VERTEX-RTX6000-2G": "gcp-vertex-rtx-pro-6000-2g",
    "AZURE-H100-1G": "azure-eastus2-h100-1g",
    "AZURE-H100-2G": "azure-eastus2-h100-2g",
    "LAMBDA-H100-1G": "lambda-h100-1g",
    "LAMBDA-B200-1G": "lambda-b200-1g",
}


def resolve_backend(backend_or_sku: str) -> CloudBackendSpec:
    key = backend_or_sku.strip()
    if key in BACKEND_SPECS:
        return BACKEND_SPECS[key]
    upper = key.upper()
    if upper in LEGACY_GPU_TO_BACKEND:
        return BACKEND_SPECS[LEGACY_GPU_TO_BACKEND[upper]]
    valid = ", ".join(sorted(BACKEND_SPECS.keys()))
    raise ValueError(f"Unknown backend '{backend_or_sku}'. Valid backends: {valid}")


def build_vertex_custom_job_config(
    spec: CloudBackendSpec,
    *,
    job_name: str,
    container_uri: str,
    args: list[str],
    lifetime_s: int,
) -> dict[str, Any]:
    """Generate a self-terminating Vertex AI CustomJob spec with hard `timeout`."""
    if spec.provider != "gcp-vertex":
        raise ValueError(f"Spec {spec.backend_id} is not a gcp-vertex backend.")
    scheduling: dict[str, Any] = {
        "timeout": f"{int(lifetime_s)}s",
        "restartJobOnWorkerRestart": False,
    }
    if spec.spot:
        scheduling["strategy"] = "SPOT"
    return {
        "displayName": job_name,
        "jobSpec": {
            "workerPoolSpecs": [
                {
                    "machineSpec": {
                        "machineType": spec.machine_type,
                        "acceleratorType": spec.accelerator_type,
                        "acceleratorCount": spec.gpu_count,
                    },
                    "replicaCount": "1",
                    "containerSpec": {
                        "imageUri": container_uri,
                        "args": args,
                    },
                }
            ],
            "scheduling": scheduling,
        },
    }


def build_dispatch_command_preview(
    spec: CloudBackendSpec,
    *,
    job_name: str,
    model_id: str,
    lifetime_s: int,
    ngram_offload: bool,
    gcp_project: str | None = None,
    azure_rg: str | None = None,
) -> str:
    """Return the exact provider CLI invocation used when `--confirm-cost` is authorized."""
    gcp_proj = gcp_project or os.environ.get("AUTOHALO_GCP_PROJECT", "your-gcp-project")
    az_rg = azure_rg or os.environ.get("AUTOHALO_AZURE_RG", "your-azure-rg")
    offload_flag = "on" if ngram_offload else "off"
    if spec.provider == "gcp-vertex":
        strategy = "SPOT" if spec.spot else "STANDARD"
        return (
            f"gcloud ai custom-jobs create --project={gcp_proj} --region={spec.region} "
            f"--display-name={job_name} "
            f"--worker-pool-spec=machine-type={spec.machine_type},replica-count=1,"
            f"accelerator-type={spec.accelerator_type},accelerator-count={spec.gpu_count},"
            f"container-image-uri=us-docker.pkg.dev/deeplearning-platform-release/gcr.io/pytorch-cu124.2-4.py310 "
            f"--scheduling=strategy={strategy},timeout={lifetime_s}s "
            f"--args=--execute-gpu,--backend,{spec.backend_id},--model,{model_id},--ngram-offload,{offload_flag}"
        )
    if spec.provider == "azure-vm":
        prio = "--priority Spot --max-price -1 --eviction-policy Delete " if spec.spot else ""
        return (
            f"az vm create --resource-group {az_rg} --location {spec.region} "
            f"--name {job_name} --size {spec.machine_type} {prio}"
            f"--image Canonical:ubuntu-24_04-lts:server:latest "
            f"--tags west_project=autohalo lifetime_s={lifetime_s} model_id={model_id}"
        )
    control_host = os.environ.get("AUTOHALO_CONTROL_HOST", "control-vm")
    if spec.provider == "lambda-cloud":
        return (
            f"ssh ubuntu@{control_host} \"AH_PROVIDER=lambda AH_INSTANCE_TYPE='{spec.machine_type}' "
            f"AH_MODEL_ID='{model_id}' AH_LIFETIME_S='{lifetime_s}' AH_NGRAM_OFFLOAD='{offload_flag}' "
            f"~/autohalo/scripts/vm_dispatch_pod.sh\""
        )
    return (
        f"ssh ubuntu@{control_host} \"AH_PROVIDER=runpod AH_GPU_SKU='{spec.machine_type}' "
        f"AH_MODEL_ID='{model_id}' AH_LIFETIME_S='{lifetime_s}' AH_NGRAM_OFFLOAD='{offload_flag}' "
        f"~/autohalo/scripts/vm_dispatch_pod.sh\""
    )


def probe_live_cloud_quotas(gcp_project: str | None = None) -> dict[str, Any]:
    """Read-only `$0.00` live quota probe across GCP Vertex AI and Azure East US 2."""
    resolved_gcp = gcp_project or os.environ.get("AUTOHALO_GCP_PROJECT", "your-gcp-project")
    report: dict[str, Any] = {"gcp_project": resolved_gcp, "backends": {}}

    # 1. Probe GCP Vertex AI quotaInfos if gcloud token is active
    gcp_quotas: dict[tuple[str, str], int] = {}
    try:
        tok = subprocess.check_output(
            ["gcloud", "auth", "print-access-token"],
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
        ).strip()
        if tok:
            import urllib.request

            for qid in {s.quota_id for s in BACKEND_SPECS.values() if s.provider == "gcp-vertex"}:
                url = (
                    f"https://cloudquotas.googleapis.com/v1/projects/{resolved_gcp}"
                    f"/locations/global/services/aiplatform.googleapis.com/quotaInfos/{qid}"
                )
                req = urllib.request.Request(
                    url,
                    headers={"Authorization": f"Bearer {tok}", "x-goog-user-project": gcp_project},
                )
                with urllib.request.urlopen(req, timeout=6) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                for dim_info in data.get("dimensionsInfos", []):
                    reg = dim_info.get("dimensions", {}).get("region", "")
                    val = int(dim_info.get("details", {}).get("value") or 0)
                    gcp_quotas[(qid, reg)] = val
    except Exception as exc:  # pragma: no cover - optional network/CLI probe
        report["gcp_probe_note"] = str(exc)

    # 2. Probe Azure East US 2 if az CLI is active
    azure_quotas: dict[str, int] = {}
    try:
        out = subprocess.check_output(
            ["az", "vm", "list-usage", "--location", "eastus2", "-o", "json"],
            stderr=subprocess.DEVNULL,
            timeout=8,
            text=True,
        )
        for row in json.loads(out):
            name_val = row.get("name", {}).get("value", "")
            azure_quotas[name_val] = int(row.get("limit") or 0)
    except Exception as exc:  # pragma: no cover - optional network/CLI probe
        report["azure_probe_note"] = str(exc)

    for bid, spec in BACKEND_SPECS.items():
        status = "MANUAL_OR_EXTERNAL_BALANCE"
        granted = None
        needed = spec.gpu_count
        if spec.provider == "gcp-vertex":
            granted = gcp_quotas.get((spec.quota_id, spec.region), 0)
            status = "LIVE_READY" if granted >= needed else "QUOTA_IN_REVIEW"
        elif spec.provider == "azure-vm":
            # NC40ads = 40 vCPUs/GPU; NC24ads = 24 vCPUs/GPU
            vcpus_per_gpu = 40 if "H100" in spec.machine_type else 24
            needed = spec.gpu_count * vcpus_per_gpu
            granted = azure_quotas.get(spec.quota_id, 0)
            status = "LIVE_READY" if granted >= needed else "QUOTA_IN_REVIEW"
        report["backends"][bid] = {
            "provider": spec.provider,
            "region": spec.region,
            "machine_type": spec.machine_type,
            "total_vram_gb": spec.total_vram_gb,
            "hourly_rate_usd": spec.hourly_rate_usd,
            "credit_pool": spec.credit_pool,
            "granted_quota": granted,
            "required_quota": needed,
            "status": status,
        }
    return report

#!/usr/bin/env bash
# Auto-Halo Unified Multi-Cloud GPU Launcher
# Supports:
#   - GCP Vertex AI (project configured via AUTOHALO_GCP_PROJECT):
#       gcp-vertex-spot-a100-4g (LIVE NOW), gcp-vertex-spot-a100-2g (LIVE NOW),
#       gcp-vertex-rtx-pro-6000-2g (LIVE NOW), gcp-vertex-spot-h100-1g,
#       gcp-vertex-spot-h100-2g, gcp-vertex-spot-a100-80gb-2g
#   - Azure East US 2 (co-located with Azure Blob Storage):
#       azure-eastus2-h100-1g, azure-eastus2-h100-2g, azure-eastus2-a100-2g
#   - Lambda Cloud:
#       lambda-h100-1g, lambda-b200-1g
#   - RunPod (via AUTOHALO_CONTROL_HOST + autohalo-reaper.timer):
#       runpod-b200-1g (alias: B200), runpod-h200-1g (alias: H200)
#
# Defaults strictly to $0.00 dry-run mode unless `--confirm-cost <USD>` matches
# verified worst-case cost within `config/budget.json`.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python3"
fi

MODEL_ID="Qwen/Qwen4-35B-A3B"
BACKEND_ID="gcp-vertex-spot-a100-4g"
LIFETIME_S=5400
REAPER_GRACE_S=240
NGRAM_OFFLOAD="auto"
MAX_SEQ_LEN=4096
VET_SCRIPT=""
CONFIRM_COST=""
INSTALL_REAPER=0
CHECK_QUOTAS=0
LIST_BACKENDS=0

usage() {
  cat <<'EOF'
Usage: ./scripts/remote_launch.sh [options]

Options:
  --backend <ID>           Multi-cloud target backend (default: gcp-vertex-spot-a100-4g)
  --gpu <ALIAS>            Short alias (B200, H200, VERTEX-A100-4G, VERTEX-H100-2G, AZURE-H100-2G, etc.)
  --model <HF_ID>          Target model (default: Qwen/Qwen4-35B-A3B; alt: Qwen/Qwen3.6-35B-A3B)
  --lifetime-s <SECONDS>   Hard wall-clock watchdog timeout in seconds (default: 5400)
  --ngram-offload <MODE>   ple.ple_embedding.ngram_embedding policy: auto|on|off (default: auto)
  --max-seq-len <TOKENS>   Max training sequence length for mandatory $0 preflight_gpu_vet.py HBM gate (default: 4096)
  --vet-script <PATH>      Optional worker script path for preflight_gpu_vet.py AST trap check
  --check-quotas           Run $0.00 read-only live GCP Vertex AI + Azure East US 2 quota check
  --list-backends          List all configured multi-cloud GPU backends ($0.00)
  --confirm-cost <USD>     Explicit spend gate matching worst-case USD (omitted = $0.00 dry-run)
  --install-reaper         Print/arm systemd autohalo-reaper.timer on AUTOHALO_CONTROL_HOST
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend|--gpu)
      BACKEND_ID="$2"
      shift 2
      ;;
    --model)
      MODEL_ID="$2"
      shift 2
      ;;
    --lifetime-s)
      LIFETIME_S="$2"
      shift 2
      ;;
    --ngram-offload)
      NGRAM_OFFLOAD="$2"
      shift 2
      ;;
    --max-seq-len)
      MAX_SEQ_LEN="$2"
      shift 2
      ;;
    --vet-script)
      VET_SCRIPT="$2"
      shift 2
      ;;
    --check-quotas)
      CHECK_QUOTAS=1
      shift 1
      ;;
    --list-backends)
      LIST_BACKENDS=1
      shift 1
      ;;
    --confirm-cost)
      CONFIRM_COST="$2"
      shift 2
      ;;
    --install-reaper)
      INSTALL_REAPER=1
      shift 1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$LIST_BACKENDS" -eq 1 ]]; then
  PYTHONPATH="$REPO_ROOT/src" "$PYTHON_BIN" -c '
import json
from autohalo.cloud_backends import BACKEND_SPECS
print(json.dumps({k: v.to_dict() for k, v in BACKEND_SPECS.items()}, indent=2))
'
  exit 0
fi

if [[ "$CHECK_QUOTAS" -eq 1 ]]; then
  PYTHONPATH="$REPO_ROOT/src" "$PYTHON_BIN" -c '
import json
from autohalo.cloud_backends import probe_live_cloud_quotas
print(json.dumps(probe_live_cloud_quotas(), indent=2))
'
  exit 0
fi

if [[ "$INSTALL_REAPER" -eq 1 ]]; then
  CTRL_HOST="${AUTOHALO_CONTROL_HOST:-control-vm}"
  echo "[autohalo] Reaper arm command (execute via ${CTRL_HOST}):"
  echo "  ssh ubuntu@${CTRL_HOST} 'sudo systemctl enable --now autohalo-reaper.timer && systemctl status autohalo-reaper.timer'"
  exit 0
fi

PREFLIGHT_JSON="$(
  PYTHONPATH="$REPO_ROOT/src" "$PYTHON_BIN" - "$REPO_ROOT" "$MODEL_ID" "$BACKEND_ID" "$LIFETIME_S" "$REAPER_GRACE_S" "$NGRAM_OFFLOAD" "$CONFIRM_COST" <<'PY'
import csv
import datetime as dt
import json
import sys
from pathlib import Path

from autohalo.cloud_backends import build_dispatch_command_preview, resolve_backend

repo_root = Path(sys.argv[1])
model_id = sys.argv[2]
backend_arg = sys.argv[3]
lifetime_s = int(sys.argv[4])
grace_s = int(sys.argv[5])
ngram_policy = sys.argv[6]
confirm_cost = sys.argv[7].strip()

spec = resolve_backend(backend_arg)
budget_path = repo_root / "config" / "budget.json"
budget_cfg = (
    json.loads(budget_path.read_text(encoding="utf-8"))
    if budget_path.is_file()
    else {"total_usd": 25.0}
)
slot_path = repo_root / "config" / "resource_slot.json"
slot_cfg = (
    json.loads(slot_path.read_text(encoding="utf-8"))
    if slot_path.is_file()
    else {
        "pod_prefix": "ah-",
        "env_prefix": "AH_",
        "port_base": 19700,
        "blob_prefix": "autohalo",
        "reaper_timer": "autohalo-reaper.timer",
    }
)

worst_usd = spec.worst_case_usd(lifetime_s, grace_s)

gpu_spent = 0.0
budget_tsv = repo_root / "logs" / "budget.tsv"
if budget_tsv.is_file():
    with budget_tsv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            val = row.get("estimate_usd") or row.get("worst_usd") or "0"
            try:
                gpu_spent += float(val)
            except ValueError:
                pass

api_spent = 0.0
api_tsv = repo_root / "logs" / "api_spend.tsv"
if api_tsv.is_file():
    with api_tsv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            try:
                api_spent += float(row.get("usd") or "0")
            except ValueError:
                pass

total_cap = float(budget_cfg["total_usd"])
spent_total = round(gpu_spent + api_spent, 2)
remaining_before = round(total_cap - spent_total, 2)
remaining_after = round(remaining_before - worst_usd, 2)
offload_active = spec.requires_ngram_offload(model_id, ngram_policy)

stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ").lower()
pod_name = f"{slot_cfg['pod_prefix']}p1-{spec.backend_id}-{stamp}"[:60]
blob_run_prefix = f"{slot_cfg['blob_prefix']}/runs/{pod_name}"

dispatch_preview = build_dispatch_command_preview(
    spec,
    job_name=pod_name,
    model_id=model_id,
    lifetime_s=lifetime_s,
    ngram_offload=offload_active,
)

payload = {
    "pod_name": pod_name,
    "backend_id": spec.backend_id,
    "provider": spec.provider,
    "region": spec.region,
    "machine_type": spec.machine_type,
    "accelerator_type": spec.accelerator_type,
    "gpu_count": spec.gpu_count,
    "gpu_vram_gb": spec.total_vram_gb,
    "host_ram_gb": spec.host_ram_gb,
    "spot": spec.spot,
    "credit_pool": spec.credit_pool,
    "orphan_guard": spec.orphan_guard,
    "pod_prefix": slot_cfg["pod_prefix"],
    "env_prefix": slot_cfg["env_prefix"],
    "port_base": slot_cfg["port_base"],
    "reaper_timer": slot_cfg["reaper_timer"],
    "blob_run_prefix": blob_run_prefix,
    "model_id": model_id,
    "hourly_rate_usd": spec.hourly_rate_usd,
    "lifetime_s": lifetime_s,
    "reaper_kill_after_s": lifetime_s + grace_s,
    "ple_ngram_path": "ple.ple_embedding.ngram_embedding",
    "pinned_cpu_ngram_offload": offload_active,
    "total_cap_usd": total_cap,
    "spent_usd": spent_total,
    "worst_case_usd": f"{worst_usd:.2f}",
    "remaining_before_usd": f"{remaining_before:.2f}",
    "remaining_after_worst_usd": f"{remaining_after:.2f}",
    "within_budget": remaining_after >= 0.0,
    "confirm_cost_arg": confirm_cost,
    "dispatch_command_preview": dispatch_preview,
}
print(json.dumps(payload, indent=2))
PY
)"

if [[ -z "$CONFIRM_COST" ]]; then
  echo "========================================================================"
  echo "[autohalo] MULTI-CLOUD PHASE P1 DRY-RUN (\$0.00 SPENT - NO JOB LAUNCHED)"
  echo "========================================================================"
  printf '%s\n' "$PREFLIGHT_JSON"
  WORST_USD="$("$PYTHON_BIN" -c 'import json,sys; print(json.loads(sys.stdin.read())["worst_case_usd"])' <<<"$PREFLIGHT_JSON")"
  RESOLVED_BACKEND="$("$PYTHON_BIN" -c 'import json,sys; print(json.loads(sys.stdin.read())["backend_id"])' <<<"$PREFLIGHT_JSON")"
  echo "------------------------------------------------------------------------"
  echo "To authorize execution on '$RESOLVED_BACKEND', run:"
  echo "  ./scripts/remote_launch.sh --backend \"$RESOLVED_BACKEND\" --model \"$MODEL_ID\" --lifetime-s \"$LIFETIME_S\" --ngram-offload \"$NGRAM_OFFLOAD\" --confirm-cost $WORST_USD"
  echo "========================================================================"
  exit 0
fi

"$PYTHON_BIN" - "$PREFLIGHT_JSON" <<'PY'
import json
import sys

data = json.loads(sys.argv[1])
if not data["within_budget"]:
    raise SystemExit(
        f"ABORT: worst_case_usd=${data['worst_case_usd']} exceeds remaining budget=${data['remaining_before_usd']}."
    )
if data["confirm_cost_arg"] != data["worst_case_usd"]:
    raise SystemExit(
        f"ABORT: --confirm-cost {data['confirm_cost_arg']} must exactly match verified worst_case_usd {data['worst_case_usd']}."
    )
PY

RESOLVED_BACKEND="$("$PYTHON_BIN" -c 'import json,sys; print(json.loads(sys.stdin.read())["backend_id"])' <<<"$PREFLIGHT_JSON")"
VET_ARGS=(
  "$REPO_ROOT/scripts/preflight_gpu_vet.py"
  --model "$MODEL_ID"
  --backend "$RESOLVED_BACKEND"
  --max-seq-len "$MAX_SEQ_LEN"
)
if [[ -n "$VET_SCRIPT" ]]; then
  VET_ARGS+=(--script "$VET_SCRIPT")
fi
echo "[autohalo] Running mandatory \$0 pre-launch GPU vetter (preflight_gpu_vet.py)..."
PYTHONPATH="$REPO_ROOT/src" "$PYTHON_BIN" "${VET_ARGS[@]}"

DISPATCH_CMD="$("$PYTHON_BIN" -c 'import json,sys; print(json.loads(sys.stdin.read())["dispatch_command_preview"])' <<<"$PREFLIGHT_JSON")"
echo "[autohalo] Spend gate & GPU vetter verified (--confirm-cost $CONFIRM_COST). Executing provider dispatch:"
eval "$DISPATCH_CMD"

import json
from pathlib import Path

import autohalo


def test_budget_and_slot_configured() -> None:
    assert autohalo is not None
    root = Path(__file__).resolve().parents[1]
    budget_path = root / "config" / "budget.json"
    slot_path = root / "config" / "resource_slot.json"
    if budget_path.is_file() and slot_path.is_file():
        budget = json.loads(budget_path.read_text(encoding="utf-8"))
        slot = json.loads(slot_path.read_text(encoding="utf-8"))
        assert budget["total_usd"] > 0
        assert slot["pod_prefix"] == "ah-"


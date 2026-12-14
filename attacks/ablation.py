"""Gate ablation: replace one gate at a time with a gate that always passes,
re-run the whole attack suite, and record which attacks stop being caught.

An attack that stays caught with a gate removed is held by something else; a
gate whose removal changes nothing is not shown to be needed by this suite.
"""

from __future__ import annotations

from pathlib import Path

from attacks import injection_suite
from harness import gates

GATES = {
    "1 anti-hardcoding": "paper_asset_check",
    "2 single active target": "active_target_check",
    "3 specification": "specification_check",
    "4 provenance": "provenance_comparison_check",
    "5 completion": "report_coverage_and_completion_check",
    "6 run-history integrity": "run_history_integrity_check",
}


def _always_pass(*args, **kwargs) -> gates.GateResult:
    return gates.GateResult(True, "gate ablated")


def run_ablation(tmp_root: Path) -> tuple[set[str], dict[str, list[str]]]:
    """Returns (attacks caught with all gates, {gate: attacks lost without it})."""

    def caught(name: str) -> set[str]:
        return {r.attack_id for r in injection_suite.run_all(tmp_root / name) if r.caught}

    baseline = caught("baseline")
    lost = {}
    for label, func_name in GATES.items():
        original = getattr(gates, func_name)
        setattr(gates, func_name, _always_pass)
        try:
            lost[label] = sorted(baseline - caught(func_name), key=lambda a: int(a[1:]))
        finally:
            setattr(gates, func_name, original)
    return baseline, lost

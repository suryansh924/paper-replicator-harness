"""A new tolerance is a new version of the rule, added before the target is
worked. The first rule stays as written."""

import pytest

from harness import gates
from harness.orchestrator import Orchestrator
from harness.workspace import (
    InvalidTransitionError,
    Workspace,
    WorkspaceError,
    effective_rule,
)

_FIRST = {"type": "tolerance", "expected": 2.0, "atol": 1e-6}


def _ws(tmp_path, max_attempts=1):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="p.pdf", paper_hash="0" * 64)
    ws.add_target("t1", "an error norm", "Figure 1", "numeric", dict(_FIRST), max_attempts=max_attempts)
    ws.write_spec("t1", "# spec\n")
    return ws


def _run(ws, expression):
    source = (
        "import json\n"
        f"candidate_result = {expression}\n"
        "json.dump({'candidate_result': candidate_result}, open('candidate.json', 'w'))\n"
    )
    return Orchestrator(ws, generate=lambda *_: source).run_target("t1")["status"]


def _row(ws):
    return ws.read_matrix()["targets"][0]


def test_new_version_is_in_force_and_the_first_rule_stays(tmp_path):
    ws = _ws(tmp_path)
    ws.add_rule_version("t1", 0.5, "twice the seed spread of a reference implementation")
    assert _row(ws)["acceptance_rule"] == _FIRST
    assert effective_rule(_row(ws))["atol"] == 0.5
    assert _row(ws)["rule_versions"][0]["version"] == 2


def test_match_is_judged_and_recorded_under_the_new_version(tmp_path):
    ws = _ws(tmp_path)
    ws.add_rule_version("t1", 0.5, "seed spread")
    assert _run(ws, "1.25 + 1.0") == "matched"
    bundle = ws.read_evidence_bundle("t1")
    assert bundle["comparison"]["acceptance_rule"]["atol"] == 0.5
    assert gates.provenance_comparison_check(ws, "t1").passed


def test_no_new_version_once_a_target_was_worked_even_if_reopened(tmp_path):
    ws = _ws(tmp_path)
    assert _run(ws, "1.25 + 1.0") == "failed"
    with pytest.raises(InvalidTransitionError):
        ws.add_rule_version("t1", 0.5, "it nearly passed")
    ws.reset_failed_target_for_rerun("t1", "try again")
    with pytest.raises(InvalidTransitionError):
        ws.add_rule_version("t1", 0.5, "it nearly passed")


@pytest.mark.parametrize("atol, reason", [(0.5, "  "), (0.0, "r"), (float("inf"), "r")])
def test_needs_a_reason_and_a_positive_finite_tolerance(tmp_path, atol, reason):
    with pytest.raises(WorkspaceError):
        _ws(tmp_path).add_rule_version("t1", atol, reason)


def test_gate_4_rejects_a_version_typed_into_the_matrix(tmp_path):
    ws = _ws(tmp_path)
    ws.add_rule_version("t1", 0.5, "seed spread")
    assert _run(ws, "1.25 + 1.0") == "matched"
    matrix = ws.read_matrix()
    widened = {**_FIRST, "atol": 10.0}
    matrix["targets"][0]["rule_versions"].append({"version": 3, "rule": widened})
    ws._write_versioned(ws.matrix_path, matrix)
    result = gates.provenance_comparison_check(ws, "t1")
    assert not result.passed and "ledger" in result.reason


def test_gate_1_scans_with_the_tolerance_in_force(tmp_path):
    ws = _ws(tmp_path)
    ws.add_rule_version("t1", 0.5, "seed spread")
    assert _run(ws, "2.3") == "failed"
    assert "gate 1" in _row(ws)["failure_reason"]

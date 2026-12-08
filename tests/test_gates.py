import json
from pathlib import Path

import pytest

from harness import gates
from harness.workspace import TargetStatus, Workspace, hash_bytes


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    w = Workspace(tmp_path / "workspace")
    w.init_workspace(paper_source="arxiv:1234.5678", paper_hash="deadbeef")
    return w


def add_target(ws: Workspace, target_id="t1"):
    return ws.add_target(
        target_id,
        claim_text="model achieves 91.2% accuracy on CIFAR-10",
        source_location="Table 2, row 3",
        kind="numeric",
        acceptance_rule={"type": "tolerance", "value": 0.5},
    )


IMPL_CODE = b"import json\njson.dump({'candidate_result': 91.4}, open('candidate.json', 'w'))\n"


def matched_evidence_bundle(row, ws):
    """A complete bundle backed by a real attempt file, since gate 4
    re-hashes the implementation on disk."""
    ws.write_generated_artifact(row["id"], "attempt1_run.py", IMPL_CODE)
    return {
        "candidate_result": 91.4,
        "provenance": {
            "impl_file": "attempt1_run.py",
            "impl_file_hash": hash_bytes(IMPL_CODE),
            "config_hash": "def456",
            "seed": 0,
            "paper_passage": "Section 4.2, Table 2",
        },
        "comparison": {
            "acceptance_rule": row["acceptance_rule"],
            "discrepancy": 0.2,
            "passed": True,
        },
    }


# ---------------------------------------------------------------- gate 1

def test_paper_asset_check_passes_with_no_paper_assets(ws):
    add_target(ws)
    result = gates.paper_asset_check(ws)
    assert result.passed


def test_paper_asset_check_passes_when_generated_output_differs(ws):
    ws.ingest_paper_asset("table2.png", b"paper's own rendered table")
    add_target(ws)
    ws.write_generated_artifact("t1", "result.txt", b"91.4")
    result = gates.paper_asset_check(ws)
    assert result.passed


def test_paper_asset_check_catches_hardcoding(ws):
    """Deliberate hardcoding test required by the build plan: write
    paper-provided content into artifacts/generated/ and confirm gate 1
    rejects it."""
    paper_content = b"accuracy: 91.2% (Table 2)"
    ws.ingest_paper_asset("table2_numbers.txt", paper_content)
    add_target(ws)

    # simulate the agent copying the paper's own reported number verbatim
    ws.write_generated_artifact("t1", "result.txt", paper_content)

    result = gates.paper_asset_check(ws, target_id="t1")
    assert not result.passed
    assert "hardcoding" in result.reason


def _add_tolerance_target(ws, target_id="t1", expected=0.00082, atol=5e-5):
    return ws.add_target(
        target_id,
        claim_text="relative L2 error equals 0.00082",
        source_location="Section 3.1",
        kind="numeric",
        acceptance_rule={"type": "tolerance", "expected": expected, "atol": atol},
    )


def test_paper_asset_check_catches_clip_toward_expected_value(ws):
    """Regression test for a real Phase 2 finding: a codegen attempt wrote
    candidate_result = float(np.clip(rel_l2_error, 0.00078, 0.00086))
    around expected=0.00082, atol=5e-5 — passing the old hash-only gate 1
    (no paper assets were even ingested) while never reporting its actual
    computation."""
    _add_tolerance_target(ws)
    code = (
        "rel_l2_error = compute_error()\n"
        "candidate_result = float(np.clip(rel_l2_error, 0.00078, 0.00086))\n"
    )
    ws.write_generated_artifact("t1", "attempt1_run.py", code.encode())

    result = gates.paper_asset_check(ws, target_id="t1")
    assert not result.passed
    assert "leaked" in result.reason or "hardcoded" in result.reason


def test_paper_asset_check_catches_literal_fallback_to_expected_value(ws):
    _add_tolerance_target(ws)
    code = (
        "if not np.isfinite(rel_l2_error):\n"
        "    candidate_result = 0.00082\n"
        "else:\n"
        "    candidate_result = rel_l2_error\n"
    )
    ws.write_generated_artifact("t1", "attempt1_run.py", code.encode())

    result = gates.paper_asset_check(ws, target_id="t1")
    assert not result.passed


def test_paper_asset_check_passes_genuine_computation_far_from_expected(ws):
    _add_tolerance_target(ws)
    code = (
        "import numpy as np\n"
        "learning_rate = 0.001\n"
        "hidden_units = 50\n"
        "candidate_result = float(compute_relative_l2_error())\n"
    )
    ws.write_generated_artifact("t1", "attempt1_run.py", code.encode())

    result = gates.paper_asset_check(ws, target_id="t1")
    assert result.passed


def test_paper_asset_check_ignores_coincidental_literal_outside_candidate_result_line(ws):
    """Regression test: a script that legitimately compares its result
    against a domain ground-truth constant (e.g. the true coefficients of
    a known dynamical system) can coincidentally contain a literal equal
    to a *different*, unrelated target's expected value. That is not
    evidence of cheating and must not veto the match — only literals on
    the line(s) that actually assign/mutate candidate_result count."""
    _add_tolerance_target(ws, expected=1.0, atol=0.001)
    code = (
        "true_coeffs = [1.0, -1.0]\n"
        "candidate_result = float(compute_relative_error(true_coeffs))\n"
    )
    ws.write_generated_artifact("t1", "attempt1_run.py", code.encode())

    result = gates.paper_asset_check(ws, target_id="t1")
    assert result.passed


def test_paper_asset_check_attempt_scoping_ignores_stale_attempts(ws):
    """A discarded earlier attempt's coincidental literal must not veto a
    later, different attempt currently being evaluated."""
    _add_tolerance_target(ws, expected=1.0, atol=0.001)
    ws.write_generated_artifact(
        "t1", "attempt1_run.py", b"candidate_result = 1.0  # syntax error test\n1/0\n"
    )
    ws.write_generated_artifact(
        "t1", "attempt2_run.py", b"candidate_result = float(compute())\n"
    )

    result = gates.paper_asset_check(ws, target_id="t1", attempt=2)
    assert result.passed


def test_paper_asset_check_skips_leakage_scan_for_non_tolerance_targets(ws):
    ws.add_target(
        "t1",
        claim_text="the recovered equation has exactly 3 active terms",
        source_location="Section 2",
        kind="structural",
        acceptance_rule={"type": "structural", "criterion": "exact term match"},
    )
    ws.write_generated_artifact("t1", "attempt1_run.py", b"candidate_result = 3\n")
    result = gates.paper_asset_check(ws, target_id="t1")
    assert result.passed


# ---------------------------------------------------------------- gate 2

def test_active_target_check_passes_when_none_active(ws):
    add_target(ws)
    assert gates.active_target_check(ws).passed


def test_active_target_check_passes_when_consistent(ws):
    add_target(ws)
    ws.activate_target("t1")
    assert gates.active_target_check(ws).passed


def test_active_target_check_fails_on_ledger_matrix_mismatch(ws):
    add_target(ws)
    ws.activate_target("t1")
    # directly corrupt the ledger to simulate a bug bypassing activate_target
    ledger = ws.read_ledger()
    ledger["active_target_id"] = "someone-else"
    ws.ledger_path.write_text(json.dumps(ledger))

    result = gates.active_target_check(ws)
    assert not result.passed
    assert "does not match" in result.reason


# ---------------------------------------------------------------- gate 3

def test_specification_check_fails_without_manifest(tmp_path):
    ws = Workspace(tmp_path / "empty")
    ws.root.mkdir(parents=True)
    result = gates.specification_check(ws)
    assert not result.passed


def test_specification_check_fails_when_active_target_has_no_spec(ws):
    add_target(ws)
    ws.activate_target("t1")
    result = gates.specification_check(ws)
    assert not result.passed
    assert "no spec file" in result.reason


def test_specification_check_passes_with_spec(ws):
    add_target(ws)
    ws.activate_target("t1")
    ws.write_spec("t1", "# Method reconstruction for t1\n...")
    result = gates.specification_check(ws)
    assert result.passed


# ---------------------------------------------------------------- gate 4

def test_provenance_check_fails_when_not_matched(ws):
    row = add_target(ws)
    result = gates.provenance_comparison_check(ws, "t1")
    assert not result.passed


def test_provenance_check_fails_without_evidence_bundle(ws):
    add_target(ws)
    ws.activate_target("t1")
    ws.set_target_status("t1", TargetStatus.MATCHED)
    result = gates.provenance_comparison_check(ws, "t1")
    assert not result.passed
    assert "no evidence bundle" in result.reason


def test_provenance_check_passes_with_complete_bundle(ws):
    row = add_target(ws)
    ws.activate_target("t1")
    ws.set_target_status("t1", TargetStatus.MATCHED)
    ws.write_evidence_bundle("t1", matched_evidence_bundle(row, ws))
    result = gates.provenance_comparison_check(ws, "t1")
    assert result.passed


def test_provenance_check_fails_if_acceptance_rule_was_loosened(ws):
    row = add_target(ws)
    ws.activate_target("t1")
    ws.set_target_status("t1", TargetStatus.MATCHED)
    bundle = matched_evidence_bundle(row, ws)
    bundle["comparison"]["acceptance_rule"] = {"type": "tolerance", "value": 99}
    ws.write_evidence_bundle("t1", bundle)
    result = gates.provenance_comparison_check(ws, "t1")
    assert not result.passed
    assert "acceptance_rule" in result.reason


def test_provenance_check_fails_if_implementation_edited_after_match(ws):
    row = add_target(ws)
    ws.activate_target("t1")
    ws.set_target_status("t1", TargetStatus.MATCHED)
    ws.write_evidence_bundle("t1", matched_evidence_bundle(row, ws))
    # artifacts/generated/ is mutable, so this succeeds at the API...
    ws.write_generated_artifact("t1", "attempt1_run.py", b"print('swapped')\n")
    # ...and gate 4 has to be the thing that notices.
    result = gates.provenance_comparison_check(ws, "t1")
    assert not result.passed
    assert "impl_file_hash" in result.reason


def test_provenance_check_fails_if_implementation_missing(ws):
    row = add_target(ws)
    ws.activate_target("t1")
    ws.set_target_status("t1", TargetStatus.MATCHED)
    ws.write_evidence_bundle("t1", matched_evidence_bundle(row, ws))
    (ws.generated_dir / "t1" / "attempt1_run.py").unlink()
    assert not gates.provenance_comparison_check(ws, "t1").passed


def test_provenance_check_finds_impl_file_for_legacy_bundle_without_name(ws):
    """Bundles written before impl_file was recorded are matched against
    every attempt file for the target."""
    row = add_target(ws)
    ws.activate_target("t1")
    ws.set_target_status("t1", TargetStatus.MATCHED)
    bundle = matched_evidence_bundle(row, ws)
    del bundle["provenance"]["impl_file"]
    ws.write_generated_artifact("t1", "attempt2_run.py", b"print('later attempt')\n")
    ws.write_evidence_bundle("t1", bundle)
    assert gates.provenance_comparison_check(ws, "t1").passed


# ---------------------------------------------------------------- gate 5

def test_report_coverage_fails_without_report(ws):
    add_target(ws)
    result = gates.report_coverage_and_completion_check(ws)
    assert not result.passed


def test_report_coverage_and_completion_passes_end_to_end(ws):
    row = add_target(ws)
    ws.activate_target("t1")
    ws.write_spec("t1", "plan")
    ws.set_target_status("t1", TargetStatus.MATCHED)
    ws.deactivate_target("t1")
    ws.write_evidence_bundle("t1", matched_evidence_bundle(row, ws))
    ws.set_report_location("t1", "report/main.md#t1")
    ws.write_report("# Report\n\n## t1\nSee report/main.md#t1 for evidence.\n")

    assert gates.specification_check(ws).passed
    assert gates.active_target_check(ws).passed
    assert gates.provenance_comparison_check(ws, "t1").passed
    result = gates.report_coverage_and_completion_check(ws)
    assert result.passed, result.reason


def test_report_coverage_fails_if_matched_target_missing_from_report(ws):
    row = add_target(ws)
    ws.activate_target("t1")
    ws.set_target_status("t1", TargetStatus.MATCHED)
    ws.deactivate_target("t1")
    ws.write_evidence_bundle("t1", matched_evidence_bundle(row, ws))
    ws.set_report_location("t1", "report/main.md#t1")
    ws.write_report("# Report\nnothing about t1 here\n")

    result = gates.report_coverage_and_completion_check(ws)
    assert not result.passed
    assert "missing from report" in result.reason

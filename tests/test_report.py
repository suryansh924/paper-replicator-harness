from eval.report import FailureCategory, classify_target, taxonomy_for_workspace
from harness.workspace import TargetStatus, Workspace


def _matrix_row(target_id, status="failed", failure_reason=None):
    return {
        "id": target_id,
        "status": status,
        "failure_reason": failure_reason,
        "acceptance_rule": {"type": "tolerance", "expected": 1.0, "atol": 0.001},
    }


def test_known_finding_takes_priority_over_text_heuristics():
    row = _matrix_row(
        "the-relative-l2-norm-prediction-error-fo-3",  # Allen-Cahn
        failure_reason="exhausted 5 attempts; last discrepancy=0.3088117003822852",
    )
    record = classify_target(row)
    assert record.category == FailureCategory.COMPUTE_CEILING
    assert "§3.14" in record.evidence


def test_known_finding_carries_a_caveat_when_recorded():
    row = _matrix_row("logistic-map-mu-x2-coefficient", failure_reason="exhausted 3 attempts; last discrepancy=91.6")
    record = classify_target(row)
    assert record.category == FailureCategory.REGRESSION_CONDITIONING
    assert record.caveat is not None
    assert "ground-truth check" in record.caveat


def test_fallback_classifies_hardcoding_from_failure_reason():
    row = _matrix_row("some-new-target", failure_reason="gate 1 rejected attempt 2: possible hardcoding: ...")
    record = classify_target(row)
    assert record.category == FailureCategory.HARDCODING_CAUGHT


def test_fallback_classifies_numerical_instability():
    row = _matrix_row("some-new-target", failure_reason="exhausted 3 attempts; last discrepancy=nan")
    record = classify_target(row)
    assert record.category == FailureCategory.NUMERICAL_INSTABILITY


def test_fallback_classifies_infra_config_bug():
    row = _matrix_row("some-new-target", failure_reason="exhausted 3 attempts; last run timed_out")
    record = classify_target(row)
    assert record.category == FailureCategory.INFRA_CONFIG_BUG


def test_fallback_unclassified_when_nothing_matches():
    row = _matrix_row("some-new-target", failure_reason="exhausted 3 attempts; last discrepancy=2.5")
    record = classify_target(row)
    assert record.category == FailureCategory.UNCLASSIFIED


def test_taxonomy_for_workspace_skips_matched_targets(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="papers/sindy/paper.pdf", paper_hash="deadbeef")
    ws.add_target(
        target_id="matched-one",
        claim_text="x",
        source_location="p1",
        kind="numeric",
        acceptance_rule={"type": "tolerance", "expected": 1.0, "atol": 0.001},
    )
    ws.activate_target("matched-one")
    ws.set_target_status("matched-one", TargetStatus.MATCHED)

    records = taxonomy_for_workspace(ws)
    assert records == []

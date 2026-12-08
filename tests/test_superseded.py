"""The `superseded` terminal status (docs/ARCHITECTURE.md §3.18).

The gap these pin: gate 5's completion conjunction required *every* matrix
row to be matched, while acceptance-rule immutability (§3.1) means a row
replaced by a target split can never become matched and can never be
deleted. So one split permanently barred V_complete for that paper — which
is exactly what had happened to SINDy. `mark_target_superseded` excludes
such a row from the conjunction without touching its evidence.
"""

import pytest

from harness import gates
from harness.workspace import (
    InvalidTransitionError,
    NotFoundError,
    TargetStatus,
    Workspace,
    WorkspaceError,
)


def _ws(tmp_path, ids=("original", "replacement")):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="papers/sindy/paper.pdf", paper_hash="deadbeef")
    for tid in ids:
        ws.add_target(
            target_id=tid,
            claim_text=f"claim for {tid}",
            source_location="Section 1",
            kind="numeric",
            acceptance_rule={"type": "tolerance", "expected": 1.0, "atol": 0.1},
            report_location=f"report/main.md#{tid}",
        )
    return ws


def _fail(ws, target_id, reason="exhausted attempts"):
    ws.activate_target(target_id)
    ws.set_target_status(target_id, TargetStatus.FAILED, reason=reason)
    ws.deactivate_target(target_id)


def _match(ws, target_id):
    ws.activate_target(target_id)
    ws.set_target_status(target_id, TargetStatus.MATCHED)
    ws.deactivate_target(target_id)
    ws.write_evidence_bundle(
        target_id,
        {
            "candidate_result": 1.0,
            "provenance": {
                "impl_file_hash": "a" * 64,
                "config_hash": "b" * 64,
                "seed": 0,
                "paper_passage": "Section 1",
            },
            "comparison": {
                "acceptance_rule": {"type": "tolerance", "expected": 1.0, "atol": 0.1},
                "discrepancy": 0.0,
                "passed": True,
            },
        },
    )


# ------------------------------------------------------------- the method


def test_supersede_preserves_the_row_and_records_a_ledger_event(tmp_path):
    ws = _ws(tmp_path)
    _fail(ws, "original", reason="exhausted 3 attempts; last discrepancy=0.99")

    row = ws.mark_target_superseded(
        "original", superseded_by="replacement", reason="split into two precise targets"
    )

    assert row["status"] == TargetStatus.SUPERSEDED.value
    assert row["superseded_by"] == "replacement"
    assert row["superseded_reason"] == "split into two precise targets"
    # Nothing about the original claim or its evidence trail is rewritten.
    assert row["claim_text"] == "claim for original"
    assert row["acceptance_rule"] == {"type": "tolerance", "expected": 1.0, "atol": 0.1}
    assert row["failure_reason"] == "exhausted 3 attempts; last discrepancy=0.99"

    events = [
        e for e in ws.read_ledger()["history"] if e["event"] == "mark_target_superseded"
    ]
    assert len(events) == 1
    assert events[0]["detail"] == {
        "target_id": "original",
        "superseded_by": "replacement",
        "reason": "split into two precise targets",
    }


def test_supersede_accepts_a_pending_target(tmp_path):
    ws = _ws(tmp_path)
    row = ws.mark_target_superseded("original", "replacement", reason="restated before work began")
    assert row["status"] == TargetStatus.SUPERSEDED.value


def test_supersede_requires_a_reason(tmp_path):
    ws = _ws(tmp_path)
    _fail(ws, "original")
    with pytest.raises(WorkspaceError):
        ws.mark_target_superseded("original", "replacement", reason="   ")
    assert ws.read_matrix()["targets"][0]["status"] == TargetStatus.FAILED.value


def test_supersede_refuses_an_active_target(tmp_path):
    ws = _ws(tmp_path)
    ws.activate_target("original")
    with pytest.raises(InvalidTransitionError):
        ws.mark_target_superseded("original", "replacement", reason="mid-run")


def test_supersede_refuses_a_matched_target(tmp_path):
    """A matched row's evidence is cited in the report at its recorded
    location, and gate 5 only enforces coverage for matched rows — so
    superseding one would quietly drop that citation out of the check."""
    ws = _ws(tmp_path)
    _match(ws, "original")
    with pytest.raises(InvalidTransitionError):
        ws.mark_target_superseded("original", "replacement", reason="nope")


def test_supersede_rejects_unknown_or_self_replacement(tmp_path):
    ws = _ws(tmp_path)
    _fail(ws, "original")
    with pytest.raises(NotFoundError):
        ws.mark_target_superseded("original", "does-not-exist", reason="typo")
    with pytest.raises(WorkspaceError):
        ws.mark_target_superseded("original", "original", reason="circular")
    assert ws.read_matrix()["targets"][0]["status"] == TargetStatus.FAILED.value


def test_supersede_rejects_a_replacement_that_is_itself_superseded(tmp_path):
    ws = _ws(tmp_path, ids=("a", "b", "c"))
    _fail(ws, "a")
    _fail(ws, "b")
    ws.mark_target_superseded("b", "c", reason="b was replaced by c")
    with pytest.raises(WorkspaceError):
        ws.mark_target_superseded("a", "b", reason="pointing at a dead row")


def test_superseded_is_terminal(tmp_path):
    ws = _ws(tmp_path)
    _fail(ws, "original")
    ws.mark_target_superseded("original", "replacement", reason="split")
    for status in (TargetStatus.ACTIVE, TargetStatus.MATCHED, TargetStatus.FAILED):
        with pytest.raises(InvalidTransitionError):
            ws.set_target_status("original", status)
    with pytest.raises(InvalidTransitionError):
        ws.activate_target("original")
    with pytest.raises(InvalidTransitionError):
        ws.reset_failed_target_for_rerun("original", reason="not a failed row any more")


# --------------------------------------------------------------- gate 5


def test_gate5_is_blocked_by_a_superseded_row_until_it_is_marked(tmp_path):
    """The §3.18 gap itself: an unmarkable leftover row blocks V_complete
    forever, and marking it superseded is what unblocks it."""
    ws = _ws(tmp_path)
    _fail(ws, "original")
    _match(ws, "replacement")
    ws.write_report("# Report\n\nreport/main.md#replacement — matched.\n")

    before = gates.report_coverage_and_completion_check(ws)
    assert not before
    assert "original" in before.reason

    ws.mark_target_superseded("original", "replacement", reason="split into precise targets")

    after = gates.report_coverage_and_completion_check(ws)
    assert after, after.reason


def test_gate5_still_fails_on_a_genuinely_failed_live_target(tmp_path):
    """Superseding must not become a way to launder a real failure: only
    the row actually marked drops out of the conjunction."""
    ws = _ws(tmp_path, ids=("original", "replacement", "still-failing"))
    _fail(ws, "original")
    _fail(ws, "still-failing")
    _match(ws, "replacement")
    ws.write_report("# Report\n\nreport/main.md#replacement — matched.\n")
    ws.mark_target_superseded("original", "replacement", reason="split")

    result = gates.report_coverage_and_completion_check(ws)
    assert not result
    assert "still-failing" in result.reason
    assert "original" not in result.reason


def test_gate5_rejects_a_matrix_where_every_row_is_superseded(tmp_path):
    """`mark_target_superseded` cannot itself produce this state — it
    refuses a replacement that is already superseded — so the matrix is
    written directly here to pin gate 5's defensive branch: an all-
    superseded matrix must never read as V_complete just because the live
    set is empty."""
    ws = _ws(tmp_path)
    matrix = ws.read_matrix()
    for row in matrix["targets"]:
        row["status"] = TargetStatus.SUPERSEDED.value
    ws._write_versioned(ws.matrix_path, matrix)
    ws.write_report("# Report\n")

    result = gates.report_coverage_and_completion_check(ws)
    assert not result
    assert "superseded" in result.reason

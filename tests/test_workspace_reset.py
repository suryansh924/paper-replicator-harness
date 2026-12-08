import pytest

from harness.workspace import InvalidTransitionError, SingleActiveTargetError, TargetStatus, Workspace


def _ws(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="papers/pinn-1/paper.pdf", paper_hash="deadbeef")
    ws.add_target(
        target_id="t1",
        claim_text="claim",
        source_location="Section 1",
        kind="numeric",
        acceptance_rule={"type": "tolerance", "expected": 1.0, "atol": 0.1},
    )
    return ws


def test_reset_failed_target_for_rerun_reopens_as_pending(tmp_path):
    ws = _ws(tmp_path)
    ws.activate_target("t1")
    ws.increment_attempts("t1")
    ws.set_target_status("t1", TargetStatus.FAILED, reason="exhausted attempts")
    ws.deactivate_target("t1")

    row = ws.reset_failed_target_for_rerun("t1", reason="sandbox timeout/threading fix")

    assert row["status"] == TargetStatus.PENDING.value
    assert row["attempts"] == 0
    assert row["failure_reason"] is None

    ledger = ws.read_ledger()
    events = [e for e in ledger["history"] if e["event"] == "reset_failed_target_for_rerun"]
    assert len(events) == 1
    assert events[0]["detail"]["target_id"] == "t1"


def test_reset_failed_target_for_rerun_rejects_non_failed_target(tmp_path):
    ws = _ws(tmp_path)
    with pytest.raises(InvalidTransitionError):
        ws.reset_failed_target_for_rerun("t1", reason="not failed yet")


def test_recover_orphaned_active_target_resets_to_pending(tmp_path):
    ws = _ws(tmp_path)
    ws.activate_target("t1")

    row = ws.recover_orphaned_active_target("t1", reason="host process killed mid-run")

    assert row["status"] == TargetStatus.PENDING.value
    assert row["attempts"] == 0
    ledger = ws.read_ledger()
    assert ledger["active_target_id"] is None
    events = [e for e in ledger["history"] if e["event"] == "recover_orphaned_active_target"]
    assert len(events) == 1


def test_recover_orphaned_active_target_rejects_non_active_target(tmp_path):
    ws = _ws(tmp_path)
    with pytest.raises(InvalidTransitionError):
        ws.recover_orphaned_active_target("t1", reason="not active")


def test_recover_orphaned_active_target_rejects_ledger_mismatch(tmp_path):
    ws = _ws(tmp_path)
    ws.add_target(
        target_id="t2",
        claim_text="claim2",
        source_location="Section 2",
        kind="numeric",
        acceptance_rule={"type": "tolerance", "expected": 2.0, "atol": 0.1},
    )
    ws.activate_target("t1")
    # force a mismatch: t2 is marked active in the matrix without the
    # ledger agreeing, simulating a workspace someone hand-edited
    matrix = ws.read_matrix()
    for row in matrix["targets"]:
        if row["id"] == "t2":
            row["status"] = TargetStatus.ACTIVE.value
    ws._write_versioned(ws.matrix_path, matrix)

    with pytest.raises(SingleActiveTargetError):
        ws.recover_orphaned_active_target("t2", reason="mismatch")


def test_reset_target_can_be_re_activated_after_reset(tmp_path):
    ws = _ws(tmp_path)
    ws.activate_target("t1")
    ws.set_target_status("t1", TargetStatus.FAILED, reason="x")
    ws.deactivate_target("t1")
    ws.reset_failed_target_for_rerun("t1", reason="retry")

    ws.activate_target("t1")
    row = next(r for r in ws.read_matrix()["targets"] if r["id"] == "t1")
    assert row["status"] == TargetStatus.ACTIVE.value

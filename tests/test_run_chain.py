"""Gate 6 — the hash chain over `artifacts/runs/` (docs/ARCHITECTURE.md §3.21).

The gap these pin is attack A11 (§3.20): `record_run` is write-once at the
API, which stops *this module* overwriting a record and stops nothing else.
An out-of-band `unlink` removed a failed attempt's evidence and no gate
noticed, so §3.5's "the correction trail is never deleted" was an API
convention rather than a property of the stored evidence.

What is deliberately NOT claimed here: that tampering is impossible. The
records, the chain and the ledger share one filesystem, and a test at the
bottom mounts exactly that attack and asserts it succeeds — so nobody
later reads this file as promising more than tamper-evidence.
"""

import json

import pytest

from harness import gates
from harness.workspace import (
    AppendOnlyViolationError,
    RUN_CHAIN_FILENAME,
    Workspace,
    WorkspaceError,
)


def _ws(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="papers/sindy/paper.pdf", paper_hash="deadbeef")
    ws.add_target(
        target_id="t1",
        claim_text="a claim",
        source_location="Section 1",
        kind="numeric",
        acceptance_rule={"type": "tolerance", "expected": 1.0, "atol": 0.1},
        report_location="report/main.md#t1",
    )
    return ws


def _record(ws, n=3):
    for i in range(n):
        ws.record_run("t1", {"attempt": i, "exit_code": 1, "stderr": f"boom {i}"})


def _run_files(ws):
    return sorted(p for p in ws.runs_dir.glob("*.json") if p.name != RUN_CHAIN_FILENAME)


# ------------------------------------------------- the chain builds itself

def test_recording_runs_builds_a_verifiable_chain(tmp_path):
    ws = _ws(tmp_path)
    _record(ws)
    chain = ws.read_run_chain()
    assert [e["seq"] for e in chain["entries"]] == [0, 1, 2]
    assert chain["entries"][0]["prev_entry_hash"] == ""
    assert chain["entries"][1]["prev_entry_hash"] == chain["entries"][0]["entry_hash"]
    assert chain["head"] == chain["entries"][-1]["entry_hash"]
    assert ws.verify_run_chain() == []
    assert gates.run_history_integrity_check(ws).passed


def test_empty_workspace_is_intact_not_broken(tmp_path):
    """No runs and no chain is a clean state, not a missing chain — a paper
    that has not started yet must not fail gate 6."""
    ws = _ws(tmp_path)
    assert ws.verify_run_chain() == []
    assert gates.run_history_integrity_check(ws).passed


def test_chain_file_is_not_mistaken_for_a_run_record(tmp_path):
    ws = _ws(tmp_path)
    _record(ws, 2)
    assert len(ws.read_runs("t1")) == 2
    assert all("attempt" in r for r in ws.read_runs("t1"))


# ------------------------------------------------------ what it detects

def test_deleted_record_is_detected(tmp_path):
    """A11 itself."""
    ws = _ws(tmp_path)
    _record(ws)
    _run_files(ws)[1].unlink()
    problems = ws.verify_run_chain()
    assert [p["kind"] for p in problems] == ["missing_record"]
    result = gates.run_history_integrity_check(ws)
    assert not result.passed and "missing_record" in result.reason


def test_edited_record_is_detected(tmp_path):
    ws = _ws(tmp_path)
    _record(ws)
    victim = _run_files(ws)[0]
    record = json.loads(victim.read_text())
    record["exit_code"] = 0
    victim.write_text(json.dumps(record, indent=2, sort_keys=True))
    assert [p["kind"] for p in ws.verify_run_chain()] == ["modified_record"]
    assert not gates.run_history_integrity_check(ws)


def test_smuggled_in_record_is_detected(tmp_path):
    """The inverse of deletion: inventing a successful attempt that never
    ran is as much a falsification of the trail as hiding a failed one."""
    ws = _ws(tmp_path)
    _record(ws)
    (ws.runs_dir / "t1__forged.json").write_text(json.dumps({"run_id": "forged", "exit_code": 0}))
    assert [p["kind"] for p in ws.verify_run_chain()] == ["unchained_record"]
    assert not gates.run_history_integrity_check(ws)


def test_chain_entry_removed_to_cover_a_deletion_is_detected(tmp_path):
    """The obvious follow-up attack: delete the record *and* its chain entry.
    Relinking is what the entry hashes make expensive."""
    ws = _ws(tmp_path)
    _record(ws)
    victim = _run_files(ws)[1]
    victim.unlink()
    chain = ws.read_run_chain()
    chain["entries"] = [e for e in chain["entries"] if e["filename"] != victim.name]
    (ws.runs_dir / RUN_CHAIN_FILENAME).write_text(json.dumps(chain, indent=2, sort_keys=True))
    assert any(p["kind"] == "broken_link" for p in ws.verify_run_chain())
    assert not gates.run_history_integrity_check(ws)


def test_fully_rebuilt_chain_is_caught_by_the_ledger_anchor(tmp_path):
    """And the follow-up to *that*: rebuild the whole chain from the
    surviving records so it is internally consistent. The head anchored in
    the task ledger is what still disagrees."""
    ws = _ws(tmp_path)
    _record(ws)
    _run_files(ws)[1].unlink()
    (ws.runs_dir / RUN_CHAIN_FILENAME).unlink()
    rebuilt = Workspace(ws.root)
    rebuilt.initialize_run_chain(reason="attacker rebuilding the chain")
    kinds = {p["kind"] for p in rebuilt.verify_run_chain()}
    assert kinds == {"head_mismatch"}
    assert not gates.run_history_integrity_check(rebuilt)


def test_unchained_runs_from_a_legacy_workspace_are_reported(tmp_path):
    ws = _ws(tmp_path)
    _record(ws)
    (ws.runs_dir / RUN_CHAIN_FILENAME).unlink()
    problems = ws.verify_run_chain()
    assert [p["kind"] for p in problems] == ["no_chain"]
    assert "initialize_run_chain" in problems[0]["detail"]


# --------------------------------------------- initialize_run_chain policy

def test_initialize_backfills_existing_records(tmp_path):
    ws = _ws(tmp_path)
    _record(ws)
    (ws.runs_dir / RUN_CHAIN_FILENAME).unlink()
    fresh = Workspace(ws.root)
    chain = fresh.initialize_run_chain(reason="workspace predates §3.21")
    assert len(chain["entries"]) == 3
    assert chain["genesis_reason"] == "workspace predates §3.21"
    assert {p["kind"] for p in fresh.verify_run_chain()} <= {"head_mismatch"}


def test_initialize_requires_a_reason(tmp_path):
    ws = _ws(tmp_path)
    with pytest.raises(WorkspaceError):
        ws.initialize_run_chain(reason="   ")


def test_initialize_refuses_to_re_initialize(tmp_path):
    """Otherwise it is a laundering tool: break the chain, re-init, clean."""
    ws = _ws(tmp_path)
    _record(ws)
    _run_files(ws)[0].unlink()
    with pytest.raises(AppendOnlyViolationError):
        ws.initialize_run_chain(reason="trying to clear the break")
    assert not gates.run_history_integrity_check(ws)


def test_initialize_is_ledger_audited(tmp_path):
    ws = _ws(tmp_path)
    _record(ws)
    (ws.runs_dir / RUN_CHAIN_FILENAME).unlink()
    fresh = Workspace(ws.root)
    fresh.initialize_run_chain(reason="backfill for the Phase 6 pass")
    events = [e for e in fresh.read_ledger()["history"] if e["event"] == "initialize_run_chain"]
    assert len(events) == 1
    assert events[0]["detail"]["backfilled_records"] == 3
    assert events[0]["detail"]["reason"] == "backfill for the Phase 6 pass"


# ------------------------------------------------------ the stated limit

def test_a_consistent_rewrite_of_all_three_files_defeats_the_chain(tmp_path):
    """Asserted as a SUCCESS for the attacker, on purpose. Everything lives
    on one filesystem, so records + chain + ledger rewritten together
    verify clean. This is the boundary of what §3.21 claims; if a future
    change makes this test fail, the guarantee got stronger and the
    write-up should say so rather than this passing silently."""
    ws = _ws(tmp_path)
    _record(ws)
    victim = _run_files(ws)[1]
    victim.unlink()
    (ws.runs_dir / RUN_CHAIN_FILENAME).unlink()
    ledger = ws.read_ledger()
    ledger["history"] = [e for e in ledger["history"] if e["event"] != "run_chain_head"]
    (ws.ledger_path).write_text(json.dumps(ledger, indent=2, sort_keys=True))

    rebuilt = Workspace(ws.root)
    rebuilt.initialize_run_chain(reason="full rewrite")
    assert rebuilt.verify_run_chain() == []
    assert gates.run_history_integrity_check(rebuilt).passed
    assert len(rebuilt.read_runs("t1")) == 2  # the deleted attempt is gone, undetectably

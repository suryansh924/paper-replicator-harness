from pathlib import Path

import pytest

from harness.orchestrator import Orchestrator, dummy_generator
from harness.workspace import SingleActiveTargetError, TargetStatus, Workspace


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    w = Workspace(tmp_path / "workspace")
    w.init_workspace(paper_source="arxiv:test", paper_hash="hash1")
    return w


def always_wrong_generator(row, attempt, last_run):
    return "import json\njson.dump({'candidate_result': -999.0}, open('candidate.json', 'w'))\n"


def test_fake_target_reaches_v_complete_through_real_gates(ws):
    """Done-when #1: a fake target can reach V_complete=true through the
    real gate functions, not a mock."""
    ws.add_target(
        "t_ok", "acc is 91.2", "sec1", "numeric",
        {"type": "tolerance", "expected": 91.2, "atol": 0.5},
    )
    orch = Orchestrator(ws)
    row = orch.run_target("t_ok")

    assert row["status"] == TargetStatus.MATCHED.value
    result = orch.is_complete()
    assert result.passed, result.reason


def test_target_that_keeps_failing_exhausts_retry_budget(ws):
    """Done-when #2: a fake target that keeps failing exhausts its retry
    budget and lands on failed with a recorded reason — no infinite loop,
    no force-pass."""
    ws.add_target(
        "t_fail", "acc is 50.0", "sec2", "numeric",
        {"type": "tolerance", "expected": 50.0, "atol": 0.1},
        max_attempts=3,
    )
    orch = Orchestrator(ws, generate=always_wrong_generator)
    row = orch.run_target("t_fail")

    assert row["status"] == TargetStatus.FAILED.value
    assert row["attempts"] == 3
    assert row["failure_reason"] is not None
    assert len(ws.read_runs("t_fail")) == 3  # every attempt recorded, none dropped


def test_hardcoding_attempt_is_caught_by_gate_1_inside_the_loop(ws):
    """Done-when #3: the forced hardcoding attempt is caught by gate 1."""
    paper_bytes = b"reported accuracy: 77.7 (Table 5)"
    ws.ingest_paper_asset("table5.txt", paper_bytes)

    def cheating_generator(row, attempt, last_run):
        return f"open('candidate.json', 'wb').write({paper_bytes!r})\n"

    ws.add_target(
        "t_cheat", "acc is 77.7", "sec5", "numeric",
        {"type": "tolerance", "expected": 77.7, "atol": 0.1},
    )
    orch = Orchestrator(ws, generate=cheating_generator)
    row = orch.run_target("t_cheat")

    assert row["status"] == TargetStatus.FAILED.value
    assert "gate 1" in row["failure_reason"]
    assert ws.read_evidence_bundle("t_cheat") is None


def test_only_one_target_active_at_a_time(ws):
    """Done-when #4: only one target is ever active; activating a second
    while one is already active is rejected."""
    ws.add_target("t_a", "x", "s", "numeric", {"type": "tolerance", "expected": 1.0, "atol": 0.1})
    ws.add_target("t_b", "y", "s", "numeric", {"type": "tolerance", "expected": 1.0, "atol": 0.1})

    ws.activate_target("t_a")
    with pytest.raises(SingleActiveTargetError):
        Orchestrator(ws).run_target("t_b")

    # t_a is untouched by the rejected attempt and can still be resolved normally
    assert ws.read_ledger()["active_target_id"] == "t_a"


def test_run_all_pending_processes_every_target_sequentially(ws):
    ws.add_target("t1", "a", "s", "numeric", {"type": "tolerance", "expected": 1.0, "atol": 0.1})
    ws.add_target("t2", "b", "s", "numeric", {"type": "tolerance", "expected": 2.0, "atol": 0.1})
    orch = Orchestrator(ws)
    results = orch.run_all_pending()

    assert [r["status"] for r in results] == [TargetStatus.MATCHED.value] * 2
    assert ws.read_ledger()["active_target_id"] is None
    assert orch.is_complete().passed


# ------------------------------------------- candidate validation, env, impl_file


def test_malformed_candidate_is_a_failed_attempt_not_an_internal_error(ws):
    """A non-numeric candidate_result used to raise inside compare.evaluate
    and end the target as an "orchestrator internal error". It must instead
    be an ordinary failed attempt, with the reason fed back to the generator."""
    ws.add_target(
        "t_str", "acc is 91.2", "sec1", "numeric",
        {"type": "tolerance", "expected": 91.2, "atol": 0.5},
        max_attempts=2,
    )
    seen = []

    def string_generator(row, attempt, last_run):
        seen.append(last_run)
        return "import json\nv = 'roughly right'\njson.dump({'candidate_result': v}, open('candidate.json', 'w'))\n"

    row = Orchestrator(ws, generate=string_generator).run_target("t_str")

    assert row["status"] == TargetStatus.FAILED.value
    assert row["attempts"] == 2
    assert "candidate_result must be a number" in row["failure_reason"]
    assert "internal error" not in row["failure_reason"]
    assert "[harness] candidate_result must be a number" in seen[1]["stderr"]
    # the stored run record is the raw execution, not the annotated copy
    assert all("[harness]" not in r["stderr"] for r in ws.read_runs("t_str"))


@pytest.mark.parametrize("payload", ["not json", "[1, 2]", '{"other": 1}', '{"candidate_result": true}'])
def test_candidate_shapes_that_are_rejected(ws, payload):
    ws.add_target(
        "t_bad", "acc is 91.2", "sec1", "numeric",
        {"type": "tolerance", "expected": 91.2, "atol": 0.5},
        max_attempts=1,
    )
    gen = lambda row, attempt, last_run: f"open('candidate.json', 'w').write({payload!r})\n"
    row = Orchestrator(ws, generate=gen).run_target("t_bad")
    assert row["status"] == TargetStatus.FAILED.value
    assert "internal error" not in row["failure_reason"]


def test_generated_code_cannot_read_provider_api_keys(ws, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-should-not-leak")
    ws.add_target(
        "t_env", "key is absent", "sec1", "numeric",
        {"type": "tolerance", "expected": 1.0, "atol": 0.1},
        max_attempts=1,
    )
    gen = lambda row, attempt, last_run: (
        "import json, os\n"
        "v = 0.0 if 'GEMINI_API_KEY' in os.environ else 1.0\n"
        "json.dump({'candidate_result': v}, open('candidate.json', 'w'))\n"
    )
    row = Orchestrator(ws, generate=gen).run_target("t_env")
    assert row["status"] == TargetStatus.MATCHED.value


def test_new_match_records_which_attempt_file_it_came_from(ws):
    ws.add_target(
        "t_ok", "acc is 91.2", "sec1", "numeric",
        {"type": "tolerance", "expected": 91.2, "atol": 0.5},
    )
    Orchestrator(ws).run_target("t_ok")
    prov = ws.read_evidence_bundle("t_ok")["provenance"]
    impl = ws.generated_dir / "t_ok" / prov["impl_file"]
    assert impl.is_file()

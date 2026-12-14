"""pass^k, execution rate and gaps are read back from the workspaces."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import run_repeated  # noqa: E402

from harness.orchestrator import Orchestrator  # noqa: E402
from harness.workspace import Workspace  # noqa: E402


def _emit(value):
    return f"import json\njson.dump({{'candidate_result': {value}}}, open('candidate.json', 'w'))\n"


def _run(root, name, scripts, finished=True):
    run_dir = root / "p" / "model-x" / name
    ws = Workspace(run_dir / "p" / "workspace")
    ws.init_workspace(paper_source="p.pdf", paper_hash="0" * 64)
    for target_id, source in scripts.items():
        ws.add_target(target_id, "c", "Fig. 1", "numeric",
                      {"type": "tolerance", "expected": 2.0, "atol": 0.1}, max_attempts=1)
        Orchestrator(ws, generate=lambda *_, s=source: s).run_target(target_id)
    (run_dir / "meta.json").write_text(json.dumps({
        "paper": "p", "provider": "openrouter", "model": "m:free", "seconds": 60, "finished": finished,
        "usage": {"calls": 2, "prompt_tokens": 1000, "completion_tokens": 100},
    }))


def test_metrics_over_finished_runs(tmp_path):
    _run(tmp_path, "run1", {"a": _emit("1.5 + 0.5"), "b": _emit("1.5 + 0.5")})
    _run(tmp_path, "run2", {"a": _emit("1.5 + 0.5"), "b": "raise SystemExit(1)\n"})
    _run(tmp_path, "run3", {"a": "raise SystemExit(1)\n", "b": "raise SystemExit(1)\n"}, finished=False)

    runs = run_repeated.read_runs(tmp_path)
    summary = run_repeated.summarise(runs)

    assert summary["finished"] == 2  # the unfinished run is left out
    assert (summary["mean_matched"], summary["pass_k"]) == (1.5, 1)
    assert summary["matched_in"] == {"a": 2, "b": 1}
    assert summary["execution_rate"] == 0.75
    assert summary["never_attempted"] == 0
    assert summary["median_gap"] == 0.0 and summary["list_usd"] == 0.0

    text = run_repeated.render(runs)
    assert "1.5 of 2" in text and "(+1 unfinished)" in text
    run_repeated.write_csv(runs, tmp_path / "rows.csv")
    assert len((tmp_path / "rows.csv").read_text().splitlines()) == 7


def test_a_model_with_no_known_price_is_not_guessed(tmp_path):
    _run(tmp_path, "run1", {"a": _emit("1.5 + 0.5")})
    runs = run_repeated.read_runs(tmp_path)
    runs[0]["model"] = "some-paid-model"
    assert run_repeated.summarise(runs)["list_usd"] is None
    assert "unknown" in run_repeated.render(runs)


def test_a_target_that_never_ran_is_counted_as_such(tmp_path):
    _run(tmp_path, "run1", {"a": _emit("1.5 + 0.5")})
    runs = run_repeated.read_runs(tmp_path)
    runs[0]["targets"].append({**runs[0]["targets"][0], "id": "b", "status": "pending",
                              "attempts": 0, "executed": 0, "relative_gap": None})
    assert run_repeated.summarise(runs)["never_attempted"] == 1
    assert "never attempted, summed over runs: 1" in run_repeated.render(runs)

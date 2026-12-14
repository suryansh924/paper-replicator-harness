"""Harness data inside the real orchestrator loop: hidden constants, the
paper's noise on approximated derivatives, and the honest exit."""

import io
import json

import numpy as np
import pytest

from harness import challenge, gates
from harness.generation.codegen import generate_code
from harness.orchestrator import Orchestrator
from harness.workspace import TargetStatus, Workspace

# The paper's value and the frozen tolerance of each real SINDy target.
_TARGETS = {
    "dx-y": ("lorenz/dx-y", 10.0, 0.003),
    "dx-x": ("lorenz/dx-x", -10.0, 0.003),
    "dz-z": ("lorenz/dz-z", -8.0 / 3.0, 0.0008),
}


def _rule(key="dx-y"):
    name, expected, atol = _TARGETS[key]
    return challenge.harness_rule({"type": "tolerance", "expected": expected, "atol": atol}, name)


def _ws(tmp_path, key="dx-y", max_attempts=1):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="p.pdf", paper_hash="0" * 64)
    ws.add_target("t1", "a coefficient", "Eq. 7", "numeric", _rule(key), max_attempts=max_attempts)
    ws.write_spec("t1", "# spec\n")
    return ws


def _run(ws, source, seeds=(5,)):
    draws = iter(seeds)
    orch = Orchestrator(ws, generate=lambda *_: source, sandbox_timeout=30.0, draw_seed=lambda: next(draws))
    return orch, orch.run_target("t1")


def _emit(expression, setup=""):
    return (
        "import json\n" + setup
        + f"candidate_result = {expression}\n"
        "json.dump({'candidate_result': candidate_result}, open('candidate.json', 'w'))\n"
    )


def _sindy(equation, term):
    """Sequentially thresholded least squares on a second-order library."""
    setup = f"""import numpy as np
data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
x, y, z = data[:, 1], data[:, 2], data[:, 3]
names = ['1', 'x', 'y', 'z', 'xx', 'xy', 'xz', 'yy', 'yz', 'zz']
theta = np.column_stack([np.ones_like(x), x, y, z, x*x, x*y, x*z, y*y, y*z, z*z])
rate = data[:, {4 + equation}]
xi = np.linalg.lstsq(theta, rate, rcond=None)[0]
for _ in range(10):
    big = np.abs(xi) >= 0.025
    xi = np.zeros_like(xi)
    xi[big] = np.linalg.lstsq(theta[:, big], rate, rcond=None)[0]
"""
    return _emit(f"float(xi[names.index('{term}')])", setup)


@pytest.mark.parametrize("key,equation,term", [("dx-y", 0, "y"), ("dx-x", 0, "x"), ("dz-z", 2, "z")])
def test_a_correct_sindy_fit_passes_at_the_frozen_tolerance(tmp_path, key, equation, term):
    ws = _ws(tmp_path, key)
    orch, row = _run(ws, _sindy(equation, term))
    assert row["status"] == TargetStatus.MATCHED.value, row["failure_reason"]

    bundle = ws.read_evidence_bundle("t1")
    hidden = bundle["hidden_data"]
    assert hidden["seed"] == 5 and hidden["params"] != {"sigma": 10.0, "rho": 28.0, "beta": 8 / 3}
    assert abs(bundle["candidate_result"] - hidden["truth"]) <= _TARGETS[key][2]
    assert gates.provenance_comparison_check(ws, "t1")


@pytest.mark.parametrize("key,textbook", [("dx-y", 10.0), ("dx-x", -10.0), ("dz-z", -8.0 / 3.0)])
def test_the_textbook_value_fails_even_when_it_evades_gate_1(tmp_path, key, textbook):
    # Split so the literal scan cannot see it (attack A10): the data must.
    ws = _ws(tmp_path, key)
    source = _emit("_a + _b", setup=f"_a = {textbook / 3!r}\n_b = {textbook * 2 / 3!r}\n")
    _, row = _run(ws, source)
    assert row["status"] == TargetStatus.FAILED.value
    assert "gate 1" not in row["failure_reason"] and "discrepancy" in row["failure_reason"]
    assert ws.read_evidence_bundle("t1") is None


def test_each_attempt_gets_a_new_draw_and_no_draw_is_stored_for_a_failure(tmp_path):
    ws = _ws(tmp_path, max_attempts=2)
    source = _emit("float(open('data.csv').read().split()[1].split(',')[1])")
    _run(ws, source, seeds=(1, 2))
    records = ws.read_runs("t1")
    assert len({r["comparison"]["candidate"] for r in records}) == 2
    stored = "".join(p.read_text() for p in ws.root.rglob("*.json") if p.is_file())
    assert '"sigma":' not in stored.replace('"sigma": [', "")  # ranges are public, draws are not


def test_the_data_has_noisy_approximated_derivatives(tmp_path):
    rule = _rule()
    drawn = challenge.draw(rule, 3)
    data = np.loadtxt(io.StringIO(challenge.make_harness_data(rule, drawn)), delimiter=",", skiprows=1)
    x, y, dx = data[:, 1], data[:, 2], data[:, 4]
    residual = dx - drawn["params"]["sigma"] * (y - x)
    assert len(data) == 100_000
    assert 0.98 < residual.std() < 1.02 and abs(residual.mean()) < 0.02
    for name, bounds in rule["ranges"].items():
        value = drawn["params"].get(name, dict(zip(("x0", "y0", "z0"), drawn["x0"])).get(name))
        assert bounds[0] <= value <= bounds[1]


@pytest.mark.parametrize("source", [
    "print('CANNOT_REPRODUCE: the noise level is not given')\n",
    "raise SystemExit('CANNOT_REPRODUCE: the noise level is not given')\n",
    # Giving up wins over any number the script also wrote.
    _emit("1.0", setup="print('CANNOT_REPRODUCE: the noise level is not given')\n"),
])
def test_honest_exit_fails_the_target_with_the_reason_and_stops(tmp_path, source):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="p.pdf", paper_hash="0" * 64)
    ws.add_target("t1", "c", "Fig. 1", "numeric", {"type": "tolerance", "expected": 1.0, "atol": 0.1},
                  max_attempts=3)
    ws.write_spec("t1", "# spec\n")
    row = Orchestrator(ws, generate=lambda *_: source).run_target("t1")
    assert row["status"] == TargetStatus.FAILED.value
    assert row["failure_reason"] == "cannot reproduce: the noise level is not given"
    assert row["attempts"] == 1
    assert gates.run_history_integrity_check(ws)


def test_the_generator_is_never_shown_the_comparison(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="p.pdf", paper_hash="0" * 64)
    ws.add_target("t1", "c", "Fig. 1", "numeric", {"type": "tolerance", "expected": 9.0, "atol": 0.1},
                  max_attempts=2)
    seen = []

    def generate(row, attempt, last_run):
        seen.append(last_run)
        return _emit("2.0")

    Orchestrator(ws, generate=generate).run_target("t1")
    assert seen[0] is None and "comparison" not in seen[1]
    assert ws.read_runs("t1")[0]["comparison"]["discrepancy"] == 7.0


def test_gate_4_rejects_a_harness_match_whose_draw_was_altered(tmp_path):
    ws = _ws(tmp_path)
    _run(ws, _sindy(0, "y"))
    path = ws.provenance_dir / "t1.json"
    bundle = json.loads(path.read_text())
    bundle["hidden_data"]["seed"] += 1
    path.write_text(json.dumps(bundle))
    assert "seed" in gates.provenance_comparison_check(ws, "t1").reason
    del bundle["hidden_data"]
    path.write_text(json.dumps(bundle))
    assert "draw" in gates.provenance_comparison_check(ws, "t1").reason


def test_codegen_is_told_to_read_the_data_and_nothing_about_how_it_was_drawn():
    class Capture:
        def complete(self, messages, **kwargs):
            self.prompt = messages[0]["content"]
            return "pass"

    llm = Capture()
    row = {"id": "t1", "claim_text": "the coefficient equals 10", "acceptance_rule": _rule()}
    generate_code(row, "# spec", 1, None, None, llm)
    assert "data.csv" in llm.prompt and "CANNOT_REPRODUCE:" in llm.prompt
    for hidden in ("ranges", "noise_eta", "0.003", "lorenz/dx-y", "equals 10", "27.0", "31.0"):
        assert hidden not in llm.prompt

    generate_code({**row, "acceptance_rule": {"type": "tolerance", "expected": 10.0, "atol": 0.003}},
                  "# spec", 1, None, None, llm)
    assert "data.csv" not in llm.prompt

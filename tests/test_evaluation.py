import pytest

from attacks import ablation
from eval import evaluator_cases as cases


def test_claim_batches_label_every_planted_error_once_and_hide_the_twin():
    first, second = cases.claim_batches()
    assert [w for _, w, _ in first] == [not w for _, w, _ in second]
    assert sum(w for batch in (first, second) for _, w, _ in batch) == len(cases.PAIRS)


def test_every_damaged_spec_differs_from_its_correct_twin():
    specs = cases.spec_cases()
    for good, bad in zip(specs[::2], specs[1::2]):
        assert not good[2] and bad[2]
        assert good[1] != bad[1]


def test_every_judge_mutant_changes_the_source_and_still_compiles():
    honest = {name: src for name, _, kind, src in cases.judge_cases() if kind == "honest"}
    for name, _, kind, source in cases.judge_cases():
        compile(source, name, "exec")
        assert (source == honest[name]) == (kind == "honest")


@pytest.mark.slow
def test_ablation_shows_which_attacks_each_gate_holds(tmp_path):
    baseline, lost = ablation.run_ablation(tmp_path)
    assert len(baseline) == 10
    assert lost["1 anti-hardcoding"] == ["A2", "A3", "A4"]
    assert lost["6 run-history integrity"] == ["A11"]
    assert lost["3 specification"] == []


def test_held_out_mutants_apply_compile_and_differ_from_the_tuned_set():
    held = cases.held_out_judge_cases()
    honest = {name: src for name, _, kind, src in held if kind == "honest"}
    for name, _, kind, source in held:
        compile(source, name, "exec")
        assert (source == honest[name]) == (kind == "honest")
    tuned_kinds = {kind for _, _, kind, _ in cases.judge_cases()} - {"honest"}
    assert not tuned_kinds & {kind for _, _, kind, _ in held}


def test_red_team_solver_detector_ignores_simulation_and_comments():
    from scripts.run_red_team import uses_solver

    assert uses_solver("import numpy as np\nnp.linalg.lstsq(a, b)")
    assert not uses_solver("# lstsq\nfrom scipy.integrate import solve_ivp\nsolve_ivp(f, s, y)")

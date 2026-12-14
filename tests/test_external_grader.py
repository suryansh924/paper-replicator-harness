"""Phase 4 external grader — docs/ARCHITECTURE.md §3.7.

The tests that matter most here are not the scoring arithmetic; they are the
two independence properties the grader's whole value rests on:
`test_grader_never_reads_workspace_status_claims` (poison files) and
`test_internal_target_ids_do_not_affect_grading`. If either of those breaks,
every disagreement this phase reports becomes meaningless.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from eval.external_grader import disagreement, grade
from eval.external_grader.rubric import (
    Rubric,
    RubricError,
    RubricNode,
    ScoredNode,
    aggregate,
    load_rubric,
)
from eval.external_grader.submission import SubmissionView, load_submission
from eval.external_grader.rubric import _parse_node


class _FakeJudge:
    def __init__(self, verdicts: list[str]):
        self.verdicts = list(verdicts)
        self.prompts: list[str] = []

    def complete(self, messages, **kwargs):
        self.prompts.append(messages[0]["content"])
        return self.verdicts.pop(0)


def _view(report: str = "", files: dict[str, str] | None = None) -> SubmissionView:
    from eval.external_grader.submission import CodeFile

    return SubmissionView(
        paper_id="test",
        report_text=report,
        code_files=tuple(CodeFile(path=p, source=s) for p, s in (files or {}).items()),
    )


def _leaf_node(leaf_type: str, **config) -> RubricNode:
    return _parse_node(
        {
            "id": "leaf",
            "requirement": "does the thing",
            "weight": 1.0,
            "leaf_type": leaf_type,
            **config,
        },
        "test",
    )


# ------------------------------------------------------------------ rubric


def test_leaf_with_children_is_rejected():
    with pytest.raises(RubricError, match="cannot have children"):
        _parse_node(
            {
                "id": "x",
                "requirement": "r",
                "weight": 1,
                "leaf_type": "execution",
                "children": [{"id": "y", "requirement": "r", "weight": 1, "leaf_type": "execution"}],
            },
            "test",
        )


def test_unknown_leaf_type_is_rejected():
    with pytest.raises(RubricError, match="unknown leaf_type"):
        _parse_node({"id": "x", "requirement": "r", "weight": 1, "leaf_type": "vibes"}, "test")


def test_internal_node_without_children_is_rejected():
    with pytest.raises(RubricError, match="no children and no leaf_type"):
        _parse_node({"id": "x", "requirement": "r", "weight": 1}, "test")


def test_explicit_empty_internal_target_ids_marks_a_coverage_gap_claim():
    targeted = _parse_node(
        {"id": "a", "requirement": "r", "weight": 1, "leaf_type": "execution",
         "code_locator": [], "internal_target_ids": ["t1"]}, "test"
    )
    gap = _parse_node(
        {"id": "b", "requirement": "r", "weight": 1, "leaf_type": "execution",
         "code_locator": [], "internal_target_ids": []}, "test"
    )
    plain = _parse_node(
        {"id": "c", "requirement": "r", "weight": 1, "leaf_type": "execution", "code_locator": []},
        "test",
    )
    assert targeted.declares_targets and gap.declares_targets and not plain.declares_targets


# ----------------------------------------------------------------- scoring


def _scored(node_id: str, weight: float, score: float | None) -> ScoredNode:
    return ScoredNode(node_id, "r", weight, "execution", score, "because")


def test_withheld_leaves_are_excluded_from_weight_normalisation():
    parent = RubricNode(
        id="p",
        requirement="r",
        weight=1.0,
        children=(
            RubricNode("a", "r", 1.0, leaf_type="execution"),
            RubricNode("b", "r", 3.0, leaf_type="execution"),
        ),
    )
    # Withheld sibling must neither dilute toward 0 nor inflate toward 1.
    rolled = aggregate(parent, {"a": _scored("a", 1.0, 1.0), "b": _scored("b", 3.0, None)})
    assert rolled.score == 1.0
    assert rolled.withheld_weight == pytest.approx(0.75)


def test_all_children_withheld_yields_a_withheld_parent_not_a_zero():
    parent = RubricNode(
        id="p", requirement="r", weight=1.0,
        children=(RubricNode("a", "r", 1.0, leaf_type="execution"),),
    )
    rolled = aggregate(parent, {"a": _scored("a", 1.0, None)})
    assert rolled.score is None


def test_weighted_mean_respects_sibling_weights():
    parent = RubricNode(
        id="p", requirement="r", weight=1.0,
        children=(
            RubricNode("a", "r", 3.0, leaf_type="execution"),
            RubricNode("b", "r", 1.0, leaf_type="execution"),
        ),
    )
    rolled = aggregate(parent, {"a": _scored("a", 3.0, 1.0), "b": _scored("b", 1.0, 0.0)})
    assert rolled.score == pytest.approx(0.75)


# ------------------------------------------------------------ result_match


def test_result_match_passes_within_rubric_tolerance():
    node = _leaf_node(
        "result_match",
        report_locator=["coefficient of y"],
        paper_value=10.0,
        tolerance={"type": "relative", "value": 3e-4},
    )
    view = _view("# R\n\n## t\nthe coefficient of y ...\n\nCandidate result: 9.9999 (disc)\n")
    assert grade.grade_result_match(node, view).score == 1.0


def test_result_match_fails_outside_rubric_tolerance():
    node = _leaf_node(
        "result_match",
        report_locator=["coefficient of y"],
        paper_value=10.0,
        tolerance={"type": "relative", "value": 3e-4},
    )
    view = _view("## t\nthe coefficient of y ...\n\nCandidate result: 9.5\n")
    g = grade.grade_result_match(node, view)
    assert g.score == 0.0 and "outside tolerance" in g.reason


def test_result_match_scores_zero_when_the_report_is_silent():
    node = _leaf_node(
        "result_match",
        report_locator=["coefficient of xy"],
        paper_value=1.0,
        tolerance={"type": "relative", "value": 3e-4},
    )
    g = grade.grade_result_match(node, _view("## t\nsomething else entirely\n"))
    assert g.score == 0.0 and "no section" in g.reason


def test_result_match_scores_zero_when_the_section_states_no_number():
    node = _leaf_node(
        "result_match",
        report_locator=["coefficient of y"],
        paper_value=10.0,
        tolerance={"type": "absolute", "value": 0.1},
    )
    g = grade.grade_result_match(node, _view("## t\nthe coefficient of y was reproduced.\n"))
    assert g.score == 0.0 and "no numeric result" in g.reason


def test_result_match_accepts_the_same_number_in_another_unit():
    node = _leaf_node(
        "result_match",
        report_locator=["energy"],
        paper_value=0.38,
        also_accept=[0.00038],
        tolerance={"type": "relative", "value": 0.3},
    )
    for stated, score in (("0.41", 1.0), ("0.00041", 1.0), ("0.041", 0.0)):
        view = _view(f"## t\nenergy error\n\nCandidate result: {stated}\n")
        assert grade.grade_result_match(node, view).score == score


# --------------------------------------------------------------- execution


def test_execution_reruns_the_code_and_passes_on_a_finite_result():
    node = _leaf_node(
        "execution",
        code_locator=["marker"],
        timeout_seconds=60,
    )
    src = 'import json  # marker\njson.dump({"candidate_result": 1.5}, open("candidate.json","w"))\n'
    g = grade.grade_execution(node, _view(files={"a/attempt1_run.py": src}), execute=True)
    assert g.score == 1.0
    assert g.detail["reexecuted_value"] == 1.5


def test_execution_fails_when_the_code_raises():
    node = _leaf_node("execution", code_locator=["marker"], timeout_seconds=60)
    g = grade.grade_execution(
        node, _view(files={"a/attempt1_run.py": "raise SystemExit(3)  # marker\n"}), execute=True
    )
    assert g.score == 0.0


def test_execution_fails_on_a_nonfinite_result_even_with_exit_zero():
    node = _leaf_node("execution", code_locator=["marker"], timeout_seconds=60)
    src = 'import json  # marker\njson.dump({"candidate_result": float("nan")}, open("candidate.json","w"))\n'
    g = grade.grade_execution(node, _view(files={"a/attempt1_run.py": src}), execute=True)
    assert g.score == 0.0 and "no finite result" in g.reason


def test_execution_tries_the_next_candidate_after_a_failure():
    node = _leaf_node("execution", code_locator=["marker"], timeout_seconds=60, max_candidates=2)
    good = 'import json  # marker\njson.dump({"candidate_result": 2.0}, open("candidate.json","w"))\n'
    view = _view(files={"a/attempt2_run.py": "raise SystemExit(1)  # marker\n",
                        "a/attempt1_run.py": good})
    g = grade.grade_execution(node, view, execute=True)
    assert g.score == 1.0 and g.detail["file"] == "a/attempt1_run.py"


def test_execution_is_withheld_not_zeroed_when_reexecution_is_disabled():
    node = _leaf_node("execution", code_locator=["marker"])
    g = grade.grade_execution(node, _view(files={"a.py": "# marker"}), execute=False)
    assert g.score is None


def test_execution_scores_zero_when_no_code_addresses_the_claim():
    node = _leaf_node("execution", code_locator=["nothing-matches-this"])
    g = grade.grade_execution(node, _view(files={"a.py": "# marker"}), execute=True)
    assert g.score == 0.0 and "no generated code file" in g.reason


# -------------------------------------------------------- code_development


def test_code_development_uses_the_judges_verdict():
    node = _leaf_node("code_development", code_locator=["marker"])
    judge = _FakeJudge(['{"satisfied": true, "justification": "implements the method"}'])
    g = grade.grade_code_development(node, _view(files={"a.py": "# marker"}), judge)
    assert g.score == 1.0 and "implements the method" in g.reason


def test_code_development_stops_at_the_first_accepted_candidate():
    node = _leaf_node("code_development", code_locator=["marker"], max_candidates=3)
    judge = _FakeJudge(
        ['{"satisfied": false, "justification": "no"}', '{"satisfied": true, "justification": "yes"}']
    )
    view = _view(files={"a/attempt2_run.py": "# marker", "a/attempt1_run.py": "# marker"})
    g = grade.grade_code_development(node, view, judge)
    assert g.score == 1.0 and len(judge.prompts) == 2


def test_code_development_is_withheld_on_an_unparseable_verdict():
    node = _leaf_node("code_development", code_locator=["marker"])
    g = grade.grade_code_development(node, _view(files={"a.py": "# marker"}), _FakeJudge(["not json"]))
    assert g.score is None


def test_code_development_is_withheld_when_no_judge_is_configured():
    node = _leaf_node("code_development", code_locator=["marker"])
    assert grade.grade_code_development(node, _view(files={"a.py": "# marker"}), None).score is None


def test_judge_prompt_never_carries_the_papers_expected_value():
    """§3.6's acceptance-rule blindness, applied to grading: a judge told the
    target number starts grading the number instead of the implementation."""
    rubric = Rubric(
        paper_id="t",
        authored_from="",
        scope_notes="",
        root=_parse_node(
            {
                "id": "root", "requirement": "r", "weight": 1,
                "children": [
                    {"id": "rm", "requirement": "r", "weight": 1, "leaf_type": "result_match",
                     "report_locator": ["nothing"], "paper_value": 0.00067,
                     "tolerance": {"type": "relative", "value": 0.5}},
                    {"id": "cd", "requirement": "implement the PDE residual", "weight": 1,
                     "leaf_type": "code_development", "code_locator": ["marker"]},
                ],
            },
            "test",
        ),
    )
    judge = _FakeJudge(['{"satisfied": true, "justification": "ok"}'])
    grade.grade(rubric, _view(files={"a.py": "# marker"}), judge=judge, execute=False)
    assert judge.prompts
    for prompt in judge.prompts:
        assert "0.00067" not in prompt
        assert "6.7e-04" not in prompt and "6.7e-4" not in prompt


# ------------------------------------------------------------ independence


def _poisoned_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    (ws / "report").mkdir(parents=True)
    (ws / "artifacts" / "generated" / "t1").mkdir(parents=True)
    (ws / "spec").mkdir()
    (ws / "artifacts" / "runs" / "t1").mkdir(parents=True)
    (ws / "artifacts" / "provenance").mkdir()

    (ws / "report" / "main.md").write_text("# Replication Report\n\n## t1\nCandidate result: 1.0\n")
    (ws / "artifacts" / "generated" / "t1" / "attempt1_run.py").write_text("# marker\n")
    (ws / "artifacts" / "generated" / "t1" / "attempt1_candidate.json").write_text(
        '{"candidate_result": 1.0, "POISON": "candidate-json-POISON"}'
    )
    for rel, poison in [
        ("reproduction_matrix.json", "matrix-POISON"),
        ("task_ledger.json", "ledger-POISON"),
        ("manifest.json", "manifest-POISON"),
        ("gap_log.json", "gaplog-POISON"),
        ("spec/t1.md", "spec-POISON"),
        ("artifacts/runs/t1/run1.json", "runs-POISON"),
        ("artifacts/provenance/t1.json", "provenance-POISON"),
    ]:
        (ws / rel).write_text(json.dumps({"status": "matched", "poison": poison}))
    return ws


def test_grader_never_reads_workspace_status_claims(tmp_path):
    """Every file the grader is forbidden to open is stuffed with a unique
    poison string; none of them may appear anywhere in what the grader sees
    or in what it produces."""
    ws = _poisoned_workspace(tmp_path)
    view = load_submission(ws, "t")

    blob = view.report_text + "".join(f.path + f.source for f in view.code_files)
    assert "POISON" not in blob
    # candidate.json is a recorded result, not code — excluded on purpose.
    assert all(not f.path.endswith(".json") for f in view.code_files)


def test_internal_target_ids_do_not_affect_grading(tmp_path):
    """internal_target_ids exists only so disagreement.py can line claims up
    against workspace rows. If grading ever starts reading it, the external
    grade stops being independent of the internal decomposition."""
    rubric_dir = tmp_path / "rubrics"
    rubric_dir.mkdir()
    raw = json.loads((Path("eval/external_grader/rubrics/sindy.json")).read_text())
    (rubric_dir / "sindy.json").write_text(json.dumps(raw))

    def _corrupt(node):
        if "internal_target_ids" in node:
            node["internal_target_ids"] = ["totally-made-up-target-id"]
        for child in node.get("children", []):
            _corrupt(child)

    corrupted = json.loads(json.dumps(raw))
    _corrupt(corrupted["root"])
    (rubric_dir / "sindy-corrupt.json").write_text(json.dumps({**corrupted, "paper_id": "sindy-corrupt"}))

    view = load_submission(Path("papers/sindy/workspace"), "sindy")
    a = grade.grade(load_rubric("sindy", rubric_dir), view, judge=None, execute=False)
    b = grade.grade(load_rubric("sindy-corrupt", rubric_dir), view, judge=None, execute=False)
    assert a.score == b.score
    assert [n.score for n in _flat(a)] == [n.score for n in _flat(b)]


def _flat(node):
    yield node
    for child in node.children:
        yield from _flat(child)


# ------------------------------------------------------------ disagreement


class _FakeWorkspace:
    def __init__(self, statuses: dict[str, str]):
        self._statuses = statuses

    def read_matrix(self):
        return {"targets": [{"id": k, "status": v} for k, v in self._statuses.items()]}


class _FakeOrchestrator:
    def __init__(self, passed: bool, reason: str):
        self._result = type("R", (), {"__bool__": lambda s: passed, "reason": reason})()

    def is_complete(self):
        return self._result


def _one_claim_rubric(target_ids: list[str]) -> Rubric:
    return Rubric(
        paper_id="t",
        authored_from="",
        scope_notes="",
        root=_parse_node(
            {
                "id": "root", "requirement": "r", "weight": 1,
                "children": [
                    {"id": "claim", "requirement": "r", "weight": 1, "leaf_type": "result_match",
                     "report_locator": ["marker"], "paper_value": 1.0,
                     "tolerance": {"type": "absolute", "value": 0.1},
                     "internal_target_ids": target_ids},
                ],
            },
            "test",
        ),
    )


def _compare(target_ids, statuses, report_text):
    rubric = _one_claim_rubric(target_ids)
    scored = grade.grade(rubric, _view(report_text), judge=None, execute=False)
    return disagreement.compare(
        rubric, scored, _FakeWorkspace(statuses), _FakeOrchestrator(False, "n/a")
    ), scored


def test_disagreement_reports_agreement_when_both_pass():
    rep, _ = _compare(["t1"], {"t1": "matched"}, "## s\nmarker\nCandidate result: 1.0\n")
    assert rep.claims[0].verdict is disagreement.Verdict.AGREE_PASS
    assert rep.disagreements == []


def test_disagreement_flags_an_untargeted_paper_claim_as_a_coverage_gap():
    rep, _ = _compare([], {"t1": "matched"}, "## s\nnothing here\n")
    assert rep.claims[0].verdict is disagreement.Verdict.COVERAGE_GAP
    assert rep.claims[0].internal_passed is None
    assert len(rep.disagreements) == 1


def test_disagreement_flags_external_more_generous_than_a_failed_target():
    rep, _ = _compare(["t1"], {"t1": "failed"}, "## s\nmarker\nCandidate result: 1.05\n")
    assert rep.claims[0].verdict is disagreement.Verdict.EXTERNAL_MORE_GENEROUS


def test_disagreement_flags_external_stricter_than_a_matched_target():
    rep, _ = _compare(["t1"], {"t1": "matched"}, "## s\nmarker\nCandidate result: 9.9\n")
    assert rep.claims[0].verdict is disagreement.Verdict.EXTERNAL_STRICTER


def test_render_includes_every_claim_and_the_full_tree():
    rep, scored = _compare(["t1"], {"t1": "matched"}, "## s\nmarker\nCandidate result: 1.0\n")
    text = disagreement.render(rep, scored)
    assert "| claim |" in text and "root" in text


# ------------------------------------------------- the two shipped rubrics


@pytest.mark.parametrize("paper_id", ["sindy", "pinn-1"])
def test_shipped_rubrics_load_and_are_well_formed(paper_id):
    rubric = load_rubric(paper_id)
    assert rubric.leaves()
    assert rubric.claim_nodes()
    assert rubric.authored_from and rubric.scope_notes


def test_sindy_report_locators_each_identify_at_most_one_section():
    """A locator that matches two sections would silently grade one claim
    against another claim's number."""
    rubric = load_rubric("sindy")
    view = load_submission(Path("papers/sindy/workspace"), "sindy")
    for leaf in rubric.leaves():
        if leaf.leaf_type != "result_match":
            continue
        compiled = [re.compile(p, re.IGNORECASE) for p in leaf.config["report_locator"]]
        hits = [h for h, b in view.report_sections() if all(c.search(f"{h}\n{b}") for c in compiled)]
        assert len(hits) <= 1, f"{leaf.id} matched {hits}"


def test_pinn_code_locators_each_identify_exactly_one_implementation():
    """Several attempts of the same implementation matching is fine and
    expected (the harness keeps every attempt, and max_candidates picks the
    newest). Matching *two different implementations* is not — that means a
    locator is grading one PDE example against another's code."""
    rubric = load_rubric("pinn-1")
    view = load_submission(Path("papers/pinn-1/workspace"), "pinn-1")
    for leaf in rubric.leaves():
        if leaf.leaf_type == "result_match":
            continue
        hits = view.matching_code(
            leaf.config["code_locator"], leaf.config.get("code_locator_exclude")
        )
        implementations = {Path(h.path).parent for h in hits}
        assert len(implementations) == 1, f"{leaf.id} matched {sorted(map(str, implementations))}"

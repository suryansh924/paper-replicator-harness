"""Run the Phase 4 external grader against a paper's workspace.

Usage: python3 scripts/run_external_grader.py <paper_id> [options]

With --papers-root, grades the workspace under that directory and writes the
report there, leaving docs/ as it is.

Grades report/main.md + artifacts/generated/ against the hand-authored
rubric in eval/external_grader/rubrics/<paper_id>.json, then compares the
result against the internal gate's verdict and writes a markdown report to
docs/external_grade_<paper_id>.md.

The grader re-executes the submission's own code (that is what an execution
leaf means — see eval/external_grader/grade.py), so this is not fast:
--no-execute withholds those leaves instead of scoring them, for a quick
pass over the report and the LLM-judged implementation leaves.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.external_grader import disagreement, grade
from eval.external_grader.rubric import load_rubric
from eval.external_grader.submission import load_submission
from harness.orchestrator import Orchestrator
from harness.workspace import Workspace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_pdf_client import make_client

ROOT = Path(__file__).resolve().parent.parent
PAPERS_ROOT = ROOT / "papers"


def main(paper_id: str, execute: bool, judge_enabled: bool, provider: str, model: str | None,
         papers_root: Path = PAPERS_ROOT) -> None:
    ws_dir = papers_root / paper_id / "workspace"
    out_dir = ROOT / "docs" if papers_root == PAPERS_ROOT else papers_root
    rubric = load_rubric(paper_id)
    view = load_submission(ws_dir, paper_id)
    print(f"rubric: {len(rubric.leaves())} leaves, {len(rubric.claim_nodes())} claim nodes")
    print(f"submission: {len(view.code_files)} code file(s), {len(view.report_text)} report chars")

    judge = None
    if judge_enabled:
        judge = make_client(provider, model)
        print(f"judge backbone: {judge.provider}/{judge.model}")

    def progress(leaf) -> None:
        score = "withheld" if leaf.score is None else f"{leaf.score:.0f}"
        print(f"  {leaf.id:38s} [{leaf.leaf_type:16s}] {score}  {leaf.reason[:90]}")

    scored = grade.grade(rubric, view, judge=judge, execute=execute, on_leaf=progress)

    ws = Workspace(ws_dir)
    report = disagreement.compare(rubric, scored, ws, Orchestrator(ws))
    markdown = disagreement.render(report, scored)

    out = out_dir / f"external_grade_{paper_id}.md"
    out.write_text(markdown)
    raw = out_dir / f"external_grade_{paper_id}.json"
    raw.write_text(json.dumps(_serialize(scored), indent=2) + "\n")

    print()
    print(markdown)
    print(f"[written] {out}")
    print(f"[written] {raw}")


def _serialize(node) -> dict:
    return {
        "id": node.id,
        "leaf_type": node.leaf_type,
        "weight": node.weight,
        "score": node.score,
        "reason": node.reason,
        "detail": node.detail,
        "children": [_serialize(c) for c in node.children],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paper_id")
    parser.add_argument(
        "--no-execute",
        action="store_true",
        help="withhold execution leaves instead of re-running the submission's code",
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="withhold code_development leaves instead of calling an LLM judge",
    )
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", default=None)
    parser.add_argument("--papers-root", type=Path, default=PAPERS_ROOT)
    args = parser.parse_args()
    main(args.paper_id, not args.no_execute, not args.no_judge, args.provider, args.model,
         args.papers_root)

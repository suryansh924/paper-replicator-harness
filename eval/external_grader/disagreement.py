"""Internal gate vs. external grade — docs/ARCHITECTURE.md §2.5, §3.7.

This module is the point of Phase 4. The internal gate answers "did the
workspace reach a valid completed state"; the external grader answers "how
much of this paper did the submission actually reproduce, judged from the
report and the code alone." §2.5 calls running both and comparing them this
project's clearest original contribution relative to 2607.02134 and
AiScientist, neither of which has an external grader alongside its internal
one — so the interesting output here is not the score, it's every row where
the two verdicts differ and the stated reason why.

Read the direction of a disagreement carefully before drawing a conclusion
from it. The two axes are not measuring the same thing:

- COVERAGE_GAP is a statement about *target extraction*, not about code. The
  internal gate can only be as complete as the target tree it was given; a
  paper claim that was never extracted is invisible to it by construction,
  and shows up as a silent zero rather than a failure. This is the failure
  mode an internal-only evaluation cannot see at all.
- EXTERNAL_MORE_GENEROUS usually means partial credit for work the binary
  gate throws away — a correct implementation whose number missed tolerance.
  It is not evidence the internal gate is wrong; the gate is doing its job.
- EXTERNAL_STRICTER means a target the gate accepted did not survive an
  independent reading of the report and code.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from eval.external_grader.rubric import Rubric, ScoredNode
from harness.orchestrator import Orchestrator
from harness.workspace import TargetStatus, Workspace


class Verdict(str, Enum):
    AGREE_PASS = "agree_pass"
    AGREE_FAIL = "agree_fail"
    EXTERNAL_STRICTER = "external_stricter"
    EXTERNAL_MORE_GENEROUS = "external_more_generous"
    COVERAGE_GAP = "coverage_gap"
    UNGRADED = "ungraded"


@dataclass
class ClaimComparison:
    claim_id: str
    requirement: str
    internal_target_ids: tuple[str, ...]
    internal_statuses: tuple[str, ...]
    internal_passed: bool | None  # None == the workspace never targeted this claim
    external_score: float | None
    verdict: Verdict
    why: str


@dataclass
class DisagreementReport:
    paper_id: str
    internal_complete: bool
    internal_complete_reason: str
    internal_matched: int
    internal_total: int
    external_score: float | None
    external_withheld_weight: float
    claims: list[ClaimComparison]

    @property
    def disagreements(self) -> list[ClaimComparison]:
        return [
            c
            for c in self.claims
            if c.verdict
            in (Verdict.EXTERNAL_STRICTER, Verdict.EXTERNAL_MORE_GENEROUS, Verdict.COVERAGE_GAP)
        ]


def _find(scored: ScoredNode, node_id: str) -> ScoredNode | None:
    if scored.id == node_id:
        return scored
    for child in scored.children:
        hit = _find(child, node_id)
        if hit is not None:
            return hit
    return None


def compare(
    rubric: Rubric, scored_root: ScoredNode, ws: Workspace, orchestrator: Orchestrator
) -> DisagreementReport:
    matrix = ws.read_matrix()
    status_by_id = {row["id"]: row["status"] for row in matrix["targets"]}
    matched = sum(1 for s in status_by_id.values() if s == TargetStatus.MATCHED.value)
    # Denominator matches gate 5's conjunction (§3.18): a superseded row is
    # not something the internal gate can ever pass, so counting it would
    # understate internal coverage — SINDy's headline "5/7" was really 5/6
    # live targets plus one row replaced by the §3.13 split. status_by_id
    # deliberately still holds every row, so a rubric claim that points at a
    # superseded target id still shows that status verbatim.
    live_total = sum(
        1 for s in status_by_id.values() if s != TargetStatus.SUPERSEDED.value
    )

    claims: list[ClaimComparison] = []
    for node in rubric.claim_nodes():
        scored = _find(scored_root, node.id)
        external = scored.score if scored is not None else None
        statuses = tuple(status_by_id.get(t, "absent") for t in node.internal_target_ids)

        if not node.internal_target_ids:
            internal_passed = None
            verdict = Verdict.COVERAGE_GAP
            why = (
                "the workspace never extracted a target for this paper claim, so the "
                "internal gate has nothing to pass or fail on it; the external grader "
                f"scores it {_fmt(external)} on the report and code alone"
            )
        else:
            internal_passed = any(s == TargetStatus.MATCHED.value for s in statuses)
            if external is None:
                verdict = Verdict.UNGRADED
                why = "every external leaf for this claim was withheld; no comparison possible"
            elif internal_passed and external >= 1.0:
                verdict = Verdict.AGREE_PASS
                why = "internal gate matched and the external rubric gives full credit"
            elif not internal_passed and external <= 0.0:
                verdict = Verdict.AGREE_FAIL
                why = "internal gate failed and the external rubric gives no credit"
            elif internal_passed:
                verdict = Verdict.EXTERNAL_STRICTER
                why = (
                    f"internal gate recorded MATCHED, but the external rubric scores this "
                    f"{_fmt(external)} — the match did not fully survive an independent "
                    "reading of the report and the code"
                )
            else:
                verdict = Verdict.EXTERNAL_MORE_GENEROUS
                why = (
                    f"internal gate recorded {'/'.join(statuses)}, but the external rubric "
                    f"scores this {_fmt(external)} — partial credit the binary gate discards"
                )

        claims.append(
            ClaimComparison(
                claim_id=node.id,
                requirement=node.requirement,
                internal_target_ids=node.internal_target_ids,
                internal_statuses=statuses,
                internal_passed=internal_passed,
                external_score=external,
                verdict=verdict,
                why=why,
            )
        )

    complete = orchestrator.is_complete()
    return DisagreementReport(
        paper_id=rubric.paper_id,
        internal_complete=bool(complete),
        internal_complete_reason=complete.reason,
        internal_matched=matched,
        internal_total=live_total,
        external_score=scored_root.score,
        external_withheld_weight=scored_root.withheld_weight,
        claims=claims,
    )


def _fmt(score: float | None) -> str:
    return "withheld" if score is None else f"{score:.2f}"


def render(report: DisagreementReport, scored_root: ScoredNode) -> str:
    lines = [
        f"# External grade vs. internal gate — {report.paper_id}\n",
        "## Headline\n",
        f"- Internal gate: {'COMPLETE' if report.internal_complete else 'NOT COMPLETE'} "
        f"({report.internal_matched}/{report.internal_total} targets matched)",
        f"  - reason: {report.internal_complete_reason}",
        f"- External rubric score: {_fmt(report.external_score)}"
        + (
            f" (with {report.external_withheld_weight:.0%} of rubric weight withheld)"
            if report.external_withheld_weight
            else ""
        ),
        "",
        "## Per-claim comparison\n",
        "| rubric claim | internal | external | verdict |",
        "| --- | --- | --- | --- |",
    ]
    for c in report.claims:
        internal = (
            "not targeted"
            if c.internal_passed is None
            else ("MATCHED" if c.internal_passed else "/".join(c.internal_statuses))
        )
        lines.append(f"| {c.claim_id} | {internal} | {_fmt(c.external_score)} | {c.verdict.value} |")

    lines += ["", "## Disagreements, with reasons\n"]
    if not report.disagreements:
        lines.append("None — every rubric claim agreed with the internal gate.\n")
    for c in report.disagreements:
        lines.append(f"### {c.claim_id} — {c.verdict.value}")
        lines.append(f"- claim: {c.requirement}")
        lines.append(f"- internal targets: {list(c.internal_target_ids) or 'none'}")
        lines.append(f"- why: {c.why}")
        lines.append("")

    lines += ["## Full rubric tree\n", "```"]
    lines += _render_tree(scored_root, 0)
    lines += ["```", ""]
    return "\n".join(lines)


def _render_tree(node: ScoredNode, depth: int) -> list[str]:
    score = "withheld" if node.score is None else f"{node.score:.2f}"
    kind = f" [{node.leaf_type}]" if node.leaf_type else ""
    out = [f"{'  ' * depth}{node.id}{kind}: {score} (w={node.weight:g}) — {node.reason}"]
    for child in node.children:
        out += _render_tree(child, depth + 1)
    return out

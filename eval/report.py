"""Failure-mode taxonomy — docs/ARCHITECTURE.md §6 Phase 3, item 3.

Derives a taxonomy classification for every non-matched target from
already-recorded workspace state (failure_reason, run records) plus this
project's own documented findings (docs/ARCHITECTURE.md §3.8-§3.14) about
*why* specific targets failed — not from new experiments. Where a target's
true cause was established by directly inspecting its run trace or
generated source (the PINN-I compute-ceiling findings, confirmed by reading
actual stdout/loss trajectories), that classification is looked up here by
target_id rather than re-derived by pattern-matching failure_reason text —
the same way a human analyst would cite a finding rather than re-run the
analysis. A target with no recorded finding falls back to a mechanical
keyword classifier over failure_reason, so this module still produces a
best-effort category for any future target it hasn't seen before.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from harness.workspace import TargetStatus, Workspace


class FailureCategory(str, Enum):
    COMPUTE_CEILING = "compute_ceiling"
    REGRESSION_CONDITIONING = "regression_conditioning"
    NUMERICAL_INSTABILITY = "numerical_instability"
    WRONG_INTERPRETATION = "wrong_interpretation"
    HARDCODING_CAUGHT = "hardcoding_caught"
    INFRA_CONFIG_BUG = "infra_config_bug"
    UNCLASSIFIED = "unclassified"


# Established findings, keyed by target_id — recorded once, from direct
# trace/source inspection documented in docs/ARCHITECTURE.md, not re-derived
# from failure_reason text (a regex over "exhausted N attempts; last
# discrepancy=X" cannot distinguish "undertrained" from "compute ceiling"
# from "wrong interpretation" — that distinction came from reading actual
# stdout and generated code, once, and is recorded as a fact about the
# target here rather than repeatedly re-inferred).
_KNOWN_FINDINGS: dict[str, dict] = {
    "the-relative-l2-norm-prediction-error-fo": {  # continuous Burgers, PINN-I
        "category": FailureCategory.COMPUTE_CEILING,
        "evidence": (
            "§3.9/§3.11: Adam-warm-start spec fix narrowed discrepancy from 0.999 to "
            "0.0028 (tolerance 5e-5) — real, measured improvement in the right "
            "direction, insufficient to clear an unusually tight tolerance; training-"
            "quality limited, not a reconstruction error."
        ),
        "caveat": (
            "Phase 4's external grader (§3.18) re-executed this target's *final* submitted "
            "attempt independently, and it does not run at all: attempt5 dies in its own "
            "reference-solution generator with scipy's 'Required step size is less than "
            "spacing between numbers' after ~10s — reproducing exactly what the workspace "
            "itself recorded for that attempt. The 0.0028 figure this classification rests "
            "on came from an earlier attempt, not the submitted one. That does not overturn "
            "the compute-ceiling reading of the target's best result, but it narrows what "
            "the classification covers: the last thing this target actually produced was a "
            "stiff-solver crash while building its reference solution, which is an "
            "implementation failure, not a training-budget one. Left as a caveat rather "
            "than a reclassification, per the standing instruction not to reopen PINN-I "
            "(§3.12)."
        ),
    },
    "the-relative-l2-norm-prediction-error-fo-2": {  # Schrodinger, PINN-I
        "category": FailureCategory.COMPUTE_CEILING,
        "evidence": (
            "§3.11: closed 0/4 alongside the other PINN-I targets after the bounded "
            "two-try process (§3.10). This session's masking eval (eval/mask.py) "
            "confirms the backbone derives the exact correct PDE-residual expression "
            "for this equation from the paper's claim alone (functionally equivalent "
            "to the real repo's net_f_uv, both f_u and f_v) — ruling out a "
            "comprehension/interpretation failure as the cause."
        ),
    },
    "the-relative-l2-norm-final-prediction-er": {  # discrete Burgers q=500, PINN-I
        "category": FailureCategory.COMPUTE_CEILING,
        "evidence": (
            "§3.13: trace-verified directly, not inferred from the final discrepancy — "
            "Adam brings loss 6.06e4 -> 1.3e2, L-BFGS is still descending steadily "
            "(9.68e1 -> 1.62e1) when the script's own internal 170s time budget cuts "
            "training off mid-descent ('Time limit approaching, stopping L-BFGS')."
        ),
    },
    "the-relative-l2-norm-prediction-error-fo-3": {  # Allen-Cahn q=100, PINN-I
        "category": FailureCategory.COMPUTE_CEILING,
        "evidence": (
            "§3.14: trace-verified directly — same interrupted-still-descending "
            "signature as discrete Burgers, capped by a 200-round L-BFGS iteration "
            "limit rather than a wall-clock cutoff (elapsed 87.6s of the 240s sandbox "
            "budget); loss still dropping round-to-round when the loop's own range() "
            "bound is reached."
        ),
    },
    "the-parameters-for-the-logistic-map-dyna": {  # original ambiguous logistic target, superseded
        "category": FailureCategory.WRONG_INTERPRETATION,
        "evidence": (
            "§3.13: candidate_result bound to a derived error-percentage metric "
            "instead of the coefficient the acceptance rule actually expected — a "
            "spec quantity-binding gap, not a science or backbone failure. The "
            "underlying SINDy identification in the same generated code was correct "
            "to ~10 significant figures. Fixed structurally in target_extraction.py/"
            "method_reconstruction.py; this row is kept as-is (acceptance-rule "
            "immutability, §3.1) and superseded by the two split targets below."
        ),
    },
    "logistic-map-mu-x2-coefficient": {
        "category": FailureCategory.REGRESSION_CONDITIONING,
        "evidence": (
            "§3.13: diagnosed as ill-conditioned sparse regression at high-degree mu "
            "powers (mu ranging 3.5-4.0, degree-3 polynomial library)."
        ),
        "caveat": (
            "This session's reference-repo ground-truth check (eval/sindy_ground_truth.py, "
            "run via Octave against dynamicslab/sindy-original-example's own "
            "EX04a_LogisticMap.m) found the real repo's own script recovers this exact "
            "coefficient cleanly: -0.99981 vs the paper's claimed -1.0 (diff 1.9e-4), on "
            "the same underlying regression setup. That casts real doubt on 'inherent "
            "ill-conditioning' as the root cause — the reference implementation doesn't "
            "struggle with it. More likely a bug specific to this LLM-generated attempt's "
            "own implementation (e.g. a pooling-library degree or indexing mismatch), not "
            "a property of the underlying regression problem. Left uninvestigated per "
            "the project's explicit instruction not to chase this bug further — recorded "
            "here as a caveat narrowing confidence in the existing classification, not a "
            "reclassification."
        ),
    },
}


def _fallback_classify(failure_reason: str | None) -> FailureCategory:
    text = (failure_reason or "").lower()
    if "gate 1 rejected" in text:
        return FailureCategory.HARDCODING_CAUGHT
    if "nan" in text or "inf" in text:
        return FailureCategory.NUMERICAL_INSTABILITY
    if "sigxcpu" in text or "timed_out" in text or "timeout" in text:
        return FailureCategory.INFRA_CONFIG_BUG
    return FailureCategory.UNCLASSIFIED


@dataclass
class FailureRecord:
    target_id: str
    category: FailureCategory
    evidence: str
    caveat: str | None
    failure_reason: str | None


def classify_target(row: dict) -> FailureRecord:
    known = _KNOWN_FINDINGS.get(row["id"])
    if known:
        return FailureRecord(
            target_id=row["id"],
            category=known["category"],
            evidence=known["evidence"],
            caveat=known.get("caveat"),
            failure_reason=row.get("failure_reason"),
        )
    category = _fallback_classify(row.get("failure_reason"))
    return FailureRecord(
        target_id=row["id"],
        category=category,
        evidence=f"mechanically classified from failure_reason: {row.get('failure_reason')!r}",
        caveat=None,
        failure_reason=row.get("failure_reason"),
    )


def taxonomy_for_workspace(ws: Workspace) -> list[FailureRecord]:
    """Classifies every non-matched target (failed, or still pending/active
    if the run was interrupted) currently recorded in `ws`. Superseded rows
    (§3.18) are skipped: a row replaced by corrected targets is a
    bookkeeping artifact of the split, not a reproduction failure, and
    counting it would double-count the same claim against its replacements."""
    matrix = ws.read_matrix()
    return [
        classify_target(row)
        for row in matrix["targets"]
        if row["status"]
        not in (TargetStatus.MATCHED.value, TargetStatus.SUPERSEDED.value)
    ]


def taxonomy_across_papers(workspaces: dict[str, Workspace]) -> dict[str, list[FailureRecord]]:
    """`workspaces` maps a paper id (e.g. "sindy", "pinn-1") to its
    Workspace. Returns the same mapping to each paper's taxonomy."""
    return {paper_id: taxonomy_for_workspace(ws) for paper_id, ws in workspaces.items()}


def render_report(workspaces: dict[str, Workspace]) -> str:
    """A short human-readable rollup — counts by category per paper, then
    the full per-target detail. Intended for report/main.md or a Phase 3
    summary doc, not for gates.py (gates never read this module)."""
    lines = ["# Failure-mode taxonomy\n"]
    taxonomies = taxonomy_across_papers(workspaces)
    for paper_id, records in taxonomies.items():
        lines.append(f"## {paper_id}\n")
        if not records:
            lines.append("All targets matched — nothing to classify.\n")
            continue
        counts: dict[FailureCategory, int] = {}
        for r in records:
            counts[r.category] = counts.get(r.category, 0) + 1
        lines.append(
            "Counts: " + ", ".join(f"{cat.value}={n}" for cat, n in counts.items()) + "\n"
        )
        for r in records:
            lines.append(f"### {r.target_id} — {r.category.value}")
            lines.append(f"- failure_reason: {r.failure_reason}")
            lines.append(f"- evidence: {r.evidence}")
            if r.caveat:
                lines.append(f"- caveat: {r.caveat}")
            lines.append("")
    return "\n".join(lines)

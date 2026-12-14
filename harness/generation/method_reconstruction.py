"""Method reconstruction — docs/ARCHITECTURE.md §3.4 step 2.

Per target: restate the relevant equations/algorithm, fix the target's own
build/dependency order (Paper2Code's logic-design step, scoped to one
target — their ablation found *unordered* file/architecture info alone
actively hurts generation, so a plan that only says "build a sparse
regression solver" without saying what it needs built first and why is
worse than no plan), and write a gap_log.json entry for every point where
the paper is silent or ambiguous about how to get this specific target's
number.

A target may not proceed to codegen without a spec file (enforced by
harness/gates.py's specification_check) — this module is what produces
that spec, and is the only place spec/<target_id>.md and per-target
gap_log entries get written for real (non-stub) targets.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from harness import challenge
from harness.generation.review import review_spec
from harness.llm_client import LLMClient
from harness.workspace import Workspace

_RECONSTRUCTION_PROMPT_TEMPLATE = """\
You are writing the implementation spec for ONE specific, already-selected
leaf target extracted from the attached paper. Do not re-decompose the
paper — focus entirely on this one target and what it takes to produce the
number it names.

Target claim: {claim_text}
Source location in the paper: {source_location}
Acceptance rule (fixed, do not change): {acceptance_rule}

The spec you write is handed to a separate code generator that must
compute this target's number itself. Do NOT state the paper's reported
result for this target anywhere in spec_markdown (no "should be about X",
no "the paper reports X", no X as a sanity check). Values the method takes
as INPUTS — simulation parameters, grid sizes, sample counts,
hyperparameters — must still be stated exactly, even if one of them
equals the expected value (e.g. a system simulated with a parameter that
the method then has to recover from data).

Return ONLY a JSON object (no markdown fences, no commentary) with this
exact shape:

{{
  "spec_markdown": "a self-contained markdown spec for this one target",
  "gaps": [
    {{
      "question": "a specific point where the paper is silent or ambiguous
        about how to produce this target's number",
      "assumption_made": "the concrete assumption you are recording to
        resolve it (a value, a method, a default)",
      "how_tested": "how an implementation could check this assumption was
        reasonable (e.g. sensitivity to the choice, a diagnostic plot, a
        comparison to a nearby reported number)",
      "supporting_evidence": "why this assumption is defensible given what
        the paper does say, standard practice in the field, or the
        target's own tolerance"
    }}
  ]
}}

spec_markdown must include, in order:
1. "## Equations / algorithm" — restate, in this target's own notation,
   exactly the equations or algorithm steps needed to produce its number.
   Do not paraphrase away numeric detail (exact library terms, thresholds,
   noise levels, integration scheme) that the paper states.

   If this target requires training a neural network to convergence via a
   full-batch second-order optimizer (e.g. L-BFGS) as its sole optimizer,
   and the paper does not explicitly state an initialization/warm-start
   procedure, this section must mandate a concrete, operational training
   schedule rather than just naming the optimizer: (a) a brief first-order
   warm-start phase (e.g. a few thousand Adam steps at a stated learning
   rate) to move the parameters off the initialization plateau before
   switching optimizers, and (b) the second-order phase actually iterated
   to convergence (a stated large `max_iter`/`max_eval`, tight gradient/
   change tolerances, and — if the loss has not plateaued — repeated
   `.step()` calls rather than a single call). State the concrete numbers
   to use (warm-start step count, learning rate, max_iter). Since the paper
   does not specify this schedule, add a corresponding gap_log entry below
   noting that a warm-start is a standard stabilization for this loss
   landscape (ill-conditioned PDE-residual second derivatives through a
   tanh network) and is not a contradiction of the paper's stated
   optimizer, just an unstated detail of how it was scheduled.
2. "## Build order" — a numbered list of implementation steps in the
   order they must be built, each step naming what it depends on from the
   previous ones. This must be genuinely ordered (step N says what breaks
   if you skip straight to it) — a flat, unordered list of components is
   not acceptable here.

   The FINAL build-order step must state, in plain language, exactly which
   single scalar the implementation is to write out as `candidate_result`
   — named precisely enough that two different engineers reading it would
   compute the identical quantity (e.g. "the coefficient of the mu*x term
   in the recovered Xi vector," not "the identification accuracy" or "the
   error in the recovered parameters"). This named quantity MUST be the
   literal same thing acceptance_rule.expected above is a value of — never
   a derived error metric, a percentage, or a normalized/aggregate score
   computed from it, even if the claim text talks about "accuracy" or
   "error." If acceptance_rule.expected is a coefficient value, the final
   step produces that coefficient, not how close it came to a target. If
   you find acceptance_rule's expected value does not correspond to any
   single quantity you can name this precisely for this target, say so
   explicitly in this step rather than guessing.
3. "## Assumptions" — a bullet per gap_log entry above, so the spec is
   readable on its own without cross-referencing gap_log.json.

Populate "gaps" with a real entry for every place you had to guess to
write the spec (e.g. an unstated noise seed, an unstated regression
threshold, an ambiguous integration time span). If the paper is fully
explicit for this target, return an empty "gaps" list — do not invent
gaps that aren't real.
"""

_HARNESS_DATA_NOTE = """
The code will NOT simulate the data for this target. The harness supplies
data.csv (header t,x,y,z,dx,dy,dz; the derivatives are numerical and noisy),
made with system constants drawn at random for each run and not disclosed.
Write the build order to load data.csv and identify the system from it with the
paper's method. Do not write the paper's constants into the spec as inputs.
"""

_REQUIRED_GAP_FIELDS = {"question", "assumption_made", "how_tested", "supporting_evidence"}


class SpecRejectedError(Exception):
    """No spec passed review. Nothing was written and no attempt was spent."""


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    return match.group(1) if match else text


def _complete_json(llm: LLMClient, pdf_path: Path, prompt: str, tries: int = 3) -> tuple[str, dict]:
    """Ask for JSON; if it doesn't parse, feed the parser's own error back
    and ask again (same structured-feedback idea as the codegen retry loop).
    LaTeX backslashes in prose are the usual culprit. Parse retries are
    spent here, not against any target's attempt budget."""
    ask = prompt
    for i in range(tries):
        raw = llm.complete_with_pdf(Path(pdf_path), ask, max_tokens=8192, json_mode=True)
        try:
            return raw, json.loads(_strip_code_fence(raw), strict=False)
        except json.JSONDecodeError as e:
            if i == tries - 1:
                raise
            ask = (
                prompt
                + f"\n\nYour previous reply was not valid JSON ({e}). Return the same content again as "
                "valid JSON; every backslash inside a string (e.g. LaTeX like \\dot or \\theta) must be "
                "written as a double backslash."
            )
    raise AssertionError("unreachable")


def reconstruct_method(
    pdf_path: Path, target_row: dict, llm: LLMClient | None = None, feedback: str | None = None
) -> dict:
    """Single LLM call scoped to one target row. Returns the parsed
    {"spec_markdown": ..., "gaps": [...]} payload without touching the
    workspace — see write_method."""
    llm = llm or LLMClient()
    prompt = _RECONSTRUCTION_PROMPT_TEMPLATE.format(
        claim_text=target_row["claim_text"],
        source_location=target_row["source_location"],
        # The spec writer needs to know WHICH quantity is graded (it reads the
        # paper, so it can see the reported value anyway), never how tightly,
        # nor anything about how harness data is drawn.
        acceptance_rule=json.dumps(
            {k: v for k, v in target_row["acceptance_rule"].items() if k in ("type", "expected", "criterion")}
        ),
    )
    if challenge.uses_harness_data(target_row["acceptance_rule"]):
        prompt += _HARNESS_DATA_NOTE
    if feedback:
        prompt += (
            "\nA reviewer rejected your previous spec for this target:\n"
            f"{feedback}\nWrite a corrected spec."
        )
    raw, payload = _complete_json(llm, pdf_path, prompt)

    if not payload.get("spec_markdown", "").strip():
        raise ValueError(f"reconstruction returned no spec_markdown: {raw!r}")
    for gap in payload.get("gaps", []):
        missing = _REQUIRED_GAP_FIELDS - gap.keys()
        if missing:
            raise ValueError(f"gap entry missing fields {sorted(missing)}: {gap!r}")
    return payload


def write_method(ws: Workspace, target_id: str, payload: dict) -> None:
    """Writes the spec file and appends every gap to gap_log.json — the
    only writer of spec/<target_id>.md and per-target gap entries for real
    targets, per this module's docstring."""
    ws.write_spec(target_id, payload["spec_markdown"])
    for gap in payload.get("gaps", []):
        ws.append_gap_log_entry(
            target_id=target_id,
            question=gap["question"],
            assumption_made=gap["assumption_made"],
            how_tested=gap["how_tested"],
            supporting_evidence=gap["supporting_evidence"],
        )


def reconstruct_and_write(
    pdf_path: Path, ws: Workspace, target_id: str, llm: LLMClient | None = None, tries: int = 3
) -> dict:
    """Full step-2 pipeline for one target: paper PDF + target row -> spec
    file + gap_log entries. Only a spec that passes review is written; a
    rejection is fed back to the spec writer and recorded in the ledger."""
    matrix = ws.read_matrix()
    row = next((r for r in matrix["targets"] if r["id"] == target_id), None)
    if row is None:
        raise ValueError(f"unknown target: {target_id}")
    llm = llm or LLMClient()
    feedback = None
    for _ in range(tries):
        payload = reconstruct_method(pdf_path, row, llm=llm, feedback=feedback)
        feedback, claim_doubt = review_spec(pdf_path, row, payload["spec_markdown"], llm)
        if claim_doubt:
            ws.record_review_event("claim_flagged", target_id, claim_doubt)
        if feedback is None:
            write_method(ws, target_id, payload)
            return payload
        ws.record_review_event("spec_rejected", target_id, feedback)
    raise SpecRejectedError(f"{target_id}: {feedback}")

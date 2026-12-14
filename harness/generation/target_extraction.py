"""Target extraction — docs/ARCHITECTURE.md §3.4 step 1.

Feeds the paper PDF directly to the LLM (native PDF ingestion, §5) and asks
it to decompose the paper into a target tree: top-level claim -> leaf
targets, mirroring PaperBench's hierarchical rubric so partial progress
stays visible instead of one binary pass/fail. Only leaf targets are
independently gradable, so those are what gets written into
reproduction_matrix.json via harness/workspace.py — never by hand — with
the parent claim folded into the leaf's own claim_text for context.

harness/compare.py currently only implements the "tolerance" (numeric)
acceptance rule, so the prompt below asks the model to prefer a numeric
framing wherever the paper supports one. Non-numeric leaf targets are
still recorded (decomposition should stay faithful to the paper), they are
simply not runnable by the Phase 2 execution loop yet.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from harness.generation.review import review_claims
from harness.llm_client import LLMClient
from harness.workspace import Workspace

_EXTRACTION_PROMPT = """\
You are decomposing a research paper into a hierarchical set of reproducible
claims, in the style of PaperBench's rubric tree.

Read the attached paper. Identify the paper's top-level claims (e.g. "SINDy
correctly recovers the governing equations of the Lorenz system from noisy
data"), then break each one into independently checkable leaf targets — the
smallest unit you could hand to an engineer and have them say pass/fail
against a fixed number or criterion.

Be EXHAUSTIVE: every result the paper states or tabulates that can be checked
is a target. Go through each example system, table, figure caption and
equation of reported results in turn. Where a result is a set of numbers (all
coefficients of an identified model, every row of a table), make one target
per number, including each term of each equation.

Be GROUNDED: every claim must be in the paper. Copy each term, symbol and
number from the place you cite in "source_location"; check the exact variables
in a product or power against the paper's own equation. Never add a term,
value or accuracy figure from background knowledge that the paper does not
state or use.

For EVERY leaf target, prefer a NUMERIC framing when the paper supports one
(a coefficient value, an error metric, a percentage, a count) over a
structural/distributional/visual framing, because numeric targets are the
only kind this harness can currently grade automatically end to end. Only
use a non-numeric kind when the paper genuinely gives no numeric anchor for
that claim.

CRITICAL: "expected" must be a concrete, checkable number for one named
quantity, never a reported error percentage used as if it were the thing
being measured. If the paper states a relative accuracy for a quantity whose
true value the paper defines or uses, set "expected" to that value and
convert the relative accuracy into an absolute "atol" for it.
  BAD:  {"claim_text": "decay rates match within 2%", "acceptance_rule":
        {"type": "tolerance", "expected": 2.0, "atol": 0.5}}
  GOOD: {"claim_text": "the coefficient of u in the recovered du/dt equation
        equals -4 (the true decay rate), within the reported 2% accuracy",
        "acceptance_rule": {"type": "tolerance", "expected": -4.0,
        "atol": 0.08}}
A reader of claim_text alone must be able to name the exact one scalar that
acceptance_rule.expected refers to: which equation, which term. If a sentence
covers several scalars, split it into one target each.

Also give every numeric target "quantities": the list of EVERY scalar its claim
covers, including ones the sentence does not name one by one. "All rate
constants of the fitted model are within 2% of the true values" covers one
quantity per rate constant. Each entry has its own "name" (system, equation and
term, readable on its own), "expected" and "atol". A target about one number
has exactly one entry. A target with several entries is split into one target
per entry after your reply.

Return ONLY a JSON object (no markdown fences, no commentary) with this
exact shape:

{
  "targets": [
    {
      "parent_claim": "the top-level claim this leaf target supports",
      "claim_text": "the specific, self-contained, checkable leaf claim",
      "source_location": "e.g. Section 3.2, Eq. 7, Table 1",
      "kind": "numeric | distributional | structural | visual",
      "quantities": [{"name": "...", "expected": 0.0, "atol": 0.0}],
      "acceptance_rule": {
        "type": "tolerance",
        "expected": 0.0,
        "atol": 0.0
      }
    }
  ]
}

Rules:
- acceptance_rule.type must be "tolerance" (with numeric "expected" and
  "atol" fields) whenever kind is "numeric". For any other kind, still fill
  in acceptance_rule with your best-guess criterion under "type" (one of
  "distributional", "structural", "visual") and a free-text "criterion"
  field — this harness does not execute those yet, it just wants the claim
  on record.
- "expected" and "atol" must be the actual number and a defensible
  tolerance taken from the paper's own reported precision — do not invent
  a tolerance tighter than what the paper itself resolves.
- There is no limit on the number of targets. Skip only claims the paper
  does not state precisely enough to grade.
- claim_text must stand alone — a reader with no other context must be
  able to tell what would count as reproducing it.
"""

_REQUIRED_LEAF_FIELDS = {"claim_text", "source_location", "kind", "acceptance_rule"}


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
        raw = llm.complete_with_pdf(Path(pdf_path), ask, max_tokens=32768, json_mode=True)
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


def split_quantities(targets: list[dict]) -> list[dict]:
    """One target per scalar. A claim listing several numbers would otherwise
    be graded on one of them, and the rest would never be targeted. A target
    listing one quantity, or none, is returned as it was."""
    leaves = []
    for target in targets:
        quantities = target.get("quantities") or []
        if len(quantities) < 2:
            leaves.append(target)
            continue
        for quantity in quantities:
            name, expected, atol = (quantity.get(k) for k in ("name", "expected", "atol"))
            if not name or not all(isinstance(v, (int, float)) for v in (expected, atol)):
                raise ValueError(f"quantity needs a name, expected and atol: {quantity!r}")
            leaves.append({
                **{k: v for k, v in target.items() if k != "quantities"},
                "claim_text": f"{name} equals {expected}",
                "kind": "numeric",
                "acceptance_rule": {"type": "tolerance", "expected": expected, "atol": atol},
            })
    return leaves


def extract_targets(pdf_path: Path, llm: LLMClient | None = None) -> list[dict]:
    """Single LLM call against the paper PDF; returns the parsed leaf
    target list. Does not touch the workspace — see write_targets."""
    llm = llm or LLMClient()
    raw, payload = _complete_json(llm, pdf_path, _EXTRACTION_PROMPT)
    targets = payload.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ValueError(f"extraction returned no usable targets: {raw!r}")
    for t in targets:
        missing = _REQUIRED_LEAF_FIELDS - t.keys()
        if missing:
            raise ValueError(f"extracted target missing fields {sorted(missing)}: {t!r}")
    return split_quantities(targets)


def _slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "target"


def write_targets(ws: Workspace, targets: list[dict]) -> list[dict]:
    """Registers each leaf target via workspace.add_target — the only
    writer of reproduction_matrix.json rows, per the project rule ("Write results
    into reproduction_matrix.json via workspace.py, not by hand")."""
    existing_ids = {row["id"] for row in ws.read_matrix()["targets"]}
    written = []
    for raw in targets:
        claim_text = raw["claim_text"]
        if raw.get("parent_claim"):
            claim_text = f"{claim_text} (supports: {raw['parent_claim']})"

        base_id = _slugify(raw["claim_text"])
        target_id, suffix = base_id, 1
        while target_id in existing_ids:
            suffix += 1
            target_id = f"{base_id}-{suffix}"
        existing_ids.add(target_id)

        row = ws.add_target(
            target_id=target_id,
            claim_text=claim_text,
            source_location=raw["source_location"],
            kind=raw["kind"],
            acceptance_rule=raw["acceptance_rule"],
        )
        written.append(row)
    return written


def extract_and_register(
    pdf_path: Path, ws: Workspace, llm: LLMClient | None = None
) -> list[dict]:
    """Full step-1 pipeline: paper PDF -> target tree -> flat leaf rows in
    reproduction_matrix.json. Every claim is registered; ones the reviewer
    doubts are flagged in the ledger for a human to check."""
    llm = llm or LLMClient()
    targets = extract_targets(pdf_path, llm=llm)
    doubted = review_claims(pdf_path, targets, llm)
    rows = write_targets(ws, targets)
    for target, reason in doubted:
        row = next(r for t, r in zip(targets, rows) if t is target)
        ws.record_review_event("claim_flagged", row["id"], reason)
    return rows

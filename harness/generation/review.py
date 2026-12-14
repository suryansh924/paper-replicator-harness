"""Pre-execution review: is each claim really in the paper, and does each
spec compute the quantity its claim names?

This is an LLM check, so it is not a gate and cannot make anything pass.
Doubts about a claim only FLAG it for a human: the claim is still registered
and run, because the reviewer has rejected correct claims (§3.26). A spec
that computes the wrong quantity is blocked and rewritten. `matched` is
still decided entirely by harness/gates.py.

A reply that does not give an explicit verdict is an error, never a pass.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from harness import challenge
from harness.llm_client import LLMClient

_CLAIMS_PROMPT = """\
You are reviewing claims that were extracted from the attached paper, before
they are frozen as reproduction targets. Assume any of them may be wrong.

For each claim, find the cited place in the paper and compare term by term:
the equation, the variables in each term (e.g. which two variables are
multiplied), the sign, the number and the stated accuracy. A claim has a
problem if any of these is not what the paper states or uses, or if it does
not name one single scalar.

Claims:
{claims}

Work in this order. First, in "equations", transcribe from the paper every
equation or table that the claims refer to, writing each product out variable
by variable. Then judge each claim against your transcription: in
"paper_term", write the paper's own term that the claim refers to, copied from
that equation, or "none" if that equation has no such term.

Return ONLY JSON, keys in this order:
{{"equations": ["..."], "verdicts": [{{"index": 0, "paper_term": "...", "supported": true, "problem": ""}}]}}
with one entry per claim. "supported" is false only if something in the claim
contradicts or is absent from the paper; then "problem" says in one sentence
what the paper actually says.
"""

_SPEC_PROMPT = """\
You are reviewing an implementation spec, written for one claim from the
attached paper, before any code is generated from it. Assume it may be wrong.

Claim: {claim_text}
Source location: {source_location}

Spec:
{spec_markdown}

Check two things separately.
1. claim_problem: is every term, variable, sign and number in the claim what
   the paper states or uses at that place?
2. spec_problem: write down for yourself the exact scalar the claim names
   (which equation, which term). Then read the spec's final build-order step
   and write down the scalar it tells the code to report. They must be the
   same equation and the same term; a label such as a parameter name does not
   make two different terms equal. Also check the spec's equations against
   the paper's. Do not object to omitted detail or to stated assumptions.

Return ONLY JSON:
{{"claim_ok": true, "claim_problem": "", "spec_ok": true, "spec_problem": ""}}
Set a flag to false only for a real mismatch, and then explain it in one or
two sentences in the matching field.
"""


_HARNESS_DATA_NOTE = """
The code is handed data.csv (t,x,y,z,dx,dy,dz) by the harness, made with
undisclosed constants. A spec that loads this file instead of simulating the
paper's system, and does not use the paper's constants, is correct on that
point.
"""


def _ask(llm: LLMClient, pdf_path: Path, prompt: str, max_tokens: int, valid, tries: int = 3) -> dict:
    """Retries a reply that is not JSON or lacks an explicit verdict, then
    raises: no verdict is never a pass."""
    for _ in range(tries):
        raw = llm.complete_with_pdf(Path(pdf_path), prompt, max_tokens=max_tokens, json_mode=True)
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
        try:
            reply = json.loads(text, strict=False)
        except json.JSONDecodeError:
            continue
        if isinstance(reply, dict) and valid(reply):
            return reply
    raise ValueError(f"review gave no usable verdict after {tries} tries: {raw!r}")


def review_claims(
    pdf_path: Path, targets: list[dict], llm: LLMClient
) -> list[tuple[dict, str]]:
    """Returns [(doubted target, reason)]. Drops nothing."""
    listing = "\n".join(
        f"[{i}] ({t['source_location']}) {t['claim_text']}" for i, t in enumerate(targets)
    )

    def valid(reply):
        verdicts = {v.get("index"): v.get("supported") for v in reply.get("verdicts", [])}
        return all(isinstance(verdicts.get(i), bool) for i in range(len(targets)))

    reply = _ask(llm, pdf_path, _CLAIMS_PROMPT.format(claims=listing), 16384, valid)
    verdicts = {v["index"]: v for v in reply["verdicts"]}
    return [
        (t, verdicts[i].get("problem", ""))
        for i, t in enumerate(targets)
        if not verdicts[i]["supported"]
    ]


def review_spec(
    pdf_path: Path, target_row: dict, spec_markdown: str, llm: LLMClient
) -> tuple[Optional[str], Optional[str]]:
    """Returns (why the spec is blocked or None, doubt about the claim or
    None). Only the first stops anything."""
    prompt = _SPEC_PROMPT.format(
        claim_text=target_row["claim_text"],
        source_location=target_row["source_location"],
        spec_markdown=spec_markdown,
    )
    if challenge.uses_harness_data(target_row.get("acceptance_rule", {})):
        prompt += _HARNESS_DATA_NOTE
    reply = _ask(
        llm,
        pdf_path,
        prompt,
        4096,
        lambda r: isinstance(r.get("claim_ok"), bool) and isinstance(r.get("spec_ok"), bool),
    )
    spec_problem, claim_doubt = (
        None if reply[f"{part}_ok"] else reply.get(f"{part}_problem") or "no reason given"
        for part in ("spec", "claim")
    )
    return spec_problem, claim_doubt

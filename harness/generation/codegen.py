"""Codegen — docs/ARCHITECTURE.md §3.4/§3.5, Paper2Code-style generation
scoped to one target at a time.

Exposes `make_generator`, a factory returning a plain GeneratorFn — the
callable type harness/orchestrator.py already drives:
    (target_row, attempt, last_run_record_or_None) -> python source
The orchestrator's retry loop is untouched; this module only supplies what
runs inside it, per its own docstring ("Phase 2 swaps in
harness/generation/codegen.py without touching this file").

Generation is scoped to exactly one target's spec (written by
method_reconstruction.py) — never the whole paper — respecting that
target's own build order. On retry, the previous attempt's code and
captured stderr/stdout are fed back into the prompt (Aider-style
structured feedback: show the model what it wrote and exactly how it
failed, not a generic "try again").
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from harness import challenge
from harness.llm_client import LLMClient
from harness.workspace import Workspace

_CODEGEN_PROMPT_TEMPLATE = """\
Write a single, self-contained Python script that reproduces one specific
numeric target from a paper, following the spec below exactly — including
its build order and stated assumptions.

## Target
Claim: {claim_text}
You are computing a single number ({acceptance_kind} comparison). You are
not told the paper's reported value (shown as [withheld] if the claim
states it) or the tolerance it will be checked against — compute it
purely from your own implementation of the method described below.

## Spec (how to compute it — restated equations, build order, assumptions)
The Claim above defines WHICH quantity to report. If the spec names a
different term, equation or quantity than the Claim does, follow the Claim.
{spec_markdown}
{data_section}
## Requirements
- The script must be fully self-contained and runnable as `python3 run.py`
  with no arguments, no network access, and no reads of any file outside
  its own working directory.
- You may use numpy, scipy, and torch (already installed, CPU-only — do
  not request CUDA/GPU). Do not use any other third-party package.
- Follow the spec's build order exactly: implement each numbered step,
  in order, using the previous steps' outputs — do not skip steps or
  shortcut the computation.
- Compute the single number named by the target claim above (a
  {acceptance_kind}-comparison quantity).
- At the very end, write EXACTLY this to disk and nothing else:
      import json
      json.dump({{"candidate_result": <the number you computed>}}, open("candidate.json", "w"))
  candidate_result must be a plain Python float (or int), not a numpy
  scalar type, not a string.
- You do not know the paper's reported value or tolerance, so there is
  nothing to hardcode, clip toward, or fall back to even if you wanted
  to — compute candidate_result purely from your own simulation/regression
  and report exactly what it produces, even if that looks wrong. Do not
  invent a plausible-looking number, clip an unstable result into a
  "reasonable" range, or substitute a fallback value when the computation
  is unstable, non-finite, or fails — let it be non-finite (or raise)
  rather than papering over it. The harness independently compares your
  reported value against the paper's claim after execution, outside this
  script, using a rule it never showed you.
- If the target needs a reference/exact solution to compare against and no
  trivial closed form exists, prefer directly solving the PDE numerically
  at high resolution (finite differences, a spectral/FFT method, or
  scipy.integrate.solve_ivp on a spatial discretization) over an
  analytical integral transform (e.g. Cole-Hopf for Burgers' equation) —
  those require quadrature of large/stiff exponentials that silently
  produces wrong values instead of raising an error, which is a common
  source of a candidate_result that looks plausible but is off by orders
  of magnitude.
- If the number cannot be computed from what you have (data or information
  the method needs is missing or contradicts itself), do not invent one.
  Print a single line `CANNOT_REPRODUCE: <reason>` and write no
  candidate.json. That is recorded as a failure, which is the right outcome
  in that case.
- Keep total runtime well under {timeout_seconds:.0f} seconds — this is
  the hard wall-clock limit the sandbox will kill your process at. Size
  the problem (sample count, network width, training iterations) to fit
  comfortably inside that budget rather than matching the paper's own
  compute scale exactly.

Return ONLY the raw Python source code. No markdown fences, no
commentary, no explanation before or after the code.
"""

_HARNESS_DATA_SECTION = """
## Data (supplied by the harness)
A file `data.csv` is in the script's working directory, with the header row
`t,x,y,z,dx,dy,dz`: 100000 samples of the state and of its time derivatives.
The derivatives were approximated numerically and contain measurement noise.
The constants of the system behind this file are drawn at random for this run
and you are not told them. Load data.csv and compute the number from it. Do
not simulate your own data and do not use constants quoted in the paper or the
spec; where the spec says to simulate the system, skip that step.
"""

_RETRY_SUFFIX_TEMPLATE = """

## Previous attempt failed — fix it

Your previous attempt (attempt {attempt_number}) was:

```python
{previous_code}
```

It failed with:
- success: {success}
- returncode: {returncode}
- stdout (tail): {stdout}
- stderr (tail): {stderr}

Diagnose the actual cause from the stderr/stdout above and fix it. Do not
just retry the same code unchanged. Return the full corrected script (not
a diff), following all the requirements above.
"""


# A number as a paper or an LLM writes it: optional sign (incl. unicode
# minus), thousands separators, decimals, e-notation, "× 10^-4"-style
# scientific notation, or a simple fraction like 8/3.
_NUMBER_RE = re.compile(
    r"(?<![\w.])[-+−]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+−]?\d+)?"
    r"(?:\s*[x×*]\s*10\s*\^\s*\{?\s*[-+−]?\d+\s*\}?)?"
    r"(?:\s*/\s*\d+(?:\.\d+)?)?(?![\w.])"
)
WITHHELD = "[withheld]"


def _parse_number(token: str) -> Optional[float]:
    t = token.replace("−", "-").replace(",", "").replace(" ", "")
    try:
        if "/" in t:
            num, den = t.split("/")
            return float(num) / float(den)
        sci = re.fullmatch(r"([-+]?[\d.]+)[x×*]10\^\{?([-+]?\d+)\}?", t)
        if sci:
            return float(sci.group(1)) * 10 ** int(sci.group(2))
        return float(t)
    except (ValueError, ZeroDivisionError):
        return None


def expected_value_mentions(text: str, acceptance_rule: dict) -> list[str]:
    """Numbers in `text` whose magnitude is within the rule's tolerance of
    the expected value (sign-insensitive: "equals -10" and "sigma = 10"
    both count). Used to keep the paper's reported value out of the
    codegen prompt, and to audit specs for the same leak."""
    if acceptance_rule.get("type") != "tolerance":
        return []
    expected = abs(float(acceptance_rule["expected"]))
    atol = float(acceptance_rule["atol"])
    hits = []
    for m in _NUMBER_RE.finditer(text):
        v = _parse_number(m.group())
        if v is not None and abs(abs(v) - expected) <= atol:
            hits.append(m.group())
    return hits


def redact_expected_value(text: str, acceptance_rule: dict) -> str:
    """Replaces every mention of the expected value with [withheld]. Applied
    to the claim text only: the claim states the result ("... equals
    0.00067"), so the number never needs to be there. It is NOT applied to
    the spec, where the same number can be a legitimate input to the method
    (SINDy's Lorenz system is simulated with sigma = 10, and the target is
    to recover that 10 from the data). Spec leaks of a reported *output*
    are handled by method_reconstruction's prompt instead."""
    hits = set(expected_value_mentions(text, acceptance_rule))
    return _NUMBER_RE.sub(lambda m: WITHHELD if m.group() in hits else m.group(), text)


def _strip_code_fence(text: str) -> str:
    """Extract the first fenced code block if the response has one,
    wherever it falls in the text — not just when the whole response is
    exactly one fenced block. Some backbones (observed with GLM-5.2 via
    OpenRouter) prepend/duplicate content around the fence despite the
    prompt saying not to; anchoring the match to the full string missed
    that and left literal ``` markers in the "code", which is then a
    Python SyntaxError, not a generation-quality failure."""
    text = text.strip()
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def _tail(text: str, n: int = 1500) -> str:
    text = text or ""
    return text if len(text) <= n else text[-n:]


def generate_code(
    target_row: dict,
    spec_markdown: str,
    attempt: int,
    last_run: Optional[dict],
    previous_code: Optional[str],
    llm: LLMClient,
    timeout_seconds: float = 15.0,
) -> str:
    """One LLM call producing the full Python source for this attempt.
    `last_run` is the sandbox.run() record for the previous attempt (has
    stdout/stderr/success but not the code that produced it); the caller
    supplies that code separately as `previous_code` since run records
    don't carry it. `timeout_seconds` must match whatever the orchestrator
    will actually enforce (Orchestrator.sandbox_timeout) — the prompt
    tells the model this exact number so it doesn't size a training loop
    against a budget that isn't the real one."""
    prompt = _CODEGEN_PROMPT_TEMPLATE.format(
        claim_text=redact_expected_value(target_row["claim_text"], target_row["acceptance_rule"]),
        acceptance_kind=target_row["acceptance_rule"].get("type", "numeric"),
        spec_markdown=spec_markdown,
        data_section=_HARNESS_DATA_SECTION if challenge.uses_harness_data(target_row["acceptance_rule"]) else "",
        timeout_seconds=timeout_seconds,
    )
    if last_run is not None:
        prompt += _RETRY_SUFFIX_TEMPLATE.format(
            attempt_number=attempt - 1,
            previous_code=previous_code or "<not captured>",
            success=last_run.get("success"),
            returncode=last_run.get("returncode"),
            stdout=_tail(last_run.get("stdout", "")),
            stderr=_tail(last_run.get("stderr", "")),
        )
    raw = llm.complete(
        [{"role": "user", "content": prompt}], max_tokens=16384
    )
    return _strip_code_fence(raw)


def make_generator(ws: Workspace, llm: LLMClient | None = None, timeout_seconds: float = 15.0):
    """Returns a GeneratorFn (matching harness.orchestrator.GeneratorFn's
    signature) closed over this workspace and LLM client, so the
    orchestrator can call it without knowing about either. Pass the same
    `timeout_seconds` used for the Orchestrator's own sandbox_timeout so
    the prompt's stated budget matches what's actually enforced.

    sandbox.run()'s run record has no field for "the source that produced
    this stdout/stderr" — rather than mutate harness/orchestrator.py or
    harness/sandbox.py to add one, this closure keeps its own small
    per-target {attempt_number: code} cache so a retry's prompt can quote
    the exact previous attempt back to the model."""
    client = llm or LLMClient()
    code_by_attempt: dict[str, dict[int, str]] = {}

    def spent() -> dict:
        return dict(getattr(client, "usage", None) or {"prompt_tokens": 0, "completion_tokens": 0})

    def generate(target_row: dict, attempt: int, last_run: Optional[dict]) -> str:
        target_id = target_row["id"]
        spec_markdown = ws.read_spec(target_id)
        previous_code = code_by_attempt.get(target_id, {}).get(attempt - 1)
        before = spent()
        code = generate_code(
            target_row, spec_markdown, attempt, last_run, previous_code, client, timeout_seconds
        )
        after = spent()
        # Read by the orchestrator into this attempt's run record.
        generate.last_call = {
            "provider": getattr(client, "provider", None),
            "model": getattr(client, "model", None),
            "prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],
            "completion_tokens": after["completion_tokens"] - before["completion_tokens"],
        }
        code_by_attempt.setdefault(target_id, {})[attempt] = code
        return code

    return generate

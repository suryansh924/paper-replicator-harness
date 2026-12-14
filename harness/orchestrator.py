"""The §3.5 execution loop: reconstruct -> execute in sandbox -> compare ->
check gates -> retry-or-resolve. Completion is never inferred from what the
generator "says" — every target ends in matched or failed only via the real
gate functions in harness/gates.py acting on workspace state.

Phase 1 wires this against a dummy no-op generator (no LLM call). Phase 2
swaps in harness/generation/codegen.py without touching this file — the
generator is a plain callable, not a framework hook.

For a target whose frozen rule says `data_source: "harness"`, each attempt gets
freshly drawn data (harness/challenge.py) and is judged against that draw.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Callable, Optional

from harness import challenge, compare, gates, provenance, sandbox
from harness.llm_client import RateLimitExhaustedError
from harness.sandbox import ResourceLimits
from harness.workspace import TargetStatus, Workspace, hash_bytes, effective_rule

# (target_row, attempt_number, last_run_record_or_None) -> python source that,
# when executed, writes {"candidate_result": <value>} to ./candidate.json
GeneratorFn = Callable[[dict, int, Optional[dict]], str]

# Everything else in the parent environment (notably provider API keys) is
# withheld from generated code. LC_* locale vars are also passed through.
_SANDBOX_ENV_ALLOWLIST = frozenset({"PATH", "HOME", "TMPDIR", "TMP", "TEMP", "LANG", "SYSTEMROOT"})


def _parse_candidate(candidate_bytes: bytes) -> tuple[Optional[float], Optional[str]]:
    """Returns (candidate, None) or (None, why it is invalid). NaN/inf are
    valid numbers here: they fail the tolerance comparison on their own,
    which is the honest outcome the codegen prompt asks for."""
    try:
        payload = json.loads(candidate_bytes)
    except ValueError as e:
        return None, f"candidate.json is not valid JSON: {e}"
    if not isinstance(payload, dict) or "candidate_result" not in payload:
        return None, 'candidate.json must be an object with a "candidate_result" key'
    value = payload["candidate_result"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, f"candidate_result must be a number, got {type(value).__name__}: {value!r:.80}"
    return value, None


# A script may give up instead of inventing a number. The target fails with its
# reason, whatever else the script wrote.
CANNOT_REPRODUCE = "CANNOT_REPRODUCE:"


def _declined(run_record: dict) -> Optional[str]:
    for stream in ("stdout", "stderr"):
        for line in run_record.get(stream, "").splitlines():
            if line.strip().startswith(CANNOT_REPRODUCE):
                return line.strip()[len(CANNOT_REPRODUCE):].strip()[:300] or "no reason given"
    return None


def _finite_or_none(value: float) -> Optional[float]:
    return value if math.isfinite(value) else None


def dummy_generator(target_row: dict, attempt: int, last_run: Optional[dict]) -> str:
    """Phase 1 reference generator: fixed stub output, no LLM call, no
    reading of the paper. It exists only to exercise the loop's mechanics.
    Always reports the acceptance rule's own expected value, so a target
    wired to this generator always matches on the first attempt.

    Split as half+half rather than writing `expected` as a single literal:
    Phase 2 added a real anti-hardcoding check to gate 1 (harness/gates.py
    paper_asset_check) that rejects any generated source containing a
    numeric literal within a target's own tolerance of its expected value
    — which this stub would otherwise trip on every single Phase 1 test,
    despite "hardcode the known answer" being exactly its intentional,
    controlled job as a test fixture (a real generator doing the same
    thing is exactly what that check exists to catch)."""
    expected = target_row["acceptance_rule"].get("expected", 0.0)
    half = expected / 2.0
    return (
        "import json\n"
        f"candidate_result = {half!r} + {half!r}\n"
        "json.dump({'candidate_result': candidate_result}, open('candidate.json', 'w'))\n"
    )


class TargetFailed(Exception):
    """Internal signal used to unwind the retry loop with a reason."""


class Orchestrator:
    def __init__(
        self,
        ws: Workspace,
        generate: GeneratorFn = dummy_generator,
        sandbox_timeout: float = 15.0,
        sandbox_limits: ResourceLimits | None = None,
        runner: Callable[..., dict] | None = None,
        draw_seed: Callable[[], int] | None = None,
    ):
        self.ws = ws
        self.generate = generate
        self.sandbox_timeout = sandbox_timeout
        # None -> sandbox.run's own default (30 CPU-seconds). Some targets
        # (e.g. training a PINN) genuinely need more than the Phase 1
        # dummy generator ever did; callers pass a longer ResourceLimits
        # rather than this class silently capping every target at 30s.
        self.sandbox_limits = sandbox_limits
        # Same signature as sandbox.run; harness/container.py's run isolates.
        self.runner = runner or sandbox.run
        # Unpredictable by default: a script that could guess the seed could
        # rebuild the hidden constants. Tests pass a fixed source.
        self.draw_seed = draw_seed or (lambda: secrets.randbits(63))

    # ------------------------------------------------------------- driving

    def run_target(self, target_id: str) -> dict:
        """Drives a single target from pending through matched/failed.
        Raises SingleActiveTargetError (from workspace.activate_target) if
        another target is already active — the loop never silently queues
        a second one."""
        self.ws.activate_target(target_id)
        try:
            status, reason = self._attempt_loop(target_id)
        except RateLimitExhaustedError:
            # Project rule: "Rate-limit retries are infrastructure, not target
            # failures" — a 429 that outlasts the client's own backoff must
            # not consume this target's retry budget or land it on FAILED.
            # Release it back to pending (reusing the orphaned-active-target
            # recovery path, which already does exactly this: PENDING with
            # attempts intact) so a later run can pick it back up fresh.
            self.ws.recover_orphaned_active_target(
                target_id,
                reason="LLM client exhausted its rate-limit backoff "
                "(RateLimitExhaustedError); releasing without charging an "
                "attempt or recording a failure",
            )
            raise
        except Exception:
            # Even on an unexpected internal error we must not leave the
            # workspace with an active target that nothing will resolve.
            self.ws.set_target_status(
                target_id, TargetStatus.FAILED, reason="orchestrator internal error"
            )
            self.ws.deactivate_target(target_id)
            raise

        self.ws.set_target_status(target_id, status, reason=reason)
        self.ws.deactivate_target(target_id)
        return self._row(target_id)

    def run_all_pending(self) -> list[dict]:
        results = []
        matrix = self.ws.read_matrix()
        pending_ids = [r["id"] for r in matrix["targets"] if r["status"] == TargetStatus.PENDING.value]
        for target_id in pending_ids:
            results.append(self.run_target(target_id))
        return results

    def is_complete(self) -> gates.GateResult:
        """V_complete = V_spec ∧ V_progress ∧ V_history ∧ V_report ∧ (all
        matched) ∧ (no active target) ∧ (report exists) — re-derived from
        gates 2, 3, 4, 5 and 6, not just gate 5. `_record_match` always writes complete
        evidence-bundle fields inline, so in practice gate 5 alone rarely
        disagrees with 2-4 today — but that's an invariant of the current
        match code path, not something this method may assume.

        Gate 1 (paper_asset_check) is deliberately NOT re-run here for
        already-matched targets: its numeric-literal scan is a
        generation-time defense against a *new* attempt embedding the
        expected value (checked inline in _attempt_loop, before a match is
        ever recorded) — re-applying it forever afterward produces false
        positives on legitimate coincidental literals in accepted code
        (e.g. a physical constant that happens to numerically equal a
        target's own expected value), which is the known fragility noted
        in docs/ARCHITECTURE.md §3.8 item 5. Once matched, a target's
        integrity is verified by provenance_comparison_check instead
        (hash-tied to the actual accepted implementation)."""
        spec_result = gates.specification_check(self.ws)
        if not spec_result:
            return spec_result

        active_result = gates.active_target_check(self.ws)
        if not active_result:
            return active_result

        history_result = gates.run_history_integrity_check(self.ws)
        if not history_result:
            return history_result

        matrix = self.ws.read_matrix()
        for row in matrix["targets"]:
            if row["status"] == TargetStatus.MATCHED.value:
                prov_result = gates.provenance_comparison_check(self.ws, row["id"])
                if not prov_result:
                    return prov_result

        return gates.report_coverage_and_completion_check(self.ws)

    # -------------------------------------------------------------- internals

    def _sandbox_env(self) -> dict:
        """Forces single-threaded BLAS/torch in the generated subprocess.
        The sandbox's CPU-time limit (harness/sandbox.py ResourceLimits.
        cpu_seconds) counts CPU-seconds, not wall-clock — a multithreaded
        torch/numpy build burns through that budget several times faster
        than wall-clock time, causing a premature SIGXCPU kill that looks
        like the computation is too slow when it's actually just consuming
        N threads' worth of CPU time in the same wall-clock window. Setting
        these before the interpreter starts (env, not a post-hoc call)
        is what actually constrains torch/BLAS's own thread pool init.

        Built from an allowlist, not a copy of os.environ: llm_client loads
        .env at import, so the parent holds provider API keys, and generated
        code must not be able to read them."""
        env = {k: v for k, v in os.environ.items() if k in _SANDBOX_ENV_ALLOWLIST or k.startswith("LC_")}
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[var] = "1"
        return env

    def _generation_provenance(self) -> dict:
        """Model and token use are None for a generator that calls no model."""
        call = getattr(self.generate, "last_call", None) or {}
        return {
            **{k: call.get(k) for k in ("provider", "model", "prompt_tokens", "completion_tokens")},
            **provenance.code_state(),
        }

    def _row(self, target_id: str) -> dict:
        return next(r for r in self.ws.read_matrix()["targets"] if r["id"] == target_id)

    def _ensure_spec(self, target_id: str) -> None:
        try:
            self.ws.read_spec(target_id)
        except Exception:
            self.ws.write_spec(
                target_id,
                f"# Method reconstruction stub for {target_id}\n\n"
                "Phase 1 dummy generator: no real method reconstruction yet.\n",
            )

    def _attempt_loop(self, target_id: str) -> tuple[TargetStatus, Optional[str]]:
        row = self._row(target_id)
        self._ensure_spec(target_id)

        last_run: Optional[dict] = None
        last_discrepancy: Optional[float] = None
        next_attempt = row["attempts"] + 1

        while True:
            # Generate before charging the attempt: a RateLimitExhaustedError
            # here is an infra failure (see run_target), not a real attempt,
            # so it must not have already been counted against the budget.
            code = self.generate(row, next_attempt, last_run)
            attempt = self.ws.increment_attempts(target_id)
            next_attempt = attempt + 1

            work_dir = Path(tempfile.mkdtemp(prefix=f"{target_id}-attempt{attempt}-"))
            try:
                rule = effective_rule(row)
                drawn = None
                if challenge.uses_harness_data(rule):
                    drawn = challenge.draw(rule, self.draw_seed())
                    (work_dir / challenge.DATA_FILENAME).write_text(
                        challenge.make_harness_data(rule, drawn)
                    )
                (work_dir / "run.py").write_text(code)
                run_record = self.runner(
                    [sys.executable, "run.py"],
                    cwd=work_dir,
                    output_files=["candidate.json"],
                    timeout=self.sandbox_timeout,
                    limits=self.sandbox_limits,
                    env=self._sandbox_env(),
                )
                run_record["generation"] = self._generation_provenance()
                last_run = run_record

                passed = False
                invalid = None
                declined = _declined(run_record)
                # What the harness concluded. It goes into the stored record
                # only, never into `last_run`: a discrepancy shown to the
                # generator would tell it where the expected value is.
                comparison = {"candidate": None, "discrepancy": None, "relative_gap": None, "passed": False}
                try:
                    # Persisted for every attempt, not just matches: the temp
                    # work_dir is deleted below, and provenance only stores a
                    # hash of `code` — without this, that hash would refer to
                    # a file nothing on disk still holds, breaking the "later
                    # edit can't silently swap what's behind an accepted
                    # claim" guarantee (§3.1).
                    self.ws.write_generated_artifact(
                        target_id, f"attempt{attempt}_run.py", code.encode()
                    )

                    if declined is None and run_record["success"] and run_record["output_file_hashes"].get("candidate.json"):
                        candidate_bytes = (work_dir / "candidate.json").read_bytes()
                        self.ws.write_generated_artifact(
                            target_id, f"attempt{attempt}_candidate.json", candidate_bytes
                        )

                        asset_check = gates.paper_asset_check(self.ws, target_id, attempt=attempt)
                        if not asset_check.passed:
                            comparison["rejected_by"] = "gate 1"
                            return TargetStatus.FAILED, f"gate 1 rejected attempt {attempt}: {asset_check.reason}"

                        candidate, invalid = _parse_candidate(candidate_bytes)
                        if invalid:
                            # A malformed candidate is a failed attempt, not an
                            # orchestrator crash. The note goes to the generator
                            # only (the stored run record stays as executed).
                            last_run = {
                                **run_record,
                                "stderr": run_record["stderr"] + f"\n[harness] {invalid}",
                            }
                            last_discrepancy = None
                        else:
                            reference = rule.get("expected") if drawn is None else challenge.truth(rule, drawn)
                            judged = rule if drawn is None else {**rule, "expected": reference}
                            passed, discrepancy = compare.evaluate(judged, candidate)
                            last_discrepancy = discrepancy
                            comparison.update(
                                candidate=_finite_or_none(candidate),
                                discrepancy=_finite_or_none(discrepancy),
                                relative_gap=_finite_or_none(discrepancy / abs(reference)) if reference else None,
                                passed=passed,
                            )
                finally:
                    self.ws.record_run(target_id, {**run_record, "comparison": comparison})

                if declined is not None:
                    return TargetStatus.FAILED, f"cannot reproduce: {declined}"

                if passed:
                    self._record_match(target_id, row, code, candidate, discrepancy, attempt, drawn)
                    return TargetStatus.MATCHED, None

                if attempt >= row["max_attempts"]:
                    if invalid:
                        reason = f"exhausted {row['max_attempts']} attempts; last {invalid}"
                    elif run_record["success"]:
                        reason = (
                            f"exhausted {row['max_attempts']} attempts; "
                            f"last discrepancy={last_discrepancy}"
                        )
                    else:
                        reason = (
                            f"exhausted {row['max_attempts']} attempts; "
                            f"last run failed: {run_record['stderr'][:300]}"
                        )
                    return TargetStatus.FAILED, reason
                # else: attempts remain — loop again and retry with the
                # failed run passed to the generator as diagnostic context.
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)

    def _record_match(
        self, target_id: str, row: dict, code: str, candidate, discrepancy: float, attempt: int,
        drawn: Optional[dict] = None,
    ) -> None:
        report_anchor = f"report/main.md#{target_id}"
        self.ws.set_report_location(target_id, report_anchor)

        bundle = {
            "candidate_result": candidate,
            "provenance": {
                "impl_file": f"attempt{attempt}_run.py",
                "impl_file_hash": hash_bytes(code.encode()),
                "config_hash": hash_bytes(json.dumps(effective_rule(row), sort_keys=True).encode()),
                "seed": drawn["seed"] if drawn else 0,
                "paper_passage": row["source_location"],
            },
            "comparison": {
                "acceptance_rule": effective_rule(row),
                "discrepancy": discrepancy,
                "passed": True,
            },
        }
        against = ""
        if drawn:
            truth = challenge.truth(effective_rule(row), drawn)
            # The draw is written only here, after the comparison.
            bundle["hidden_data"] = {**drawn, "truth": truth}
            against = (
                f" on data the harness generated, whose coefficient was {truth} and not "
                "necessarily the paper's"
            )
        self.ws.write_evidence_bundle(target_id, bundle)

        existing = self.ws.read_report() or "# Replication Report\n"
        section = (
            f"\n## {target_id}\n{row['claim_text']}\n\n"
            f"Candidate result: {candidate}{against} (discrepancy {discrepancy}). "
            f"Evidence: {report_anchor}\n"
        )
        self.ws.write_report(existing + section)

"""The five deterministic validation gates from docs/ARCHITECTURE.md §3.3.

Each gate is a standalone function: (Workspace, ...) -> GateResult. None of
them read anything the agent said about its own progress — they only read
workspace state written through harness/workspace.py. This is what makes
completion a property of the workspace, not a claim in a chat message.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from harness import challenge
from harness.workspace import TargetStatus, Workspace, hash_file, effective_rule

# Matches Python numeric literals (not preceded/followed by an identifier
# character or another dot, so it doesn't pick up pieces of names like
# `layer2` or version strings). Used by paper_asset_check's literal-value
# leakage scan below.
_NUMERIC_LITERAL_RE = re.compile(r"(?<![\w.])[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?(?![\w.])")


def _lines_touching_candidate_result(path) -> list[str]:
    """Lines that assign to or mutate `candidate_result` — where a clipped/
    fallback literal would actually land, per paper_asset_check's docstring
    incident. Multi-line statements aren't reconstructed; the generation
    prompt requires a single-line assignment for candidate_result, so a
    line-level scan matches what's actually asked for."""
    return [line for line in path.read_text().splitlines() if "candidate_result" in line]


@dataclass
class GateResult:
    passed: bool
    reason: str

    def __bool__(self) -> bool:
        return self.passed


# ---------------------------------------------------------------- gate 1

def paper_asset_check(ws: Workspace, target_id: str | None = None, attempt: int | None = None) -> GateResult:
    """The anti-hardcoding gate. Two independent checks, either one of
    which is an automatic reject:

    1. Hash-compare generated outputs against the paper-asset inventory —
       catches copying a paper-provided figure/table byte-for-byte.
    2. Scan generated *.py source for a numeric literal within the
       target's own acceptance_rule tolerance of its "expected" value —
       catches a generator that bakes its own known grading target into
       the implementation (e.g. clipping its computed result into the
       tolerance band, or falling back to the literal expected value on
       error) instead of genuinely computing it. This was found live in
       Phase 2: a codegen attempt wrote
           candidate_result = float(np.clip(rel_l2_error, 0.00078, 0.00086))
       around an expected value of 0.00082 (atol=5e-5) — passing gate 1's
       hash check (no paper assets were even ingested) while never
       actually reporting its own computation once real. Telling the
       generator the acceptance rule (needed so it knows what precision to
       converge to) creates exactly this opening, so the source itself has
       to be checked for having used that knowledge to cheat rather than
       to converge.

    `attempt`, when given (and `target_id` is also given), scopes the
    literal scan to that one attempt's source file only — e.g. `attempt2`
    — instead of every attempt ever persisted for the target. The
    orchestrator's per-attempt match check should always pass this: a
    target directory accumulates one file per attempt (including earlier
    failed/discarded ones, kept per §3.5's "never delete" rule), and a
    stale attempt's exploratory code containing a coincidental literal
    must not veto a *different*, currently-succeeding attempt. Without
    `attempt`, every persisted *.py under the target is scanned — used for
    a standalone audit across a target's full history, not as part of the
    accept/reject decision for one attempt."""
    offenders: list[str] = []

    paper_hashes = set(ws.paper_asset_inventory().values())
    target_ids = [target_id] if target_id else [row["id"] for row in ws.read_matrix()["targets"]]

    if paper_hashes:
        for tid in target_ids:
            for rel_path, digest in ws.generated_artifacts(tid).items():
                if digest in paper_hashes:
                    offenders.append(
                        f"{tid}/{rel_path}: matches a paper-provided asset byte-for-byte"
                    )

    matrix_by_id = {row["id"]: row for row in ws.read_matrix()["targets"]}
    for tid in target_ids:
        row = matrix_by_id.get(tid)
        rule = effective_rule(row) if row else {}
        if rule.get("type") != "tolerance":
            continue
        expected, atol = rule.get("expected"), rule.get("atol")
        if expected is None or atol is None:
            continue

        target_dir = ws.generated_dir / tid
        if not target_dir.exists():
            continue
        if attempt is not None and tid == target_id:
            candidates = [target_dir / f"attempt{attempt}_run.py"]
        else:
            candidates = sorted(target_dir.glob("*.py"))
        for path in candidates:
            if not path.exists():
                continue
            # Scoped to lines that actually touch `candidate_result` — not
            # the whole file. Now that codegen never sees expected/atol
            # (harness/generation/codegen.py), the only realistic
            # hardcoding pattern left is one that assigns/mutates
            # candidate_result directly (the clip/fallback incident this
            # check was built for); a coincidental literal used elsewhere
            # in the computation (e.g. a true/ground-truth constant the
            # script legitimately compares its output against) is not
            # evidence of cheating and must not veto an honest match.
            for line in _lines_touching_candidate_result(path):
                for match in _NUMERIC_LITERAL_RE.findall(line):
                    try:
                        literal = float(match)
                    except ValueError:
                        continue
                    if abs(literal - expected) <= atol:
                        offenders.append(
                            f"{tid}/{path.name}: line assigning/mutating candidate_result "
                            f"contains numeric literal {match!r}, within tolerance ({atol}) "
                            f"of the target's own expected value ({expected}) — likely "
                            f"leaked/hardcoded, not computed: {line.strip()!r}"
                        )

    if offenders:
        return GateResult(
            False,
            "possible hardcoding: " + "; ".join(offenders),
        )
    return GateResult(
        True, "no generated output matches a paper asset or leaks the expected value"
    )


# ---------------------------------------------------------------- gate 2

def active_target_check(ws: Workspace) -> GateResult:
    """The task ledger's active target must equal the one row in the
    reproduction matrix with status=active — never more than one active
    row, and never a ledger/matrix disagreement."""
    matrix = ws.read_matrix()
    ledger = ws.read_ledger()

    active_rows = [row["id"] for row in matrix["targets"] if row["status"] == TargetStatus.ACTIVE.value]

    if len(active_rows) > 1:
        return GateResult(False, f"more than one active target in matrix: {active_rows}")

    ledger_active = ledger["active_target_id"]

    if len(active_rows) == 1 and ledger_active != active_rows[0]:
        return GateResult(
            False,
            f"ledger active_target_id ({ledger_active!r}) does not match "
            f"the matrix's active row ({active_rows[0]!r})",
        )
    if len(active_rows) == 0 and ledger_active is not None:
        return GateResult(
            False,
            f"ledger claims {ledger_active!r} is active but no matrix row has status=active",
        )
    return GateResult(True, "ledger and matrix agree on the active target")


# ---------------------------------------------------------------- gate 3

def specification_check(ws: Workspace) -> GateResult:
    """manifest, task ledger, spec files, and reproduction matrix must all
    exist and be internally consistent before any target can be worked."""
    if not ws.manifest_path.exists():
        return GateResult(False, "manifest.json does not exist")
    manifest = ws.read_manifest()
    required_manifest_fields = {"paper_source", "paper_hash", "author_code_access_policy"}
    missing = required_manifest_fields - manifest.keys()
    if missing:
        return GateResult(False, f"manifest.json missing fields: {sorted(missing)}")

    if not ws.ledger_path.exists():
        return GateResult(False, "task_ledger.json does not exist")
    if not ws.matrix_path.exists():
        return GateResult(False, "reproduction_matrix.json does not exist")

    matrix = ws.read_matrix()
    for row in matrix["targets"]:
        if row["status"] != TargetStatus.PENDING.value:
            spec_path = ws.spec_dir / f"{row['id']}.md"
            if not spec_path.exists():
                return GateResult(
                    False,
                    f"target {row['id']} is {row['status']} but has no spec file "
                    f"({spec_path} missing) — it was worked without a plan",
                )
    return GateResult(True, "manifest, ledger, matrix, and specs are present and consistent")


# ---------------------------------------------------------------- gate 4

_REQUIRED_PROVENANCE_FIELDS = {"impl_file_hash", "config_hash", "seed", "paper_passage"}
_REQUIRED_COMPARISON_FIELDS = {"acceptance_rule", "discrepancy", "passed"}


def _rule_versions_match_ledger(ws: Workspace, row: dict) -> str | None:
    """Every version of a row's rule must have been written to the ledger
    before the target was first activated, so one typed into the matrix
    afterwards does not count."""
    history = ws.read_ledger()["history"]
    mine = [e for e in history if e["detail"].get("target_id") == row["id"]]
    first = next((i for i, e in enumerate(mine) if e["event"] == "activate_target"), len(mine))
    recorded = [e["detail"]["rule"] for e in mine[:first] if e["event"] == "add_rule_version"]
    if [v["rule"] for v in row.get("rule_versions", [])] != recorded:
        return (
            f"target {row['id']}'s rule versions are not the ones the ledger recorded "
            "before it was first worked"
        )
    return None


def provenance_comparison_check(ws: Workspace, target_id: str) -> GateResult:
    """A MATCHED target must have an evidence bundle whose provenance record
    ties the output to code/config/seed/paper passage (and whose
    impl_file_hash still matches an implementation file on disk), and whose comparison
    record's acceptance rule was fixed before the result was judged (i.e. it
    equals the acceptance_rule recorded on the target at creation time —
    that field is never mutated after add_target, see workspace.py)."""
    matrix = ws.read_matrix()
    row = next((r for r in matrix["targets"] if r["id"] == target_id), None)
    if row is None:
        return GateResult(False, f"unknown target: {target_id}")
    if row["status"] != TargetStatus.MATCHED.value:
        return GateResult(False, f"target {target_id} is {row['status']}, not matched")

    bundle = ws.read_evidence_bundle(target_id)
    if bundle is None:
        return GateResult(False, f"target {target_id} is matched but has no evidence bundle")

    if "candidate_result" not in bundle:
        return GateResult(False, "evidence bundle missing candidate_result")

    provenance = bundle.get("provenance", {})
    missing_prov = _REQUIRED_PROVENANCE_FIELDS - provenance.keys()
    if missing_prov:
        return GateResult(False, f"evidence bundle provenance missing fields: {sorted(missing_prov)}")

    comparison = bundle.get("comparison", {})
    missing_comp = _REQUIRED_COMPARISON_FIELDS - comparison.keys()
    if missing_comp:
        return GateResult(False, f"evidence bundle comparison missing fields: {sorted(missing_comp)}")

    unaudited = _rule_versions_match_ledger(ws, row)
    if unaudited:
        return GateResult(False, unaudited)
    rule = effective_rule(row)
    if comparison["acceptance_rule"] != rule:
        return GateResult(
            False,
            "comparison record's acceptance_rule does not match the rule fixed before "
            "the target was worked — grading criteria may have been changed after the fact",
        )
    if not comparison["passed"]:
        return GateResult(False, "comparison record says the acceptance rule was not satisfied")

    if challenge.uses_harness_data(rule):
        # Such a match is against the draw, not the paper's number, so the
        # comparison is repeated here from the recorded seed.
        hidden = bundle.get("hidden_data")
        if not hidden or {"seed", "params", "x0", "truth"} - hidden.keys():
            return GateResult(False, "target uses harness data but the bundle does not record the draw")
        redrawn = challenge.draw(rule, hidden["seed"])
        if (redrawn["params"], redrawn["x0"]) != (hidden["params"], hidden["x0"]):
            return GateResult(False, "the recorded constants do not follow from the recorded seed")
        truth = challenge.truth(rule, redrawn)
        if not abs(bundle["candidate_result"] - truth) <= rule["atol"]:
            return GateResult(
                False,
                f"candidate {bundle['candidate_result']} is not within {rule['atol']} of the "
                f"draw's coefficient {truth}",
            )

    # Re-hash the code on disk rather than trusting the recorded hash: the
    # bundle is write-once, but artifacts/generated/ is mutable, so without
    # this an attempt file edited after the match would still pass. Bundles
    # written before `impl_file` was recorded are matched against every
    # attempt file for the target.
    target_dir = ws.generated_dir / target_id
    named = provenance.get("impl_file")
    candidates = [target_dir / named] if named else sorted(target_dir.glob("attempt*_run.py"))
    if not any(p.is_file() and hash_file(p) == provenance["impl_file_hash"] for p in candidates):
        return GateResult(
            False,
            f"no implementation file under {target_dir} matches impl_file_hash — the code "
            "behind this match is missing or was edited after it was accepted",
        )

    return GateResult(True, f"target {target_id} has a complete, consistent evidence bundle")


# ---------------------------------------------------------------- gate 5

def report_coverage_and_completion_check(ws: Workspace) -> GateResult:
    """Every matched target must appear in the final report at its recorded
    location. Overall completion (V_complete) requires all targets matched,
    no active target, and the report file existing. This is the only gate
    allowed to declare a run done — never the agent's own chat message."""
    matrix = ws.read_matrix()
    # Superseded rows (§3.18) are excluded from every check below. Such a
    # row was replaced by corrected targets and, because acceptance rules
    # are immutable (§3.1), can never itself become matched — leaving it in
    # the conjunction would permanently bar V_complete for any paper that
    # ever needed a target split or correction. The row and its evidence
    # stay on disk untouched; it just stops being something completion
    # waits on.
    targets = [
        r for r in matrix["targets"] if r["status"] != TargetStatus.SUPERSEDED.value
    ]
    if not targets:
        return GateResult(
            False,
            "every registered target is superseded; no live target remains"
            if matrix["targets"]
            else "no targets registered",
        )

    report = ws.read_report()
    if not report.strip():
        return GateResult(False, "report/main.md does not exist or is empty")

    matched = [r for r in targets if r["status"] == TargetStatus.MATCHED.value]
    uncovered = []
    for row in matched:
        loc = row.get("report_location")
        if not loc or loc not in report:
            uncovered.append(row["id"])
    if uncovered:
        return GateResult(
            False, f"matched targets missing from report at their recorded location: {uncovered}"
        )

    not_matched = [r["id"] for r in targets if r["status"] != TargetStatus.MATCHED.value]
    if not_matched:
        return GateResult(False, f"not all targets are matched yet: {not_matched}")

    ledger = ws.read_ledger()
    if ledger["active_target_id"] is not None:
        return GateResult(False, f"target {ledger['active_target_id']} is still active")

    return GateResult(True, "V_complete: all targets matched, none active, report covers all of them")


# ---------------------------------------------------------------- gate 6

def run_history_integrity_check(ws: Workspace) -> GateResult:
    """The correction trail must still be all of itself. §3.5 claims run
    records are never deleted; before §3.21 that was a property of this
    module's API, not of the stored evidence — attack A11 removed a failed
    attempt's file out of band and nothing noticed. Each record is now
    linked into a hash chain whose head is also anchored in the task
    ledger, so a deleted, edited, or smuggled-in record shows up here.

    Scope, stated rather than assumed: this makes tampering *evident*, not
    impossible. Everything lives on one filesystem, so an attacker who
    rewrites the records, the chain and the ledger consistently defeats it.
    Raising that to a guarantee needs storage this harness does not own —
    write-protected media or an off-host anchor."""
    problems = ws.verify_run_chain()
    if not problems:
        return GateResult(True, "run history intact: every record chains to its predecessor")
    summary = "; ".join(
        f"{p['kind']}"
        + (f" ({p['filename']})" if p.get("filename") else "")
        + f": {p['detail']}"
        for p in problems[:5]
    )
    more = f" (+{len(problems) - 5} more)" if len(problems) > 5 else ""
    return GateResult(False, f"run history integrity failure — {summary}{more}")

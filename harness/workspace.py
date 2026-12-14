"""Persistent workspace for a single paper-reproduction run.

Implements the file schema from docs/ARCHITECTURE.md §3.2 and the
append-only / versioned / mutable update-mode distinction from §2.4.
Every artifact in the workspace is written through this module — there
is no code path elsewhere that reads or writes workspace files directly.
That is what makes the update-mode rules enforceable: a caller cannot
"accidentally" overwrite an append-only file because the only write
method for that artifact refuses to do it.
"""

from __future__ import annotations

import enum
import hashlib
import json
import math
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class WorkspaceError(Exception):
    """Base class for all workspace-layer violations."""


class AppendOnlyViolationError(WorkspaceError):
    """Raised when code attempts to overwrite an append-only artifact."""


class SingleActiveTargetError(WorkspaceError):
    """Raised when a second target is activated while one is already active."""


class InvalidTransitionError(WorkspaceError):
    """Raised when a target status transition does not follow pending -> active -> matched|failed."""


class NotFoundError(WorkspaceError):
    """Raised when a referenced target or artifact does not exist."""


class UpdateMode(enum.Enum):
    APPEND_ONLY = "append_only"   # write-once; never overwritten or deleted
    VERSIONED = "versioned"       # overwritten, but prior content is snapshotted first
    MUTABLE = "mutable"           # short-lived control state, overwritten freely


class TargetStatus(str, enum.Enum):
    PENDING = "pending"
    ACTIVE = "active"
    MATCHED = "matched"
    FAILED = "failed"
    # Terminal, and NOT part of the normal state machine: a row that has
    # been replaced by one or more corrected targets (§3.13's logistic
    # split) and must therefore stop counting toward completion. Only
    # mark_target_superseded can produce it — see that method and §3.18.
    SUPERSEDED = "superseded"


# pending -> active -> matched | failed. matched/failed are terminal.
# superseded is terminal too, but is never reachable through
# set_target_status; it is only ever set by mark_target_superseded.
_VALID_TRANSITIONS = {
    TargetStatus.PENDING: {TargetStatus.ACTIVE},
    TargetStatus.ACTIVE: {TargetStatus.MATCHED, TargetStatus.FAILED},
    TargetStatus.MATCHED: set(),
    TargetStatus.FAILED: set(),
    TargetStatus.SUPERSEDED: set(),
}

# Documents the update mode for every artifact in §3.2. Enforcement itself
# lives in the specific read/write method for each artifact below.
ARTIFACT_MODES = {
    "manifest.json": UpdateMode.VERSIONED,
    "reproduction_matrix.json": UpdateMode.VERSIONED,
    "task_ledger.json": UpdateMode.MUTABLE,
    "gap_log.json": UpdateMode.APPEND_ONLY,
    "spec/<target_id>.md": UpdateMode.VERSIONED,
    "artifacts/paper_assets/": UpdateMode.APPEND_ONLY,
    "artifacts/generated/": UpdateMode.MUTABLE,
    "artifacts/runs/": UpdateMode.APPEND_ONLY,
    "artifacts/provenance/": UpdateMode.APPEND_ONLY,
    "report/main.md": UpdateMode.VERSIONED,
}


RUN_CHAIN_FILENAME = "_chain.json"


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: Path) -> str:
    return hash_bytes(Path(path).read_bytes())


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp-{uuid.uuid4().hex}")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
    tmp.replace(path)


def effective_rule(row: dict) -> dict:
    """The acceptance rule in force for a matrix row: the latest version
    added before the target was worked, else the rule it was created with."""
    versions = row.get("rule_versions")
    return versions[-1]["rule"] if versions else row["acceptance_rule"]


@dataclass
class Workspace:
    root: Path

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    # ---------------------------------------------------------------- paths

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    @property
    def matrix_path(self) -> Path:
        return self.root / "reproduction_matrix.json"

    @property
    def ledger_path(self) -> Path:
        return self.root / "task_ledger.json"

    @property
    def gap_log_path(self) -> Path:
        return self.root / "gap_log.json"

    @property
    def spec_dir(self) -> Path:
        return self.root / "spec"

    @property
    def paper_assets_dir(self) -> Path:
        return self.root / "artifacts" / "paper_assets"

    @property
    def generated_dir(self) -> Path:
        return self.root / "artifacts" / "generated"

    @property
    def runs_dir(self) -> Path:
        return self.root / "artifacts" / "runs"

    @property
    def provenance_dir(self) -> Path:
        return self.root / "artifacts" / "provenance"

    @property
    def report_path(self) -> Path:
        return self.root / "report" / "main.md"

    @property
    def _versions_dir(self) -> Path:
        return self.root / ".versions"

    # ------------------------------------------------------------- lifecycle

    def init_workspace(
        self,
        paper_source: str,
        paper_hash: str,
        author_code_access_policy: str = "deny",
        compute_env: dict | None = None,
        rerun_instructions: str = "",
    ) -> None:
        """Create a brand new, empty workspace on disk."""
        for d in (
            self.spec_dir,
            self.paper_assets_dir,
            self.generated_dir,
            self.runs_dir,
            self.provenance_dir,
            self.report_path.parent,
            self._versions_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        self._write_versioned(
            self.manifest_path,
            {
                "paper_source": paper_source,
                "paper_hash": paper_hash,
                "author_code_access_policy": author_code_access_policy,
                "compute_env": compute_env or {},
                "rerun_instructions": rerun_instructions,
                "created_at": _now(),
            },
        )
        self._write_versioned(self.matrix_path, {"targets": []})
        _write_json_atomic(
            self.ledger_path,
            {
                "active_target_id": None,
                "open_questions": [],
                "pending_checks": [],
                "history": [],
            },
        )
        if not self.gap_log_path.exists():
            _write_json_atomic(self.gap_log_path, {"entries": []})

    # ------------------------------------------------------- generic helpers

    def _write_versioned(self, path: Path, data: Any) -> None:
        """Overwrite `path`, snapshotting the previous content first (§2.4)."""
        if path.exists():
            snap_dir = self._versions_dir / path.name
            snap_dir.mkdir(parents=True, exist_ok=True)
            snapshot = snap_dir / f"{_now().replace(':', '')}-{uuid.uuid4().hex[:8]}{path.suffix}"
            shutil.copy2(path, snapshot)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            _write_json_atomic(path, data)
        else:
            path.write_text(data)

    # --------------------------------------------------------------- manifest

    def read_manifest(self) -> dict:
        return _read_json(self.manifest_path)

    def update_manifest(self, **fields: Any) -> dict:
        data = self.read_manifest()
        data.update(fields)
        self._write_versioned(self.manifest_path, data)
        return data

    # -------------------------------------------------------- reproduction matrix

    def read_matrix(self) -> dict:
        return _read_json(self.matrix_path)

    def _find_target_row(self, matrix: dict, target_id: str) -> dict:
        for row in matrix["targets"]:
            if row["id"] == target_id:
                return row
        raise NotFoundError(f"unknown target: {target_id}")

    def add_target(
        self,
        target_id: str,
        claim_text: str,
        source_location: str,
        kind: str,
        acceptance_rule: dict,
        report_location: str | None = None,
        max_attempts: int = 3,
    ) -> dict:
        """Register a new target in status=pending. acceptance_rule is fixed
        here and no other method in this class ever mutates it again — that
        is how §3.1's "immutable after creation" rule is enforced."""
        matrix = self.read_matrix()
        if any(row["id"] == target_id for row in matrix["targets"]):
            raise WorkspaceError(f"target already exists: {target_id}")
        row = {
            "id": target_id,
            "claim_text": claim_text,
            "source_location": source_location,
            "kind": kind,
            "acceptance_rule": acceptance_rule,
            "status": TargetStatus.PENDING.value,
            "report_location": report_location,
            "attempts": 0,
            "max_attempts": max_attempts,
            "failure_reason": None,
        }
        matrix["targets"].append(row)
        self._write_versioned(self.matrix_path, matrix)
        return row

    def add_rule_version(self, target_id: str, atol: float, reason: str) -> dict:
        """Records a new tolerance for a target as a new version of its
        rule. `acceptance_rule` is never edited: it stays readable next to
        the new one, and the highest version is the one in force
        (effective_rule).

        Refused once the ledger shows the target was ever worked, reopened
        or not: a tolerance chosen after seeing a result is not a rule.
        To apply one to a paper already run, clone its targets and add the
        version to the clone. Reason-required and written to the ledger,
        which gate 4 checks the matrix against."""
        if not reason or not reason.strip():
            raise WorkspaceError("add_rule_version requires a non-empty reason")
        if not (math.isfinite(atol) and atol > 0):
            raise WorkspaceError(f"atol must be a positive number, not {atol!r}")

        matrix = self.read_matrix()
        row = self._find_target_row(matrix, target_id)
        current = effective_rule(row)
        if current.get("type") != "tolerance":
            raise WorkspaceError(f"target {target_id} has no numeric tolerance to version")
        ledger = self.read_ledger()
        worked = any(
            e["event"] == "activate_target" and e["detail"]["target_id"] == target_id
            for e in ledger["history"]
        )
        if worked or TargetStatus(row["status"]) != TargetStatus.PENDING:
            raise InvalidTransitionError(
                f"target {target_id} has already been worked; its rule cannot change"
            )

        rule = {**current, "atol": atol}
        versions = row.setdefault("rule_versions", [])
        versions.append(
            {"version": len(versions) + 2, "rule": rule, "reason": reason, "created_at": _now()}
        )
        self._write_versioned(self.matrix_path, matrix)
        self._append_ledger_event(
            ledger, "add_rule_version", {"target_id": target_id, "rule": rule, "reason": reason}
        )
        _write_json_atomic(self.ledger_path, ledger)
        return row

    def set_target_status(
        self, target_id: str, new_status: TargetStatus, reason: str | None = None
    ) -> dict:
        """Move a target along pending -> active -> matched|failed. Any other
        transition raises InvalidTransitionError. This does not touch
        active_target_id in the ledger — see activate_target/deactivate_target
        for the single-active-target enforcement."""
        matrix = self.read_matrix()
        row = self._find_target_row(matrix, target_id)
        current = TargetStatus(row["status"])
        if new_status not in _VALID_TRANSITIONS[current]:
            raise InvalidTransitionError(
                f"target {target_id}: cannot go from {current.value} to {new_status.value}"
            )
        row["status"] = new_status.value
        if new_status == TargetStatus.FAILED:
            row["failure_reason"] = reason
        self._write_versioned(self.matrix_path, matrix)
        return row

    def increment_attempts(self, target_id: str) -> int:
        matrix = self.read_matrix()
        row = self._find_target_row(matrix, target_id)
        row["attempts"] += 1
        self._write_versioned(self.matrix_path, matrix)
        return row["attempts"]

    def reset_failed_target_for_rerun(self, target_id: str, reason: str) -> dict:
        """Reopens a FAILED target back to PENDING so it can be re-attempted
        under a corrected sandbox/infra configuration (e.g. a timeout or
        threading bug that made a prior run's failure an infra artifact
        rather than an honest result). This is deliberately NOT part of the
        normal pending -> active -> matched|failed state machine — §3.5
        says a target that exhausts its budget is terminal, "not silently
        dropped" — so this method only accepts FAILED targets, always
        requires a reason, resets attempts back to 0 so the retry budget is
        fully restored, and records the reset as a ledger history event so
        the fact that this target was ever reopened (and why) stays
        auditable rather than looking like a first-try match."""
        matrix = self.read_matrix()
        row = self._find_target_row(matrix, target_id)
        if TargetStatus(row["status"]) != TargetStatus.FAILED:
            raise InvalidTransitionError(
                f"target {target_id} is {row['status']}, not failed; only a failed "
                "target can be reset for rerun"
            )
        row["status"] = TargetStatus.PENDING.value
        row["attempts"] = 0
        row["failure_reason"] = None
        self._write_versioned(self.matrix_path, matrix)

        ledger = self.read_ledger()
        self._append_ledger_event(
            ledger, "reset_failed_target_for_rerun", {"target_id": target_id, "reason": reason}
        )
        _write_json_atomic(self.ledger_path, ledger)
        return row

    def recover_orphaned_active_target(self, target_id: str, reason: str) -> dict:
        """Recovers a target stuck in ACTIVE with no process still running
        it — e.g. the orchestrator's host process was killed (SIGTERM/
        SIGKILL) rather than raising a Python exception, so run_target's
        own `except Exception` cleanup (which deactivates and marks
        failed) never got to run. Requires the ledger to actually agree
        this target is the active one, so it can't be used to silently
        yank a target that a *different*, still-running orchestrator
        legitimately owns. Resets to PENDING with attempts intact (unlike
        reset_failed_target_for_rerun, this isn't spending a retry budget
        cycle — the interrupted attempt honestly never finished)."""
        matrix = self.read_matrix()
        row = self._find_target_row(matrix, target_id)
        if TargetStatus(row["status"]) != TargetStatus.ACTIVE:
            raise InvalidTransitionError(
                f"target {target_id} is {row['status']}, not active; nothing to recover"
            )
        ledger = self.read_ledger()
        if ledger["active_target_id"] != target_id:
            raise SingleActiveTargetError(
                f"ledger's active target is {ledger['active_target_id']!r}, not {target_id!r}; "
                "refusing to recover a target the ledger doesn't agree is active"
            )
        row["status"] = TargetStatus.PENDING.value
        self._write_versioned(self.matrix_path, matrix)

        ledger["active_target_id"] = None
        self._append_ledger_event(
            ledger, "recover_orphaned_active_target", {"target_id": target_id, "reason": reason}
        )
        _write_json_atomic(self.ledger_path, ledger)
        return row

    def mark_target_superseded(self, target_id: str, superseded_by: str, reason: str) -> dict:
        """Marks a target as replaced by one or more corrected targets — the
        §3.13 case, where an ambiguous claim was split into two precise ones
        and the original row was deliberately left untouched because
        acceptance-rule immutability (§3.1) gives it no edit-in-place path.

        Why this exists (§3.18): gate 5's completion conjunction requires
        *all* matrix rows to be matched. An immutable superseded row can
        never become matched and can never be deleted, so before this
        method any paper that ever needed a target split or correction was
        structurally barred from V_complete forever. Superseding excludes
        the row from that conjunction; it does not touch the row's evidence.

        Nothing is deleted or rewritten: claim_text, acceptance_rule,
        attempts and failure_reason all stay exactly as they were, and the
        target keeps every run record, spec and evidence file it had. The
        only additions are the terminal status and a pointer to what
        replaced it. Same pattern as reset_failed_target_for_rerun /
        recover_orphaned_active_target (§3.9): reason-required, and
        recorded as a ledger history event so the supersession is auditable
        rather than looking like a row that simply stopped mattering.

        Only PENDING and FAILED targets may be superseded. ACTIVE is
        refused because a target being worked right now is owned by the
        orchestrator loop and superseding it would desync the ledger
        (gate 2). MATCHED is refused because a matched row's evidence is
        already cited in the report at its recorded location, and gate 5
        only enforces report coverage for matched rows — superseding one
        would quietly drop that citation out of the coverage check.
        """
        if not reason or not reason.strip():
            raise WorkspaceError("mark_target_superseded requires a non-empty reason")

        matrix = self.read_matrix()
        row = self._find_target_row(matrix, target_id)

        if target_id == superseded_by:
            raise WorkspaceError(f"target {target_id} cannot supersede itself")
        replacement = self._find_target_row(matrix, superseded_by)
        if TargetStatus(replacement["status"]) == TargetStatus.SUPERSEDED:
            raise WorkspaceError(
                f"replacement target {superseded_by} is itself superseded; "
                "point at the live target that actually replaced this row"
            )

        current = TargetStatus(row["status"])
        if current not in (TargetStatus.PENDING, TargetStatus.FAILED):
            raise InvalidTransitionError(
                f"target {target_id} is {current.value}; only a pending or failed "
                "target can be superseded"
            )

        row["status"] = TargetStatus.SUPERSEDED.value
        row["superseded_by"] = superseded_by
        row["superseded_reason"] = reason
        self._write_versioned(self.matrix_path, matrix)

        ledger = self.read_ledger()
        self._append_ledger_event(
            ledger,
            "mark_target_superseded",
            {"target_id": target_id, "superseded_by": superseded_by, "reason": reason},
        )
        _write_json_atomic(self.ledger_path, ledger)
        return row

    def set_report_location(self, target_id: str, location: str) -> dict:
        matrix = self.read_matrix()
        row = self._find_target_row(matrix, target_id)
        row["report_location"] = location
        self._write_versioned(self.matrix_path, matrix)
        return row

    # ------------------------------------------------------------ task ledger

    def read_ledger(self) -> dict:
        return _read_json(self.ledger_path)

    def _append_ledger_event(self, ledger: dict, event: str, detail: dict) -> None:
        ledger["history"].append({"ts": _now(), "event": event, "detail": detail})

    def record_review_event(self, event: str, subject: str, reason: str) -> None:
        """Ledger-audits a review outcome: "claim_flagged" (nothing is
        blocked) or "spec_rejected" (that spec is not used)."""
        ledger = self.read_ledger()
        self._append_ledger_event(ledger, event, {"subject": subject, "reason": reason})
        _write_json_atomic(self.ledger_path, ledger)

    def activate_target(self, target_id: str) -> dict:
        """Enforces §3.3 gate 2 at the data layer: refuses to activate a
        target while another is already active, and refuses to activate a
        target that is not currently pending."""
        matrix = self.read_matrix()
        row = self._find_target_row(matrix, target_id)
        if TargetStatus(row["status"]) != TargetStatus.PENDING:
            raise InvalidTransitionError(
                f"target {target_id} is {row['status']}, not pending; cannot activate"
            )

        ledger = self.read_ledger()
        if ledger["active_target_id"] is not None:
            raise SingleActiveTargetError(
                f"target {ledger['active_target_id']} is already active; "
                f"cannot activate {target_id} until it is resolved"
            )

        ledger["active_target_id"] = target_id
        self._append_ledger_event(ledger, "activate_target", {"target_id": target_id})
        _write_json_atomic(self.ledger_path, ledger)

        self.set_target_status(target_id, TargetStatus.ACTIVE)
        return ledger

    def deactivate_target(self, target_id: str) -> dict:
        """Clears the active target. Called after the target has been moved
        to matched/failed. Refuses to clear if target_id doesn't match the
        currently active target, to catch orchestrator bugs early."""
        ledger = self.read_ledger()
        if ledger["active_target_id"] != target_id:
            raise SingleActiveTargetError(
                f"cannot deactivate {target_id}: active target is "
                f"{ledger['active_target_id']!r}"
            )
        ledger["active_target_id"] = None
        self._append_ledger_event(ledger, "deactivate_target", {"target_id": target_id})
        _write_json_atomic(self.ledger_path, ledger)
        return ledger

    def add_open_question(self, question: str) -> dict:
        ledger = self.read_ledger()
        ledger["open_questions"].append(question)
        self._append_ledger_event(ledger, "add_open_question", {"question": question})
        _write_json_atomic(self.ledger_path, ledger)
        return ledger

    # --------------------------------------------------------------- gap log

    def append_gap_log_entry(
        self,
        target_id: str,
        question: str,
        assumption_made: str,
        how_tested: str,
        supporting_evidence: str,
    ) -> dict:
        """Append-only per §2.4/§3.4: reads the existing entry list, appends
        one new entry, and writes back — refusing if the write would drop or
        alter any previously recorded entry."""
        data = _read_json(self.gap_log_path) if self.gap_log_path.exists() else {"entries": []}
        before = list(data["entries"])
        entry = {
            "id": uuid.uuid4().hex[:12],
            "target_id": target_id,
            "question": question,
            "assumption_made": assumption_made,
            "how_tested": how_tested,
            "supporting_evidence": supporting_evidence,
            "ts": _now(),
        }
        after = before + [entry]
        self._assert_append_only(before, after, self.gap_log_path)
        _write_json_atomic(self.gap_log_path, {"entries": after})
        return entry

    def read_gap_log(self) -> list[dict]:
        if not self.gap_log_path.exists():
            return []
        return _read_json(self.gap_log_path)["entries"]

    @staticmethod
    def _assert_append_only(before: list, after: list, path: Path) -> None:
        if len(after) < len(before) or after[: len(before)] != before:
            raise AppendOnlyViolationError(
                f"{path} is append-only: existing entries were altered or removed"
            )

    # ------------------------------------------------------------------ spec

    def write_spec(self, target_id: str, content: str) -> Path:
        path = self.spec_dir / f"{target_id}.md"
        self._write_versioned(path, content)
        return path

    def read_spec(self, target_id: str) -> str:
        path = self.spec_dir / f"{target_id}.md"
        if not path.exists():
            raise NotFoundError(f"no spec for target {target_id}")
        return path.read_text()

    # ------------------------------------------------------------- paper assets

    def ingest_paper_asset(self, name: str, content: bytes) -> dict:
        """Write-once ingestion of a paper-provided figure/table. Refuses to
        overwrite an existing asset of the same name — paper_assets/ is never
        written to again once ingested."""
        path = self.paper_assets_dir / name
        if path.exists():
            raise AppendOnlyViolationError(f"paper asset already ingested: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return {"name": name, "path": str(path), "sha256": hash_bytes(content)}

    def paper_asset_inventory(self) -> dict[str, str]:
        """name -> sha256, for every ingested paper asset."""
        if not self.paper_assets_dir.exists():
            return {}
        return {
            p.name: hash_file(p)
            for p in sorted(self.paper_assets_dir.iterdir())
            if p.is_file()
        }

    # -------------------------------------------------------------- generated

    def write_generated_artifact(self, target_id: str, filename: str, content: bytes) -> dict:
        """Mutable per §2.4: the agent's own output, freely overwritable
        across attempts. Anti-hardcoding protection comes from gate 1
        hash-comparing this content against paper_assets, not from freezing
        this directory."""
        target_dir = self.generated_dir / target_id
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / filename
        path.write_bytes(content)
        return {"path": str(path), "sha256": hash_bytes(content)}

    def generated_artifacts(self, target_id: str) -> dict[str, str]:
        target_dir = self.generated_dir / target_id
        if not target_dir.exists():
            return {}
        return {
            str(p.relative_to(target_dir)): hash_file(p)
            for p in sorted(target_dir.rglob("*"))
            if p.is_file()
        }

    # ------------------------------------------------------------------ runs

    def record_run(self, target_id: str, run_record: dict) -> Path:
        """Append-only per §3.1/§3.5: every attempt (including failed and
        superseded ones) gets its own file, keyed by a fresh run id, and is
        never deleted or overwritten."""
        run_id = run_record.get("run_id") or uuid.uuid4().hex
        path = self.runs_dir / f"{target_id}__{run_id}.json"
        if path.exists():
            raise AppendOnlyViolationError(f"run record already exists: {path.name}")
        record = dict(run_record)
        record["run_id"] = run_id
        record["target_id"] = target_id
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(path, record)
        self._append_run_chain_entry(path.name, hash_file(path))
        return path

    def read_runs(self, target_id: str) -> list[dict]:
        return [
            _read_json(p)
            for p in sorted(self.runs_dir.glob(f"{target_id}__*.json"))
            if p.name != RUN_CHAIN_FILENAME
        ]

    # ------------------------------------------------------- run hash chain

    @property
    def run_chain_path(self) -> Path:
        return self.runs_dir / RUN_CHAIN_FILENAME

    @staticmethod
    def chain_entry_hash(
        seq: int, filename: str, record_hash: str, prev_entry_hash: str
    ) -> str:
        """Links an entry to its predecessor. Recomputable by anyone holding
        the run files, which is what makes a removed or edited record
        detectable rather than merely disallowed-by-convention (§3.20 A11)."""
        payload = json.dumps(
            {
                "seq": seq,
                "filename": filename,
                "record_hash": record_hash,
                "prev_entry_hash": prev_entry_hash,
            },
            sort_keys=True,
        ).encode()
        return hash_bytes(payload)

    def read_run_chain(self) -> dict | None:
        """None means no chain has ever been established for this workspace —
        distinct from an empty chain, which attests that no runs happened."""
        if not self.run_chain_path.exists():
            return None
        return _read_json(self.run_chain_path)

    def _anchor_chain_head(self, head: str, seq: int) -> None:
        """Writes the chain head into the task ledger too. Rebuilding a
        forged chain now has to stay consistent with a second, separately
        versioned file — it does not make tampering impossible (§3.21), it
        makes a surgical single-file deletion detectable in two places."""
        if not self.ledger_path.exists():
            return
        ledger = self.read_ledger()
        self._append_ledger_event(ledger, "run_chain_head", {"head": head, "seq": seq})
        _write_json_atomic(self.ledger_path, ledger)

    def _append_run_chain_entry(self, filename: str, record_hash: str) -> dict:
        chain = self.read_run_chain()
        if chain is None:
            chain = {"genesis": _now(), "genesis_reason": None, "entries": [], "head": ""}
        seq = len(chain["entries"])
        prev = chain["head"]
        entry = {
            "seq": seq,
            "filename": filename,
            "record_hash": record_hash,
            "prev_entry_hash": prev,
            "ts": _now(),
        }
        entry["entry_hash"] = self.chain_entry_hash(seq, filename, record_hash, prev)
        chain["entries"].append(entry)
        chain["head"] = entry["entry_hash"]
        self.run_chain_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(self.run_chain_path, chain)
        self._anchor_chain_head(chain["head"], seq)
        return entry

    def initialize_run_chain(self, reason: str) -> dict:
        """Establishes a chain over run records that predate it (workspaces
        written before §3.21). Reason-required and ledger-audited, matching
        mark_target_superseded / reset_failed_target_for_rerun. Refuses to
        re-initialize, so it can never be used to launder a break: a chain
        that fails verification stays failed.

        Honest limit, stated because it would otherwise be assumed away: a
        retroactive chain attests to the run records that exist *at genesis*
        and to everything appended after it. It cannot attest that nothing
        was already removed beforehand."""
        if not reason or not reason.strip():
            raise WorkspaceError("initialize_run_chain requires a non-empty reason")
        if self.read_run_chain() is not None:
            raise AppendOnlyViolationError(
                "a run chain already exists for this workspace; it cannot be "
                "re-initialized (that would erase the break it is meant to expose)"
            )
        existing = sorted(
            p for p in self.runs_dir.glob("*.json") if p.name != RUN_CHAIN_FILENAME
        ) if self.runs_dir.exists() else []
        chain = {"genesis": _now(), "genesis_reason": reason.strip(), "entries": [], "head": ""}
        self.run_chain_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(self.run_chain_path, chain)
        for path in existing:
            self._append_run_chain_entry(path.name, hash_file(path))
        if self.ledger_path.exists():
            ledger = self.read_ledger()
            self._append_ledger_event(
                ledger,
                "initialize_run_chain",
                {"reason": reason.strip(), "backfilled_records": len(existing)},
            )
            _write_json_atomic(self.ledger_path, ledger)
        return self.read_run_chain()

    def verify_run_chain(self) -> list[dict]:
        """Returns the problems found, empty if the history is intact. Split
        out from gate 6 so it is independently callable and unit-testable
        like the other five (§3.3)."""
        chain = self.read_run_chain()
        on_disk = {
            p.name: p
            for p in (self.runs_dir.glob("*.json") if self.runs_dir.exists() else [])
            if p.name != RUN_CHAIN_FILENAME
        }
        if chain is None:
            if not on_disk:
                return []
            return [
                {
                    "kind": "no_chain",
                    "detail": f"{len(on_disk)} run records exist with no hash chain; "
                    "call initialize_run_chain(reason) to establish one",
                }
            ]

        problems: list[dict] = []
        prev = ""
        chained: set[str] = set()
        for i, entry in enumerate(chain["entries"]):
            expected = self.chain_entry_hash(
                entry["seq"], entry["filename"], entry["record_hash"], entry["prev_entry_hash"]
            )
            if entry["seq"] != i or entry["prev_entry_hash"] != prev or entry["entry_hash"] != expected:
                problems.append(
                    {"kind": "broken_link", "filename": entry["filename"],
                     "detail": f"chain entry {i} does not link to its predecessor"}
                )
            prev = entry["entry_hash"]
            chained.add(entry["filename"])
            path = on_disk.get(entry["filename"])
            if path is None:
                problems.append(
                    {"kind": "missing_record", "filename": entry["filename"],
                     "detail": "a chained run record has been deleted from artifacts/runs/"}
                )
            elif hash_file(path) != entry["record_hash"]:
                problems.append(
                    {"kind": "modified_record", "filename": entry["filename"],
                     "detail": "a chained run record's contents no longer match its recorded hash"}
                )
        if chain["head"] != prev:
            problems.append({"kind": "broken_link", "filename": None,
                             "detail": "chain head does not match the last entry"})
        for name in sorted(set(on_disk) - chained):
            problems.append(
                {"kind": "unchained_record", "filename": name,
                 "detail": "a run record exists that was never entered into the chain"}
            )
        if self.ledger_path.exists():
            # Every head this workspace ever committed to the ledger must
            # still be a prefix-hash of the current chain, in order. Checking
            # only the *latest* anchor would be worthless: an attacker who
            # deletes a record and rebuilds the chain re-anchors as they go,
            # so the last anchor always agrees with the forgery. It is the
            # abandoned intermediate heads that expose the rewrite.
            hashes = [e["entry_hash"] for e in chain["entries"]]
            position = {h: i for i, h in enumerate(hashes)}
            seen = -1
            for anchor in (
                e for e in self.read_ledger()["history"] if e["event"] == "run_chain_head"
            ):
                head = anchor["detail"]["head"]
                index = position.get(head)
                if index is None or index <= seen:
                    problems.append(
                        {"kind": "head_mismatch", "filename": None,
                         "detail": "a chain head previously anchored in the task ledger is "
                         "not in the current chain; the run history has been rewritten"}
                    )
                    break
                seen = index
        return problems

    # ----------------------------------------------------------- provenance

    def write_evidence_bundle(self, target_id: str, bundle: dict) -> Path:
        """Write-once per §3.1/§3.2: one provenance+comparison record per
        matched target (E_j minus the run record, which lives in runs/, and
        minus report_location, which lives in the matrix row). Refuses to
        overwrite — a later edit cannot silently swap what's behind an
        already-accepted claim."""
        path = self.provenance_dir / f"{target_id}.json"
        if path.exists():
            raise AppendOnlyViolationError(
                f"provenance record already exists for {target_id}; it is immutable"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(path, bundle)
        return path

    def read_evidence_bundle(self, target_id: str) -> dict | None:
        path = self.provenance_dir / f"{target_id}.json"
        if not path.exists():
            return None
        return _read_json(path)

    # ---------------------------------------------------------------- report

    def read_report(self) -> str:
        if not self.report_path.exists():
            return ""
        return self.report_path.read_text()

    def write_report(self, content: str) -> Path:
        self._write_versioned(self.report_path, content)
        return self.report_path

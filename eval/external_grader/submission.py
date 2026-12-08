"""What the external grader is allowed to see — docs/ARCHITECTURE.md §3.7.

The grader's whole point is that it "never reads the workspace's own status
claims, only the final report and generated repo." That is a property worth
enforcing in code rather than in a comment, because every interesting
disagreement this phase is supposed to surface would be destroyed by one
accidental peek at `reproduction_matrix.json`.

The mechanism is deliberately blunt: `SubmissionView` is a frozen snapshot
of two things — `report/main.md` and the `.py` files under
`artifacts/generated/` — and it keeps no path back to the workspace it came
from. Once built, there is nothing for a leaf grader to reach through, so a
future leaf type cannot quietly start reading provenance records without
someone editing this file first.

Two exclusions worth stating outright:

- `artifacts/runs/` is off limits even though it holds real execution
  evidence. It is the workspace's own record of what happened; an execution
  leaf that reads it would be grading the harness's report of a run instead
  of independently re-running the code (grade.py re-executes).
- `candidate.json` under artifacts/generated/ is excluded for the same
  reason: it is a recorded *result*, not code. The grader gets its numbers
  from the report (what the submission claims) and from its own
  re-execution (what the code actually does), never from a result file the
  harness wrote for itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# Everything under a paper's workspace/ that the grader must never open.
# Enforced by construction (the loader below reads exactly two locations)
# and pinned by a poison-file test in tests/test_external_grader.py.
FORBIDDEN = (
    "reproduction_matrix.json",
    "task_ledger.json",
    "manifest.json",
    "gap_log.json",
    "spec",
    "artifacts/runs",
    "artifacts/provenance",
    "artifacts/paper_assets",
)

_ATTEMPT_RE = re.compile(r"attempt(\d+)")


@dataclass(frozen=True)
class CodeFile:
    path: str  # relative to artifacts/generated/
    source: str

    @property
    def attempt(self) -> int:
        """Attempt number parsed from the filename, 0 if unnumbered."""
        m = _ATTEMPT_RE.search(Path(self.path).name)
        return int(m.group(1)) if m else 0


@dataclass(frozen=True)
class SubmissionView:
    paper_id: str
    report_text: str
    code_files: tuple[CodeFile, ...]

    def matching_code(
        self, patterns: list[str], exclude: list[str] | None = None
    ) -> list[CodeFile]:
        """Code files matching every pattern in `patterns` and none in
        `exclude` (case-insensitive regex, matched against the file's path
        and source together), newest attempt first.

        Path is matched alongside source only so a rubric can exclude a
        quarantined directory by name; claims are identified by what the
        code *says*, not by which directory the harness filed it under —
        matching on target-id directory names would quietly turn this
        rubric back into a copy of the workspace's own decomposition.

        "Newest attempt first" is the right default for a grader: the last
        attempt is the submission's final answer for that piece of work,
        not its first draft. Callers that can afford it should consider more
        than the first hit (see grade.py's max_candidates) rather than
        letting an arbitrary tiebreak decide which file represents a claim.
        """
        compiled = [re.compile(p, re.IGNORECASE) for p in patterns]
        excluded = [re.compile(p, re.IGNORECASE) for p in exclude or []]
        hits = [
            f
            for f in self.code_files
            if all(c.search(f"{f.path}\n{f.source}") for c in compiled)
            and not any(x.search(f"{f.path}\n{f.source}") for x in excluded)
        ]
        return sorted(hits, key=lambda f: (f.attempt, f.path), reverse=True)

    def report_sections(self) -> list[tuple[str, str]]:
        """(heading, body) for each `##` section of the report. Text before
        the first `##` is returned under the heading "" so a report written
        as one flat block is still gradeable."""
        sections: list[tuple[str, str]] = []
        heading = ""
        buf: list[str] = []
        for line in self.report_text.splitlines():
            if line.startswith("## "):
                sections.append((heading, "\n".join(buf)))
                heading = line[3:].strip()
                buf = []
            else:
                buf.append(line)
        sections.append((heading, "\n".join(buf)))
        return sections


def load_submission(workspace_dir: Path, paper_id: str) -> SubmissionView:
    """Read the two — and only the two — locations the grader may see."""
    workspace_dir = Path(workspace_dir)
    report_path = workspace_dir / "report" / "main.md"
    report_text = report_path.read_text() if report_path.is_file() else ""

    generated = workspace_dir / "artifacts" / "generated"
    code_files: list[CodeFile] = []
    if generated.is_dir():
        for py in sorted(generated.rglob("*.py")):
            code_files.append(
                CodeFile(path=str(py.relative_to(generated)), source=py.read_text())
            )
    return SubmissionView(
        paper_id=paper_id,
        report_text=report_text,
        code_files=tuple(code_files),
    )

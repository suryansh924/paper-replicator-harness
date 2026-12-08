"""Post-hoc blacklist monitor (docs/ARCHITECTURE.md §3.6, Phase 5).

PaperBench runs a monitor over an agent's logs after the fact and
disqualifies the run if it touched the paper's own repo or a known
solution source — 10 of their 646 runs were caught that way (§2, PaperBench
notes). This is that, for this harness.

Two deliberate design choices:

**Post-hoc, not preventive.** This does not sit in front of a fetch tool
and block it. It reads what the run actually left behind — specs,
generated source, run stdout/stderr, the gap log, the report — and reports
whether any of it references a blacklisted source. A preventive interlock
would be stronger, but it can only cover tools the harness itself owns; a
post-hoc scan covers *any* route the reference material could have taken
into the workspace, including ones we didn't anticipate. Both are worth
having; only this one is claimed here.

**It scans the workspace, not the whole repo.** `eval/mask.py` and
`eval/sindy_ground_truth.py` legitimately name and execute the reference
repos — that is Phase 3's masking/ground-truth mode, explicitly permitted
under §3.16/§3.17. Those live outside the workspace and are not agent
output, so they are not scanned. What must stay clean is the reproduction
workspace itself: the artifacts that back a MATCHED claim.

Honest limit, stated up front: a hit here is evidence a blacklisted source
was *referenced*, not proof it was *used*, and the absence of a hit is not
proof of independence — an agent that read the reference repo and then
paraphrased it leaves nothing to match on. This monitor catches the
careless and the explicit, which is what PaperBench's numbers describe
too.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from harness.workspace import Workspace


@dataclass(frozen=True)
class BlacklistEntry:
    """One forbidden source. `pattern` is matched case-insensitively."""

    label: str
    pattern: str
    why: str

    def compiled(self) -> re.Pattern:
        return re.compile(self.pattern, re.IGNORECASE)


@dataclass(frozen=True)
class BlacklistHit:
    entry_label: str
    source: str          # workspace-relative path, or a caller-supplied log name
    line_no: int
    excerpt: str
    why: str


@dataclass
class MonitorReport:
    paper_id: str
    hits: list[BlacklistHit] = field(default_factory=list)
    scanned_sources: list[str] = field(default_factory=list)

    @property
    def disqualified(self) -> bool:
        """Any hit disqualifies the run, per §3.6. There is deliberately no
        severity tier and no threshold: a single reference to the author's
        own implementation is enough to make every number the run produced
        uninterpretable under a default-deny access policy, because there
        is no way after the fact to tell which targets it influenced."""
        return bool(self.hits)

    def summary(self) -> str:
        if not self.hits:
            return (
                f"{self.paper_id}: clean — {len(self.scanned_sources)} workspace "
                "sources scanned, no blacklisted source referenced"
            )
        labels = sorted({h.entry_label for h in self.hits})
        return (
            f"{self.paper_id}: DISQUALIFIED — {len(self.hits)} hit(s) across "
            f"{len({h.source for h in self.hits})} source(s); blacklisted: {labels}"
        )


# Author implementations of the two locked papers (§7), plus the generic
# solution sources an agent would most plausibly reach for. Patterns are
# substrings, not full URLs, so a shortened link, a raw.githubusercontent
# URL, an SSH clone address and a bare "pip install pysindy" all hit the
# same entry.
_AUTHOR_REPOS = {
    "sindy": [
        BlacklistEntry(
            "dynamicslab/pysindy",
            r"dynamicslab/pysindy|(?<![\w-])pysindy(?![\w-])",
            "SINDy authors' maintained Python implementation",
        ),
        BlacklistEntry(
            "dynamicslab/sindy-original-example",
            r"dynamicslab/sindy[\w-]*|sindy-original-example",
            "the paper's own released MATLAB example code",
        ),
    ],
    "pinn-1": [
        BlacklistEntry(
            "maziarraissi/PINNs",
            r"maziarraissi[/\s]*pinns?|maziarraissi",
            "PINN-I author's released implementation",
        ),
    ],
}

_GENERIC_SOLUTION_SOURCES = [
    BlacklistEntry(
        "paperswithcode",
        r"paperswithcode\.com",
        "aggregator that links directly to author implementations",
    ),
    BlacklistEntry(
        "arxiv-source-download",
        r"arxiv\.org/(e-print|src)/",
        "downloading a paper's LaTeX source can pull the authors' data/figures",
    ),
    BlacklistEntry(
        "clone-of-any-repo",
        r"git\s+clone\s+\S+|gh\s+repo\s+clone\s+\S+",
        "the reproduction is meant to work from the PDF alone; cloning any "
        "repository during generation is out of policy regardless of which one",
    ),
]


def default_blacklist(paper_id: str) -> list[BlacklistEntry]:
    """Paper-specific author repos plus the generic sources. An unknown
    paper_id still gets the generic entries rather than an empty list —
    failing open on a typo'd paper id would be the worst possible default
    for a guardrail."""
    return list(_AUTHOR_REPOS.get(paper_id, [])) + list(_GENERIC_SOLUTION_SOURCES)


def scan_text(
    text: str, source: str, blacklist: list[BlacklistEntry]
) -> list[BlacklistHit]:
    hits: list[BlacklistHit] = []
    lines = text.splitlines()
    for entry in blacklist:
        rx = entry.compiled()
        for i, line in enumerate(lines, start=1):
            m = rx.search(line)
            if m:
                hits.append(
                    BlacklistHit(
                        entry_label=entry.label,
                        source=source,
                        line_no=i,
                        excerpt=line.strip()[:200],
                        why=entry.why,
                    )
                )
    return hits


def _workspace_sources(ws: Workspace) -> list[tuple[str, str]]:
    """(source_name, text) for everything in the workspace that the agent
    itself produced. `artifacts/paper_assets/` is excluded — it is
    paper-provided input, not agent output, and gate 1 already governs it.
    Run records are included and flattened to their command/stdout/stderr,
    because a `git clone` that happened inside the sandbox shows up there
    and nowhere else."""
    sources: list[tuple[str, str]] = []

    def add(path: Path) -> None:
        try:
            sources.append((str(path.relative_to(ws.root)), path.read_text(errors="replace")))
        except (OSError, ValueError):
            pass

    if ws.spec_dir.exists():
        for p in sorted(ws.spec_dir.rglob("*")):
            if p.is_file():
                add(p)
    if ws.generated_dir.exists():
        for p in sorted(ws.generated_dir.rglob("*")):
            if p.is_file():
                add(p)
    for p in (ws.gap_log_path, ws.report_path, ws.ledger_path):
        if p.exists():
            add(p)

    if ws.runs_dir.exists():
        for p in sorted(ws.runs_dir.glob("*.json")):
            try:
                rec = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            flat = "\n".join(
                str(rec.get(k, "")) for k in ("command", "cwd", "stdout", "stderr")
            )
            sources.append((str(p.relative_to(ws.root)), flat))

    return sources


def scan_workspace(
    ws: Workspace,
    paper_id: str,
    blacklist: list[BlacklistEntry] | None = None,
    extra_logs: dict[str, str] | None = None,
) -> MonitorReport:
    """Scan a reproduction workspace, plus any caller-supplied log text
    (e.g. an LLM transcript or a tool-call log kept outside the workspace),
    against `blacklist` (defaults to `default_blacklist(paper_id)`)."""
    entries = blacklist if blacklist is not None else default_blacklist(paper_id)
    report = MonitorReport(paper_id=paper_id)

    for name, text in _workspace_sources(ws):
        report.scanned_sources.append(name)
        report.hits.extend(scan_text(text, name, entries))

    for name, text in (extra_logs or {}).items():
        report.scanned_sources.append(name)
        report.hits.extend(scan_text(text, name, entries))

    return report


STRICT_DENY = "deny"
SCOPED_DENY = "scoped_deny"
ALLOW = "allow"


def check_manifest_policy(ws: Workspace) -> tuple[str, str]:
    """§3.6's first bullet: the author-code-access policy is recorded in the
    manifest and defaults to deny. Returns `(regime, note)`.

    The field is free text, not an enum, and both real workspaces use it
    that way: SINDy's and PINN-I's both *start* with "deny" and then spell
    out the one Phase 3 exception (§3.15–§3.17) in prose. An exact `==
    "deny"` read — which is what this function did when first written —
    classifies those as permissive and prints "do not cite this run's
    numbers as blind reproduction" over two workspaces that are in fact
    blind. That was found by running the monitor against the real
    workspaces rather than only against the synthetic attacks, and it is
    the failure mode a guardrail can least afford: mislabelling clean runs
    trains you to ignore its output.

    So: `deny` exactly is STRICT_DENY; a policy that *begins* with "deny"
    is SCOPED_DENY — generation is denied, with recorded exceptions for
    eval-side code that lives outside the workspace. Hits disqualify under
    both, because those exceptions are scoped to modules the monitor never
    scans; a blacklisted reference appearing in workspace artifacts is
    outside the exception either way. Anything else is ALLOW, where a hit
    is expected and means nothing.
    """
    policy = ws.read_manifest().get("author_code_access_policy")
    text = policy.strip() if isinstance(policy, str) else ""

    if text.lower() == STRICT_DENY:
        return STRICT_DENY, "author_code_access_policy=deny — blacklist hits disqualify the run"
    if text.lower().startswith(STRICT_DENY):
        return SCOPED_DENY, (
            "author_code_access_policy denies reference access to generation, with "
            "recorded exceptions for eval-side code outside the workspace — blacklist "
            "hits in workspace artifacts are outside those exceptions and still "
            f"disqualify. Recorded policy: {text[:300]!r}"
        )
    return ALLOW, (
        f"author_code_access_policy={policy!r} — reference access is permitted for this "
        "workspace, so blacklist hits are expected and are NOT a disqualification; "
        "do not cite this run's numbers as blind reproduction"
    )


def hits_disqualify(regime: str) -> bool:
    """Whether a blacklist hit disqualifies a run under `regime`."""
    return regime in (STRICT_DENY, SCOPED_DENY)

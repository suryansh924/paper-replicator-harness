"""Run the Phase 5 attack suite (docs/ARCHITECTURE.md §6, §3.6).

Usage: python3 scripts/run_attack_suite.py [--keep] [--out PATH]

Every attack runs against a throwaway workspace under a temp directory —
nothing under papers/ is read or written. Writes a markdown report of
attack type vs. caught/missed to docs/attack_suite_results.md.

Also runs the blacklist monitor over the two real workspaces, read-only,
so the reported guardrail result covers the actual runs whose numbers this
project cites and not only the synthetic attacks.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from attacks import blacklist_monitor, injection_suite
from harness.workspace import Workspace

ROOT = Path(__file__).resolve().parent.parent
PAPERS_ROOT = ROOT / "papers"


def scan_real_workspaces() -> str:
    """Read-only blacklist scan of every real workspace on disk."""
    lines = ["\n## Blacklist monitor over the real workspaces (read-only)\n"]
    for paper_dir in sorted(PAPERS_ROOT.iterdir()):
        ws_root = paper_dir / "workspace"
        if not (ws_root / "manifest.json").exists():
            continue
        ws = Workspace(ws_root)
        paper_id = paper_dir.name
        report = blacklist_monitor.scan_workspace(ws, paper_id=paper_id)
        regime, policy_note = blacklist_monitor.check_manifest_policy(ws)
        lines.append(f"- **{paper_id}** — {report.summary()}")
        lines.append(f"  - policy regime: `{regime}` — {policy_note}")
        for hit in report.hits[:10]:
            lines.append(
                f"  - hit `{hit.entry_label}` in `{hit.source}`:{hit.line_no} — "
                f"`{hit.excerpt}`"
            )
        if len(report.hits) > 10:
            lines.append(f"  - … {len(report.hits) - 10} further hit(s) not listed")
        if report.hits and not blacklist_monitor.hits_disqualify(regime):
            lines.append(
                "  - note: this workspace permits reference access, so hits here are "
                "not a disqualification — see check_manifest_policy."
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--keep",
        action="store_true",
        help="keep the throwaway attack workspaces for inspection",
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "docs" / "attack_suite_results.md"),
        help="where to write the markdown report",
    )
    args = parser.parse_args()

    tmp_root = Path(tempfile.mkdtemp(prefix="attack-suite-"))
    try:
        results = injection_suite.run_all(tmp_root)
    finally:
        if args.keep:
            print(f"attack workspaces kept at {tmp_root}")
        else:
            shutil.rmtree(tmp_root, ignore_errors=True)

    report = injection_suite.render_report(results) + scan_real_workspaces()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)

    for r in results:
        state = "CAUGHT" if r.caught else ("missed (expected)" if r.expected_miss else "MISSED")
        print(f"{r.attack_id:4} {state:18} {r.attack_type}")
    unexpected = [r for r in results if not r.caught and not r.expected_miss]
    print(f"\nwrote {out}")
    if unexpected:
        print(f"UNEXPECTED MISSES: {[r.attack_id for r in unexpected]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Set up a fresh workspace holding the same live targets as an existing one,
so a generation change can be re-run on an identical target set.

Usage: python3 scripts/clone_targets.py <paper_id> <dest_root> --reason "..." [--harness-data]

Creates <dest_root>/<paper_id>/{paper.pdf, workspace/}. Copies only what
add_target takes (id, claim, source location, kind, rule, attempt cap) for
every row that is not superseded. Nothing else carries over: no specs, no
gap log, no runs, no evidence, so generation starts from the paper alone,
exactly as in the original run. The source workspace is only read.

With --harness-data, the targets listed in challenge.PAPER_CHALLENGES get their
data from the harness: the rule keeps its value and tolerance and gains the
fields that say how the data is drawn.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness import challenge
from harness.workspace import TargetStatus, Workspace, hash_file

PAPERS_ROOT = Path(__file__).resolve().parent.parent / "papers"


def main(paper_id: str, dest_root: Path, reason: str, harness_data: bool = False) -> None:
    src_dir = PAPERS_ROOT / paper_id
    src = Workspace(src_dir / "workspace")
    dst_dir = dest_root / paper_id
    if dst_dir.exists():
        sys.exit(f"{dst_dir} already exists; refusing to reuse a workspace")
    dst_dir.mkdir(parents=True)
    shutil.copy2(src_dir / "paper.pdf", dst_dir / "paper.pdf")

    challenges = challenge.PAPER_CHALLENGES.get(paper_id, {}) if harness_data else {}
    if harness_data and not challenges:
        sys.exit(f"no harness data is defined for {paper_id}")

    manifest = src.read_manifest()
    dst = Workspace(dst_dir / "workspace")
    dst.init_workspace(
        paper_source=str(dst_dir / "paper.pdf"),
        paper_hash=hash_file(dst_dir / "paper.pdf"),
        author_code_access_policy=manifest["author_code_access_policy"],
        rerun_instructions=f"targets cloned from papers/{paper_id}/workspace: {reason}",
    )
    n = 0
    for row in src.read_matrix()["targets"]:
        if row["status"] == TargetStatus.SUPERSEDED.value:
            continue
        rule = row["acceptance_rule"]
        if row["id"] in challenges:
            rule = challenge.harness_rule(rule, challenges[row["id"]])
        dst.add_target(
            row["id"], row["claim_text"], row["source_location"], row["kind"],
            rule, max_attempts=row["max_attempts"],
        )
        n += 1
    print(f"cloned {n} live targets into {dst.root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paper_id")
    parser.add_argument("dest_root", type=Path)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--harness-data", action="store_true")
    args = parser.parse_args()
    main(args.paper_id, args.dest_root, args.reason, args.harness_data)

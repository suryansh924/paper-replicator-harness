"""Set up a fresh workspace holding the same live targets as an existing one,
so a generation change can be re-run on an identical target set.

Usage: python3 scripts/clone_targets.py <paper_id> <dest_root> --reason "..."

Creates <dest_root>/<paper_id>/{paper.pdf, workspace/}. Copies only what
add_target takes (id, claim, source location, kind, rule, attempt cap) for
every row that is not superseded. Nothing else carries over: no specs, no
gap log, no runs, no evidence, so generation starts from the paper alone,
exactly as in the original run. The source workspace is only read.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.workspace import TargetStatus, Workspace, hash_file

PAPERS_ROOT = Path(__file__).resolve().parent.parent / "papers"


def main(paper_id: str, dest_root: Path, reason: str) -> None:
    src_dir = PAPERS_ROOT / paper_id
    src = Workspace(src_dir / "workspace")
    dst_dir = dest_root / paper_id
    if dst_dir.exists():
        sys.exit(f"{dst_dir} already exists; refusing to reuse a workspace")
    dst_dir.mkdir(parents=True)
    shutil.copy2(src_dir / "paper.pdf", dst_dir / "paper.pdf")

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
        dst.add_target(
            row["id"], row["claim_text"], row["source_location"], row["kind"],
            row["acceptance_rule"], max_attempts=row["max_attempts"],
        )
        n += 1
    print(f"cloned {n} live targets into {dst.root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paper_id")
    parser.add_argument("dest_root", type=Path)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    main(args.paper_id, args.dest_root, args.reason)

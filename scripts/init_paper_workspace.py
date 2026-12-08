"""Bootstrap a paper's workspace: manifest + target extraction (§3.4 step 1).

Usage: python3 scripts/init_paper_workspace.py <paper_id>

Idempotent: re-running after the manifest already exists just leaves it in
place (manifest.json is versioned, not recreated) and skips extraction if
reproduction_matrix.json already has rows, so repeated runs don't spam
duplicate targets or burn extra LLM calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.generation.target_extraction import extract_and_register
from harness.workspace import Workspace, hash_file

PAPERS_ROOT = Path(__file__).resolve().parent.parent / "papers"


def main(paper_id: str, papers_root: Path = PAPERS_ROOT) -> None:
    paper_dir = papers_root / paper_id
    pdf_path = paper_dir / "paper.pdf"
    if not pdf_path.exists():
        raise SystemExit(f"no paper.pdf at {pdf_path}")

    ws = Workspace(paper_dir / "workspace")
    if not ws.manifest_path.exists():
        ws.init_workspace(
            paper_source=f"papers/{paper_id}/paper.pdf",
            paper_hash=hash_file(pdf_path),
            author_code_access_policy="deny",
        )
        print(f"initialized workspace at {ws.root}")
    else:
        print(f"workspace already initialized at {ws.root}")

    matrix = ws.read_matrix()
    if matrix["targets"]:
        print(f"reproduction_matrix.json already has {len(matrix['targets'])} targets; skipping extraction")
        return

    rows = extract_and_register(pdf_path, ws)
    flagged = [e["detail"] for e in ws.read_ledger()["history"] if e["event"] == "claim_flagged"]
    if flagged:
        print(f"{len(flagged)} claims FLAGGED by review (still registered; check these, the review can be wrong):")
        for d in flagged:
            print(f"  - {d['subject']}\n    reason: {d['reason']}")
    print(f"registered {len(rows)} leaf targets:")
    for row in rows:
        print(f"  [{row['kind']:>14}] {row['id']}: {row['claim_text']}")


if __name__ == "__main__":
    args = sys.argv[1:]
    root = PAPERS_ROOT
    if len(args) == 3 and args[1] == "--papers-root":
        root = Path(args[2])
        args = args[:1]
    if len(args) != 1:
        raise SystemExit("usage: init_paper_workspace.py <paper_id> [--papers-root DIR]")
    main(args[0], root)

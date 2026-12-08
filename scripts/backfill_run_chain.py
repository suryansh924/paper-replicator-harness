"""Establish the §3.21 run hash chain over workspaces written before it.

Run once per workspace. Deliberately explicit rather than automatic: a
chain that silently created itself on first access would also silently
re-create itself after an attacker deleted it, which is the one thing
`initialize_run_chain` refuses to do.

The genesis reason recorded on each chain states the limit in the artifact
itself — a retroactive chain attests to the records present at genesis and
to every record appended afterwards. It cannot attest that nothing was
removed before that point. For these two workspaces the independent
support for that is §3.20's monitor pass and the fact that every matched
target's evidence bundle still hash-verifies against its implementation
(gate 4), not the chain.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness import gates  # noqa: E402
from harness.workspace import Workspace  # noqa: E402

REASON = (
    "Backfilled 2026-08-31 when the run hash chain was introduced (§3.21, closing "
    "attack A11). These records predate the chain; genesis attests to the records "
    "present at this point and to everything appended after it, not to the absence "
    "of removals before it."
)


def main(paths: list[str]) -> int:
    failed = False
    for path in paths:
        ws = Workspace(path)
        before = gates.run_history_integrity_check(ws)
        if ws.read_run_chain() is not None:
            print(f"{path}: chain already exists — skipping (gate 6: {before.passed})")
            continue
        chain = ws.initialize_run_chain(reason=REASON)
        after = gates.run_history_integrity_check(ws)
        print(f"{path}: chained {len(chain['entries'])} run records")
        print(f"  gate 6 before: {before.passed} — {before.reason}")
        print(f"  gate 6 after:  {after.passed} — {after.reason}")
        failed |= not after.passed
    return 1 if failed else 0


if __name__ == "__main__":
    args = sys.argv[1:] or ["papers/sindy/workspace", "papers/pinn-1/workspace"]
    raise SystemExit(main(args))

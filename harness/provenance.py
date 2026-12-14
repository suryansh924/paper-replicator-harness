"""Which code and which prompts were in force when a run record was written.

The model and its token use come from the generator (codegen.make_generator);
this module supplies the other half, so a number can be traced to the exact
prompt text that produced it and a prompt freeze can be checked after the fact.
"""

from __future__ import annotations

import functools
import subprocess
from pathlib import Path

from harness.workspace import hash_bytes

ROOT = Path(__file__).resolve().parent.parent
PROMPT_DIR = "harness/generation"  # every prompt the pipeline sends lives here


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


@functools.lru_cache(maxsize=1)
def code_state() -> dict:
    """Read once per process, which is also when the prompts were imported.
    The git fields are None outside a git checkout."""
    files = sorted((ROOT / PROMPT_DIR).glob("*.py"))
    dirty = _git("status", "--porcelain", "--", PROMPT_DIR)
    return {
        "code_commit": _git("rev-parse", "HEAD"),
        "prompt_commit": _git("log", "-1", "--format=%H", "--", PROMPT_DIR),
        "prompts_dirty": None if dirty is None else bool(dirty),
        "prompt_sha256": hash_bytes(b"".join(p.read_bytes() for p in files)),
    }

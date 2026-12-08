"""Subprocess sandbox + run recorder — §3.1's R_j (run record) and the
execution half of the §3.5 loop.

Deliberately just `subprocess` + `resource` + a timeout, per the project rule:
"subprocess + timeout + resource limits to start. Do not reach for Docker
until the subprocess version works and there's time budget left."
"""

from __future__ import annotations

import os
import platform
import resource
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from harness.workspace import hash_file

_OUTPUT_CAP = 100_000  # chars; long enough for diagnosis, short enough to keep run records small


@dataclass
class ResourceLimits:
    cpu_seconds: int = 30
    memory_bytes: int = 1 << 30  # 1 GiB
    max_output_files: int = 64


def _apply_limits(limits: ResourceLimits):
    """Returned as a preexec_fn; runs in the forked child before exec.

    RLIMIT_AS is skipped on macOS: dyld/libSystem reserve well over a
    gigabyte of address space before a child process even starts running,
    so any RLIMIT_AS low enough to be a useful memory cap makes every
    subprocess launch fail immediately, before it can be timed out or
    diagnosed. CPU-time limiting plus the wall-clock `timeout` on
    subprocess.run is the effective guard on this platform.
    """

    def _set() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (limits.cpu_seconds, limits.cpu_seconds))
        if platform.system() != "Darwin":
            resource.setrlimit(resource.RLIMIT_AS, (limits.memory_bytes, limits.memory_bytes))

    return _set


def _truncate(text: str) -> str:
    if len(text) <= _OUTPUT_CAP:
        return text
    return text[:_OUTPUT_CAP] + f"\n...[truncated, {len(text) - _OUTPUT_CAP} more chars]"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def run(
    command: list[str],
    cwd: Path,
    *,
    timeout: float = 60.0,
    output_files: list[str] | None = None,
    limits: ResourceLimits | None = None,
    env: dict | None = None,
) -> dict:
    """Execute `command` in `cwd` under a timeout and resource limits, and
    return a full run record: command, cwd, start/end time, success/fail,
    stdout/stderr, and sha256 hashes of any declared output files.

    This never raises on the command's own failure or timeout — those are
    recorded as success=False in the returned record so the orchestrator's
    retry loop can inspect stderr and decide what to do next. It only raises
    for genuine sandbox setup errors (e.g. cwd doesn't exist).
    """
    cwd = Path(cwd)
    if not cwd.is_dir():
        raise FileNotFoundError(f"sandbox cwd does not exist: {cwd}")

    limits = limits or ResourceLimits()
    start = _now()
    start_t = time.monotonic()
    timed_out = False
    stdout = ""
    stderr = ""
    returncode: int | None = None

    preexec = _apply_limits(limits) if os.name == "posix" else None

    try:
        proc = subprocess.run(
            command,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            preexec_fn=preexec,
        )
        stdout, stderr, returncode = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as e:
        timed_out = True
        stdout = (e.stdout or "") if isinstance(e.stdout, str) else (e.stdout or b"").decode(errors="replace")
        stderr = (e.stderr or "") if isinstance(e.stderr, str) else (e.stderr or b"").decode(errors="replace")
    except OSError as e:
        stderr = f"sandbox failed to launch command: {e}"

    end = _now()
    elapsed = time.monotonic() - start_t
    success = (not timed_out) and returncode == 0

    output_hashes: dict[str, str | None] = {}
    for rel in output_files or []:
        p = cwd / rel
        output_hashes[rel] = hash_file(p) if p.is_file() else None

    return {
        "command": command,
        "cwd": str(cwd),
        "start": start,
        "end": end,
        "elapsed_seconds": round(elapsed, 3),
        "success": success,
        "timed_out": timed_out,
        "returncode": returncode,
        "stdout": _truncate(stdout),
        "stderr": _truncate(stderr),
        "output_file_hashes": output_hashes,
    }

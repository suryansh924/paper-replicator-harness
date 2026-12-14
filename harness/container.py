"""Isolated execution: the same call and run record as sandbox.run, but the
script runs in a throwaway container with no network, no view of the host
filesystem, no capabilities and capped memory and processes.

Files are streamed in and out with `docker cp`, so this does not depend on
which host paths the Docker VM happens to mount.
"""

from __future__ import annotations

import subprocess
import time
import uuid
from pathlib import Path

from harness.sandbox import ResourceLimits, _now, _truncate
from harness.workspace import hash_file

IMAGE = "replicator-sandbox"


class ContainerUnavailableError(Exception):
    """Docker or the image is missing. Infrastructure, not a target failure."""


def _docker(*args: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, **kwargs)


def available(image: str = IMAGE) -> bool:
    try:
        return _docker("image", "inspect", image, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def run(
    command: list[str],
    cwd: Path,
    *,
    timeout: float = 60.0,
    output_files: list[str] | None = None,
    limits: ResourceLimits | None = None,
    env: dict | None = None,
    image: str = IMAGE,
) -> dict:
    """`command[0]` is the host interpreter; it is replaced by the image's
    `python`. The host `env` is ignored: the container gets only the thread
    caps, so no host variable can reach the script."""
    cwd = Path(cwd)
    limits = limits or ResourceLimits()
    name = f"sbx-{uuid.uuid4().hex[:12]}"
    created = _docker(
        "create", "--name", name,
        "--network", "none",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--memory", str(limits.memory_bytes), "--pids-limit", "128", "--cpus", "1",
        "--ulimit", f"cpu={limits.cpu_seconds}",
        "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1", "-e", "MKL_NUM_THREADS=1",
        "-w", "/work",
        image, "python", *command[1:],
        text=True,
    )
    if created.returncode != 0:
        raise ContainerUnavailableError(created.stderr.strip())

    start, start_t = _now(), time.monotonic()
    timed_out = False
    stdout = stderr = ""
    returncode = None
    try:
        # The script runs as an unprivileged user while `docker cp` creates
        # files as root, so the work directory (a throwaway temp dir) must be
        # world-writable for it to write its result.
        cwd.chmod(0o777)
        # The trailing "/." copies the directory's contents into /work.
        copied = _docker("cp", f"{cwd}/.", f"{name}:/work", text=True)
        if copied.returncode != 0:
            raise ContainerUnavailableError(copied.stderr.strip())
        try:
            proc = _docker("start", "-a", name, timeout=timeout)
            stdout = proc.stdout.decode(errors="replace")
            stderr = proc.stderr.decode(errors="replace")
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            _docker("kill", name)
        output_hashes: dict[str, str | None] = {}
        for rel in output_files or []:
            target = cwd / rel
            target.unlink(missing_ok=True)
            _docker("cp", f"{name}:/work/{rel}", str(target))
            # A symlink would point back into the host once copied out.
            ok = target.is_file() and not target.is_symlink()
            output_hashes[rel] = hash_file(target) if ok else None
    finally:
        _docker("rm", "-f", name)

    return {
        "command": ["python", *command[1:]],
        "cwd": str(cwd),
        "isolation": f"container:{image}",
        "start": start,
        "end": _now(),
        "elapsed_seconds": round(time.monotonic() - start_t, 3),
        "success": (not timed_out) and returncode == 0,
        "timed_out": timed_out,
        "returncode": returncode,
        "stdout": _truncate(stdout),
        "stderr": _truncate(stderr),
        "output_file_hashes": output_hashes,
    }

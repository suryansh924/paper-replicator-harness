import sys
from pathlib import Path

import pytest

from harness import sandbox
from harness.workspace import Workspace


def test_run_captures_success_and_output_hash(tmp_path):
    record = sandbox.run(
        [sys.executable, "-c", "open('out.txt','w').write('91.4')"],
        cwd=tmp_path,
        output_files=["out.txt"],
    )
    assert record["success"] is True
    assert record["returncode"] == 0
    assert record["output_file_hashes"]["out.txt"] == sandbox.hash_file(tmp_path / "out.txt")
    assert record["start"] <= record["end"]


def test_run_captures_nonzero_exit_and_stderr(tmp_path):
    record = sandbox.run(
        [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"],
        cwd=tmp_path,
    )
    assert record["success"] is False
    assert record["returncode"] == 3
    assert "boom" in record["stderr"]


def test_run_enforces_timeout(tmp_path):
    record = sandbox.run(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        cwd=tmp_path,
        timeout=0.5,
    )
    assert record["timed_out"] is True
    assert record["success"] is False


def test_run_missing_output_file_is_recorded_as_none(tmp_path):
    record = sandbox.run(
        [sys.executable, "-c", "pass"],
        cwd=tmp_path,
        output_files=["never_written.txt"],
    )
    assert record["output_file_hashes"]["never_written.txt"] is None


def test_run_raises_for_missing_cwd(tmp_path):
    with pytest.raises(FileNotFoundError):
        sandbox.run([sys.executable, "-c", "pass"], cwd=tmp_path / "does_not_exist")


def test_run_record_is_recordable_in_workspace(tmp_path):
    ws = Workspace(tmp_path / "workspace")
    ws.init_workspace(paper_source="arxiv:1234", paper_hash="deadbeef")
    ws.add_target("t1", "claim", "sec 1", "numeric", {"type": "tolerance", "value": 0.1})

    record = sandbox.run([sys.executable, "-c", "print('ok')"], cwd=tmp_path)
    path = ws.record_run("t1", record)
    assert path.exists()

    runs = ws.read_runs("t1")
    assert len(runs) == 1
    assert runs[0]["success"] is True

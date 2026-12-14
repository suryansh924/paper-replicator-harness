import sys

import pytest

from harness import container

pytestmark = pytest.mark.skipif(not container.available(), reason="sandbox image not built")


def _run(tmp_path, source, **kwargs):
    (tmp_path / "run.py").write_text(source)
    return container.run([sys.executable, "run.py"], tmp_path, output_files=["candidate.json"], **kwargs)


def test_script_runs_and_its_output_comes_back(tmp_path):
    record = _run(tmp_path, "open('candidate.json','w').write('{\"candidate_result\": 1}')")
    assert record["success"], record["stderr"]
    assert record["output_file_hashes"]["candidate.json"]


def test_no_network(tmp_path):
    record = _run(tmp_path, "import socket; socket.create_connection(('1.1.1.1', 443), 3)")
    assert not record["success"]
    assert "unreachable" in record["stderr"].lower()


def test_host_files_are_not_visible(tmp_path):
    secret = tmp_path.parent / "host_secret.txt"
    secret.write_text("x")
    record = _run(tmp_path, f"open({str(secret)!r}).read()")
    assert not record["success"]
    assert "FileNotFoundError" in record["stderr"]


def test_wall_clock_timeout(tmp_path):
    record = _run(tmp_path, "import time; time.sleep(30)", timeout=3)
    assert record["timed_out"] and not record["success"]

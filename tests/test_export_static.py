"""The published pages: model-written text is escaped, local paths are removed,
and nothing in the workspace is written."""

from pathlib import Path

from harness.workspace import Workspace
from scripts import export_static


def test_export_escapes_text_hides_paths_and_only_reads(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="p.pdf", paper_hash="0" * 64)
    ws.add_target("t1", "<script>x</script>", "Eq. 1", "numeric",
                  {"type": "tolerance", "expected": 1.0, "atol": 0.1})
    ws.record_run("t1", {"start": "a", "end": "b", "success": False,
                         "stderr": f"File {Path.home()}/x.py {export_static.ROOT}/y.py"})
    before = {p: p.read_bytes() for p in ws.root.rglob("*") if p.is_file()}

    export_static.export(tmp_path / "out", [("demo", "Demo", str(ws.root), "note")])

    text = (tmp_path / "out" / "site" / "demo.html").read_text()
    assert "<script>x" not in text and "&lt;script&gt;x" in text
    assert str(Path.home()) not in text and "~/x.py" in text and "&lt;repo&gt;/y.py" in text
    assert before == {p: p.read_bytes() for p in ws.root.rglob("*") if p.is_file()}

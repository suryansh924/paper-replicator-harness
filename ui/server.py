"""Read-only dashboard over the harness's workspace files, plus one write
path: starting a fresh demo reproduction in an isolated directory.

Usage: python3 ui/server.py [--port 8765]

Stdlib only (http.server) — same no-framework rule as the rest of the repo.
Everything shown is read straight from the workspace's flat JSON files and
the real gate functions in harness/gates.py; the UI never decides a
target's status. Demo runs copy ONLY paper.pdf into demo_runs/<id>/, so a
demo can never touch papers/*/workspace or papers/*/repo (§3.6).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness import gates  # noqa: E402
from harness.orchestrator import Orchestrator  # noqa: E402
from harness.workspace import TargetStatus, Workspace  # noqa: E402

PAPERS = ROOT / "papers"
DEMOS = ROOT / "demo_runs"
INDEX = Path(__file__).resolve().parent / "index.html"

_procs: dict[str, subprocess.Popen] = {}
_lock = threading.Lock()


# ------------------------------------------------------------------ lookup

def _workspace_dir(key: str) -> tuple[Path, Path | None]:
    """key 'ref:<paper>' -> committed workspace; 'demo:<id>' -> demo run.
    Returns (workspace_dir, log_path_or_None). Keys are validated against
    directory listings, never joined blindly."""
    kind, _, name = key.partition(":")
    if kind == "ref" and (PAPERS / name / "workspace" / "manifest.json").exists() and "/" not in name:
        return PAPERS / name / "workspace", None
    if kind == "demo" and "/" not in name and (DEMOS / name).is_dir():
        paper = next((DEMOS / name / "papers").iterdir()).name
        return DEMOS / name / "papers" / paper / "workspace", DEMOS / name / "run.log"
    raise KeyError(key)


def _is_running(key: str) -> bool:
    p = _procs.get(key)
    return p is not None and p.poll() is None


def _counts(ws: Workspace) -> dict:
    try:
        rows = ws.read_matrix()["targets"]
    except Exception:
        return {"live": 0, "matched": 0, "failed": 0, "superseded": 0, "pending": 0}
    c = {s.value: 0 for s in TargetStatus}
    for r in rows:
        c[r["status"]] = c.get(r["status"], 0) + 1
    live = len(rows) - c.get("superseded", 0)
    return {"live": live, **c}


def list_runs() -> list[dict]:
    out = []
    for d in sorted(PAPERS.glob("*/workspace")):
        ws = Workspace(d)
        if ws.manifest_path.exists():
            out.append({"key": f"ref:{d.parent.name}", "label": f"{d.parent.name} (recorded run)",
                        "kind": "ref", "running": False, **_counts(ws)})
    if DEMOS.is_dir():
        for d in sorted(DEMOS.iterdir(), reverse=True):
            try:
                key = f"demo:{d.name}"
                wdir, _ = _workspace_dir(key)
            except (KeyError, StopIteration):
                continue
            ws = Workspace(wdir)
            out.append({"key": key, "label": f"{wdir.parent.name} demo {d.name}", "kind": "demo",
                        "running": _is_running(key), **_counts(ws)})
    return out


# ------------------------------------------------------------------ detail

def _gate(fn, *a) -> dict:
    try:
        r = fn(*a)
        return {"passed": bool(r.passed), "reason": r.reason}
    except Exception as e:  # a half-built demo workspace must not 500 the page
        return {"passed": False, "reason": f"{type(e).__name__}: {e}"}


def run_detail(key: str) -> dict:
    wdir, log = _workspace_dir(key)
    ws = Workspace(wdir)
    matrix = ws.read_matrix()["targets"]
    targets = []
    for r in matrix:
        tid = r["id"]
        bundle = ws.read_evidence_bundle(tid)
        runs = sorted(ws.read_runs(tid), key=lambda x: x.get("start", ""))
        gen = ws.generated_artifacts(tid) if ws.generated_dir.joinpath(tid).exists() else {}
        code_files = sorted(n for n in gen if n.endswith("_run.py"))
        code = ""
        if code_files:
            code = (ws.generated_dir / tid / code_files[-1]).read_text()
        try:
            spec = ws.read_spec(tid)
        except Exception:
            spec = ""
        targets.append({
            **{k: r.get(k) for k in ("id", "claim_text", "kind", "status", "attempts", "max_attempts",
                                      "failure_reason", "acceptance_rule", "source_location",
                                      "superseded_by", "superseded_reason")},
            "evidence": bundle,
            "runs": [{"start": x.get("start"), "success": x.get("success"), "returncode": x.get("returncode"),
                      "timed_out": x.get("timed_out"), "elapsed": x.get("elapsed_seconds"),
                      "stderr": (x.get("stderr") or "")[-1200:]} for x in runs],
            "code": code, "code_file": code_files[-1] if code_files else None,
            "spec": spec,
        })

    ledger = ws.read_ledger()
    gate_rows = {
        "spec": _gate(gates.specification_check, ws),
        "active": _gate(gates.active_target_check, ws),
        "evidence": [dict(id=r["id"], **_gate(gates.provenance_comparison_check, ws, r["id"]))
                     for r in matrix if r["status"] == TargetStatus.MATCHED.value],
        "report": _gate(gates.report_coverage_and_completion_check, ws),
        "history": _gate(gates.run_history_integrity_check, ws),
    }
    try:
        v = Orchestrator(ws).is_complete()
        complete = {"passed": bool(v.passed), "reason": v.reason}
    except Exception as e:
        complete = {"passed": False, "reason": f"{type(e).__name__}: {e}"}

    return {
        "key": key,
        "running": _is_running(key),
        "counts": _counts(ws),
        "targets": targets,
        "gates": gate_rows,
        "v_complete": complete,
        "gaps": len(ws.read_gap_log()) if ws.gap_log_path.exists() else 0,
        "ledger": ledger["history"][-12:],
        "manifest": {k: v for k, v in ws.read_manifest().items() if k in ("paper_source", "created_at", "paper_hash")},
        "has_log": bool(log and log.exists()),
    }


def read_log(key: str, offset: int) -> dict:
    _, log = _workspace_dir(key)
    if not log or not log.exists():
        return {"text": "", "offset": 0}
    data = log.read_bytes()
    return {"text": data[offset:].decode("utf-8", "replace"), "offset": len(data)}


# ------------------------------------------------------------------- start

def start_demo(paper: str, provider: str) -> dict:
    src = PAPERS / paper / "paper.pdf"
    if "/" in paper or not src.exists():
        raise ValueError(f"no paper.pdf for {paper!r}")
    with _lock:
        if any(p.poll() is None for p in _procs.values()):
            raise RuntimeError("a demo run is already in progress")
        run_id = time.strftime("%Y%m%d-%H%M%S")
        base = DEMOS / run_id
        (base / "papers" / paper).mkdir(parents=True)
        shutil.copy(src, base / "papers" / paper / "paper.pdf")  # pdf only — never repo/
        log = base / "run.log"
        py = sys.executable
        cmd = (
            f'"{py}" -u scripts/init_paper_workspace.py {paper} --papers-root "{base / "papers"}" && '
            f'"{py}" -u scripts/run_reproduction.py {paper} --papers-root "{base / "papers"}" --provider {provider}'
        )
        with open(log, "wb") as f:
            proc = subprocess.Popen(cmd, shell=True, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        key = f"demo:{run_id}"
        _procs[key] = proc
    return {"key": key}


# ------------------------------------------------------------------ server

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode())

    def do_GET(self):
        from urllib.parse import parse_qs, urlparse
        u = urlparse(self.path)
        try:
            if u.path == "/":
                return self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/runs":
                return self._json(list_runs())
            if u.path == "/api/run":
                return self._json(run_detail(parse_qs(u.query)["key"][0]))
            if u.path == "/api/log":
                q = parse_qs(u.query)
                return self._json(read_log(q["key"][0], int(q.get("offset", ["0"])[0])))
        except KeyError:
            return self._json({"error": "not found"}, 404)
        except Exception as e:
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/api/demo":
            return self._json({"error": "not found"}, 404)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            self._json(start_demo(body.get("paper", "sindy"), body.get("provider", "gemini")))
        except (ValueError, RuntimeError) as e:
            self._json({"error": str(e)}, 400)
        except Exception as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    print(f"dashboard: http://127.0.0.1:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()

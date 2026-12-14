"""Repeat a paper's reproduction on the same targets and measure what varies.

Usage:
  python3 scripts/run_repeated.py --paper sindy --runs 5
  python3 scripts/run_repeated.py --paper sindy --runs 5 --provider openrouter
  python3 scripts/run_repeated.py --report-only

Each run clones the paper's live targets into
experiments/repeats/<paper>/<backbone>/run<N>/ and generates from the paper
alone, in the container. SINDy's Lorenz targets take harness data. A finished
run is not repeated. A run cut short by the provider (quota, outage) is picked
up where it stopped by the same command.

Writes docs/repeats.md and docs/data/repeats.csv from everything on disk.
(docs/repeated_runs.md is the earlier study, before harness data, and is kept.)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import clone_targets  # noqa: E402
import run_reproduction  # noqa: E402
from text_pdf_client import make_client  # noqa: E402

from harness import challenge, container  # noqa: E402
from harness.llm_client import PROVIDERS, RateLimitExhaustedError  # noqa: E402
from harness.workspace import TargetStatus, Workspace  # noqa: E402

REPEATS = Path("experiments") / "repeats"

# USD per million tokens (input, output) at list price. A model that is not
# here is reported as "unknown", never guessed.
# Gemini: https://ai.google.dev/gemini-api/docs/pricing, paid standard tier,
# read 2026-12-14; output includes thinking tokens.
LIST_PRICES = {
    "gemini/gemini-3.5-flash-lite": (0.30, 2.50),
}


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-")


def one_run(paper: str, run_dir: Path, provider: str, model: str | None) -> None:
    meta_path = run_dir / "meta.json"
    ws_path = run_dir / paper / "workspace"
    if not ws_path.exists():
        clone_targets.main(paper, run_dir, reason=f"repeated-run study, {run_dir.name}",
                           harness_data=paper in challenge.PAPER_CHALLENGES)
    llm = make_client(provider, model)
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {
        "paper": paper, "provider": llm.provider, "model": llm.model, "seconds": 0, "finished": False,
        "usage": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0},
    }
    earlier = dict(meta["usage"])
    start, spent = time.monotonic(), meta["seconds"]
    try:
        run_reproduction.main(paper, False, provider, llm.model, 6, 2.0, run_dir, True, llm=llm)
        meta["finished"] = True
    finally:
        # Saved whether or not the run finished, so a resumed run adds to it.
        meta["seconds"] = round(spent + time.monotonic() - start)
        meta["usage"] = {k: earlier[k] + llm.usage[k] for k in earlier}
        partial = meta_path.with_suffix(".tmp")
        partial.write_text(json.dumps(meta, indent=1) + "\n")
        partial.replace(meta_path)


# ------------------------------------------------------------------ reporting


def read_runs(root: Path = REPEATS) -> list[dict]:
    """Everything is read back from the workspaces: matrix for status, run
    records for what each attempt did."""
    runs = []
    for meta_path in sorted(root.glob("*/*/run*/meta.json")):
        meta = json.loads(meta_path.read_text())
        ws = Workspace(meta_path.parent / meta["paper"] / "workspace")
        targets = []
        for row in ws.read_matrix()["targets"]:
            records = sorted(ws.read_runs(row["id"]), key=lambda r: (r["start"], r["end"]))
            gaps = [r.get("comparison", {}).get("relative_gap") for r in records]
            gaps = [g for g in gaps if g is not None]
            targets.append({
                "id": row["id"],
                "status": row["status"],
                "attempts": len(records),
                "executed": sum(bool(r["success"] and r["output_file_hashes"].get("candidate.json"))
                                for r in records),
                "declined": (row["failure_reason"] or "").startswith("cannot reproduce"),
                "relative_gap": gaps[-1] if gaps else None,
                "reference": "drawn" if challenge.uses_harness_data(row["acceptance_rule"]) else "paper",
            })
        runs.append({**meta, "name": meta_path.parent.name, "targets": targets})
    return runs


def summarise(runs: list[dict]) -> dict:
    """Over the finished runs of one paper on one backbone."""
    done = [r for r in runs if r["finished"]]
    if not done:
        return {"finished": 0}
    attempts = sum(t["attempts"] for r in done for t in r["targets"])
    gaps = [t["relative_gap"] for r in done for t in r["targets"] if t["relative_gap"] is not None]
    ids = [t["id"] for t in done[0]["targets"]]
    matched_in = {
        i: sum(t["status"] == TargetStatus.MATCHED.value for r in done for t in r["targets"] if t["id"] == i)
        for i in ids
    }
    mean = lambda values: statistics.fmean(values)
    tokens = (mean([r["usage"]["prompt_tokens"] for r in done]),
              mean([r["usage"]["completion_tokens"] for r in done]))
    price = LIST_PRICES.get(f"{done[0]['provider']}/{done[0]['model']}")
    if price is None and done[0]["model"].endswith(":free"):
        price = (0.0, 0.0)
    return {
        "finished": len(done),
        "targets": len(ids),
        "mean_matched": mean([sum(t["status"] == "matched" for t in r["targets"]) for r in done]),
        "matched_in": matched_in,
        "pass_k": sum(n == len(done) for n in matched_in.values()),
        "execution_rate": sum(t["executed"] for r in done for t in r["targets"]) / attempts if attempts else None,
        "median_gap": statistics.median(gaps) if gaps else None,
        "declined": sum(t["declined"] for r in done for t in r["targets"]),
        "never_attempted": sum(not t["attempts"] for r in done for t in r["targets"]),
        "prompt_tokens": tokens[0],
        "completion_tokens": tokens[1],
        "list_usd": None if price is None else (tokens[0] * price[0] + tokens[1] * price[1]) / 1e6,
        "seconds": mean([r["seconds"] for r in done]),
    }


def group(runs: list[dict]) -> dict:
    out: dict = {}
    for r in runs:
        out.setdefault(r["paper"], {}).setdefault(f"{r['provider']}/{r['model']}", []).append(r)
    return out


def render(runs: list[dict]) -> str:
    lines = [
        "# Repeated runs: pass^k, cost and time", "",
        "Same live targets every run, generated from the paper each time, executed in the "
        "container. pass^k counts the targets matched in all k finished runs (tau-bench). "
        "Execution rate is the share of attempts whose script exited 0 and wrote a result. The "
        "gap is |result - reference| / |reference| on each target's last result, where the "
        "reference is the paper's value, or the drawn coefficient for harness-data targets. "
        "Generated by `scripts/run_repeated.py`; rows in `data/repeats.csv`.",
    ]
    for paper, backbones in group(runs).items():
        lines += ["", f"## {paper}", "",
                  "| Backbone | Runs (k) | Mean matched | pass^k | Execution rate | Median gap | "
                  "Tokens in / out | List price per run | Wall time |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        summaries = {name: summarise(members) for name, members in backbones.items()}
        for name, s in summaries.items():
            unfinished = len(backbones[name]) - s["finished"]
            count = f"{s['finished']}" + (f" (+{unfinished} unfinished)" if unfinished else "")
            if not s["finished"]:
                lines.append(f"| {name} | {count} |" + " - |" * 7)
                continue
            usd = "unknown" if s["list_usd"] is None else f"${s['list_usd']:.3f}"
            rate = "-" if s["execution_rate"] is None else f"{s['execution_rate']:.0%}"
            gap = "-" if s["median_gap"] is None else f"{s['median_gap']:.1e}"
            lines.append(
                f"| {name} | {count} | {s['mean_matched']:.1f} of {s['targets']} | {s['pass_k']} of "
                f"{s['targets']} | {rate} | {gap} | {s['prompt_tokens']:,.0f} / "
                f"{s['completion_tokens']:,.0f} | {usd} | {s['seconds'] / 60:.1f} min |"
            )
        for name, s in summaries.items():
            if not s["finished"]:
                continue
            lines += ["", f"### {name}: per target", "", "| Target | Matched in |", "| --- | --- |"]
            lines += [f"| {t} | {n} of {s['finished']} |" for t, n in s["matched_in"].items()]
            if s["declined"]:
                lines += ["", f"`CANNOT_REPRODUCE` exits: {s['declined']}."]
            if s["never_attempted"]:
                lines += ["", f"Targets never attempted, summed over runs: {s['never_attempted']}. The "
                          "spec writer returned no usable spec (bad JSON, or rejected by review), so no "
                          "code ran. They count as not matched."]
    lines += ["", "Gemini and OpenRouter runs used free tiers, so nothing was billed for them; their "
              "price column is what the tokens would cost at list price. Modal runs are billed to the "
              "Modal account and no price is recorded here. The Modal endpoint takes text only, so it "
              "was given the paper as text extracted from the PDF. Unfinished runs are left out of the "
              "figures."]
    return "\n".join(lines) + "\n"


def write_csv(runs: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["paper", "provider", "model", "run", "finished", "target", "status", "attempts",
                         "executed_attempts", "relative_gap", "reference", "run_seconds", "run_calls",
                         "run_prompt_tokens", "run_completion_tokens"])
        for r in runs:
            u = r["usage"]
            for t in r["targets"]:
                writer.writerow([r["paper"], r["provider"], r["model"], r["name"], r["finished"], t["id"],
                                 t["status"], t["attempts"], t["executed"], t["relative_gap"],
                                 t["reference"], r["seconds"], u["calls"], u["prompt_tokens"],
                                 u["completion_tokens"]])


def write_report() -> str:
    runs = read_runs()
    write_csv(runs, ROOT / "docs" / "data" / "repeats.csv")
    text = render(runs)
    (ROOT / "docs" / "repeats.md").write_text(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper", default="sindy")
    parser.add_argument("--provider", default="gemini", choices=sorted(PROVIDERS))
    parser.add_argument("--model", default=None)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--only", type=int, nargs="+", help="run numbers to do, to run several in parallel")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.report_only:
        print(write_report())
        return
    if not container.available():
        sys.exit("build the image first: docker build -t replicator-sandbox sandbox_image")

    backbone = slug(args.model or PROVIDERS[args.provider].model)
    for i in args.only or range(1, args.runs + 1):
        run_dir = REPEATS / args.paper / backbone / f"run{i}"
        meta = run_dir / "meta.json"
        if meta.exists() and json.loads(meta.read_text())["finished"]:
            continue
        print(f"=== {args.paper} {backbone} run{i}", flush=True)
        try:
            one_run(args.paper, run_dir, args.provider, args.model)
        except RateLimitExhaustedError as e:
            write_report()
            sys.exit(f"stopped by the provider: {e}\nThe same command resumes this run.")
        write_report()
    print(write_report())


if __name__ == "__main__":
    main()

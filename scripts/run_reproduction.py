"""Drive the real §3.5 execution loop for a paper's workspace.

Usage: python3 scripts/run_reproduction.py <paper_id> [--reset-failed]

Assumes scripts/init_paper_workspace.py already ran (manifest + target
extraction exist). For every target still pending, runs method
reconstruction (if no spec yet) then the orchestrator's generate ->
sandbox -> compare -> gate loop through to matched/failed.

--reset-failed reopens any currently FAILED target back to pending before
running, via Workspace.reset_failed_target_for_rerun — use this after a
genuine infra/config fix (sandbox timeout, threading) invalidates a prior
run's failures, not to give a target more attempts at the same config.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness import container
from harness.generation.codegen import make_generator
from harness.generation.method_reconstruction import SpecRejectedError, reconstruct_and_write
from harness.llm_client import LLMClient
from harness.orchestrator import Orchestrator
from harness.sandbox import ResourceLimits
from harness.workspace import TargetStatus, Workspace

PAPERS_ROOT = Path(__file__).resolve().parent.parent / "papers"

# PINN-class targets need real training time, not the SINDy-class sparse
# regression default — see docs/ARCHITECTURE.md §3.8.
RUN_PROFILES = {
    "sindy": {"sandbox_timeout": 30.0, "cpu_seconds": 30},
    "pinn-1": {"sandbox_timeout": 240.0, "cpu_seconds": 240},
    # The held-out papers: the generated code has to make its own data. Set
    # before the freeze (docs/heldout.md).
    "hnn": {"sandbox_timeout": 240.0, "cpu_seconds": 240},
    "pde-find": {"sandbox_timeout": 240.0, "cpu_seconds": 240},
}
DEFAULT_PROFILE = {"sandbox_timeout": 30.0, "cpu_seconds": 30}


def main(
    paper_id: str,
    reset_failed: bool,
    provider: str,
    model: str | None,
    max_retries: int,
    base_delay: float,
    papers_root: Path = PAPERS_ROOT,
    isolate: bool = False,
    llm: LLMClient | None = None,
) -> None:
    paper_dir = papers_root / paper_id
    pdf_path = paper_dir / "paper.pdf"
    ws = Workspace(paper_dir / "workspace")

    if reset_failed:
        matrix = ws.read_matrix()
        for row in matrix["targets"]:
            if row["status"] == TargetStatus.FAILED.value:
                ws.reset_failed_target_for_rerun(
                    row["id"],
                    reason="re-run after codegen acceptance-rule-blindness fix "
                    "and sandbox timeout/threading fix (docs/ARCHITECTURE.md §3.8)",
                )
                print(f"reset {row['id']} failed -> pending")

    profile = RUN_PROFILES.get(paper_id, DEFAULT_PROFILE)
    limits = ResourceLimits(cpu_seconds=profile["cpu_seconds"])
    llm = llm or LLMClient(provider=provider, model=model, max_retries=max_retries, base_delay=base_delay)
    print(f"backbone: {llm.provider}/{llm.model}")
    generate = make_generator(ws, llm=llm, timeout_seconds=profile["sandbox_timeout"])
    orch = Orchestrator(
        ws,
        generate=generate,
        sandbox_timeout=profile["sandbox_timeout"],
        sandbox_limits=limits,
        runner=container.run if isolate else None,
    )

    matrix = ws.read_matrix()
    pending_ids = [r["id"] for r in matrix["targets"] if r["status"] == TargetStatus.PENDING.value]
    if not pending_ids:
        print("no pending targets")
    for target_id in pending_ids:
        try:
            ws.read_spec(target_id)
        except Exception:
            print(f"reconstructing method for {target_id}...")
            try:
                reconstruct_and_write(pdf_path, ws, target_id, llm=llm)
            except (SpecRejectedError, ValueError) as e:
                # ValueError: the model's reply was unusable (bad JSON, no
                # verdict). That is this target's problem, not the run's.
                print(f"  -> left pending, no usable spec: {e}")
                continue

        print(f"running {target_id}...")
        row = orch.run_target(target_id)
        print(f"  -> {row['status']}" + (f" ({row.get('failure_reason')})" if row.get("failure_reason") else ""))

    print()
    print("V_complete:", orch.is_complete())
    print(f"llm usage: {llm.usage}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paper_id")
    parser.add_argument("--reset-failed", action="store_true")
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--base-delay", type=float, default=2.0)
    parser.add_argument("--papers-root", type=Path, default=PAPERS_ROOT)
    parser.add_argument("--isolate", action="store_true", help="run generated code in a container")
    args = parser.parse_args()
    if args.isolate and not container.available():
        sys.exit("build the image first: docker build -t replicator-sandbox sandbox_image")
    main(
        args.paper_id, args.reset_failed, args.provider, args.model,
        args.max_retries, args.base_delay, args.papers_root, args.isolate,
    )

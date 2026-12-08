"""SINDy reference-execution ground truth — docs/ARCHITECTURE.md §6 Phase 3,
item 2.

`dynamicslab/sindy-original-example`'s reference implementation is MATLAB;
`harness/generation/codegen.py` only generates Python, so literal
AutoExperiment-style masking (splice a candidate implementation into the
existing repo and run its own harness) doesn't work across that language
gap. Instead: run the repo's own `.m` scripts — via Octave, no MATLAB
license available (`brew install octave`; scripts inspected so far use only
base MATLAB/Octave-compatible operations, no toolbox-specific calls) — to
get real executed numbers, and compare Phase 2's already-generated SINDy
targets against that stronger ground truth instead of just the paper's
stated headline figures.

The driver `.m` files live in this directory (`eval/sindy_*_ground_truth.m`),
not inside `papers/sindy/repo/` — that directory stays an untouched,
off-limits copy of the paper's own code (docs/ARCHITECTURE.md §3.6). Each
driver script copies the repo's own data-generation and sparse-regression
algorithm verbatim (from `EX04a_LogisticMap.m` / `EX02_Lorenz.m`), with only
the plotting sections stripped, and calls into the repo's own `utils/*.m`
(`poolData`, `sparsifyDynamics`) via `addpath`.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from harness.workspace import Workspace

EVAL_DIR = Path(__file__).resolve().parent
REPO_UTILS_PATH = EVAL_DIR.parent / "papers" / "sindy" / "repo" / "utils"


class GroundTruthError(Exception):
    pass


@dataclass(frozen=True)
class GroundTruthMapping:
    target_id: str
    script: str  # filename in EVAL_DIR
    output_key: str  # the `key=value` line printed by that script


GROUND_TRUTH_MAPPINGS: list[GroundTruthMapping] = [
    GroundTruthMapping("logistic-map-mu-x-coefficient", "sindy_logistic_ground_truth.m", "mu_x_coefficient"),
    GroundTruthMapping("logistic-map-mu-x2-coefficient", "sindy_logistic_ground_truth.m", "mu_x2_coefficient"),
    GroundTruthMapping("the-coefficient-of-y-in-the-recovered-dx", "sindy_lorenz_ground_truth.m", "dx_coefficient_of_y"),
    GroundTruthMapping("the-coefficient-of-x-in-the-recovered-dx", "sindy_lorenz_ground_truth.m", "dx_coefficient_of_x"),
    GroundTruthMapping("the-coefficient-of-xz-in-the-recovered-d", "sindy_lorenz_ground_truth.m", "dy_coefficient_of_xz"),
    GroundTruthMapping("the-coefficient-of-z-in-the-recovered-dz", "sindy_lorenz_ground_truth.m", "dz_coefficient_of_z"),
]


def _run_octave_script(script_name: str) -> dict[str, float]:
    """Runs one of this directory's headless .m drivers under octave-cli
    (not the `octave` GUI binary — that one probes for a Qt platform plugin
    even with --no-gui and aborts in a headless sandbox) and parses its
    `key=value` stdout lines into floats."""
    script_path = EVAL_DIR / script_name
    if not REPO_UTILS_PATH.exists():
        raise GroundTruthError(
            f"{REPO_UTILS_PATH} does not exist — clone the sindy-original-example "
            "repo (community mirror commonly named sparsedynamics) into "
            "papers/sindy/repo/ before running ground-truth checks"
        )
    proc = subprocess.run(
        [
            "octave-cli",
            "--eval",
            f"REPO_UTILS_PATH='{REPO_UTILS_PATH}'; run('{script_path}')",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        raise GroundTruthError(f"{script_name} failed: {proc.stderr[-2000:]}")
    values: dict[str, float] = {}
    for line in proc.stdout.splitlines():
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        try:
            values[key.strip()] = float(value.strip())
        except ValueError:
            continue
    return values


def compute_ground_truth() -> dict[str, float]:
    """Runs every distinct driver script once and returns target_id ->
    ground-truth value for every mapping in GROUND_TRUTH_MAPPINGS."""
    by_script: dict[str, dict[str, float]] = {}
    result: dict[str, float] = {}
    for mapping in GROUND_TRUTH_MAPPINGS:
        if mapping.script not in by_script:
            by_script[mapping.script] = _run_octave_script(mapping.script)
        values = by_script[mapping.script]
        if mapping.output_key not in values:
            raise GroundTruthError(
                f"{mapping.script} did not print {mapping.output_key!r} (got: {sorted(values)})"
            )
        result[mapping.target_id] = values[mapping.output_key]
    return result


@dataclass
class GroundTruthComparison:
    target_id: str
    paper_claimed_value: float
    ground_truth_value: float
    paper_vs_ground_truth_diff: float
    workspace_status: str
    candidate_result: float | None
    candidate_vs_ground_truth_diff: float | None


def compare_against_workspace(ws: Workspace) -> list[GroundTruthComparison]:
    """For every target with a ground-truth mapping: how far the paper's own
    claimed value sits from what the reference repo's own script actually
    computes, and — separately — how far Phase 2's generated candidate (if
    any evidence bundle exists) sits from that same ground truth. These are
    two independent comparisons; a target can match the paper's claim while
    still being far from the repo's own execution, or vice versa."""
    ground_truth = compute_ground_truth()
    matrix_by_id = {row["id"]: row for row in ws.read_matrix()["targets"]}

    comparisons = []
    for mapping in GROUND_TRUTH_MAPPINGS:
        row = matrix_by_id.get(mapping.target_id)
        if row is None:
            continue
        gt_value = ground_truth[mapping.target_id]
        expected = row["acceptance_rule"]["expected"]

        bundle = ws.read_evidence_bundle(mapping.target_id)
        candidate_result = bundle["candidate_result"] if bundle else None
        candidate_diff = abs(candidate_result - gt_value) if candidate_result is not None else None

        comparisons.append(
            GroundTruthComparison(
                target_id=mapping.target_id,
                paper_claimed_value=expected,
                ground_truth_value=gt_value,
                paper_vs_ground_truth_diff=abs(expected - gt_value),
                workspace_status=row["status"],
                candidate_result=candidate_result,
                candidate_vs_ground_truth_diff=candidate_diff,
            )
        )
    return comparisons

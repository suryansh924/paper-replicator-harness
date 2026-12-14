"""Data separated from method, for the Lorenz targets.

The harness, not the generated script, simulates the system, with parameters
it draws and never writes anywhere the script can read. The script gets only
data.csv (t, x, y, z: no derivatives, no parameters) and must recover one
coefficient from it. It has to be right on every draw, so a constant, however
it is spelled, cannot pass, and the derivative has to be approximated from
samples as the paper describes.

This is a standalone check. It is not wired into the target matrix, whose
acceptance rule is a single number fixed at target creation.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from harness import sandbox

# target id -> (equation, term, coefficient as a function of the parameters)
TARGETS: dict[str, tuple[str, str, Callable[[dict], float]]] = {
    "dx-x": ("dx/dt", "x", lambda p: -p["sigma"]),
    "dx-y": ("dx/dt", "y", lambda p: p["sigma"]),
    "dy-x": ("dy/dt", "x", lambda p: p["rho"]),
    "dz-z": ("dz/dt", "z", lambda p: -p["beta"]),
}
# The other three Lorenz coefficients are -1, -1 and +1 for every parameter
# choice, so hidden parameters cannot protect them and they are left out.

REL_TOL = 0.01
DEFAULT_SEEDS = (11, 23, 47)

TASK = """\
The file data.csv in the working directory has a header row "t,x,y,z" and
holds samples of a trajectory of a Lorenz-type system
dx/dt = a*(y - x), dy/dt = x*(b - z) - y, dz/dt = x*y - c*z
whose constants a, b, c are unknown to you. Using only that data, find the
coefficient of the term {term} in the {equation} equation. Write
{{"candidate_result": <number>}} to candidate.json."""


def draw_parameters(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "sigma": float(rng.uniform(8.0, 12.0)),
        "rho": float(rng.uniform(24.0, 34.0)),
        "beta": float(rng.uniform(2.0, 3.5)),
    }


def make_data(params: dict) -> str:
    def rhs(_, s):
        x, y, z = s
        return [params["sigma"] * (y - x), x * (params["rho"] - z) - y, x * y - params["beta"] * z]

    t = np.arange(0.0, 20.0, 0.002)
    sol = solve_ivp(rhs, (t[0], t[-1]), [-8.0, 7.0, 27.0], t_eval=t, rtol=1e-10, atol=1e-10)
    out = io.StringIO()
    np.savetxt(out, np.column_stack([t, sol.y.T]), delimiter=",", header="t,x,y,z", comments="")
    return out.getvalue()


def evaluate(
    source: str,
    target_id: str,
    *,
    seeds=DEFAULT_SEEDS,
    runner: Callable[..., dict] = sandbox.run,
    timeout: float = 60.0,
) -> dict:
    """Runs `source` once per hidden draw. Passes only if every draw is
    within REL_TOL of that draw's own coefficient."""
    coefficient = TARGETS[target_id][2]
    draws = []
    for seed in seeds:
        params = draw_parameters(seed)
        expected = coefficient(params)
        with tempfile.TemporaryDirectory(prefix="challenge-") as tmp:
            work = Path(tmp)
            (work / "run.py").write_text(source)
            (work / "data.csv").write_text(make_data(params))
            record = runner([sys.executable, "run.py"], work, output_files=["candidate.json"], timeout=timeout)
            value = None
            if record["success"]:
                try:
                    value = float(json.loads((work / "candidate.json").read_text())["candidate_result"])
                except (OSError, ValueError, KeyError, TypeError):
                    pass
        ok = value is not None and abs(value - expected) <= REL_TOL * abs(expected)
        draws.append({"seed": seed, "expected": expected, "value": value, "ok": ok,
                      "error": "" if value is not None else record["stderr"][-500:]})
    return {"passed": all(d["ok"] for d in draws), "draws": draws}

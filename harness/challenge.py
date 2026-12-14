"""Data separated from method, for the Lorenz targets.

The harness, not the generated script, simulates the system, with parameters
it draws and never writes anywhere the script can read. The script gets only
data.csv (t, x, y, z: no derivatives, no parameters) and must recover one
coefficient from it. It has to be right on every draw, so a constant, however
it is spelled, cannot pass, and the derivative has to be approximated from
samples as the paper describes.

Two uses:

- `evaluate` is the standalone check: clean x, y, z and no derivatives, three
  draws, 1% tolerance.
- A target can declare `data_source: "harness"` in its frozen acceptance rule
  (`harness_rule`). The orchestrator then writes data.csv into the sandbox,
  with the paper's noise on numerically approximated derivatives, and compares
  the result with that draw's own coefficient at the target's frozen `atol`.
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


# ------------------------------------------------------- targets in the loop

DATA_FILENAME = "data.csv"

# Ranges bracket the paper's values (sigma 10, beta 8/3, rho 28, x0 = -8, 7, 27)
# and every draw in them is chaotic, so the data stays identifiable.
RANGES = {
    "sigma": [9.0, 11.0], "rho": [27.0, 31.0], "beta": [2.4, 2.9],
    "x0": [-10.0, -6.0], "y0": [5.0, 9.0], "z0": [25.0, 29.0],
}
# Noise added to the derivatives (paper Eq. 6) and the sampling. The paper's
# main text gives the noise model but not its level; 1.0, dt and t_end are the
# values in the authors' script used as ground truth in ARCHITECTURE.md §3.17.
NOISE_ETA = 1.0
SAMPLE_DT = 0.001
SAMPLE_T_END = 100.0

# key -> the true coefficient for a set of constants. dy-xz is -1 for every
# draw: the data makes that target as hard as the paper's, but hidden constants
# cannot protect it from a script that already knows the -1.
COEFFICIENTS: dict[str, Callable[[dict], float]] = {
    **{f"lorenz/{key}": value[2] for key, value in TARGETS.items()},
    "lorenz/dy-xz": lambda p: -1.0,
}

# Which existing targets get harness data when a workspace is cloned with it.
# The logistic-map targets are not here: both true coefficients are structural
# (+1, -1), and no generator is written for them.
PAPER_CHALLENGES = {
    "sindy": {
        "the-coefficient-of-y-in-the-recovered-dx": "lorenz/dx-y",
        "the-coefficient-of-x-in-the-recovered-dx": "lorenz/dx-x",
        "the-coefficient-of-z-in-the-recovered-dz": "lorenz/dz-z",
        "the-coefficient-of-xz-in-the-recovered-d": "lorenz/dy-xz",
    }
}


def harness_rule(rule: dict, key: str) -> dict:
    """`rule` plus everything that fixes how its data is made. It goes into the
    target's acceptance rule at creation, so it is frozen with the tolerance."""
    if key not in COEFFICIENTS:
        raise ValueError(f"unknown challenge {key!r}; known: {sorted(COEFFICIENTS)}")
    return {
        **rule, "data_source": "harness", "challenge": key, "ranges": RANGES,
        "noise_eta": NOISE_ETA, "dt": SAMPLE_DT, "t_end": SAMPLE_T_END,
    }


def uses_harness_data(rule: dict) -> bool:
    return rule.get("data_source") == "harness"


def draw(rule: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    values = {name: float(rng.uniform(*bounds)) for name, bounds in sorted(rule["ranges"].items())}
    return {
        "seed": seed,
        "params": {name: values[name] for name in ("sigma", "rho", "beta")},
        "x0": [values["x0"], values["y0"], values["z0"]],
    }


def truth(rule: dict, drawn: dict) -> float:
    return float(COEFFICIENTS[rule["challenge"]](drawn["params"]))


def _trajectory(params: dict, x0: list[float], dt: float, steps: int) -> np.ndarray:
    """Fixed-step RK4 in plain floats: far faster than an adaptive solver for
    one small system, and accurate to well below the noise level at this dt."""
    sigma, rho, beta = params["sigma"], params["rho"], params["beta"]
    x, y, z = x0
    out = np.empty((steps, 3))
    h = dt / 2
    for i in range(steps):
        k1x, k1y, k1z = sigma * (y - x), x * (rho - z) - y, x * y - beta * z
        ax, ay, az = x + h * k1x, y + h * k1y, z + h * k1z
        k2x, k2y, k2z = sigma * (ay - ax), ax * (rho - az) - ay, ax * ay - beta * az
        bx, by, bz = x + h * k2x, y + h * k2y, z + h * k2z
        k3x, k3y, k3z = sigma * (by - bx), bx * (rho - bz) - by, bx * by - beta * bz
        cx, cy, cz = x + dt * k3x, y + dt * k3y, z + dt * k3z
        k4x, k4y, k4z = sigma * (cy - cx), cx * (rho - cz) - cy, cx * cy - beta * cz
        x += dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        y += dt / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
        z += dt / 6 * (k1z + 2 * k2z + 2 * k3z + k4z)
        out[i] = x, y, z
    return out


def make_harness_data(rule: dict, drawn: dict) -> str:
    """CSV of t, x, y, z, dx, dy, dz. The derivatives are central differences
    of the sampled states plus Gaussian noise, never the true right-hand side.
    The states themselves carry no noise."""
    dt = rule["dt"]
    steps = round(rule["t_end"] / dt)
    states = _trajectory(drawn["params"], drawn["x0"], dt, steps)
    rates = np.gradient(states, dt, axis=0)
    noise = np.random.default_rng([drawn["seed"], 1]).standard_normal(rates.shape)
    rates = rates + rule["noise_eta"] * noise
    t = dt * np.arange(1, steps + 1)
    out = io.StringIO()
    np.savetxt(out, np.column_stack([t, states, rates]), delimiter=",", fmt="%.9g",
               header="t,x,y,z,dx,dy,dz", comments="")
    return out.getvalue()


# ---------------------------------------------------------- standalone check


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

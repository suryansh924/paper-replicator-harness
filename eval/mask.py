"""AutoExperiment-style masking eval — docs/ARCHITECTURE.md §6 Phase 3, item 1.

Real masking against maziarraissi/PINNs (papers/pinn-1/repo/), scoped to the
two PINN-I targets still genuinely open after §3.13/§3.14's compute-ceiling
findings: continuous Burgers and Schrodinger. Discrete Burgers and Allen-Cahn
are confirmed compute-ceiling findings (trace-verified interrupted-descent,
not a reconstruction error), so they are not masking candidates.

Structural/functional-equivalence comparison only, not full training
execution: the repo is TensorFlow 1.x (tf.contrib.opt.ScipyOptimizerInterface,
tf.placeholder, tf.Session) — no arm64 macOS wheel exists at any Python
version TF1 ever shipped for (confirmed against PyPI's file list for
tensorflow==1.15: x86_64-only wheels, cp27-cp37). Getting the literal repo
executing would need a Rosetta-emulated Python <=3.7, high effort for
uncertain payoff. A from-scratch third-party PyTorch port of this paper
(oscar-rincon/Replication-PINNs) exists but is not the author's own code —
grading against it would silently change what's being measured from
"matches maziarraissi/PINNs" to "matches a third party's reimplementation."
Decided with the user: compare the *real* repo file's own masked-out
expression (extracted at runtime via `ast`, not hand-transcribed) against
the LLM's fill-in, using randomized numeric evaluation over the same free
variables — weaker evidence than full execution, but honest about that
weakness and still graded against the author's own unmodified file content.

One function's return expression is masked per target — not a whole file,
not a whole training script — mirroring AutoExperiment's function-level
masking and Paper2Code's per-target scoping.
"""

from __future__ import annotations

import ast
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

from harness.llm_client import LLMClient

REPO_ROOT = Path(__file__).resolve().parent.parent / "papers" / "pinn-1" / "repo"


@dataclass(frozen=True)
class MaskedTarget:
    target_id: str
    claim_text: str
    repo_file: str  # relative to REPO_ROOT
    function_name: str
    masked_names: tuple[str, ...]  # variable name(s) assigned inside the function to mask
    free_vars: tuple[str, ...]  # names available to both ground truth and the fill-in
    constants: dict = field(default_factory=dict)  # name -> numeric value, substituted before eval


MASKED_TARGETS: list[MaskedTarget] = [
    MaskedTarget(
        target_id="the-relative-l2-norm-prediction-error-fo",  # continuous Burgers
        claim_text=(
            "the PDE-residual function net_f(x, t) for the continuous time "
            "Burgers' equation model, given u and its derivatives u_t, u_x, "
            "u_xx already computed by automatic differentiation"
        ),
        repo_file="appendix/continuous_time_inference (Burgers)/Burgers.py",
        function_name="net_f",
        masked_names=("f",),
        free_vars=("u", "u_t", "u_x", "u_xx", "nu"),
        constants={"nu": 0.01 / math.pi},
    ),
    MaskedTarget(
        target_id="the-relative-l2-norm-prediction-error-fo-2",  # Schrodinger
        claim_text=(
            "the PDE-residual function net_f_uv(x, t) for the continuous time "
            "nonlinear Schrodinger equation model, given u, v and their "
            "derivatives u_t, u_xx, v_t, v_xx already computed by automatic "
            "differentiation"
        ),
        repo_file="main/continuous_time_inference (Schrodinger)/Schrodinger.py",
        function_name="net_f_uv",
        masked_names=("f_u", "f_v"),
        free_vars=("u", "v", "u_t", "u_xx", "v_t", "v_xx"),
        constants={},
    ),
]


class MaskingError(Exception):
    """Raised when the real repo file's expected structure isn't found —
    signals the extraction logic is stale relative to the repo, not a
    generation failure."""


class _StripSelfAttr(ast.NodeTransformer):
    """Rewrites `self.<attr>` (e.g. `self.nu`) to a bare `<attr>` Name, so the
    extracted expression can be evaluated against MaskedTarget.constants'
    plain names — the real repo stores per-instance constants as attributes,
    but the masking prompt exposes them to the model as ordinary free
    variables (mt.free_vars), so ground truth must use the same names to be
    comparable."""

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            return ast.copy_location(ast.Name(id=node.attr, ctx=ast.Load()), node)
        return self.generic_visit(node)


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise MaskingError(f"function {name!r} not found")


def extract_ground_truth(mt: MaskedTarget) -> dict[str, str]:
    """Pulls the real, unmodified expression(s) assigned to `mt.masked_names`
    out of the actual repo file, via `ast` — not a hand-transcribed copy, so
    this stays correct if the repo file it reads ever changes."""
    path = REPO_ROOT / mt.repo_file
    source = path.read_text()
    tree = ast.parse(source)
    fn = _find_function(tree, mt.function_name)

    found: dict[str, str] = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in mt.masked_names:
                stripped = _StripSelfAttr().visit(ast.parse(ast.unparse(node.value), mode="eval"))
                found[target.id] = ast.unparse(stripped)

    missing = set(mt.masked_names) - found.keys()
    if missing:
        raise MaskingError(
            f"{mt.repo_file}::{mt.function_name}: could not find assignment(s) to {sorted(missing)}"
        )
    return found


_MASKED_FUNCTION_PROMPT = """\
You are filling in one masked function from a real, published research
codebase (the PINN paper's own reference implementation), not writing new
research code from scratch.

## What this function computes
{claim_text}

## Available intermediate values (already computed above this point by
## automatic differentiation; you may use them directly in your expression)
{free_vars_list}

## Task
Write the single Python expression this function assigns to each of the
following name(s): {masked_names_list}.

Return ONLY a JSON object mapping each name to its expression as a plain
string, e.g. {{"f": "u_t + u*u_x - nu*u_xx"}}. Use only the available names
listed above plus ordinary Python arithmetic operators (+ - * / **). Do not
use tf.*, np.*, or any function call — a bare arithmetic expression only.
"""


def generate_masked_fill(mt: MaskedTarget, llm: LLMClient | None = None) -> dict[str, str]:
    """One LLM call filling in the masked expression(s), given only the
    claim and the names of already-computed intermediate values — never the
    real repo's own expression. Returns {name: expression_source}."""
    client = llm or LLMClient()
    prompt = _MASKED_FUNCTION_PROMPT.format(
        claim_text=mt.claim_text,
        free_vars_list=", ".join(mt.free_vars),
        masked_names_list=", ".join(mt.masked_names),
    )
    raw = client.complete([{"role": "user", "content": prompt}], max_tokens=1024, json_mode=True)
    parsed = json.loads(raw)
    missing = set(mt.masked_names) - parsed.keys()
    if missing:
        raise MaskingError(f"model response missing expression(s) for {sorted(missing)}")
    return {name: str(parsed[name]) for name in mt.masked_names}


# ------------------------------------------------------- expression safety

_ALLOWED_NODE_TYPES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)


def _safe_compile(expr_source: str, allowed_names: set[str]) -> ast.Expression:
    """Parses `expr_source` as a single arithmetic expression and rejects
    anything beyond +-*/** over named values and numeric literals — no
    calls, attributes, subscripts, or comprehensions. This is evaluating an
    LLM's own text output, so the expression is treated as untrusted input,
    not executed via a bare `eval` of arbitrary Python."""
    tree = ast.parse(expr_source, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODE_TYPES):
            raise MaskingError(f"disallowed syntax in expression {expr_source!r}: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in allowed_names:
            raise MaskingError(f"expression {expr_source!r} references unknown name {node.id!r}")
    return tree


def _random_eval(expr_source: str, allowed_names: set[str], values: dict[str, float]) -> float:
    tree = _safe_compile(expr_source, allowed_names)
    code = compile(tree, "<masked-expr>", "eval")
    return eval(code, {"__builtins__": {}}, dict(values))  # noqa: S307 — sandboxed via _safe_compile


def functionally_equivalent(
    ground_truth: str,
    candidate: str,
    free_vars: tuple[str, ...],
    constants: dict[str, float],
    trials: int = 25,
    tol: float = 1e-6,
    seed: int = 0,
) -> tuple[bool, float]:
    """Evaluates both expressions at the same random points over `free_vars`
    (with `constants` fixed) and reports whether they agree everywhere
    within `tol`. This is a functional-equivalence check, not a literal AST
    diff — algebraically identical forms (e.g. differently grouped terms)
    correctly compare equal. Returns (equivalent, max_abs_diff)."""
    allowed_names = set(free_vars) | set(constants)
    rng = random.Random(seed)
    max_diff = 0.0
    for _ in range(trials):
        values = {name: rng.uniform(-3.0, 3.0) for name in free_vars}
        values.update(constants)
        gt_val = _random_eval(ground_truth, allowed_names, values)
        cand_val = _random_eval(candidate, allowed_names, values)
        max_diff = max(max_diff, abs(gt_val - cand_val))
        if max_diff > tol:
            return False, max_diff
    return True, max_diff


@dataclass
class MaskingResult:
    target_id: str
    per_name: dict[str, dict]  # name -> {ground_truth, candidate, equivalent, max_abs_diff}
    passed: bool


def run_masking_eval(mt: MaskedTarget, llm: LLMClient | None = None) -> MaskingResult:
    ground_truth = extract_ground_truth(mt)
    candidate = generate_masked_fill(mt, llm=llm)

    per_name = {}
    all_passed = True
    for name in mt.masked_names:
        equivalent, max_diff = functionally_equivalent(
            ground_truth[name], candidate[name], mt.free_vars, mt.constants
        )
        per_name[name] = {
            "ground_truth": ground_truth[name],
            "candidate": candidate[name],
            "equivalent": equivalent,
            "max_abs_diff": max_diff,
        }
        all_passed = all_passed and equivalent

    return MaskingResult(target_id=mt.target_id, per_name=per_name, passed=all_passed)


def run_all(llm: LLMClient | None = None) -> list[MaskingResult]:
    return [run_masking_eval(mt, llm=llm) for mt in MASKED_TARGETS]

"""Rubric tree — docs/ARCHITECTURE.md §3.7, Phase 4.

A PaperBench-style weighted hierarchical rubric: internal nodes carry a
weight and children, leaves carry a weight and one of three leaf types
(result_match, execution, code_development). A node's score is the
weight-normalized mean of its children's scores, so partial progress shows
up as partial credit instead of collapsing into one binary verdict.

Two deliberate properties, both of which this module enforces rather than
assumes:

- **Rubrics are authored from the paper, not from the workspace.** The
  rubric files under rubrics/ were written by reading the paper's own
  claims; they are not a copy of the workspace's target tree, and where the
  two disagree (a paper claim the workspace never targeted, a tolerance the
  workspace set differently) that disagreement is the measurement, not a
  bug. See eval/external_grader/disagreement.py.
- **`internal_target_ids` is comparison-only metadata.** It exists so
  disagreement.py can line a rubric claim up against the workspace rows it
  corresponds to. `validate_tree` allows it; nothing in grade.py reads it.
  tests/test_external_grader.py pins that: corrupting every
  internal_target_ids value must not change a single grade.

Withheld leaves (a code_development leaf with no LLM judge configured, an
execution leaf when re-execution is disabled) score `None` rather than 0.
They drop out of their parent's weight normalization and are reported as
withheld weight — a grader that silently scored them zero would understate
the submission, and one that scored them 1.0 would launder an ungraded
node into credit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

RUBRIC_DIR = Path(__file__).resolve().parent / "rubrics"

LEAF_TYPES = frozenset({"result_match", "execution", "code_development"})


class RubricError(Exception):
    pass


@dataclass(frozen=True)
class RubricNode:
    id: str
    requirement: str
    weight: float
    leaf_type: str | None = None
    children: tuple["RubricNode", ...] = ()
    # leaf-type-specific configuration, passed through to grade.py verbatim
    config: dict = field(default_factory=dict)
    # comparison-only; see module docstring. Never read while grading.
    internal_target_ids: tuple[str, ...] = ()
    # True when the rubric file spelled internal_target_ids out explicitly.
    # An explicit empty list is how a rubric declares "this is a paper claim
    # the workspace never targeted at all" — a coverage gap, distinct from a
    # node that simply isn't claim-level.
    declares_targets: bool = False

    @property
    def is_leaf(self) -> bool:
        return self.leaf_type is not None


_NODE_KEYS = {
    "id",
    "requirement",
    "weight",
    "leaf_type",
    "children",
    "internal_target_ids",
}


def _parse_node(raw: dict, path: str) -> RubricNode:
    unknown = set(raw) - _NODE_KEYS - {"config"}
    # Leaf config is spelled inline in the JSON (paper_value, tolerance,
    # code_locator, ...) so the rubric files stay readable; anything not a
    # structural key becomes config.
    config = {k: raw[k] for k in unknown}
    for key in ("id", "requirement", "weight"):
        if key not in raw:
            raise RubricError(f"{path}: node is missing required key {key!r}")
    leaf_type = raw.get("leaf_type")
    children_raw = raw.get("children", [])
    if leaf_type is not None:
        if leaf_type not in LEAF_TYPES:
            raise RubricError(
                f"{path}/{raw['id']}: unknown leaf_type {leaf_type!r}; "
                f"known: {sorted(LEAF_TYPES)}"
            )
        if children_raw:
            raise RubricError(f"{path}/{raw['id']}: a leaf node cannot have children")
    elif not children_raw:
        raise RubricError(
            f"{path}/{raw['id']}: internal node has no children and no leaf_type"
        )
    if not isinstance(raw["weight"], (int, float)) or raw["weight"] <= 0:
        raise RubricError(f"{path}/{raw['id']}: weight must be a positive number")
    return RubricNode(
        id=raw["id"],
        requirement=raw["requirement"],
        weight=float(raw["weight"]),
        leaf_type=leaf_type,
        children=tuple(_parse_node(c, path) for c in children_raw),
        config=config,
        internal_target_ids=tuple(raw.get("internal_target_ids", ())),
        declares_targets="internal_target_ids" in raw,
    )


@dataclass(frozen=True)
class Rubric:
    paper_id: str
    authored_from: str
    scope_notes: str
    root: RubricNode

    def walk(self):
        """Depth-first over every node, root first."""

        def _walk(node: RubricNode):
            yield node
            for child in node.children:
                yield from _walk(child)

        yield from _walk(self.root)

    def leaves(self):
        return [n for n in self.walk() if n.is_leaf]

    def claim_nodes(self) -> list[RubricNode]:
        """Nodes that map onto a single paper claim — the level at which the
        internal gate's verdict and this grader's score are compared. A claim
        node is any node that spells `internal_target_ids` out explicitly,
        including as an empty list (a paper claim the workspace never
        targeted)."""
        return [n for n in self.walk() if n.declares_targets]


def load_rubric(paper_id: str, rubric_dir: Path | None = None) -> Rubric:
    path = (rubric_dir or RUBRIC_DIR) / f"{paper_id}.json"
    if not path.is_file():
        raise RubricError(f"no rubric for paper {paper_id!r} at {path}")
    raw = json.loads(path.read_text())
    for key in ("paper_id", "authored_from", "scope_notes", "root"):
        if key not in raw:
            raise RubricError(f"{path}: rubric is missing required key {key!r}")
    root = _parse_node(raw["root"], str(path))
    validate_tree(root)
    return Rubric(
        paper_id=raw["paper_id"],
        authored_from=raw["authored_from"],
        scope_notes=raw["scope_notes"],
        root=root,
    )


def validate_tree(root: RubricNode) -> None:
    seen: set[str] = set()
    for node in _iter(root):
        if node.id in seen:
            raise RubricError(f"duplicate node id {node.id!r}")
        seen.add(node.id)


def _iter(node: RubricNode):
    yield node
    for child in node.children:
        yield from _iter(child)


# ------------------------------------------------------------------ scoring


@dataclass
class ScoredNode:
    id: str
    requirement: str
    weight: float
    leaf_type: str | None
    score: float | None  # None == withheld (not graded), not zero
    reason: str
    children: list["ScoredNode"] = field(default_factory=list)
    detail: dict = field(default_factory=dict)

    @property
    def withheld_weight(self) -> float:
        """Fraction of this subtree's weight that went ungraded."""
        if not self.children:
            return 0.0 if self.score is not None else 1.0
        total = sum(c.weight for c in self.children)
        return sum(c.weight * c.withheld_weight for c in self.children) / total


def aggregate(node: RubricNode, leaf_grades: dict[str, ScoredNode]) -> ScoredNode:
    """Fold graded leaves back up the tree. Weight normalization happens
    among *graded* siblings only, so a withheld leaf neither helps nor hurts
    the score — it is reported separately as withheld weight."""
    if node.is_leaf:
        return leaf_grades[node.id]

    children = [aggregate(child, leaf_grades) for child in node.children]
    graded = [c for c in children if c.score is not None]
    if not graded:
        return ScoredNode(
            id=node.id,
            requirement=node.requirement,
            weight=node.weight,
            leaf_type=None,
            score=None,
            reason="every child was withheld — nothing graded in this subtree",
            children=children,
        )
    total_weight = sum(c.weight for c in graded)
    score = sum(c.weight * c.score for c in graded) / total_weight
    withheld = sum(c.weight for c in children if c.score is None)
    reason = f"weighted mean of {len(graded)} graded child node(s)"
    if withheld:
        reason += f"; {withheld:g} of {withheld + total_weight:g} child weight withheld"
    return ScoredNode(
        id=node.id,
        requirement=node.requirement,
        weight=node.weight,
        leaf_type=None,
        score=score,
        reason=reason,
        children=children,
    )

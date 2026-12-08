"""Acceptance-rule evaluation (§3.1's comparison_record C_j).

The acceptance rule is fixed on the target at creation time (harness/
workspace.py:add_target) and this module never mutates it — it only reads
a rule and a candidate result and reports whether they match.

Phase 1 only needs the numeric case; distributional/structural/visual
acceptance types are Phase 2+ concerns and are deliberately not stubbed
out here until a real target needs them.
"""

from __future__ import annotations


def evaluate(acceptance_rule: dict, candidate) -> tuple[bool, float]:
    """Returns (passed, discrepancy)."""
    rule_type = acceptance_rule["type"]
    if rule_type == "tolerance":
        expected = acceptance_rule["expected"]
        atol = acceptance_rule["atol"]
        discrepancy = abs(candidate - expected)
        return discrepancy <= atol, discrepancy
    raise ValueError(f"unsupported acceptance rule type: {rule_type!r}")

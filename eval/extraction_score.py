"""Claim recall and precision of target extraction against a hand-labelled list.

A gold claim and an extracted target match when the values agree and the
claim's own text names the quantity and the setting. Matching is one-to-one, so
two targets for the same claim count once for recall and cost precision.
No model is involved.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

GOLD_DIR = Path(__file__).resolve().parent / "gold_claims"
DEFAULT_VALUE_TOLERANCE = 1e-3  # relative


class GoldNotApproved(Exception):
    pass


def load_gold(paper_id: str, gold_dir: Path = GOLD_DIR) -> list[dict]:
    path = gold_dir / f"{paper_id}.json"
    if not path.is_file():
        raise GoldNotApproved(f"{path} does not exist; see {gold_dir / 'README.md'}")
    data = json.loads(path.read_text())
    if data.get("status") != "approved" or not data.get("approved_by"):
        raise GoldNotApproved(f'{path} is not approved: set "status": "approved" and "approved_by"')
    claims = data.get("claims") or []
    if not claims:
        raise GoldNotApproved(f"{path} lists no claims")
    ids = [c.get("id") for c in claims]
    if len(set(ids)) != len(ids) or not all(ids):
        raise GoldNotApproved(f"{path}: every claim needs a unique id")
    for claim in claims:
        if not claim.get("quantity_patterns") or "value" not in claim:
            raise GoldNotApproved(f'{path}: claim {claim["id"]} needs "quantity_patterns" and "value"')
    return claims


def matches(gold: dict, target: dict) -> bool:
    claim = target["claim_text"]
    # The parent claim is appended as "(supports: ...)". It may name the
    # setting, but it must not supply the quantity.
    own = claim.split(" (supports:")[0]
    everything = f"{claim} {target.get('source_location', '')}"
    if not all(re.search(p, own, re.IGNORECASE) for p in gold["quantity_patterns"]):
        return False
    if not all(re.search(p, everything, re.IGNORECASE) for p in gold.get("setting_patterns", [])):
        return False
    if gold["value"] is None:
        return True
    value = target.get("acceptance_rule", {}).get("expected")
    if not isinstance(value, (int, float)):
        return False
    tolerance = gold.get("value_tolerance", DEFAULT_VALUE_TOLERANCE)
    # A table with a scale factor or a percent sign can be read two ways.
    return any(abs(value - stated) <= tolerance * max(abs(stated), 1e-12)
               for stated in (gold["value"], *gold.get("also_accept", [])))


def assign(gold: list[dict], targets: list[dict]) -> dict[int, int]:
    """{gold index: target index}, as many pairs as possible."""
    edges = [[j for j, t in enumerate(targets) if matches(g, t)] for g in gold]
    owner: dict[int, int] = {}

    def place(i: int, seen: set[int]) -> bool:
        for j in edges[i]:
            if j not in seen:
                seen.add(j)
                if j not in owner or place(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    for i in range(len(gold)):
        place(i, set())
    return {i: j for j, i in owner.items()}


def score(gold: list[dict], targets: list[dict]) -> dict:
    pairs = assign(gold, targets)
    used = set(pairs.values())
    missed = []
    for i, claim in enumerate(gold):
        if i in pairs:
            continue
        # Shown so that a pattern that is too strict is visible to a reader.
        same_value = [
            t["id"] for j, t in enumerate(targets)
            if j not in used and claim["value"] is not None
            and matches({**claim, "quantity_patterns": [], "setting_patterns": []}, t)
        ]
        missed.append({"id": claim["id"], "quantity": claim.get("quantity", ""),
                       "value": claim["value"], "unmatched_targets_with_this_value": same_value})
    return {
        "gold": len(gold),
        "extracted": len(targets),
        "matched": len(pairs),
        "recall": len(pairs) / len(gold) if gold else 0.0,
        "precision": len(pairs) / len(targets) if targets else 0.0,
        "missed": missed,
        "extra": [t["id"] for j, t in enumerate(targets) if j not in used],
    }

"""Recall and precision against a gold list, and the refusal to score a draft."""

import json

import pytest

from eval import extraction_score as es


def _gold(claim_id, patterns, value, **extra):
    return {"id": claim_id, "quantity": claim_id, "value": value, "quantity_patterns": patterns, **extra}


def _target(target_id, claim, value, source="Table 1"):
    return {"id": target_id, "claim_text": claim, "source_location": source,
            "acceptance_rule": {"type": "tolerance", "expected": value, "atol": 0.1}}


def test_recall_precision_and_one_to_one_matching():
    gold = [
        _gold("u", [r"coefficient of u\b"], -4.0),
        _gold("v", [r"coefficient of v\b"], 2.0),
        _gold("w", [r"coefficient of w\b"], 7.0),
    ]
    targets = [
        _target("t-u", "the coefficient of u equals -4", -4.0),
        _target("t-u-again", "the coefficient of u equals -4", -4.0),
        _target("t-v-wrong", "the coefficient of v equals 3", 3.0),
    ]
    result = es.score(gold, targets)
    assert (result["matched"], result["recall"], result["precision"]) == (1, 1 / 3, 1 / 3)
    assert [m["id"] for m in result["missed"]] == ["v", "w"]
    assert result["extra"] == ["t-u-again", "t-v-wrong"]


def test_the_parent_claim_names_a_setting_but_never_the_quantity():
    target = _target("t", "the coefficient of u equals -4 (supports: the decay model recovers v)", -4.0)
    assert es.matches(_gold("u", ["coefficient of u"], -4.0, setting_patterns=["decay"]), target)
    assert not es.matches(_gold("v", [r"\bv\b"], -4.0), target)


def test_matching_finds_the_largest_assignment_not_the_first():
    gold = [_gold("any", ["rate"], 1.0), _gold("specific", ["rate", "fast"], 1.0)]
    targets = [_target("t-fast", "the fast rate is 1", 1.0), _target("t-slow", "the slow rate is 1", 1.0)]
    assert es.score(gold, targets)["matched"] == 2


def test_a_missed_claim_lists_unmatched_targets_with_the_same_value():
    result = es.score([_gold("u", ["no such words"], -4.0)], [_target("t", "u is -4", -4.0)])
    assert result["missed"][0]["unmatched_targets_with_this_value"] == ["t"]


@pytest.mark.parametrize("content", [
    None,
    {"status": "draft", "approved_by": "x", "claims": [_gold("u", ["u"], 1.0)]},
    {"status": "approved", "claims": [_gold("u", ["u"], 1.0)]},
    {"status": "approved", "approved_by": "x", "claims": []},
])
def test_an_unapproved_or_empty_list_is_refused(tmp_path, content):
    if content:
        (tmp_path / "p.json").write_text(json.dumps(content))
    with pytest.raises(es.GoldNotApproved):
        es.load_gold("p", tmp_path)


def test_an_approved_list_loads(tmp_path):
    claims = [_gold("u", ["u"], 1.0)]
    (tmp_path / "p.json").write_text(json.dumps({"status": "approved", "approved_by": "x", "claims": claims}))
    assert es.load_gold("p", tmp_path) == claims


def test_also_accept_reads_a_scaled_number_either_way():
    gold = {"id": "g", "quantity_patterns": ["energy"], "value": 0.38, "also_accept": [0.00038]}
    for expected in (0.38, 0.00038):
        assert es.matches(gold, _target("t", "energy error", expected))
    assert not es.matches(gold, _target("t", "energy error", 0.038))

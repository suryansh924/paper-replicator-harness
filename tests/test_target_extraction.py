import json

import pytest

from harness.generation import target_extraction as te
from harness.workspace import Workspace


# approves any claim index used by these tests
_APPROVE = json.dumps({"verdicts": [{"index": i, "supported": True} for i in range(10)]})


class _FakeLLM:
    def __init__(self, response_text: str, reviews=()):
        self.response_text = response_text
        self.reviews = list(reviews)
        self.calls = []

    def complete_with_pdf(self, pdf_path, prompt, **kwargs):
        self.calls.append({"pdf_path": pdf_path, "prompt": prompt, **kwargs})
        if prompt.startswith("You are reviewing"):
            return self.reviews.pop(0) if self.reviews else _APPROVE
        return self.response_text


def _payload(targets):
    return json.dumps({"targets": targets})


def _numeric_target(claim_text="Lorenz coefficient recovered", parent="SINDy recovers Lorenz"):
    return {
        "parent_claim": parent,
        "claim_text": claim_text,
        "source_location": "Section 3.2, Eq. 7",
        "kind": "numeric",
        "acceptance_rule": {"type": "tolerance", "expected": 10.0, "atol": 0.01},
    }


def test_extract_targets_parses_valid_json(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    llm = _FakeLLM(_payload([_numeric_target()]))

    targets = te.extract_targets(pdf, llm=llm)

    assert len(targets) == 1
    assert targets[0]["kind"] == "numeric"
    assert llm.calls[0]["json_mode"] is True


def test_extract_targets_strips_markdown_fence(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    fenced = "```json\n" + _payload([_numeric_target()]) + "\n```"
    llm = _FakeLLM(fenced)

    targets = te.extract_targets(pdf, llm=llm)
    assert len(targets) == 1


def test_extract_targets_rejects_empty_list(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    llm = _FakeLLM(_payload([]))
    with pytest.raises(ValueError, match="no usable targets"):
        te.extract_targets(pdf, llm=llm)


def test_extract_targets_rejects_missing_fields(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    bad = {"claim_text": "x"}  # missing source_location/kind/acceptance_rule
    llm = _FakeLLM(_payload([bad]))
    with pytest.raises(ValueError, match="missing fields"):
        te.extract_targets(pdf, llm=llm)


def test_write_targets_registers_rows_with_folded_parent_claim(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="papers/sindy/paper.pdf", paper_hash="deadbeef")

    rows = te.write_targets(ws, [_numeric_target()])

    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "pending"
    assert "supports: SINDy recovers Lorenz" in row["claim_text"]
    matrix = ws.read_matrix()
    assert len(matrix["targets"]) == 1


def test_write_targets_dedupes_ids_from_similar_claims(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="papers/sindy/paper.pdf", paper_hash="deadbeef")

    rows = te.write_targets(
        ws,
        [
            _numeric_target(claim_text="Lorenz sigma coefficient"),
            _numeric_target(claim_text="Lorenz sigma coefficient"),
        ],
    )

    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))


def test_extract_and_register_end_to_end(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="papers/sindy/paper.pdf", paper_hash="deadbeef")
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    llm = _FakeLLM(_payload([_numeric_target(), _numeric_target(claim_text="rho coefficient")]))

    rows = te.extract_and_register(pdf, ws, llm=llm)

    assert len(rows) == 2
    assert all(r["status"] == "pending" for r in rows)


def test_doubted_claim_is_still_registered_and_flagged(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="papers/sindy/paper.pdf", paper_hash="deadbeef")
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    review = json.dumps({"verdicts": [{"index": 0, "supported": True},
                                      {"index": 1, "supported": False, "problem": "paper has xz, not xy"}]})
    llm = _FakeLLM(
        _payload([_numeric_target(), _numeric_target(claim_text="xy coefficient")]), reviews=[review]
    )
    rows = te.extract_and_register(pdf, ws, llm=llm)
    assert len(rows) == 2
    events = [e for e in ws.read_ledger()["history"] if e["event"] == "claim_flagged"]
    assert events[0]["detail"]["subject"] == rows[1]["id"]
    assert events[0]["detail"]["reason"] == "paper has xz, not xy"


def test_a_claim_covering_several_numbers_becomes_one_target_each(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    aggregate = _numeric_target("all rate constants are recovered", parent="the model is identified")
    aggregate["quantities"] = [
        {"name": "the coefficient of u in du/dt", "expected": -4.0, "atol": 0.08},
        {"name": "the coefficient of v in du/dt", "expected": 2.0, "atol": 0.04},
    ]
    single = _numeric_target("one number")
    single["quantities"] = [{"name": "one number", "expected": 10.0, "atol": 0.01}]
    llm = _FakeLLM(_payload([aggregate, single]))

    targets = te.extract_targets(pdf, llm=llm)

    assert [t["claim_text"] for t in targets] == [
        "the coefficient of u in du/dt equals -4.0",
        "the coefficient of v in du/dt equals 2.0",
        "one number",
    ]
    assert targets[1]["acceptance_rule"] == {"type": "tolerance", "expected": 2.0, "atol": 0.04}
    assert all(t["parent_claim"] for t in targets)

    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="p.pdf", paper_hash="0" * 64)
    rows = te.write_targets(ws, targets)
    assert len({row["id"] for row in rows}) == 3


def test_a_quantity_without_its_own_tolerance_is_an_error(tmp_path):
    target = _numeric_target()
    target["quantities"] = [{"name": "a", "expected": 1.0, "atol": 0.1}, {"name": "b", "expected": 2.0}]
    with pytest.raises(ValueError, match="atol"):
        te.split_quantities([target])

import json

import pytest

from harness.generation import method_reconstruction as mr
from harness.workspace import Workspace


_APPROVE = json.dumps({"claim_ok": True, "spec_ok": True})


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


def _row(target_id="lorenz-x-coeff"):
    return {
        "id": target_id,
        "claim_text": "coefficient of y in dx/dt equals 10",
        "source_location": "Section 3.2",
        "kind": "numeric",
        "acceptance_rule": {"type": "tolerance", "expected": 10.0, "atol": 0.003},
    }


def _payload(spec="## Equations / algorithm\n...\n## Build order\n1. ...\n## Assumptions\n- ...", gaps=None):
    return json.dumps({"spec_markdown": spec, "gaps": gaps or []})


def test_reconstruct_method_parses_valid_json(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    llm = _FakeLLM(_payload())

    payload = mr.reconstruct_method(pdf, _row(), llm=llm)

    assert "Build order" in payload["spec_markdown"]
    assert payload["gaps"] == []
    assert llm.calls[0]["json_mode"] is True


def test_reconstruct_method_strips_markdown_fence(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    llm = _FakeLLM("```json\n" + _payload() + "\n```")

    payload = mr.reconstruct_method(pdf, _row(), llm=llm)
    assert "Build order" in payload["spec_markdown"]


def test_reconstruct_method_rejects_empty_spec(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    llm = _FakeLLM(_payload(spec=""))
    with pytest.raises(ValueError, match="no spec_markdown"):
        mr.reconstruct_method(pdf, _row(), llm=llm)


def test_reconstruct_method_rejects_malformed_gap(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    bad_gap = {"question": "what noise level?"}  # missing other required fields
    llm = _FakeLLM(_payload(gaps=[bad_gap]))
    with pytest.raises(ValueError, match="missing fields"):
        mr.reconstruct_method(pdf, _row(), llm=llm)


def test_write_method_writes_spec_and_gaps(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="papers/sindy/paper.pdf", paper_hash="deadbeef")
    ws.add_target(
        target_id="lorenz-x-coeff",
        claim_text="coefficient of y in dx/dt equals 10",
        source_location="Section 3.2",
        kind="numeric",
        acceptance_rule={"type": "tolerance", "expected": 10.0, "atol": 0.003},
    )
    payload = {
        "spec_markdown": "## Equations / algorithm\nfoo\n## Build order\n1. bar\n## Assumptions\n- baz",
        "gaps": [
            {
                "question": "what threshold lambda was used?",
                "assumption_made": "lambda=0.025 as in the paper's Lorenz example",
                "how_tested": "check sensitivity of result at lambda=0.02 and 0.03",
                "supporting_evidence": "paper states 0.025 elsewhere for a similar system",
            }
        ],
    }

    mr.write_method(ws, "lorenz-x-coeff", payload)

    assert "Build order" in ws.read_spec("lorenz-x-coeff")
    gap_log = ws.read_gap_log()
    assert len(gap_log) == 1
    assert gap_log[0]["target_id"] == "lorenz-x-coeff"
    assert gap_log[0]["question"] == "what threshold lambda was used?"


def test_reconstruct_and_write_end_to_end(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="papers/sindy/paper.pdf", paper_hash="deadbeef")
    ws.add_target(
        target_id="lorenz-x-coeff",
        claim_text="coefficient of y in dx/dt equals 10",
        source_location="Section 3.2",
        kind="numeric",
        acceptance_rule={"type": "tolerance", "expected": 10.0, "atol": 0.003},
    )
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    llm = _FakeLLM(_payload())

    payload = mr.reconstruct_and_write(pdf, ws, "lorenz-x-coeff", llm=llm)

    assert "Build order" in payload["spec_markdown"]
    assert ws.read_spec("lorenz-x-coeff")


def test_reconstruct_and_write_unknown_target_raises(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="papers/sindy/paper.pdf", paper_hash="deadbeef")
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    with pytest.raises(ValueError, match="unknown target"):
        mr.reconstruct_and_write(pdf, ws, "nonexistent", llm=_FakeLLM(_payload()))


def test_reconstruction_prompt_hides_tolerance_and_forbids_stating_the_result(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    llm = _FakeLLM(_payload())
    mr.reconstruct_method(pdf, _row(), llm=llm)
    prompt = llm.calls[0]["prompt"]
    assert '"atol"' not in prompt and "0.003" not in prompt
    assert '"expected": 10.0' in prompt  # which quantity is graded, not how tightly
    assert "Do NOT state the paper's reported" in prompt


def _ws_with_target(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="papers/sindy/paper.pdf", paper_hash="deadbeef")
    ws.add_target("lorenz-x-coeff", "coefficient of y in dx/dt equals 10", "Section 3.2",
                  "numeric", {"type": "tolerance", "expected": 10.0, "atol": 0.003})
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    return ws, pdf


_REJECT = json.dumps({"claim_ok": True, "spec_ok": False, "spec_problem": "reports the x term"})


def test_rejected_spec_is_rewritten_with_the_reviewers_reason(tmp_path):
    ws, pdf = _ws_with_target(tmp_path)
    llm = _FakeLLM(_payload(), reviews=[_REJECT])
    mr.reconstruct_and_write(pdf, ws, "lorenz-x-coeff", llm=llm)
    assert ws.read_spec("lorenz-x-coeff")
    assert "reports the x term" in llm.calls[2]["prompt"]
    assert any(e["event"] == "spec_rejected" for e in ws.read_ledger()["history"])


def test_spec_that_never_passes_review_is_not_written(tmp_path):
    ws, pdf = _ws_with_target(tmp_path)
    llm = _FakeLLM(_payload(), reviews=[_REJECT] * 3)
    with pytest.raises(mr.SpecRejectedError):
        mr.reconstruct_and_write(pdf, ws, "lorenz-x-coeff", llm=llm)
    with pytest.raises(Exception, match="no spec"):
        ws.read_spec("lorenz-x-coeff")
    assert ws.read_matrix()["targets"][0]["status"] == "pending"


def test_review_without_a_verdict_is_not_a_pass(tmp_path):
    ws, pdf = _ws_with_target(tmp_path)
    with pytest.raises(ValueError, match="no usable verdict"):
        mr.reconstruct_and_write(pdf, ws, "lorenz-x-coeff", llm=_FakeLLM(_payload(), reviews=["{}"] * 3))


def test_doubt_about_the_claim_does_not_block_the_spec(tmp_path):
    ws, pdf = _ws_with_target(tmp_path)
    doubt = json.dumps({"claim_ok": False, "claim_problem": "odd claim", "spec_ok": True})
    mr.reconstruct_and_write(pdf, ws, "lorenz-x-coeff", llm=_FakeLLM(_payload(), reviews=[doubt]))
    assert ws.read_spec("lorenz-x-coeff")
    assert any(e["event"] == "claim_flagged" for e in ws.read_ledger()["history"])

import pytest

from harness.generation import codegen
from harness.workspace import Workspace


class _FakeLLM:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def complete(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        return self.responses.pop(0)


def _row(target_id="lorenz-x-coeff"):
    return {
        "id": target_id,
        "claim_text": "coefficient of y in dx/dt equals 10",
        "acceptance_rule": {"type": "tolerance", "expected": 10.0, "atol": 0.003},
    }


def _ws(tmp_path, target_id="lorenz-x-coeff", spec="## Build order\n1. do the thing\n"):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="papers/sindy/paper.pdf", paper_hash="deadbeef")
    ws.add_target(
        target_id=target_id,
        claim_text=_row(target_id)["claim_text"],
        source_location="Section 3.2",
        kind="numeric",
        acceptance_rule=_row(target_id)["acceptance_rule"],
    )
    ws.write_spec(target_id, spec)
    return ws


def test_generate_code_never_exposes_expected_value_or_tolerance():
    """The claim says "equals 10". The old version of this test only checked
    for the strings "10.0" and "0.003", so it passed while "equals 10" was
    in the prompt. Check by value instead, over the whole prompt."""
    llm = _FakeLLM(["print('hi')"])
    row = _row()
    codegen.generate_code(row, "## Build order\n1. x", 1, None, None, llm)
    prompt = llm.calls[0]["messages"][0]["content"]
    assert codegen.expected_value_mentions(prompt, row["acceptance_rule"]) == []
    assert "equals [withheld]" in prompt
    assert "0.003" not in prompt
    assert "atol" not in prompt.lower()
    assert "acceptance_rule" not in prompt.lower()


@pytest.mark.parametrize(
    "claim, rule, gone, kept",
    [
        # PINN-style: a reported output, with configuration numbers to keep
        ("error with Nu = 100 and Nf = 10,000 equals 0.00067",
         {"type": "tolerance", "expected": 0.00067, "atol": 5e-5}, "0.00067", ["Nu = 100", "10,000"]),
        ("error equals 6.7e-4", {"type": "tolerance", "expected": 0.00067, "atol": 5e-5}, "6.7e-4", []),
        ("error equals 6.7 \u00d7 10^-4", {"type": "tolerance", "expected": 0.00067, "atol": 5e-5}, "10^-4", []),
        # sign-insensitive, unicode minus, fractions
        ("coefficient of x equals \u221210 (i.e. -sigma)", {"type": "tolerance", "expected": -10.0, "atol": 0.003}, "10", []),
        ("coefficient of z equals -2.6665 (beta=8/3)",
         {"type": "tolerance", "expected": -2.6666666666666665, "atol": 0.0008}, "8/3", []),
        # "1D" and "x^2" are not the value 1
        ("coefficient of mu*x^2 in the 1D map equals -1.0",
         {"type": "tolerance", "expected": -1.0, "atol": 0.001}, "-1.0", ["x^2", "1D"]),
    ],
)
def test_redact_expected_value_formats(claim, rule, gone, kept):
    out = codegen.redact_expected_value(claim, rule)
    assert gone not in out
    assert "[withheld]" in out
    assert codegen.expected_value_mentions(out, rule) == []
    for k in kept:
        assert k in out


def test_retry_prompt_also_has_the_value_withheld():
    llm = _FakeLLM(["print('hi')"])
    last_run = {"success": False, "returncode": 1, "stdout": "", "stderr": "boom"}
    codegen.generate_code(_row(), "## Build order\n1. x", 2, last_run, "print(1)", llm)
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "equals 10" not in prompt


def test_generate_code_strips_markdown_fence():
    llm = _FakeLLM(["```python\nprint('hi')\n```"])
    code = codegen.generate_code(_row(), "## Build order\n1. x", 1, None, None, llm)
    assert code == "print('hi')"


def test_generate_code_first_attempt_has_no_retry_suffix():
    llm = _FakeLLM(["print('hi')"])
    codegen.generate_code(_row(), "## Build order\n1. x", 1, None, None, llm)
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "Previous attempt failed" not in prompt


def test_generate_code_retry_includes_previous_code_and_stderr():
    llm = _FakeLLM(["print('fixed')"])
    last_run = {"success": False, "returncode": 1, "stdout": "", "stderr": "NameError: x undefined"}
    codegen.generate_code(
        _row(), "## Build order\n1. x", 2, last_run, "print('broken'", llm
    )
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "Previous attempt failed" in prompt
    assert "print('broken'" in prompt
    assert "NameError: x undefined" in prompt


def test_make_generator_reads_spec_from_workspace(tmp_path):
    ws = _ws(tmp_path, spec="## Build order\n1. integrate the ODE\n")
    llm = _FakeLLM(["print('ok')"])
    generate = codegen.make_generator(ws, llm=llm)

    generate(_row(), 1, None)

    prompt = llm.calls[0]["messages"][0]["content"]
    assert "integrate the ODE" in prompt


def test_make_generator_feeds_back_previous_code_on_retry(tmp_path):
    ws = _ws(tmp_path)
    llm = _FakeLLM(["print('broken')", "print('fixed')"])
    generate = codegen.make_generator(ws, llm=llm)

    code1 = generate(_row(), 1, None)
    assert code1 == "print('broken')"

    last_run = {"success": False, "returncode": 1, "stdout": "", "stderr": "boom"}
    generate(_row(), 2, last_run)

    retry_prompt = llm.calls[1]["messages"][0]["content"]
    assert "print('broken')" in retry_prompt
    assert "boom" in retry_prompt


def test_make_generator_keeps_separate_code_history_per_target(tmp_path):
    ws = _ws(tmp_path, target_id="target-a")
    ws.add_target(
        target_id="target-b",
        claim_text="coefficient of z equals -1",
        source_location="Section 3.2",
        kind="numeric",
        acceptance_rule={"type": "tolerance", "expected": -1.0, "atol": 0.003},
    )
    ws.write_spec("target-b", "## Build order\n1. other thing\n")
    llm = _FakeLLM(["print('a1')", "print('b1')", "print('a2')"])
    generate = codegen.make_generator(ws, llm=llm)

    generate(_row("target-a"), 1, None)
    generate(_row("target-b"), 1, None)
    last_run = {"success": False, "returncode": 1, "stdout": "", "stderr": "err-a"}
    generate(_row("target-a"), 2, last_run)

    retry_prompt = llm.calls[2]["messages"][0]["content"]
    assert "print('a1')" in retry_prompt
    assert "print('b1')" not in retry_prompt

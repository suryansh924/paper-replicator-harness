import json

import pytest

from eval import mask

# The authors' repo is deliberately not committed (reference access is
# default-deny), so a fresh clone and CI skip the tests that read it.
needs_reference_repo = pytest.mark.skipif(
    not (mask.REPO_ROOT / "appendix").is_dir(), reason="papers/pinn-1/repo not present"
)


class _FakeLLM:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def complete(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        return self.responses.pop(0)


@needs_reference_repo
def test_extract_ground_truth_burgers_matches_real_repo_file():
    mt = mask.MASKED_TARGETS[0]
    gt = mask.extract_ground_truth(mt)
    assert gt == {"f": "u_t + u * u_x - nu * u_xx"}


@needs_reference_repo
def test_extract_ground_truth_schrodinger_matches_real_repo_file():
    mt = mask.MASKED_TARGETS[1]
    gt = mask.extract_ground_truth(mt)
    assert gt["f_u"] == "u_t + 0.5 * v_xx + (u ** 2 + v ** 2) * v"
    assert gt["f_v"] == "v_t - 0.5 * u_xx - (u ** 2 + v ** 2) * u"


def test_functionally_equivalent_true_for_reordered_algebra():
    equivalent, max_diff = mask.functionally_equivalent(
        "u_t + u*u_x - nu*u_xx",
        "-nu*u_xx + u_t + u*u_x",
        ("u", "u_t", "u_x", "u_xx"),
        {"nu": 0.01},
    )
    assert equivalent
    assert max_diff < 1e-9


def test_functionally_equivalent_false_for_wrong_sign():
    equivalent, max_diff = mask.functionally_equivalent(
        "u_t + u*u_x - nu*u_xx",
        "u_t + u*u_x + nu*u_xx",
        ("u", "u_t", "u_x", "u_xx"),
        {"nu": 0.01},
    )
    assert not equivalent
    assert max_diff > 0.0


def test_safe_compile_rejects_function_calls():
    with pytest.raises(mask.MaskingError):
        mask._safe_compile("__import__('os').system('echo hi')", {"u"})


def test_safe_compile_rejects_unknown_names():
    with pytest.raises(mask.MaskingError):
        mask._safe_compile("u + secret", {"u"})


@needs_reference_repo
def test_generate_masked_fill_never_shown_the_real_expression():
    mt = mask.MASKED_TARGETS[0]
    ground_truth = mask.extract_ground_truth(mt)["f"]
    llm = _FakeLLM([json.dumps({"f": "u_t + u*u_x - nu*u_xx"})])
    mask.generate_masked_fill(mt, llm=llm)
    prompt = llm.calls[0]["messages"][0]["content"]
    assert ground_truth not in prompt


def test_generate_masked_fill_raises_on_missing_name():
    mt = mask.MASKED_TARGETS[0]
    llm = _FakeLLM([json.dumps({"not_f": "0"})])
    with pytest.raises(mask.MaskingError):
        mask.generate_masked_fill(mt, llm=llm)


@needs_reference_repo
def test_run_masking_eval_reports_pass_for_correct_fill():
    mt = mask.MASKED_TARGETS[0]
    llm = _FakeLLM([json.dumps({"f": "u_t + u*u_x - nu*u_xx"})])
    result = mask.run_masking_eval(mt, llm=llm)
    assert result.passed
    assert result.per_name["f"]["equivalent"]


@needs_reference_repo
def test_run_masking_eval_reports_fail_for_wrong_fill():
    mt = mask.MASKED_TARGETS[0]
    llm = _FakeLLM([json.dumps({"f": "u_t - u*u_x - nu*u_xx"})])
    result = mask.run_masking_eval(mt, llm=llm)
    assert not result.passed
    assert not result.per_name["f"]["equivalent"]

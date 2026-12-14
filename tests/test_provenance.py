"""Every run record says which model, how many tokens and which prompts."""

from harness import provenance
from harness.generation.codegen import make_generator
from harness.orchestrator import Orchestrator
from harness.workspace import Workspace

_SCRIPT = (
    "import json\n"
    "candidate_result = 0.5 + 0.5\n"
    "json.dump({'candidate_result': candidate_result}, open('candidate.json', 'w'))\n"
)


class _FakeLLM:
    provider, model = "fake-provider", "fake-model"

    def __init__(self):
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def complete(self, messages, **kwargs):
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += 100
        self.usage["completion_tokens"] += 7
        return _SCRIPT


def _ws(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.init_workspace(paper_source="p.pdf", paper_hash="0" * 64)
    ws.add_target("t1", "a claim", "Fig. 1", "numeric",
                  {"type": "tolerance", "expected": 3.0, "atol": 0.1}, max_attempts=2)
    ws.write_spec("t1", "# spec\n")
    return ws


def test_each_run_record_names_model_tokens_and_prompts(tmp_path):
    ws = _ws(tmp_path)
    Orchestrator(ws, generate=make_generator(ws, llm=_FakeLLM())).run_target("t1")

    records = ws.read_runs("t1")
    assert len(records) == 2  # both attempts miss the rule
    for record in records:
        generation = record["generation"]
        assert (generation["provider"], generation["model"]) == ("fake-provider", "fake-model")
        # Per attempt, not the client's running total.
        assert (generation["prompt_tokens"], generation["completion_tokens"]) == (100, 7)
        assert len(generation["prompt_sha256"]) == 64
        assert generation["code_commit"] == provenance.code_state()["code_commit"]


def test_a_generator_without_a_model_records_none_not_a_guess(tmp_path):
    ws = _ws(tmp_path)
    Orchestrator(ws, generate=lambda *_: _SCRIPT).run_target("t1")
    assert ws.read_runs("t1")[0]["generation"]["model"] is None

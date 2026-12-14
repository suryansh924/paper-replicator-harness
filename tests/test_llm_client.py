import httpx2
import pytest
from openai import InternalServerError, RateLimitError

from harness import llm_client
from harness.llm_client import LLMClient, RateLimitExhaustedError


def _rate_limit_error() -> RateLimitError:
    req = httpx2.Request("POST", "https://example.com")
    resp = httpx2.Response(429, request=req)
    return RateLimitError("rate limited", response=resp, body=None)


class _FakeChoice:
    def __init__(self, content: str):
        self.message = type("Msg", (), {"content": content})()


class _FakeResponse:
    def __init__(self, content: str):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    """Stands in for client.chat.completions. `behaviors` is a list of
    either exceptions to raise or strings to return, consumed in order."""

    def __init__(self, behaviors: list):
        self.behaviors = list(behaviors)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        behavior = self.behaviors.pop(0)
        if isinstance(behavior, Exception):
            raise behavior
        return _FakeResponse(behavior)


class _FakeOpenAI:
    def __init__(self, completions: _FakeCompletions):
        self.chat = type("Chat", (), {"completions": completions})()


def _make_client(monkeypatch, behaviors, provider="gemini"):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake_completions = _FakeCompletions(behaviors)
    monkeypatch.setattr(
        llm_client, "OpenAI", lambda **kwargs: _FakeOpenAI(fake_completions)
    )
    monkeypatch.setattr(llm_client.time, "sleep", lambda _seconds: None)
    client = LLMClient(provider=provider, max_retries=3, base_delay=0.01)
    return client, fake_completions


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        LLMClient(provider="gemini")


def test_unknown_provider_raises(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with pytest.raises(ValueError, match="unknown provider"):
        LLMClient(provider="not-a-real-provider")


def test_complete_returns_text(monkeypatch):
    client, fake = _make_client(monkeypatch, ["hello world"])
    result = client.complete([{"role": "user", "content": "hi"}])
    assert result == "hello world"
    assert fake.calls[0]["model"] == llm_client.PROVIDERS["gemini"].model


def test_complete_retries_on_rate_limit_then_succeeds(monkeypatch):
    client, fake = _make_client(
        monkeypatch, [_rate_limit_error(), _rate_limit_error(), "recovered"]
    )
    result = client.complete([{"role": "user", "content": "hi"}])
    assert result == "recovered"
    assert len(fake.calls) == 3


def test_complete_raises_after_exhausting_retries(monkeypatch):
    client, fake = _make_client(
        monkeypatch, [_rate_limit_error(), _rate_limit_error(), _rate_limit_error(), _rate_limit_error()]
    )
    with pytest.raises(RateLimitExhaustedError):
        client.complete([{"role": "user", "content": "hi"}])
    # max_retries=3 -> 1 initial attempt + 3 retries = 4 calls before giving up
    assert len(fake.calls) == 4


def test_complete_json_mode_sets_response_format(monkeypatch):
    client, fake = _make_client(monkeypatch, ['{"ok": true}'])
    result = client.complete([{"role": "user", "content": "hi"}], json_mode=True)
    assert result == '{"ok": true}'
    assert fake.calls[0]["response_format"] == {"type": "json_object"}


def test_complete_without_json_mode_omits_response_format(monkeypatch):
    client, fake = _make_client(monkeypatch, ["plain text"])
    client.complete([{"role": "user", "content": "hi"}])
    assert "response_format" not in fake.calls[0]


def test_complete_with_pdf_embeds_base64_data_uri(monkeypatch, tmp_path):
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 fake pdf bytes")
    client, fake = _make_client(monkeypatch, ["extracted"])

    result = client.complete_with_pdf(pdf_path, "extract targets")

    assert result == "extracted"
    sent_messages = fake.calls[0]["messages"]
    content = sent_messages[0]["content"]
    assert content[0] == {"type": "text", "text": "extract targets"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:application/pdf;base64,")


def test_server_errors_are_retried_as_infrastructure(monkeypatch):
    req = httpx2.Request("POST", "https://example.com")
    err = InternalServerError("unavailable", response=httpx2.Response(503, request=req), body=None)
    client, fake = _make_client(monkeypatch, [err, "recovered"])
    assert client.complete([{"role": "user", "content": "hi"}]) == "recovered"
    client, _ = _make_client(monkeypatch, [err] * 4)
    with pytest.raises(RateLimitExhaustedError):
        client.complete([{"role": "user", "content": "hi"}])


@pytest.mark.parametrize("status", [401, 402, 403, 404])
def test_account_errors_are_infrastructure_and_not_retried(monkeypatch, status):
    import httpx2
    from openai import APIStatusError

    from harness.llm_client import ProviderAccountError

    monkeypatch.setenv("GEMINI_API_KEY", "x")
    llm = LLMClient()
    calls = []

    def refuse(**kwargs):
        calls.append(1)
        response = httpx2.Response(status, request=httpx2.Request("POST", "https://example.invalid"))
        raise APIStatusError("refused", response=response, body=None)

    monkeypatch.setattr(llm._client.chat.completions, "create", refuse)
    with pytest.raises(ProviderAccountError) as excinfo:
        llm.complete([{"role": "user", "content": "hi"}])
    assert isinstance(excinfo.value, RateLimitExhaustedError) and len(calls) == 1


def test_a_reply_with_no_choices_is_infrastructure(monkeypatch):
    client, _ = _make_client(monkeypatch, [])
    monkeypatch.setattr(client._client.chat.completions, "create",
                        lambda **kwargs: type("R", (), {"choices": None, "usage": None})())
    with pytest.raises(RateLimitExhaustedError):
        client.complete([{"role": "user", "content": "hi"}])


@pytest.mark.parametrize("provider,part", [("gemini", "image_url"), ("openrouter", "file")])
def test_each_provider_gets_the_pdf_in_the_shape_it_reads(monkeypatch, tmp_path, provider, part):
    for name in ("GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(name, "x")
    llm = LLMClient(provider=provider)
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        message = type("M", (), {"content": "ok"})()
        return type("R", (), {"choices": [type("C", (), {"message": message})()], "usage": None})()

    monkeypatch.setattr(llm._client.chat.completions, "create", create)
    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    assert llm.complete_with_pdf(pdf, "read it") == "ok"
    assert sent["messages"][0]["content"][1]["type"] == part
    assert ("plugins" in sent.get("extra_body", {})) == (provider == "openrouter")


def test_a_hung_request_times_out_and_only_our_loop_retries(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = LLMClient()._client
    assert client.timeout == llm_client.REQUEST_TIMEOUT and client.max_retries == 0

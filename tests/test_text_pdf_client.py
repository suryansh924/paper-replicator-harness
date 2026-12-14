"""The text-only client sends extracted text, never a file part."""

import pytest

from scripts import text_pdf_client as tpc


def test_text_only_backbone_gets_the_paper_as_text(monkeypatch):
    monkeypatch.setenv("MODAL_API_KEY", "a.b")
    monkeypatch.setenv("MODAL_BASE_URL", "http://unused.invalid/v1")
    monkeypatch.setattr(tpc, "paper_text", lambda path: "TABLE 1")
    client = tpc.make_client("modal")
    sent = {}
    monkeypatch.setattr(client, "complete", lambda messages, **kwargs: sent.update(m=messages, **kwargs) or "ok")

    assert client.complete_with_pdf("p.pdf", "Read it.", json_mode=True) == "ok"
    (message,) = sent["m"]
    assert isinstance(message["content"], str)
    assert message["content"].startswith("Read it.") and message["content"].endswith("TABLE 1")
    assert sent["json_mode"] is True


def test_modal_without_an_endpoint_is_refused(monkeypatch):
    monkeypatch.delenv("MODAL_BASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="MODAL_BASE_URL"):
        tpc.make_client("modal")

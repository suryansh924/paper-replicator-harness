"""A client for a text-only endpoint: the paper goes in as text, not as a file.

The harness sends the PDF itself (llm_client.complete_with_pdf). The Qwen endpoint
on Modal rejects that ("Model only supports text input"), so this sends the text
pypdf extracts instead. Layout, figures and superscripts are lost (10^3 reads as
103), so a run made this way is not like for like with a native-PDF run. Nothing
under harness/ changes.
"""

from __future__ import annotations

import os
from pathlib import Path

from pypdf import PdfReader

from harness.llm_client import LLMClient

TEXT_ONLY = frozenset({"modal"})


def paper_text(pdf_path: Path) -> str:
    text = "\n".join(page.extract_text() or "" for page in PdfReader(pdf_path).pages)
    if not text.strip():
        raise RuntimeError(f"no text could be extracted from {pdf_path}")
    return text.replace("\x00", "")


class TextPDFClient(LLMClient):
    def complete_with_pdf(self, pdf_path, prompt, *, temperature=0.0, max_tokens=None, json_mode=False):
        content = f"{prompt}\n\nThe paper, as text extracted from its PDF:\n\n{paper_text(pdf_path)}"
        return self.complete(
            [{"role": "user", "content": content}],
            temperature=temperature, max_tokens=max_tokens, json_mode=json_mode,
        )


def make_client(provider: str, model: str | None = None, **kwargs) -> LLMClient:
    # An empty base URL must not fall through to some other host with this key.
    if provider == "modal" and not os.environ.get("MODAL_BASE_URL"):
        raise RuntimeError("MODAL_BASE_URL is not set; add your endpoint (ending in /v1) to .env")
    cls = TextPDFClient if provider in TEXT_ONLY else LLMClient
    return cls(provider=provider, model=model, **kwargs)

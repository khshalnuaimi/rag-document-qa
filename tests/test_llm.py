"""Tests for the provider-agnostic answer-synthesis backends.

No test here touches the network or a real LLM SDK: the OpenAI/Anthropic paths
are exercised either through availability monkeypatching of
:func:`get_llm_backend`, or by injecting a fake SDK module so the backends'
lazy imports resolve to a mock client (asserting the exact call/read shapes).
"""

from __future__ import annotations

import sys
import types

import pytest

import rag_qa.llm as llm
from rag_qa.llm import (
    DONT_KNOW,
    AnthropicBackend,
    ExtractiveBackend,
    OpenAIBackend,
    get_llm_backend,
)

_PROMPT = """\
Answer using only the context.

Context:
[1] (mars) Mars is called the Red Planet because iron oxide in its dust gives \
it a reddish color. It has two small moons.

[2] (jupiter) Jupiter is the largest planet and is a gas giant.

Question: Why is Mars called the Red Planet?

Answer:"""


def test_extractive_returns_grounded_text() -> None:
    backend = ExtractiveBackend()
    answer = backend.generate(_PROMPT)
    assert answer != DONT_KNOW
    # The answer is drawn from the relevant chunk's own words.
    assert "iron oxide" in answer.lower()
    assert "red planet" in answer.lower()


def test_extractive_abstains_when_irrelevant() -> None:
    prompt = """\
Context:
[1] (a) The recipe calls for two cups of flour and one egg.

[2] (b) Whisk the batter until smooth and bake for twenty minutes.

Question: What is the orbital period of Neptune?

Answer:"""
    backend = ExtractiveBackend()
    assert backend.generate(prompt) == DONT_KNOW


def test_extractive_empty_context_abstains() -> None:
    prompt = "Context:\n\nQuestion: anything at all?\n\nAnswer:"
    assert ExtractiveBackend().generate(prompt) == DONT_KNOW


def test_extractive_respects_max_sentences() -> None:
    prompt = """\
Context:
[1] (x) Water boils at one hundred degrees. Water freezes at zero degrees. \
Water is essential for life. Water covers most of Earth.

Question: Tell me about water boiling and freezing temperatures.

Answer:"""
    backend = ExtractiveBackend(max_sentences=2)
    answer = backend.generate(prompt)
    # At most max_sentences sentences stitched (count terminal punctuation).
    assert answer.count(".") <= 2


def test_get_llm_backend_auto_falls_back_to_extractive(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # Simulate: no SDKs installed, no keys set.
    monkeypatch.setattr(llm, "_openai_available", lambda: False)
    monkeypatch.setattr(llm, "_anthropic_available", lambda: False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    backend = get_llm_backend(prefer="auto")
    assert isinstance(backend, ExtractiveBackend)


def test_get_llm_backend_auto_extractive_when_sdk_present_but_no_key(
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    # SDK importable but no key → still fall back, never instantiate the client.
    monkeypatch.setattr(llm, "_openai_available", lambda: True)
    monkeypatch.setattr(llm, "_anthropic_available", lambda: True)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    backend = get_llm_backend(prefer="auto")
    assert isinstance(backend, ExtractiveBackend)


def test_get_llm_backend_auto_prefers_openai_when_key_present(
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    # SDKs "available" and OPENAI key set → it should attempt OpenAI first. We
    # replace OpenAIBackend with a sentinel so no real client is constructed.
    sentinel = object()
    monkeypatch.setattr(llm, "_openai_available", lambda: True)
    monkeypatch.setattr(llm, "_anthropic_available", lambda: True)
    monkeypatch.setattr(llm, "OpenAIBackend", lambda **kw: sentinel)
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    backend = get_llm_backend(prefer="auto")
    assert backend is sentinel


def test_get_llm_backend_auto_forwards_max_tokens_to_openai(
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    # Regression: auto-selecting OpenAI with max_tokens must not raise TypeError.
    captured = {}

    def fake_openai(**kw: object) -> object:
        captured.update(kw)
        return object()

    monkeypatch.setattr(llm, "_openai_available", lambda: True)
    monkeypatch.setattr(llm, "_anthropic_available", lambda: False)
    monkeypatch.setattr(llm, "OpenAIBackend", fake_openai)
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    get_llm_backend(prefer="auto", model="gpt-4o-mini", max_tokens=256)
    assert captured.get("max_tokens") == 256
    assert captured.get("model") == "gpt-4o-mini"


def test_get_llm_backend_auto_uses_anthropic_when_only_anthropic_key(
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    sentinel = object()
    monkeypatch.setattr(llm, "_openai_available", lambda: True)
    monkeypatch.setattr(llm, "_anthropic_available", lambda: True)
    monkeypatch.setattr(llm, "AnthropicBackend", lambda **kw: sentinel)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "y")
    backend = get_llm_backend(prefer="auto")
    assert backend is sentinel


def test_get_llm_backend_explicit_extractive() -> None:
    backend = get_llm_backend(prefer="extractive", max_sentences=1)
    assert isinstance(backend, ExtractiveBackend)
    assert backend.max_sentences == 1


def test_get_llm_backend_invalid_prefer() -> None:
    with pytest.raises(ValueError):
        get_llm_backend(prefer="nonsense")


def test_extractive_invalid_params() -> None:
    with pytest.raises(ValueError):
        ExtractiveBackend(max_sentences=0)
    with pytest.raises(ValueError):
        ExtractiveBackend(min_overlap=0)


def test_extractive_ignores_document_internal_question_marker() -> None:
    # A retrieved chunk that itself contains a "Question:" line must not truncate
    # the context: the real template markers are the *last* ones.
    prompt = """\
Context:
[1] (faq) Our refund window is 30 days. Question: How do I start a refund? \
Answer: email support within the window to begin a refund.

Question: What is the refund window?

Answer:"""
    answer = ExtractiveBackend().generate(prompt)
    assert answer != DONT_KNOW
    assert "30 days" in answer or "refund window" in answer.lower()


def test_extractive_emits_marker_for_used_chunk() -> None:
    # The extractive backend must tag the sentence it drew with that chunk's
    # marker, so markers are honest by construction.
    prompt = """\
Context:
[1] (sun) The Sun is the star at the center.

[2] (mars) Mars is the Red Planet because of iron oxide.

Question: Why is Mars red?

Answer:"""
    answer = ExtractiveBackend().generate(prompt)
    assert "[2]" in answer  # cites the Mars chunk it drew from
    assert "[1]" not in answer  # does not cite the irrelevant Sun chunk
    assert "iron oxide" in answer


def test_extractive_drops_weak_matches_from_other_chunks() -> None:
    # Spare answer slots must not be filled by a sentence about another planet
    # just because it shares a word or two ("called", "planet") with the question.
    prompt = """\
Context:
[1] (mars) Mars is often called the Red Planet because of iron oxide.

[2] (earth) About 71 percent of its surface is covered by water, which is why \
it is sometimes called the blue planet.

[3] (jupiter) Jupiter is the fifth planet from the Sun.

Question: Why is Mars called the Red Planet?

Answer:"""
    answer = ExtractiveBackend().generate(prompt)
    assert answer == "[1] Mars is often called the Red Planet because of iron oxide."


# --- Mocked-client tests for the hosted backends (no network) -------------------


def _install_fake_openai(monkeypatch, content: str, captured: dict) -> None:  # type: ignore[no-untyped-def]
    """Inject a fake ``openai`` module exposing the minimal client surface."""

    class _Message:
        def __init__(self, text: str) -> None:
            self.content = text

    class _Choice:
        def __init__(self, text: str) -> None:
            self.message = _Message(text)

    class _Response:
        def __init__(self, text: str) -> None:
            self.choices = [_Choice(text)]

    class _Completions:
        def create(self, **kwargs: object) -> _Response:
            captured.update(kwargs)
            return _Response(content)

    class _Chat:
        def __init__(self) -> None:
            self.completions = _Completions()

    class _OpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["__init__"] = kwargs
            self.chat = _Chat()

    fake = types.ModuleType("openai")
    fake.OpenAI = _OpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake)


def _install_fake_anthropic(monkeypatch, text: str, captured: dict) -> None:  # type: ignore[no-untyped-def]
    """Inject a fake ``anthropic`` module exposing the minimal client surface."""

    class _Block:
        def __init__(self, text: str) -> None:
            self.text = text

    class _Response:
        def __init__(self, text: str) -> None:
            self.content = [_Block(text)]

    class _Messages:
        def create(self, **kwargs: object) -> _Response:
            captured.update(kwargs)
            return _Response(text)

    class _Anthropic:
        def __init__(self, **kwargs: object) -> None:
            captured["__init__"] = kwargs
            self.messages = _Messages()

    fake = types.ModuleType("anthropic")
    fake.Anthropic = _Anthropic  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "anthropic", fake)


def test_openai_backend_call_and_read_shape(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    captured: dict = {}
    _install_fake_openai(monkeypatch, "  Paris.  ", captured)
    backend = OpenAIBackend(model="gpt-4o-mini", max_tokens=128)
    out = backend.generate("Where is the Eiffel Tower?")
    # Reads resp.choices[0].message.content and strips it.
    assert out == "Paris."
    # Calls chat.completions.create(model=..., messages=[{user}], max_tokens).
    assert captured["model"] == "gpt-4o-mini"
    assert captured["messages"] == [
        {"role": "user", "content": "Where is the Eiffel Tower?"}
    ]
    assert captured["max_tokens"] == 128


def test_openai_backend_omits_max_tokens_when_unset(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    captured: dict = {}
    _install_fake_openai(monkeypatch, "ok", captured)
    OpenAIBackend(model="gpt-4o-mini").generate("hi")
    assert "max_tokens" not in captured


def test_openai_backend_base_url_passed_to_client(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    captured: dict = {}
    _install_fake_openai(monkeypatch, "ok", captured)
    OpenAIBackend(model="m", base_url="http://localhost:11434/v1").generate("hi")
    assert captured["__init__"]["base_url"] == "http://localhost:11434/v1"


def test_anthropic_backend_call_and_read_shape(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    captured: dict = {}
    _install_fake_anthropic(monkeypatch, "  London.  ", captured)
    backend = AnthropicBackend(model="claude-sonnet-4-6", max_tokens=512)
    out = backend.generate("Capital of the UK?")
    # Reads resp.content[0].text and strips it.
    assert out == "London."
    # Calls messages.create(model, max_tokens, messages=[{user}]).
    assert captured["model"] == "claude-sonnet-4-6"
    assert captured["max_tokens"] == 512
    assert captured["messages"] == [
        {"role": "user", "content": "Capital of the UK?"}
    ]
    # Minimal call: no temperature is sent.
    assert "temperature" not in captured


def test_anthropic_backend_default_model() -> None:
    # The default model id is a current Anthropic Sonnet model
    # (see https://docs.anthropic.com/en/docs/about-claude/models).
    import inspect

    sig = inspect.signature(AnthropicBackend.__init__)
    assert sig.parameters["model"].default == "claude-sonnet-4-6"

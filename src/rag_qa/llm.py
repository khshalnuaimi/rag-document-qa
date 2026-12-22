"""Provider-agnostic answer synthesis behind one ``generate`` interface.

The pipeline asks a backend to turn a prompt (question + retrieved context) into
a grounded answer. Four backends share the :class:`LLMBackend` protocol:

- :class:`ExtractiveBackend` -- the default. It needs no API key and no LLM: it
  re-ranks the sentences of the retrieved context by overlap with the question
  and stitches the best ones into an extractive answer. This is what lets the
  whole demo run fully offline.
- :class:`OpenAIBackend` -- optional, gated import of ``openai``. ``base_url``
  lets it talk to any OpenAI-compatible server (Ollama, vLLM, LM Studio).
- :class:`AnthropicBackend` -- optional, gated import of ``anthropic``.

Use :func:`get_llm_backend` to choose automatically: a hosted LLM when its SDK
and key are present, otherwise the offline extractive backend. Key *presence* is
checked via ``in os.environ`` membership; key values are never read or logged.
"""

from __future__ import annotations

import os
import re
from typing import Protocol, runtime_checkable

__all__ = [
    "LLMBackend",
    "ExtractiveBackend",
    "OpenAIBackend",
    "AnthropicBackend",
    "get_llm_backend",
    "DONT_KNOW",
]

#: Sentinel answer returned when nothing in the context is relevant.
DONT_KNOW = "I don't know based on the provided documents."

_WORD_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r'(?<=[.!?])["\')\]]?\s+')

# Lexical noise discounted when scoring sentence/question overlap. Kept small and
# generic on purpose — this is a lexical re-ranker, not a stopword study.
_STOPWORDS = frozenset(
    """
    a an the of to in on at for and or but is are was were be been being
    this that these those it its as by with from into about which who whom
    what when where why how do does did has have had will would can could
    i you he she we they me my your our their not no
    """.split()
)


@runtime_checkable
class LLMBackend(Protocol):
    """Anything that turns a fully-formed prompt into an answer string."""

    def generate(self, prompt: str) -> str:
        """Return the model's answer to ``prompt``."""
        ...


def _tokenize(text: str) -> list[str]:
    """Lowercase-tokenize ``text`` into alphanumeric words."""
    return _WORD_RE.findall(text.lower())


def _split_sentences(text: str) -> list[str]:
    """Split ``text`` into stripped, non-empty sentences."""
    return [s.strip() for s in _SENTENCE_RE.split(text.strip()) if s.strip()]


def _content_terms(text: str) -> set[str]:
    """Return the set of non-stopword content terms in ``text``."""
    return {t for t in _tokenize(text) if t not in _STOPWORDS}


# A numbered chunk header in the pipeline context: "[3] (mars) <text...>".
_CHUNK_HEADER_RE = re.compile(r"^\[(\d+)\]\s*(?:\([^)]*\)\s*)?", re.MULTILINE)


def _parse_context_sentences(context: str) -> list[tuple[int | None, str]]:
    """Split a numbered context block into ``(marker, sentence)`` pairs.

    The pipeline renders context as blank-line-separated chunks, each beginning
    with a ``[n] (source)`` header. This walks those headers so every sentence
    carries the marker of the chunk it came from (``None`` if the context has no
    headers, e.g. a hand-built prompt). The leaked ``[n] (source)`` prefix is
    stripped from the sentence text itself, so the marker is tracked structurally
    rather than left embedded in the prose.
    """
    blocks = [b for b in context.split("\n\n") if b.strip()]
    out: list[tuple[int | None, str]] = []
    for block in blocks:
        header = _CHUNK_HEADER_RE.match(block)
        if header is not None:
            marker: int | None = int(header.group(1))
            body = block[header.end() :]
        else:
            marker = None
            body = block
        for sentence in _split_sentences(body):
            out.append((marker, sentence))
    return out


class ExtractiveBackend:
    """Offline, key-free extractive answerer.

    Given a prompt that embeds a question and numbered context chunks, this
    backend re-ranks every sentence in the context by lexical overlap with the
    question and stitches together the top few, skipping sentences that match at
    most half as many question words as the best one. It never invents text: the
    answer is assembled from sentences that actually appear in the retrieved
    documents. If no sentence shares any content word with the question, it
    returns :data:`DONT_KNOW`.

    Parameters
    ----------
    max_sentences : int, default 3
        Maximum number of context sentences to stitch into an answer.
    min_overlap : int, default 1
        Minimum number of shared content words a sentence must have with the
        question to be eligible. Below this, the backend abstains.
    """

    def __init__(self, *, max_sentences: int = 3, min_overlap: int = 1) -> None:
        if max_sentences < 1:
            raise ValueError("max_sentences must be positive")
        if min_overlap < 1:
            raise ValueError("min_overlap must be positive")
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap

    @staticmethod
    def _parse_prompt(prompt: str) -> tuple[str, str]:
        """Split the pipeline prompt into ``(question, context)`` text.

        The pipeline template lays out ``Context: ... Question: ... Answer:`` in
        that order, but the retrieved context itself may *contain* lines that
        start with ``Question:`` (e.g. an FAQ document). To avoid such a line
        truncating the context, this binds to the template's own markers: the
        last ``Answer`` marker is the answer boundary, and the last ``Question:``
        before it is the real question. Everything between ``Context:`` and that
        question is the context. Falls back to treating the whole prompt as
        context if the markers are absent, so hand-built prompts degrade
        gracefully.
        """
        ctx_match = re.search(r"(?im)^Context:[ \t]*", prompt)
        if ctx_match is None:
            return "", prompt
        body = prompt[ctx_match.end() :]

        # Trim the trailing "Answer:" cue (the last one, in case context has its
        # own), so a stray "Answer" inside a document does not eat the question.
        answer_marks = list(re.finditer(r"(?im)^Answer\b", body))
        before_answer = body[: answer_marks[-1].start()] if answer_marks else body

        q_marks = list(re.finditer(r"(?im)^Question:[ \t]*", before_answer))
        if not q_marks:
            return "", before_answer.strip()
        q = q_marks[-1]
        context = before_answer[: q.start()].strip()
        question = " ".join(before_answer[q.end() :].split())
        return question, context

    def generate(self, prompt: str) -> str:
        """Build a grounded extractive answer from a pipeline ``prompt``.

        Every sentence in the answer is copied verbatim from a retrieved chunk
        and tagged with that chunk's ``[n]`` marker, so the markers are honest by
        construction: a marker appears in the answer only for a chunk a sentence
        was actually drawn from. Sentences without a chunk header (hand-built
        prompts) are emitted without a marker.
        """
        question, context = self._parse_prompt(prompt)
        q_terms = _content_terms(question) if question else set()
        tagged = _parse_context_sentences(context)
        if not tagged:
            return DONT_KNOW

        # If we somehow have no question terms (degenerate prompt), there is no
        # signal to rank by — abstain rather than guess.
        if not q_terms:
            return DONT_KNOW

        scored: list[tuple[int, float, int, int | None, str]] = []
        for idx, (marker, sentence) in enumerate(tagged):
            terms = _content_terms(sentence)
            if not terms:
                continue
            overlap = len(q_terms & terms)
            if overlap < self.min_overlap:
                continue
            # Normalize by sentence length so a long sentence does not win on
            # raw overlap alone; keep the index for stable, readable ordering.
            score = overlap / (1.0 + 0.01 * len(terms))
            scored.append((overlap, score, idx, marker, sentence))

        if not scored:
            return DONT_KNOW

        # Drop weak matches: a sentence must share more than half as many
        # question terms as the best one. Otherwise spare answer slots fill up
        # with sentences about something else that share one common word.
        best_overlap = max(item[0] for item in scored)
        scored = [item for item in scored if 2 * item[0] > best_overlap]

        # Pick the best sentences by score, then restore document order so the
        # stitched answer reads naturally. Each kept sentence is emitted with the
        # marker of the chunk it came from.
        scored.sort(key=lambda t: (-t[1], t[2]))
        chosen = sorted(scored[: self.max_sentences], key=lambda t: t[2])
        parts = []
        for _overlap, _score, _idx, marker, sentence in chosen:
            if marker is None:
                parts.append(sentence)
            else:
                parts.append(f"[{marker}] {sentence}")
        return " ".join(parts)


class OpenAIBackend:
    """Answer synthesis via the OpenAI chat completions API.

    The ``base_url`` parameter makes this work against any OpenAI-compatible
    server, so the same backend drives OpenAI, a local Ollama/vLLM/LM Studio
    endpoint, or any other compatible gateway.

    Parameters
    ----------
    model : str, default "gpt-4o-mini"
        Chat model id.
    api_key : str, optional
        API key. If omitted, the ``openai`` SDK reads ``OPENAI_API_KEY`` from the
        environment.
    base_url : str, optional
        Override the API base URL to target an OpenAI-compatible local server.
    max_tokens : int, optional
        Cap on generated tokens. If omitted, the server default applies.

    Raises
    ------
    ImportError
        If the ``openai`` package is not installed. Install it with the
        ``openai`` extra: ``uv sync --extra openai``.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - exercised only without extra
            raise ImportError(
                "OpenAIBackend requires the 'openai' extra. "
                "Install it with: uv sync --extra openai"
            ) from exc
        self.model = model
        self.max_tokens = max_tokens
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(self, prompt: str) -> str:  # pragma: no cover - needs network/SDK
        """Return the chat model's answer to ``prompt``."""
        kwargs: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        response = self._client.chat.completions.create(**kwargs)
        return (response.choices[0].message.content or "").strip()


class AnthropicBackend:
    """Answer synthesis via the Anthropic Messages API.

    Parameters
    ----------
    model : str, default "claude-sonnet-4-6"
        Anthropic model id.
    api_key : str, optional
        API key. If omitted, the ``anthropic`` SDK reads ``ANTHROPIC_API_KEY``
        from the environment.
    max_tokens : int, default 1024
        Maximum tokens to generate.

    Raises
    ------
    ImportError
        If the ``anthropic`` package is not installed. Install it with the
        ``anthropic`` extra: ``uv sync --extra anthropic``.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        *,
        api_key: str | None = None,
        max_tokens: int = 1024,
    ) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - exercised only without extra
            raise ImportError(
                "AnthropicBackend requires the 'anthropic' extra. "
                "Install it with: uv sync --extra anthropic"
            ) from exc
        self.model = model
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic(api_key=api_key)

    def generate(self, prompt: str) -> str:  # pragma: no cover - needs network/SDK
        """Return the model's answer to ``prompt`` via the Messages API."""
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()


def get_llm_backend(prefer: str = "auto", **kwargs: object) -> LLMBackend:
    """Pick an answer-synthesis backend.

    Precedence for ``prefer="auto"``:

    1. :class:`OpenAIBackend` if the ``openai`` SDK is importable **and**
       ``OPENAI_API_KEY`` is set.
    2. :class:`AnthropicBackend` if the ``anthropic`` SDK is importable **and**
       ``ANTHROPIC_API_KEY`` is set.
    3. :class:`ExtractiveBackend` otherwise (the offline default).

    Only the *presence* of an API key is checked (via ``"KEY" in os.environ``
    membership — the value is never bound to a variable, read, printed, or
    passed anywhere by this function).

    Parameters
    ----------
    prefer : {"auto", "extractive", "openai", "anthropic"}, default "auto"
        ``"auto"`` follows the precedence above. The explicit names force a
        backend (and surface a clear :class:`ImportError` if its SDK is missing).
    **kwargs
        Forwarded to the selected backend's constructor (e.g. ``model``,
        ``base_url``, ``api_key``, ``max_tokens``). Ignored by the extractive
        backend except for its own ``max_sentences`` / ``min_overlap``.

    Returns
    -------
    LLMBackend
        A ready-to-use backend.

    Raises
    ------
    ValueError
        If ``prefer`` is not a recognized option.
    """
    if prefer == "extractive":
        extractive_keys = {"max_sentences", "min_overlap"}
        return ExtractiveBackend(
            **{k: v for k, v in kwargs.items() if k in extractive_keys}  # type: ignore[arg-type]
        )
    if prefer == "openai":
        return OpenAIBackend(**kwargs)  # type: ignore[arg-type]
    if prefer == "anthropic":
        return AnthropicBackend(**kwargs)  # type: ignore[arg-type]
    if prefer == "auto":
        return _auto_backend(**kwargs)
    raise ValueError(
        "prefer must be 'auto', 'extractive', 'openai', or 'anthropic'; "
        f"got {prefer!r}"
    )


def _openai_available() -> bool:
    """Return ``True`` if the ``openai`` SDK is importable."""
    import importlib.util

    return importlib.util.find_spec("openai") is not None


def _anthropic_available() -> bool:
    """Return ``True`` if the ``anthropic`` SDK is importable."""
    import importlib.util

    return importlib.util.find_spec("anthropic") is not None


def _auto_backend(**kwargs: object) -> LLMBackend:
    """Resolve the best available backend per :func:`get_llm_backend` precedence."""
    hosted_keys = {"model", "api_key", "base_url", "max_tokens"}
    hosted_kwargs = {k: v for k, v in kwargs.items() if k in hosted_keys}
    # Presence-only checks: membership never binds the key value to a variable.
    if _openai_available() and "OPENAI_API_KEY" in os.environ:
        return OpenAIBackend(**hosted_kwargs)  # type: ignore[arg-type]
    if _anthropic_available() and "ANTHROPIC_API_KEY" in os.environ:
        anthropic_keys = {"model", "api_key", "max_tokens"}
        return AnthropicBackend(
            **{k: v for k, v in kwargs.items() if k in anthropic_keys}  # type: ignore[arg-type]
        )
    extractive_keys = {"max_sentences", "min_overlap"}
    return ExtractiveBackend(
        **{k: v for k, v in kwargs.items() if k in extractive_keys}  # type: ignore[arg-type]
    )

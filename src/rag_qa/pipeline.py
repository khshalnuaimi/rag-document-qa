"""The end-to-end retrieval-augmented generation pipeline.

:class:`RagPipeline` ties the pieces together: it chunks documents, embeds them
into a :class:`~rag_qa.vectorstore.VectorStore`, and answers questions by
retrieving the most relevant chunks, building a grounded prompt that numbers the
context ``[1] .. [k]``, calling a backend, and attaching citations to the chunks
actually used.

The prompt template instructs the backend to answer **only** from the supplied
context, cite sources with ``[n]`` markers, and say it does not know when the
answer is not present — a correct, explicit version of the grounding contract.
The default backend is the offline :class:`~rag_qa.llm.ExtractiveBackend`, so
:meth:`RagPipeline.answer` returns a real, cited answer with no API key.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from .chunking import Chunk, chunk_documents
from .embeddings import Embedder, get_embedder
from .llm import DONT_KNOW, ExtractiveBackend, LLMBackend
from .vectorstore import VectorStore

__all__ = ["Citation", "RagAnswer", "RagPipeline", "PROMPT_TEMPLATE"]

#: The grounding contract handed to every backend. ``{context}`` is replaced with
#: the numbered chunks and ``{question}`` with the user question.
PROMPT_TEMPLATE = """\
You are a careful assistant. Answer the question using ONLY the numbered context
below. Cite the context you use with bracketed markers like [1] or [2]. If the
answer is not contained in the context, say you don't know — do not use outside
knowledge and do not guess.

Context:
{context}

Question: {question}

Answer (grounded in the context, with [n] citations):"""


@dataclass(frozen=True)
class Citation:
    """A reference from an answer back to a retrieved chunk.

    Parameters
    ----------
    marker : str
        The in-text marker, e.g. ``"[1]"``.
    source : str
        The source document the cited chunk came from.
    chunk_index : int
        Index of the chunk within its source document.
    score : float
        Cosine similarity of the chunk to the question.
    snippet : str
        A short preview of the chunk text.
    """

    marker: str
    source: str
    chunk_index: int
    score: float
    snippet: str


@dataclass(frozen=True)
class RagAnswer:
    """The result of answering one question.

    Parameters
    ----------
    question : str
        The question that was asked.
    answer : str
        The grounded answer text.
    citations : list of Citation
        Citations for the chunks actually used in the answer.
    retrieved : list of (Chunk, float)
        Every ``(chunk, score)`` pair retrieved for the question, in rank order.
    backend : str
        Name of the backend class that produced the answer.
    """

    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[tuple[Chunk, float]] = field(default_factory=list)
    backend: str = ""


def _snippet(text: str, limit: int = 160) -> str:
    """Return a single-line preview of ``text`` truncated to ``limit`` chars."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _build_context(retrieved: list[tuple[Chunk, float]]) -> str:
    """Render retrieved chunks as a numbered ``[n] (source) text`` block.

    Blank lines separate chunks, so whitespace inside a chunk is collapsed.
    """
    lines = []
    for i, (chunk, _score) in enumerate(retrieved, start=1):
        text = " ".join(chunk.text.split())
        lines.append(f"[{i}] ({chunk.source}) {text}")
    return "\n\n".join(lines)


class RagPipeline:
    """Chunk, index, retrieve, and answer over a document collection.

    Build one with :meth:`from_documents`, then call :meth:`answer`. The pipeline
    owns a :class:`~rag_qa.vectorstore.VectorStore` and an
    :class:`~rag_qa.embeddings.Embedder`; the answer backend is chosen per call
    (defaulting to the offline extractive backend).

    Attributes
    ----------
    store : VectorStore
        The vector store holding the chunked, embedded corpus.
    embedder : Embedder
        The embedding backend used for both indexing and querying.
    """

    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    @classmethod
    def from_documents(
        cls,
        docs: Mapping[str, str],
        *,
        embedder: Embedder | None = None,
        max_chars: int = 800,
        overlap: int = 150,
    ) -> RagPipeline:
        """Build a pipeline from ``{source_name: text}`` documents.

        Parameters
        ----------
        docs : Mapping[str, str]
            Documents keyed by source name.
        embedder : Embedder, optional
            Embedding backend. Defaults to :func:`~rag_qa.embeddings.get_embedder`
            with ``prefer="auto"`` (real embeddings if available, else hashing).
        max_chars : int, default 800
            Chunk size, passed to the chunker.
        overlap : int, default 150
            Chunk overlap, passed to the chunker.

        Returns
        -------
        RagPipeline
            A pipeline with the corpus chunked and indexed.
        """
        if embedder is None:
            embedder = get_embedder(prefer="auto")
        chunks = chunk_documents(docs, max_chars=max_chars, overlap=overlap)
        store = VectorStore()
        store.add(chunks, embedder)
        return cls(store, embedder)

    def answer(
        self,
        question: str,
        *,
        k: int = 4,
        use_mmr: bool = True,
        lambda_mult: float = 0.5,
        llm: LLMBackend | None = None,
    ) -> RagAnswer:
        """Answer ``question`` over the indexed corpus.

        Parameters
        ----------
        question : str
            The question to answer.
        k : int, default 4
            Number of chunks to retrieve.
        use_mmr : bool, default True
            Use Maximal Marginal Relevance retrieval (diverse) instead of plain
            cosine top-k.
        lambda_mult : float, default 0.5
            MMR relevance/diversity tradeoff (only used when ``use_mmr``).
        llm : LLMBackend, optional
            Answer-synthesis backend. Defaults to the offline
            :class:`~rag_qa.llm.ExtractiveBackend`.

        Returns
        -------
        RagAnswer
            The grounded answer, its citations, and the retrieved chunks.
        """
        backend = llm if llm is not None else ExtractiveBackend()

        if use_mmr:
            retrieved = self.store.search_mmr(
                question, self.embedder, k=k, lambda_mult=lambda_mult
            )
        else:
            retrieved = self.store.search(question, self.embedder, k=k)

        if not retrieved:
            return RagAnswer(
                question=question,
                answer=DONT_KNOW,
                citations=[],
                retrieved=[],
                backend=type(backend).__name__,
            )

        prompt = PROMPT_TEMPLATE.format(
            context=_build_context(retrieved), question=question
        )
        answer_text = backend.generate(prompt).strip()
        if not answer_text:
            answer_text = DONT_KNOW

        # Reconcile markers and citations: the returned answer's [n] markers and
        # its citation list are always consistent (orphan/unsupported markers are
        # stripped from the text and never cited).
        answer_text, citations = self._reconcile(answer_text, retrieved)
        return RagAnswer(
            question=question,
            answer=answer_text,
            citations=citations,
            retrieved=retrieved,
            backend=type(backend).__name__,
        )

    @staticmethod
    def _reconcile(
        answer_text: str, retrieved: list[tuple[Chunk, float]]
    ) -> tuple[str, list[Citation]]:
        """Reconcile an answer's ``[n]`` markers with verified citations.

        The displayed markers and the returned citations are kept strictly
        consistent. The rule for keeping a marker (and emitting its citation):

        1. **In range.** ``n`` must index a chunk that was actually retrieved
           (``1 <= n <= len(retrieved)``). An out-of-range marker like ``[99]``
           is an orphan — it is removed from the answer text and never cited.
        2. **Supported.** The chunk it points at must actually back a sentence in
           the answer: some answer sentence carrying that marker must appear in
           the chunk's text. This stops an arbitrary in-range integer the model
           emitted (e.g. ``"Paris is the capital [1]."`` over an unrelated chunk)
           from producing a citation. The default :class:`ExtractiveBackend`
           emits markers only for chunks it drew sentences from, so its markers
           normally pass; this check is the safety net for hosted LLM backends.
           The match is verbatim, so a marker on a paraphrase is dropped.

        A marker that fails either test is stripped from the returned answer, so
        no orphan marker is ever shown to the user with no backing citation.

        Returns
        -------
        (str, list of Citation)
            The sanitized answer text and the citations for the markers kept,
            one per distinct kept chunk, in chunk order.
        """
        if answer_text == DONT_KNOW:
            return answer_text, []

        k = len(retrieved)
        # Build (prose, markers) units. A marker can appear before, inside, or
        # after the sentence it annotates ("[1] X.", "X [1].", "X. [1]"); a
        # trailing marker-only fragment is attached to the preceding sentence so
        # its marker inherits that sentence's support. The prose used for the
        # support check has its markers removed AND the whitespace they left
        # before punctuation repaired ("blue [1]." -> "blue."), so a genuine
        # chunk sentence still matches. The chunk text gets the same treatment,
        # because a source can contain bracketed reference numbers of its own.
        units = _answer_units(answer_text)
        supported: dict[int, bool] = {}
        for prose, markers in units:
            norm_prose = _normalize(prose)
            for n in markers:
                if not 1 <= n <= k:
                    continue
                chunk_text = _normalize(_strip_markers(retrieved[n - 1][0].text))
                if norm_prose and norm_prose in chunk_text:
                    supported[n] = True
                else:
                    supported.setdefault(n, False)

        kept = {n for n, ok in supported.items() if ok}

        # Sanitize: drop every marker that was not kept (out of range or
        # unsupported), leaving the answer text consistent with its citations.
        def _replace(match: re.Match[str]) -> str:
            n = int(match.group(1))
            return match.group(0) if n in kept else ""

        sanitized = _MARKER_RE.sub(_replace, answer_text)
        sanitized = re.sub(r"[ \t]{2,}", " ", sanitized).strip()
        sanitized = re.sub(r"\s+([.,;:])", r"\1", sanitized)

        citations = []
        for n in sorted(kept):
            chunk, score = retrieved[n - 1]
            citations.append(
                Citation(
                    marker=f"[{n}]",
                    source=chunk.source,
                    chunk_index=chunk.chunk_index,
                    score=score,
                    snippet=_snippet(chunk.text),
                )
            )
        return sanitized, citations


# A bracketed integer marker anywhere in text: "[3]".
_MARKER_RE = re.compile(r"\[(\d+)\]")
# An optional "(source)" cue the extractive backend may leave at a sentence head.
_SOURCE_CUE_RE = re.compile(r"^\s*\([^)]*\)\s*")


def _normalize(text: str) -> str:
    """Whitespace-collapse and lowercase ``text`` for substring comparison."""
    return " ".join(text.lower().split())


def _strip_markers(text: str) -> str:
    """Remove ``[n]`` markers and repair the punctuation spacing they leave.

    Removing an inline marker can leave a space before punctuation
    (``"blue [1]."`` -> ``"blue ."``); this collapses that back
    (``-> "blue."``) so the prose still matches a genuine chunk sentence.
    """
    body = _MARKER_RE.sub("", text)
    return re.sub(r"\s+([.,;:!?])", r"\1", body)  # repair " ." -> "."


def _marker_free_prose(text: str) -> str:
    """Strip markers and any leading ``(source)`` cue from answer prose.

    Only answer prose is passed through here — never a raw chunk body, where a
    leading parenthetical may be real content.
    """
    return _SOURCE_CUE_RE.sub("", _strip_markers(text))


def _answer_units(answer_text: str) -> list[tuple[str, list[int]]]:
    """Split an answer into ``(prose, markers)`` verification units.

    Sentences are split on terminal punctuation. A fragment that is *only*
    markers (e.g. a trailing ``"[1]"`` after ``"X."``) carries no prose of its
    own, so its markers are attached to the preceding unit — that is the
    sentence the marker annotates. The prose stored per unit is marker-free and
    punctuation-repaired, ready for the substring support check.
    """
    pieces = [s for s in re.split(r"(?<=[.!?])\s+", answer_text) if s.strip()]
    units: list[tuple[str, list[int]]] = []
    for piece in pieces:
        markers = [int(m) for m in _MARKER_RE.findall(piece)]
        prose = _marker_free_prose(piece).strip()
        if not prose and markers and units:
            # Marker-only fragment: fold its markers into the previous sentence.
            prev_prose, prev_markers = units[-1]
            units[-1] = (prev_prose, prev_markers + markers)
            continue
        units.append((prose, markers))
    return units

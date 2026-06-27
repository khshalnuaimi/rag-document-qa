"""Split documents into overlapping, sentence-aware chunks.

Retrieval-augmented generation works on chunks, not whole documents: a question
is matched against pieces small enough to embed meaningfully and to fit a
prompt, but large enough to carry a self-contained answer. The chunker here is
deterministic and dependency-free.

The strategy is:

1. Split the text into sentences with a lightweight regex on terminal
   punctuation (``.``/``!``/``?``) followed by whitespace.
2. Greedily pack consecutive sentences into a chunk until adding the next one
   would exceed ``max_chars``.
3. Carry the trailing ``overlap`` characters of one chunk into the next, so a
   fact straddling a boundary is still recoverable from both sides.

Two edge cases are handled explicitly: text shorter than ``max_chars`` becomes a
single chunk, and a lone sentence longer than ``max_chars`` is hard-split on
character boundaries rather than dropped. Character offsets are tracked honestly
against the original text so every :class:`Chunk` can be located in its source.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["Chunk", "chunk_text", "chunk_documents"]

# Sentence boundary: terminal punctuation, optional closing quote/bracket, then
# whitespace. Kept deliberately simple — no abbreviation dictionary — because the
# packing step makes over-splitting harmless and the behavior stays predictable.
_SENTENCE_BOUNDARY = re.compile(r'(?<=[.!?])["\')\]]?\s+')


@dataclass(frozen=True)
class Chunk:
    """A contiguous slice of a source document.

    Parameters
    ----------
    text : str
        The chunk text.
    source : str
        Name of the document the chunk came from.
    chunk_index : int
        Zero-based index of this chunk within its source document.
    start_char : int
        Offset of the chunk's first character in the original document text.
    end_char : int
        Offset one past the chunk's last character (so ``text[start:end]``
        recovers the chunk body from the original document).
    """

    text: str
    source: str
    chunk_index: int
    start_char: int
    end_char: int


def _split_sentences(text: str) -> list[tuple[int, int]]:
    """Return ``(start, end)`` spans for each sentence in ``text``.

    Spans cover the whole text with no gaps and no overlaps; trailing
    whitespace between sentences is attached to the preceding span so the
    concatenation of all spans reconstructs ``text`` exactly.
    """
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _SENTENCE_BOUNDARY.finditer(text):
        end = match.end()
        spans.append((cursor, end))
        cursor = end
    if cursor < len(text):
        spans.append((cursor, len(text)))
    return spans


def chunk_text(
    text: str,
    *,
    source: str,
    max_chars: int = 800,
    overlap: int = 150,
) -> list[Chunk]:
    """Split ``text`` into sentence-aware overlapping chunks.

    Parameters
    ----------
    text : str
        The document text to split.
    source : str
        Name recorded on every emitted chunk.
    max_chars : int, default 800
        Soft upper bound on chunk length in characters. A chunk may be shorter;
        it exceeds the bound only when a single sentence is itself longer, in
        which case the sentence is hard-split.
    overlap : int, default 150
        Number of trailing characters carried from one chunk into the start of
        the next, to preserve context across boundaries. Must be smaller than
        ``max_chars``.

    Returns
    -------
    list of Chunk
        Chunks in document order. Empty or whitespace-only input yields ``[]``.

    Raises
    ------
    ValueError
        If ``max_chars < 1`` or ``overlap < 0`` or ``overlap >= max_chars``.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")

    if not text.strip():
        return []

    spans = _split_sentences(text)
    chunks: list[Chunk] = []
    chunk_index = 0

    # `buffer` accumulates sentence spans for the current chunk. We track the
    # chunk's start offset and running length so offsets stay honest.
    buf_start: int | None = None
    buf_end = 0

    def flush(start: int, end: int) -> None:
        nonlocal chunk_index
        body = text[start:end]
        if not body.strip():
            return
        chunks.append(
            Chunk(
                text=body.strip(),
                source=source,
                chunk_index=chunk_index,
                start_char=start + (len(body) - len(body.lstrip())),
                end_char=end - (len(body) - len(body.rstrip())),
            )
        )
        chunk_index += 1

    for span_start, span_end in spans:
        sentence_len = span_end - span_start

        # A single sentence longer than max_chars: flush anything pending, then
        # hard-split the oversized sentence on character boundaries, stepping by
        # ``max_chars - overlap`` so adjacent pieces share ``overlap`` characters
        # just like the sentence-packed chunks do.
        if sentence_len > max_chars:
            if buf_start is not None:
                flush(buf_start, buf_end)
                buf_start = None
            step = max(max_chars - overlap, 1)
            pos = span_start
            while pos < span_end:
                hard_end = min(pos + max_chars, span_end)
                flush(pos, hard_end)
                if hard_end == span_end:
                    break
                pos += step
            continue

        if buf_start is None:
            buf_start = span_start
            buf_end = span_end
            continue

        # Would appending this sentence overflow the current chunk?
        if (span_end - buf_start) > max_chars:
            flush(buf_start, buf_end)
            # Start the next chunk `overlap` chars back from the boundary, so the
            # tail of the previous chunk is repeated. Clamp the start so the new
            # chunk never exceeds max_chars (the carried overlap plus this
            # sentence could otherwise overflow when the sentence itself is long),
            # and never reach past the new sentence's own start.
            overlap_start = max(buf_end - overlap, span_end - max_chars, 0)
            buf_start = min(overlap_start, span_start)
            buf_end = span_end
        else:
            buf_end = span_end

    if buf_start is not None:
        flush(buf_start, buf_end)

    return chunks


def chunk_documents(
    docs: Mapping[str, str],
    *,
    max_chars: int = 800,
    overlap: int = 150,
) -> list[Chunk]:
    """Chunk a mapping of ``{source_name: text}`` into one flat list.

    Parameters
    ----------
    docs : Mapping[str, str]
        Documents keyed by source name.
    max_chars : int, default 800
        Passed through to :func:`chunk_text`.
    overlap : int, default 150
        Passed through to :func:`chunk_text`.

    Returns
    -------
    list of Chunk
        All chunks, grouped by source in the mapping's iteration order, each
        source's chunks numbered from zero.
    """
    out: list[Chunk] = []
    for source, text in docs.items():
        out.extend(
            chunk_text(text, source=source, max_chars=max_chars, overlap=overlap)
        )
    return out

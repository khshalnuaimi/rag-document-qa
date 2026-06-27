"""Tests for the sentence-aware chunker."""

from __future__ import annotations

import pytest

from rag_qa.chunking import Chunk, chunk_documents, chunk_text


def test_empty_text_yields_no_chunks() -> None:
    assert chunk_text("", source="s") == []
    assert chunk_text("   \n  ", source="s") == []


def test_short_text_is_single_chunk() -> None:
    text = "A short sentence. Another short one."
    chunks = chunk_text(text, source="doc", max_chars=800, overlap=150)
    assert len(chunks) == 1
    assert chunks[0].source == "doc"
    assert chunks[0].chunk_index == 0
    assert "short sentence" in chunks[0].text


def test_long_text_produces_multiple_chunks() -> None:
    sentence = "This is sentence number {} with enough words to add length. "
    text = "".join(sentence.format(i) for i in range(40))
    chunks = chunk_text(text, source="long", max_chars=200, overlap=50)
    assert len(chunks) > 1
    for c in chunks:
        assert c.source == "long"
    # chunk indices are contiguous from zero
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_offsets_are_in_range_and_recover_text() -> None:
    sentence = "Offsets must stay honest in sentence {}. "
    text = "".join(sentence.format(i) for i in range(30))
    chunks = chunk_text(text, source="off", max_chars=180, overlap=40)
    for c in chunks:
        assert 0 <= c.start_char <= c.end_char <= len(text)
        # the recorded body matches the source slice (modulo the strip we apply)
        assert c.text == text[c.start_char : c.end_char].strip()


def test_overlap_is_present_between_consecutive_chunks() -> None:
    sentence = "Alpha beta gamma delta sentence {} epsilon zeta. "
    text = "".join(sentence.format(i) for i in range(30))
    chunks = chunk_text(text, source="ov", max_chars=160, overlap=60)
    assert len(chunks) >= 2
    # With overlap, consecutive chunks should share some character span.
    overlaps = [
        chunks[i + 1].start_char < chunks[i].end_char
        for i in range(len(chunks) - 1)
    ]
    assert any(overlaps), "expected at least one overlapping boundary"


def test_oversized_single_sentence_is_hard_split() -> None:
    # One sentence with no internal boundary, longer than max_chars.
    long_sentence = "word " * 200  # 1000 chars, no terminal punctuation until end
    text = long_sentence.strip() + "."
    chunks = chunk_text(text, source="big", max_chars=100, overlap=20)
    assert len(chunks) > 1
    # Every hard-split piece respects the cap (after stripping whitespace).
    for c in chunks:
        assert len(c.text) <= 100


def test_oversized_hard_split_carries_overlap() -> None:
    # Adjacent hard-split pieces of an oversized sentence must share characters.
    text = "x" * 250 + "."  # 251 chars, no internal sentence boundary
    chunks = chunk_text(text, source="big", max_chars=100, overlap=30)
    assert len(chunks) > 1
    overlaps = [
        chunks[i + 1].start_char < chunks[i].end_char
        for i in range(len(chunks) - 1)
    ]
    assert all(overlaps), "hard-split pieces must overlap by `overlap` chars"


def test_overlap_never_exceeds_max_chars() -> None:
    # A large overlap plus a long-but-not-oversized sentence must not overflow.
    text = "Short. " + "B" * 95 + "."
    chunks = chunk_text(text, source="cap", max_chars=100, overlap=90)
    for c in chunks:
        assert len(c.text) <= 100, f"chunk exceeded max_chars: {len(c.text)}"


def test_determinism() -> None:
    text = "First sentence here. Second sentence here. Third sentence here. " * 10
    a = chunk_text(text, source="d", max_chars=150, overlap=40)
    b = chunk_text(text, source="d", max_chars=150, overlap=40)
    assert a == b


def test_chunk_is_frozen() -> None:
    chunk = Chunk(text="x", source="s", chunk_index=0, start_char=0, end_char=1)
    with pytest.raises((AttributeError, Exception)):
        chunk.text = "y"  # type: ignore[misc]


def test_invalid_parameters_raise() -> None:
    with pytest.raises(ValueError):
        chunk_text("hi", source="s", max_chars=0)
    with pytest.raises(ValueError):
        chunk_text("hi", source="s", max_chars=100, overlap=-1)
    with pytest.raises(ValueError):
        chunk_text("hi", source="s", max_chars=100, overlap=100)


def test_chunk_documents_groups_by_source() -> None:
    docs = {
        "a": "Doc A sentence one. Doc A sentence two.",
        "b": "Doc B sentence one. Doc B sentence two.",
    }
    chunks = chunk_documents(docs, max_chars=800, overlap=100)
    sources = {c.source for c in chunks}
    assert sources == {"a", "b"}
    # Each source numbers its chunks from zero.
    a_indices = [c.chunk_index for c in chunks if c.source == "a"]
    assert a_indices[0] == 0


def test_chunk_documents_empty_mapping() -> None:
    assert chunk_documents({}) == []

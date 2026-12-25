"""End-to-end pipeline tests over the bundled corpus.

Everything runs offline with ``HashingEmbedder(seed=0)`` and the extractive
backend; no network and no LLM SDK are involved.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

from rag_qa import Citation, RagAnswer, RagPipeline
from rag_qa.embeddings import HashingEmbedder
from rag_qa.llm import DONT_KNOW

# Import the bundled demo corpus the same way the example runner does.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.sample_docs import SAMPLE_DOCS  # noqa: E402


def _pipeline() -> RagPipeline:
    return RagPipeline.from_documents(
        SAMPLE_DOCS, embedder=HashingEmbedder(seed=0)
    )


def test_pipeline_builds_and_indexes() -> None:
    pipe = _pipeline()
    assert len(pipe.store) >= len(SAMPLE_DOCS)  # at least one chunk per doc


def test_known_question_cites_right_source() -> None:
    pipe = _pipeline()
    result = pipe.answer(
        "Why is Mars called the Red Planet?", k=4, use_mmr=True
    )
    assert result.answer != DONT_KNOW
    assert "iron oxide" in result.answer.lower()
    # At least one citation points at the Mars document.
    sources = {c.source for c in result.citations}
    assert "mars" in sources


def test_sun_mass_question() -> None:
    pipe = _pipeline()
    result = pipe.answer(
        "What fraction of the Solar System's mass is in the Sun?", k=4
    )
    assert result.answer != DONT_KNOW
    assert "99.86" in result.answer
    assert any(c.source == "sun" for c in result.citations)


def test_out_of_scope_question_says_dont_know() -> None:
    pipe = _pipeline()
    result = pipe.answer("What is the capital city of France?", k=4)
    assert result.answer == DONT_KNOW
    assert result.citations == []


def test_citations_reference_real_retrieved_chunks() -> None:
    pipe = _pipeline()
    result = pipe.answer("How far is the Moon from Earth?", k=4)
    retrieved_pairs = {
        (chunk.source, chunk.chunk_index) for chunk, _ in result.retrieved
    }
    for cite in result.citations:
        assert (cite.source, cite.chunk_index) in retrieved_pairs


def test_result_types() -> None:
    pipe = _pipeline()
    result = pipe.answer("What is the Great Red Spot?", k=3)
    assert isinstance(result, RagAnswer)
    assert result.backend == "ExtractiveBackend"
    assert all(isinstance(c, Citation) for c in result.citations)
    assert all(0.0 <= c.score <= 1.0 + 1e-9 for c in result.citations)


def test_deterministic_answers() -> None:
    q = "Where is the asteroid belt?"
    a = _pipeline().answer(q, k=4)
    b = _pipeline().answer(q, k=4)
    assert a.answer == b.answer
    assert [c.marker for c in a.citations] == [c.marker for c in b.citations]


def test_mmr_and_plain_topk_both_answer() -> None:
    pipe = _pipeline()
    q = "What is Jupiter made of?"
    mmr = pipe.answer(q, k=4, use_mmr=True)
    topk = pipe.answer(q, k=4, use_mmr=False)
    assert mmr.answer != DONT_KNOW
    assert topk.answer != DONT_KNOW


def test_retrieved_is_populated_in_scope() -> None:
    pipe = _pipeline()
    result = pipe.answer("How long does sunlight take to reach Earth?", k=4)
    assert len(result.retrieved) >= 1
    assert "eight minutes" in result.answer.lower()


# --- Citation-honesty regression tests (no fabricated citations) ----------------

from rag_qa.chunking import Chunk  # noqa: E402
from rag_qa.pipeline import RagPipeline as _RP  # noqa: E402


def _retrieved(*specs: tuple[str, str, float]) -> list[tuple[Chunk, float]]:
    out = []
    for source, text, score in specs:
        out.append(
            (
                Chunk(
                    text=text,
                    source=source,
                    chunk_index=0,
                    start_char=0,
                    end_char=len(text),
                ),
                score,
            )
        )
    return out


def test_orphan_out_of_range_marker_is_stripped_and_uncited() -> None:
    # An out-of-range marker [99] must be removed from the answer text and never
    # cited — no orphan marker shown to the user.
    retrieved = _retrieved(("a", "Alpha text.", 0.9), ("b", "Beta text.", 0.5))
    answer, cites = _RP._reconcile("Alpha text. [99]", retrieved)
    assert "[99]" not in answer
    assert cites == []


def test_unsupported_in_range_marker_is_rejected() -> None:
    # An in-range marker that the chunk does NOT actually support must not yield
    # a citation, and the marker is stripped. "Paris is the capital"
    # is not in either chunk.
    retrieved = _retrieved(
        ("a", "The sky is blue.", 0.9),
        ("b", "Grass is green.", 0.6),
    )
    answer, cites = _RP._reconcile("Paris is the capital [1].", retrieved)
    assert cites == []
    assert "[1]" not in answer


def test_supported_marker_is_kept_and_cited() -> None:
    # A marker on a sentence that genuinely appears in its chunk is kept verbatim
    # and cited.
    retrieved = _retrieved(
        ("a", "The sky is blue.", 0.9),
        ("b", "Grass is green.", 0.6),
    )
    answer, cites = _RP._reconcile("[1] The sky is blue.", retrieved)
    assert "[1]" in answer
    assert [c.source for c in cites] == ["a"]


def test_multiple_supported_markers_each_cited() -> None:
    # Two supported markers → two citations, in chunk order, consistent with the
    # markers left in the answer.
    retrieved = _retrieved(
        ("a", "The sky is blue.", 0.9),
        ("b", "Grass is green.", 0.6),
    )
    answer, cites = _RP._reconcile(
        "[1] The sky is blue. [2] Grass is green.", retrieved
    )
    assert {c.source for c in cites} == {"a", "b"}
    # Every marker shown has a backing citation and vice versa.
    shown = set(re.findall(r"\[(\d+)\]", answer))
    cited = {c.marker.strip("[]") for c in cites}
    assert shown == cited


def test_mixed_valid_and_orphan_markers_reconciled() -> None:
    # One valid supported marker plus one orphan: keep the valid one, strip the
    # orphan, and the citation list matches exactly the surviving markers.
    retrieved = _retrieved(("a", "Water boils at 100 degrees.", 0.9))
    answer, cites = _RP._reconcile(
        "[1] Water boils at 100 degrees. [5] Extra claim.", retrieved
    )
    assert "[1]" in answer and "[5]" not in answer
    assert [c.source for c in cites] == ["a"]


def test_marker_after_words_before_period_is_supported() -> None:
    # Hosted-LLM style "X [1]." — marker between the last word and the period.
    # The chunk genuinely contains the sentence, so the citation must survive
    # (the marker-removal whitespace before "." must be repaired before matching).
    retrieved = _retrieved(
        ("a", "The sky is blue.", 0.9),
        ("b", "Grass is green.", 0.6),
    )
    answer, cites = _RP._reconcile("The sky is blue [1].", retrieved)
    assert [c.source for c in cites] == ["a"]
    assert "[1]" in answer


def test_marker_after_period_attaches_to_preceding_sentence() -> None:
    # Hosted-LLM style "X. [1]" — a trailing marker-only fragment must attach to
    # the preceding sentence and be supported by chunk [1].
    retrieved = _retrieved(
        ("a", "The sky is blue.", 0.9),
        ("b", "Grass is green.", 0.6),
    )
    answer, cites = _RP._reconcile("The sky is blue. [1]", retrieved)
    assert [c.source for c in cites] == ["a"]
    assert "[1]" in answer


def test_trailing_unsupported_marker_after_period_still_rejected() -> None:
    # Trailing-marker attachment must NOT rescue a genuinely unsupported marker:
    # "[2]" attaches to the preceding sentence, which is not in chunk b.
    retrieved = _retrieved(
        ("a", "The sky is blue.", 0.9),
        ("b", "Grass is green.", 0.6),
    )
    answer, cites = _RP._reconcile("The sky is blue. [2]", retrieved)
    assert cites == []
    assert "[2]" not in answer


def test_dont_know_passes_through_with_no_citations() -> None:
    retrieved = _retrieved(("a", "Alpha.", 0.9))
    answer, cites = _RP._reconcile(DONT_KNOW, retrieved)
    assert answer == DONT_KNOW
    assert cites == []


def test_sentence_after_blank_line_is_cited() -> None:
    # A chunk can hold several paragraphs; sentences from every paragraph must
    # carry the chunk's marker, not only those from the first one.
    pipe = RagPipeline.from_documents(
        {"pets": "Cats sleep for most of the day.\n\nDogs bark loudly at night."},
        embedder=HashingEmbedder(seed=0),
    )
    result = pipe.answer("Why do dogs bark?")
    assert result.answer == "[1] Dogs bark loudly at night."
    assert [c.source for c in result.citations] == ["pets"]


def test_source_with_bracketed_reference_number_is_cited() -> None:
    # A reference number inside the source text must not break the support check.
    pipe = RagPipeline.from_documents(
        {
            "paper": "Attention models outperform recurrent networks on "
            "translation [7]. Training is faster."
        },
        embedder=HashingEmbedder(seed=0),
    )
    result = pipe.answer("Do attention models outperform recurrent networks?")
    assert result.answer.startswith("[1] Attention models outperform")
    assert [c.source for c in result.citations] == ["paper"]


def test_example_does_not_call_a_paraphrase_ungrounded(capsys) -> None:  # type: ignore[no-untyped-def]
    # A paraphrase loses its citation because the check is verbatim. That does
    # not show the answer is ungrounded, so the demo must not say so.
    spec = importlib.util.spec_from_file_location(
        "run_qa_example", _REPO_ROOT / "examples" / "run_qa.py"
    )
    assert spec is not None and spec.loader is not None
    run_qa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_qa)

    class _Paraphrase:
        def answer(self, question: str, **_kwargs: object) -> RagAnswer:
            return RagAnswer(question=question, answer="Rust makes Mars red.")

    run_qa._print_answer(_Paraphrase(), "Why is Mars red?", 4)
    assert "Citations: (none verified)" in capsys.readouterr().out

"""Run the RAG document-QA pipeline on the bundled Solar System corpus.

This script builds a :class:`~rag_qa.RagPipeline` from the bundled demo corpus,
prints which embedding and answer backends resolved (with install hints when it
falls back to the offline path), answers a battery of example questions — one of
which is deliberately out of scope to show the honest "I don't know" path — and
saves a bar chart of the retrieval scores for one query.

It runs fully offline with no API key: the embedding backend falls back to the
deterministic hashing embedder and the answer backend to the extractive one when
the optional extras and keys are absent.

Examples
--------
Run the full battery::

    uv run python examples/run_qa.py

Ask a single ad-hoc question::

    uv run python examples/run_qa.py --query "What is the Great Red Spot?"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the repo root importable so `data.sample_docs` resolves when run directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.sample_docs import SAMPLE_DOCS  # noqa: E402

from rag_qa import RagPipeline, get_embedder  # noqa: E402
from rag_qa.embeddings import sentence_transformers_available  # noqa: E402
from rag_qa.llm import DONT_KNOW, get_llm_backend  # noqa: E402

EXAMPLE_QUESTIONS = [
    "What fraction of the Solar System's mass is in the Sun?",
    "Why is Mars called the Red Planet?",
    "How long does sunlight take to reach Earth?",
    "What is the Great Red Spot on Jupiter?",
    "Where is the asteroid belt and what is its largest object?",
    "What is the capital city of France?",  # deliberately out of scope
]


def _describe_embedder() -> str:
    """Return a human-readable line about which embedding backend is in use."""
    if sentence_transformers_available():
        return "sentence-transformers (semantic embeddings)"
    return (
        "HashingEmbedder (offline lexical fallback) "
        "— install real embeddings with: uv sync --extra embed"
    )


def _describe_llm(backend_name: str) -> str:
    """Return a human-readable line about which answer backend is in use."""
    if backend_name == "ExtractiveBackend":
        return (
            "ExtractiveBackend (offline, no API key) "
            "— enable a hosted LLM by installing the 'openai' or 'anthropic' "
            "extra and setting OPENAI_API_KEY / ANTHROPIC_API_KEY"
        )
    return backend_name


def _save_score_figure(
    pipeline: RagPipeline, query: str, out_paths: list[Path]
) -> None:
    """Save a horizontal bar chart of top-k retrieval scores for ``query``.

    Skips gracefully (printing an install hint) if matplotlib is not installed.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "\n[figure skipped] matplotlib not installed — "
            "install it with: uv sync --extra viz"
        )
        return

    result = pipeline.answer(query, k=5, use_mmr=False)
    labels = [
        f"{chunk.source}#{chunk.chunk_index}" for chunk, _ in result.retrieved
    ]
    scores = [score for _, score in result.retrieved]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = range(len(labels))
    ax.barh(list(y), scores, color="#3b6ea5")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()  # highest score on top
    ax.set_xlabel("cosine similarity to query")
    ax.set_title(f"Top-{len(labels)} retrieved chunks for:\n{query!r}")
    for i, s in enumerate(scores):
        ax.text(s, i, f" {s:.3f}", va="center", fontsize=9)
    fig.tight_layout()

    for out_path in out_paths:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print("\nSaved retrieval figure to:")
    for out_path in out_paths:
        print(f"  {out_path}")


def _print_answer(pipeline: RagPipeline, question: str, k: int) -> None:
    """Answer one question and pretty-print the answer + citations."""
    result = pipeline.answer(question, k=k, use_mmr=True)
    print("\n" + "=" * 78)
    print(f"Q: {question}")
    print(f"A: {result.answer}")
    if result.citations:
        print("Citations:")
        for cite in result.citations:
            print(
                f"  {cite.marker} {cite.source}#{cite.chunk_index} "
                f"(score {cite.score:.3f}): {cite.snippet}"
            )
    elif result.answer == DONT_KNOW:
        print("Citations: (none — answer not grounded in the corpus)")
    else:
        print("Citations: (none verified)")


def main(argv: list[str] | None = None) -> None:
    """Entry point for the demo runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Ask a single ad-hoc question instead of the example battery.",
    )
    parser.add_argument(
        "--pdf",
        type=str,
        action="append",
        default=None,
        metavar="PATH",
        help=(
            "Index a PDF instead of the bundled corpus (repeatable). Requires "
            "the 'pdf' extra: uv sync --extra pdf. Pair with --query to ask it "
            "a question."
        ),
    )
    parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="Number of chunks to retrieve per question (default: 4).",
    )
    args = parser.parse_args(argv)

    embedder = get_embedder(prefer="auto")
    backend = get_llm_backend(prefer="auto")

    if args.pdf:
        from rag_qa import load_pdfs

        docs = load_pdfs(args.pdf)
        title = f"bring-your-own PDF ({len(docs)} file(s))"
    else:
        docs = dict(SAMPLE_DOCS)
        title = "bundled Solar System demo"

    print(f"RAG document QA — {title}")
    print(f"  embedding backend: {_describe_embedder()}")
    print(f"  answer backend:    {_describe_llm(type(backend).__name__)}")
    print(f"  documents:         {len(docs)}")

    pipeline = RagPipeline.from_documents(docs, embedder=embedder)
    print(f"  indexed chunks:    {len(pipeline.store)}")

    if args.query is not None:
        _print_answer(pipeline, args.query, args.k)
        return

    if args.pdf:
        print(
            "\n(PDF indexed. Pass --query \"...\" to ask it a question.)"
        )
        return

    for question in EXAMPLE_QUESTIONS:
        _print_answer(pipeline, question, args.k)

    _save_score_figure(
        pipeline,
        "What is the Great Red Spot on Jupiter?",
        [
            _REPO_ROOT / "examples" / "outputs" / "retrieval_scores.png",
            _REPO_ROOT / "docs" / "assets" / "retrieval_scores.png",
        ],
    )


if __name__ == "__main__":
    main()

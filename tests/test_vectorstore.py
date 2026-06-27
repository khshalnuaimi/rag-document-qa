"""Tests for the from-scratch numpy vector store."""

from __future__ import annotations

import numpy as np

from rag_qa.chunking import Chunk
from rag_qa.embeddings import HashingEmbedder
from rag_qa.vectorstore import VectorStore


def _chunk(text: str, idx: int, source: str = "s") -> Chunk:
    return Chunk(
        text=text, source=source, chunk_index=idx, start_char=0, end_char=len(text)
    )


def _build_store(texts: list[str], seed: int = 0) -> VectorStore:
    store = VectorStore()
    embedder = HashingEmbedder(seed=seed)
    chunks = [_chunk(t, i) for i, t in enumerate(texts)]
    store.add(chunks, embedder)
    return store


def test_add_and_len() -> None:
    store = _build_store(["alpha beta", "gamma delta", "epsilon zeta"])
    assert len(store) == 3
    assert store.embeddings.shape[0] == 3
    assert store.dim == 512


def test_embeddings_are_unit_norm() -> None:
    store = _build_store(["one two three", "four five six"])
    norms = np.linalg.norm(store.embeddings, axis=1)
    assert np.allclose(norms, 1.0)


def test_search_topk_ordering_on_known_set() -> None:
    # The query shares the most lexical overlap with the "apple" chunk.
    store = _build_store(
        [
            "apple banana cherry fruit",
            "engine piston crankshaft motor",
            "violin cello orchestra music",
        ]
    )
    embedder = HashingEmbedder(seed=0)
    results = store.search("apple banana fruit", embedder, k=3)
    assert len(results) == 3
    # Top result is the lexically matching chunk.
    assert results[0][0].text.startswith("apple banana cherry")
    # Scores are sorted descending.
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)


def test_search_k_larger_than_store() -> None:
    store = _build_store(["only one chunk here"])
    embedder = HashingEmbedder(seed=0)
    results = store.search("chunk", embedder, k=10)
    assert len(results) == 1


def test_search_empty_store() -> None:
    store = VectorStore()
    embedder = HashingEmbedder(seed=0)
    assert store.search("anything", embedder, k=4) == []
    assert store.search_mmr("anything", embedder, k=4) == []


def test_mmr_is_more_diverse_than_plain_topk() -> None:
    # Three near-duplicate "cat" chunks and one distinct "dog" chunk. Plain top-k
    # fills up with the redundant cats; MMR should reach for the dog for variety.
    store = _build_store(
        [
            "cat feline whiskers purr kitten",
            "cat feline whiskers purr tabby",
            "cat feline whiskers purr meow",
            "dog canine bark loyal puppy",
        ]
    )
    embedder = HashingEmbedder(seed=0)
    query = "cat feline whiskers"

    topk = store.search(query, embedder, k=3)
    mmr = store.search_mmr(query, embedder, k=3, lambda_mult=0.3)

    topk_sources = {c.text.split()[-1] for c, _ in topk}
    mmr_texts = {c.text for c, _ in mmr}

    # Plain top-k retrieves three cat chunks (no dog).
    assert all("dog" not in t for t in {c.text for c, _ in topk})
    # Diversity-weighted MMR pulls in the distinct dog chunk.
    assert any("dog" in t for t in mmr_texts)
    assert len(topk_sources) >= 1  # sanity


def test_mmr_lambda_one_matches_topk_membership() -> None:
    store = _build_store(
        [
            "red green blue color spectrum",
            "red crimson scarlet shade hue",
            "wind rain storm weather cloud",
        ]
    )
    embedder = HashingEmbedder(seed=0)
    query = "red color hue"
    topk = {c.text for c, _ in store.search(query, embedder, k=2)}
    mmr = {c.text for c, _ in store.search_mmr(query, embedder, k=2, lambda_mult=1.0)}
    assert topk == mmr


def test_save_load_roundtrip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = _build_store(
        ["alpha beta gamma", "delta epsilon zeta", "eta theta iota"]
    )
    path = tmp_path / "index"
    store.save(path)

    loaded = VectorStore.load(path)
    assert len(loaded) == len(store)
    # Exact (bit-for-bit) round-trip, not just approximate, and dtype preserved.
    assert loaded.embeddings.dtype == store.embeddings.dtype == np.float64
    assert np.array_equal(loaded.embeddings, store.embeddings)
    assert loaded.chunks == store.chunks
    # Files written with the expected suffixes.
    assert (tmp_path / "index.npz").exists()
    assert (tmp_path / "index.json").exists()


def test_save_load_preserves_search_results(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = _build_store(
        [
            "mercury venus earth mars planets",
            "guitar drums bass band rock",
            "ocean river lake water sea",
        ]
    )
    embedder = HashingEmbedder(seed=0)
    before = store.search("earth mars planets", embedder, k=2)

    path = tmp_path / "idx"
    store.save(path)
    after = VectorStore.load(path).search("earth mars planets", embedder, k=2)

    assert [c.text for c, _ in before] == [c.text for c, _ in after]
    assert np.allclose([s for _, s in before], [s for _, s in after])


class _FixedEmbedder:
    """Deterministic embedder mapping known labels to hand-chosen unit vectors.

    Lets a test assert the EXACT MMR selection order, since the embeddings — and
    therefore every cosine similarity — are fixed and computable by hand.
    """

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = {k: np.asarray(v, dtype=np.float64) for k, v in vectors.items()}

    def encode(self, texts):  # type: ignore[no-untyped-def]
        return np.vstack([self._vectors[t] for t in texts])


def test_mmr_exact_selection_order_on_known_vectors() -> None:
    # 4 unit vectors in 3-D. Query q = e0.
    #   d_a = e0                      -> sim(q,a) = 1.00  (most relevant)
    #   d_b = 0.9*e0 + sqrt(0.19)*e1  -> sim(q,b) = 0.90  (relevant, ~like a)
    #   d_c = 0.8*e0 + 0.6*e2         -> sim(q,c) = 0.80  (relevant, less like a)
    #   d_d = e2                      -> sim(q,d) = 0.00  (irrelevant)
    # With lambda=0.5, after picking `a` (top relevance), the second pick maximizes
    #   0.5*sim(q,d) - 0.5*max sim(d, {a})
    #   b: 0.5*0.90 - 0.5*0.90 = 0.000
    #   c: 0.5*0.80 - 0.5*0.80 = 0.000   (sim(c,a)=0.8)
    #   d: 0.5*0.00 - 0.5*0.00 = 0.000   (sim(d,a)=0.0)
    # All tie at 0.0, so the relevance-sorted pool order (b before c before d)
    # breaks the tie -> b is chosen second. Third pick (over {a,b}):
    #   c: 0.5*0.80 - 0.5*max(0.80, sim(c,b)=0.72) = 0.4 - 0.4 = 0.000
    #   d: 0.5*0.00 - 0.5*max(0.00, sim(d,b)=0.436) = -0.218
    # c wins -> final order: a, b, c.
    import math

    embedder = _FixedEmbedder(
        {
            "q": [1.0, 0.0, 0.0],
            "a": [1.0, 0.0, 0.0],
            "b": [0.9, math.sqrt(0.19), 0.0],
            "c": [0.8, 0.0, 0.6],
            "d": [0.0, 0.0, 1.0],
        }
    )
    store = VectorStore()
    store.add(
        [_chunk("a", 0), _chunk("b", 1), _chunk("c", 2), _chunk("d", 3)],
        embedder,
    )
    order = [c.text for c, _ in store.search_mmr("q", embedder, k=3, lambda_mult=0.5)]
    assert order == ["a", "b", "c"]

    # Plain relevance top-3 would instead be a, b, c by descending sim — confirm
    # MMR's tie/diversity logic still yields the documented order here.
    topk = [c.text for c, _ in store.search("q", embedder, k=3)]
    assert topk == ["a", "b", "c"]

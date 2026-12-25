"""A from-scratch numpy vector store with top-k and MMR retrieval.

This is the retrieval core of the pipeline, written in plain numpy rather than
delegating to a vector-database dependency. It holds a list of :class:`Chunk`
objects alongside an ``(n, dim)`` embedding matrix and supports:

- :meth:`VectorStore.search` -- plain cosine top-k.
- :meth:`VectorStore.search_mmr` -- Maximal Marginal Relevance, which trades a
  little query relevance for diversity so the retrieved set does not pile up
  near-duplicate chunks.
- :meth:`VectorStore.save` / :meth:`VectorStore.load` -- persist the embeddings
  (``.npz``) and chunk text and metadata (``.json``) and round-trip them.

Embeddings are L2-normalized on insertion, so a dot product is exactly a cosine
similarity and retrieval is a single matrix-vector product.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .chunking import Chunk
from .embeddings import Embedder

__all__ = ["VectorStore"]


def _l2_normalize(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``matrix`` with each row scaled to unit L2 norm (zeros left as-is)."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


class VectorStore:
    """An in-memory cosine-similarity vector store over document chunks.

    The store keeps chunks and a parallel ``(n, dim)`` matrix of unit-norm
    embeddings. Add chunks with :meth:`add`, then retrieve with :meth:`search`
    (plain top-k) or :meth:`search_mmr` (diversity-aware).

    Attributes
    ----------
    chunks : list of Chunk
        The stored chunks, in insertion order.
    embeddings : numpy.ndarray
        ``(n, dim)`` array of L2-normalized embeddings, one row per chunk.
    """

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.embeddings: NDArray[np.float64] = np.zeros((0, 0), dtype=np.float64)

    def __len__(self) -> int:
        """Return the number of stored chunks."""
        return len(self.chunks)

    @property
    def dim(self) -> int:
        """Embedding dimension, or ``0`` if the store is empty."""
        return int(self.embeddings.shape[1]) if self.embeddings.size else 0

    def add(self, chunks: Sequence[Chunk], embedder: Embedder) -> None:
        """Embed and append ``chunks`` to the store.

        Parameters
        ----------
        chunks : Sequence[Chunk]
            Chunks to add. An empty sequence is a no-op.
        embedder : Embedder
            Backend used to embed the chunk texts.

        Raises
        ------
        ValueError
            If the new embeddings' dimension does not match the existing store.
        """
        if not chunks:
            return
        vectors = _l2_normalize(
            np.asarray(embedder.encode([c.text for c in chunks]), dtype=np.float64)
        )
        if self.embeddings.size == 0:
            self.embeddings = vectors
        else:
            if vectors.shape[1] != self.embeddings.shape[1]:
                raise ValueError(
                    f"embedding dim mismatch: store has {self.embeddings.shape[1]}, "
                    f"got {vectors.shape[1]}"
                )
            self.embeddings = np.vstack([self.embeddings, vectors])
        self.chunks.extend(chunks)

    def _query_vector(self, query: str, embedder: Embedder) -> NDArray[np.float64]:
        """Embed and L2-normalize a single query string into a 1-D vector."""
        vec = np.asarray(embedder.encode([query]), dtype=np.float64)
        return _l2_normalize(vec)[0]

    def search(
        self, query: str, embedder: Embedder, k: int = 4
    ) -> list[tuple[Chunk, float]]:
        """Return the ``k`` chunks most similar to ``query`` by cosine score.

        Parameters
        ----------
        query : str
            The query text.
        embedder : Embedder
            Backend used to embed the query (must match the store's embeddings).
        k : int, default 4
            Number of results to return. Clamped to the store size.

        Returns
        -------
        list of (Chunk, float)
            ``(chunk, score)`` pairs sorted by descending cosine similarity.
            Empty if the store is empty.
        """
        if len(self) == 0 or k < 1:
            return []
        q = self._query_vector(query, embedder)
        scores = self.embeddings @ q
        k = min(k, len(self))
        # argsort the top-k then sort that slice descending — cheaper than a full
        # sort when k << n, and gives a stable, deterministic ordering.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def search_mmr(
        self,
        query: str,
        embedder: Embedder,
        k: int = 4,
        *,
        lambda_mult: float = 0.5,
        fetch_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        r"""Retrieve ``k`` chunks with Maximal Marginal Relevance.

        MMR balances relevance to the query against novelty relative to the
        chunks already chosen, picking each next chunk to maximize

        .. math::

            \mathrm{MMR} = \lambda \cdot \mathrm{sim}(q, d)
                           - (1 - \lambda) \cdot \max_{d' \in S}
                             \mathrm{sim}(d, d')

        where :math:`q` is the query, :math:`d` a candidate chunk, and :math:`S`
        the set already selected. ``lambda_mult = 1`` reduces to plain top-k;
        ``lambda_mult = 0`` maximizes diversity and ignores the query.

        Parameters
        ----------
        query : str
            The query text.
        embedder : Embedder
            Backend used to embed the query.
        k : int, default 4
            Number of results to return. Clamped to the store size.
        lambda_mult : float, default 0.5
            Relevance/diversity tradeoff in ``[0, 1]``.
        fetch_k : int, optional
            Size of the candidate pool ranked by relevance before MMR selection.
            Defaults to ``min(4 * k, len(self))``. A larger pool gives MMR more
            room to find diverse-but-relevant chunks.

        Returns
        -------
        list of (Chunk, float)
            ``(chunk, query_cosine_score)`` pairs in MMR selection order. The
            score reported is the chunk's cosine similarity to the query (not the
            MMR objective value), to stay comparable with :meth:`search`.

        Raises
        ------
        ValueError
            If ``lambda_mult`` is not in ``[0, 1]``.
        """
        if not 0.0 <= lambda_mult <= 1.0:
            raise ValueError("lambda_mult must be in [0, 1]")
        if len(self) == 0 or k < 1:
            return []

        q = self._query_vector(query, embedder)
        query_sim = self.embeddings @ q

        if fetch_k is None:
            fetch_k = min(4 * k, len(self))
        fetch_k = min(max(fetch_k, k), len(self))

        # Candidate pool: the fetch_k most query-relevant chunks.
        pool = np.argpartition(-query_sim, fetch_k - 1)[:fetch_k]
        pool = pool[np.argsort(-query_sim[pool], kind="stable")].tolist()

        k = min(k, len(pool))
        selected: list[int] = []

        while pool and len(selected) < k:
            if not selected:
                best = pool.pop(0)  # pool is relevance-sorted; first is the top
                selected.append(best)
                continue
            sel_mat = self.embeddings[selected]
            best_idx = -1
            best_score = -np.inf
            for cand in pool:
                redundancy = float(np.max(self.embeddings[cand] @ sel_mat.T))
                mmr = lambda_mult * float(query_sim[cand]) - (
                    1.0 - lambda_mult
                ) * redundancy
                if mmr > best_score:
                    best_score = mmr
                    best_idx = cand
            selected.append(best_idx)
            pool.remove(best_idx)

        return [(self.chunks[i], float(query_sim[i])) for i in selected]

    def save(self, path: str | Path) -> None:
        """Persist the store to ``path.npz`` (embeddings) and ``path.json`` (chunks).

        Parameters
        ----------
        path : str or pathlib.Path
            Base path. Any suffix is stripped; ``.npz`` and ``.json`` siblings
            are written. Parent directories are created if needed.
        """
        base = Path(path).with_suffix("")
        base.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(base.with_suffix(".npz"), embeddings=self.embeddings)
        meta = [
            {
                "text": c.text,
                "source": c.source,
                "chunk_index": c.chunk_index,
                "start_char": c.start_char,
                "end_char": c.end_char,
            }
            for c in self.chunks
        ]
        base.with_suffix(".json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> VectorStore:
        """Load a store previously written by :meth:`save`.

        Parameters
        ----------
        path : str or pathlib.Path
            Base path (with or without a suffix) used for :meth:`save`.

        Returns
        -------
        VectorStore
            A store whose ``chunks`` and ``embeddings`` round-trip the saved
            state exactly.
        """
        base = Path(path).with_suffix("")
        with np.load(base.with_suffix(".npz")) as data:
            embeddings = np.asarray(data["embeddings"], dtype=np.float64)
        meta = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
        store = cls()
        store.embeddings = embeddings
        store.chunks = [
            Chunk(
                text=m["text"],
                source=m["source"],
                chunk_index=m["chunk_index"],
                start_char=m["start_char"],
                end_char=m["end_char"],
            )
            for m in meta
        ]
        return store

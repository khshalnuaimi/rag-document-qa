"""Provider-agnostic retrieval-augmented generation for document question answering.

This package builds a small but complete RAG system from scratch and runs it
fully offline by default — no API keys required:

- sentence-aware chunking of documents into overlapping pieces,
- dense embeddings with a real ``sentence-transformers`` backend when installed
  and a deterministic hashing fallback otherwise,
- a from-scratch numpy vector store with cosine top-k and Maximal Marginal
  Relevance (MMR) retrieval, plus persistence,
- grounded, cited answer synthesis behind a provider-agnostic backend interface
  (an offline extractive answerer by default; pluggable OpenAI / Anthropic /
  OpenAI-compatible local backends when their SDK and key are present).

Public API
----------
- :class:`RagPipeline` / :class:`RagAnswer` / :class:`Citation` -- the pipeline
  and its result types.
- :class:`Chunk` / :func:`chunk_text` / :func:`chunk_documents` -- chunking.
- :class:`VectorStore` -- the numpy vector store with top-k and MMR.
- :func:`get_embedder` / :class:`HashingEmbedder` -- embedding backends.
- :class:`ExtractiveBackend` / :class:`OpenAIBackend` / :class:`AnthropicBackend`
  / :func:`get_llm_backend` / :class:`LLMBackend` -- answer synthesis.
- :func:`load_pdf` / :func:`load_pdfs` -- read PDFs into pipeline text (``pdf``
  extra).
"""

from __future__ import annotations

from .chunking import Chunk, chunk_documents, chunk_text
from .embeddings import HashingEmbedder, get_embedder
from .llm import (
    AnthropicBackend,
    ExtractiveBackend,
    LLMBackend,
    OpenAIBackend,
    get_llm_backend,
)
from .loaders import load_pdf, load_pdfs
from .pipeline import Citation, RagAnswer, RagPipeline
from .vectorstore import VectorStore

__all__ = [
    "AnthropicBackend",
    "Chunk",
    "Citation",
    "ExtractiveBackend",
    "HashingEmbedder",
    "LLMBackend",
    "OpenAIBackend",
    "RagAnswer",
    "RagPipeline",
    "VectorStore",
    "chunk_documents",
    "chunk_text",
    "get_embedder",
    "get_llm_backend",
    "load_pdf",
    "load_pdfs",
]

__version__ = "0.1.0"

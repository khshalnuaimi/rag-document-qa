# RAG Document QA

Provider-agnostic retrieval-augmented generation for document question answering — runs fully offline, with no API key, by default.

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![Build from source](https://img.shields.io/badge/build-from%20source-informational.svg)

## Overview

Retrieval-augmented generation (RAG) answers a question over a document collection by *retrieving* the most relevant passages and *grounding* the answer in them, instead of relying on a model's parametric memory. The standard pipeline is: split documents into chunks, embed the chunks into vectors, store them, retrieve the chunks closest to the question, and synthesize an answer that cites those chunks.

This repository implements that pipeline from scratch, with two design choices that set it apart from the usual framework-plus-OpenAI tutorial:

- **It is provider-agnostic.** Answer synthesis sits behind a one-method `LLMBackend` protocol. The default backend is an *offline extractive answerer* that needs no API key and no model download — it re-ranks the sentences of the retrieved context against the question and stitches the best ones into a grounded answer. Pluggable OpenAI, Anthropic, and OpenAI-compatible (Ollama / vLLM / LM Studio) backends light up automatically when their SDK and API key are present.
- **It runs fully offline.** Embeddings use a real `sentence-transformers` encoder when the `embed` extra is installed, and fall back to a deterministic dependency-free hashing embedder otherwise. Paired with the extractive backend, the entire demo — chunking, retrieval, cited answers — runs end to end on a clean machine with `numpy` as the only required dependency.

The vector store is hand-written numpy (cosine top-k **and** maximal marginal relevance), not a vector database, so the retrieval mechanics are visible and testable.

## Method

1. **Chunking** (`chunking.py`) — documents are split sentence-aware: text is broken on sentence boundaries, sentences are greedily packed up to `max_chars`, and a trailing `overlap` of characters is carried into the next chunk so a fact straddling a boundary stays recoverable. A single sentence longer than `max_chars` is hard-split. Character offsets are tracked honestly so every chunk can be located in its source.
2. **Embeddings** (`embeddings.py`) — `get_embedder` picks `sentence-transformers` (default `all-MiniLM-L6-v2`) when the `embed` extra is installed, and otherwise a `HashingEmbedder`: a signed hashing trick over token hashes, L2-normalized, deterministic across runs and machines. The fallback captures lexical overlap, not deep semantics, but keeps the pipeline running with zero downloads.
3. **Vector store + MMR** (`vectorstore.py`) — a from-scratch numpy store holds the chunks and an `(n, dim)` matrix of unit-norm embeddings, so a cosine similarity is a single matrix–vector product. `search` returns plain cosine top-k. `search_mmr` implements **Maximal Marginal Relevance**, which selects each next chunk to maximize

   ```
   MMR = λ · sim(q, d) − (1 − λ) · max_{d' ∈ S} sim(d, d')
   ```

   where `q` is the query, `d` a candidate, and `S` the set already chosen. `λ = 1` reduces to plain top-k; lower `λ` trades a little relevance for diversity, so the retrieved set does not pile up near-duplicate chunks. The store also persists to `.npz` (embeddings) + `.json` (chunk metadata) and round-trips exactly.
4. **Retrieval** — the pipeline retrieves the top `k` chunks for a question (MMR by default), and reports each chunk's cosine score for transparency.
5. **Grounded, cited synthesis** (`pipeline.py`, `llm.py`) — the retrieved chunks are numbered `[1] .. [k]` into a prompt that instructs the backend to answer **only** from the context, cite with `[n]` markers, and say it does not know when the answer is not present. The default extractive backend produces an answer drawn verbatim from the context (never invented) and tags each sentence with the marker of the chunk it came from, so its markers are honest by construction. After synthesis the pipeline **reconciles markers with citations**: a marker is kept (and its citation emitted) only if it is in range *and* the chunk it points at actually contains a sentence in the answer. A marker that is out of range or unsupported is stripped from the answer text and never cited — so the `[n]` markers shown to the reader and the returned `citations` list are always consistent (this also catches a hosted LLM hallucinating a marker over an unrelated chunk).
6. **Provider-agnostic backends** — `get_llm_backend` resolves a backend by precedence: OpenAI if its SDK is installed and `OPENAI_API_KEY` is set, else Anthropic if its SDK is installed and `ANTHROPIC_API_KEY` is set, else the offline extractive backend. Only the *presence* of a key is checked; key values are never read or logged.

## Install

The project uses [uv](https://docs.astral.sh/uv/). The core install is `numpy` only and already runs the full offline pipeline:

```bash
git clone https://github.com/khshalnuaimi/rag-document-qa.git
cd rag-document-qa
uv sync
```

Optional extras add capabilities without changing the default offline path:

| Extra | Adds | Why |
| --- | --- | --- |
| `embed` | `sentence-transformers` | Real semantic embeddings instead of the hashing fallback. |
| `pdf` | `pypdf` | Read PDFs as input documents via `load_pdf` / `load_pdfs`. |
| `viz` | `matplotlib` | The retrieval-score chart in the demo. |
| `openai` | `openai` SDK | OpenAI / OpenAI-compatible (Ollama, vLLM, LM Studio via `base_url`) answer backend. |
| `anthropic` | `anthropic` SDK | Anthropic Messages-API answer backend. |

```bash
uv sync --extra embed --extra viz          # real embeddings + the demo figure
uv sync --extra openai --extra anthropic   # enable hosted LLM backends
```

The `dev` extra installs the test tooling plus `embed`, `viz`, and `pdf` (the `openai` / `anthropic` SDKs are intentionally omitted — those code paths are gated lazy imports and type-check without the SDKs present):

```bash
uv sync --extra dev
```

## Quickstart

The whole thing runs offline — no key, no network:

```python
from rag_qa import RagPipeline
from data.sample_docs import SAMPLE_DOCS

pipeline = RagPipeline.from_documents(SAMPLE_DOCS)
result = pipeline.answer("Why is Mars called the Red Planet?")

print(result.answer)
for cite in result.citations:
    print(cite.marker, cite.source, f"{cite.score:.3f}", cite.snippet)
```

To use a real LLM instead of the extractive backend, install the relevant extra, set the key, and pass an explicit backend:

```python
from rag_qa.llm import get_llm_backend

llm = get_llm_backend(prefer="auto")          # OpenAI/Anthropic if available, else extractive
result = pipeline.answer("...", llm=llm)
# Or target a local OpenAI-compatible server:
# llm = get_llm_backend(prefer="openai", base_url="http://localhost:11434/v1", model="llama3")
```

## Data

The repository bundles a tiny demo corpus, `data/sample_docs.py` — six short, self-written, public-domain passages about the Solar System (the Sun, Earth, the Moon, Mars, Jupiter, the asteroid belt). Every fact is a well-established, verifiable astronomical fact; the prose is original, not scraped, and carries no license restriction. It is committed so the demo runs with **zero downloads**.

To run on your own documents, pass any `{name: text}` mapping to `RagPipeline.from_documents(...)`. PDFs are read with the `pdf` extra via `load_pdf(path)` / `load_pdfs(paths)` (and the `examples/run_qa.py --pdf <file>` flag):

```python
from rag_qa import RagPipeline, load_pdfs

pipeline = RagPipeline.from_documents(load_pdfs(["report.pdf", "notes.pdf"]))
print(pipeline.answer("What does the report conclude?").answer)
```

Bring-your-own documents and saved vector-store indexes are gitignored (`data/corpus/`, `*.npz`) — nothing of yours is committed.

## Results

Running the demo on the bundled corpus retrieves the right chunks, grounds each answer in them with citations whose `[n]` markers are consistent with the answer text, and abstains honestly when the answer is not in the documents. The figure below shows the top-5 cosine scores for one query — `jupiter#0` dominates, exactly as it should:

![Retrieval scores for a Jupiter query](docs/assets/retrieval_scores.png)

The block below is the **exact output with the `embed` extra installed** (the `sentence-transformers` backend) — i.e. after `uv sync --extra dev` (which includes `embed`) or `uv sync --extra embed`, then `uv run python examples/run_qa.py`. Retrieval scores are embedding-model-specific, so the **offline hashing fallback** (no `embed` extra) produces different scores and, for some questions, different retrieved chunks; it still runs end to end and returns grounded, cited answers, just not the verbatim numbers shown here. The answer backend in both cases is the offline `ExtractiveBackend` (no API key); to switch to a real LLM, install the `openai` or `anthropic` extra and set the corresponding key. Each answer sentence is prefixed with the `[n]` marker of the chunk it was drawn from, so the markers and the citation list always agree.

```text
RAG document QA — bundled Solar System demo
  embedding backend: sentence-transformers (semantic embeddings)
  answer backend:    ExtractiveBackend (offline, no API key) — enable a hosted LLM by installing the 'openai' or 'anthropic' extra and setting OPENAI_API_KEY / ANTHROPIC_API_KEY
  documents:         6
  indexed chunks:    6

==============================================================================
Q: What fraction of the Solar System's mass is in the Sun?
A: [1] The Sun is the star at the center of the Solar System. [1] It is a nearly perfect sphere of hot plasma, made mostly of hydrogen and helium, and it accounts for about 99.86 percent of the total mass of the Solar System. [2] Jupiter is the fifth planet from the Sun and the largest in the Solar System.
Citations:
  [1] sun#0 (score 0.649): The Sun is the star at the center of the Solar System. It is a nearly perfect sphere of hot plasma, made mostly of hydrogen and helium, and it accounts for abo…
  [2] jupiter#0 (score 0.408): Jupiter is the fifth planet from the Sun and the largest in the Solar System. It is a gas giant composed mainly of hydrogen and helium, with no solid surface t…

==============================================================================
Q: Why is Mars called the Red Planet?
A: [1] Mars is the fourth planet from the Sun and is often called the Red Planet because iron oxide, or rust, in its surface dust gives it a reddish color. [3] About 71 percent of its surface is covered by water, which is why it is sometimes called the blue planet. [4] Jupiter is the fifth planet from the Sun and the largest in the Solar System.
Citations:
  [1] mars#0 (score 0.736): Mars is the fourth planet from the Sun and is often called the Red Planet because iron oxide, or rust, in its surface dust gives it a reddish color. It is a co…
  [3] earth#0 (score 0.447): Earth is the third planet from the Sun and the only place known to support life. About 71 percent of its surface is covered by water, which is why it is someti…
  [4] jupiter#0 (score 0.488): Jupiter is the fifth planet from the Sun and the largest in the Solar System. It is a gas giant composed mainly of hydrogen and helium, with no solid surface t…

==============================================================================
Q: How long does sunlight take to reach Earth?
A: [1] Sunlight takes about eight minutes and twenty seconds to reach Earth. [2] It lies on average about 384,400 kilometers from Earth. [3] Earth has a single natural satellite, the Moon.
Citations:
  [1] sun#0 (score 0.570): The Sun is the star at the center of the Solar System. It is a nearly perfect sphere of hot plasma, made mostly of hydrogen and helium, and it accounts for abo…
  [2] moon#0 (score 0.340): The Moon is Earth's only natural satellite and the brightest object in the night sky after the Sun. It lies on average about 384,400 kilometers from Earth. The…
  [3] earth#0 (score 0.422): Earth is the third planet from the Sun and the only place known to support life. About 71 percent of its surface is covered by water, which is why it is someti…

==============================================================================
Q: What is the Great Red Spot on Jupiter?
A: [1] Jupiter is the fifth planet from the Sun and the largest in the Solar System. [1] Jupiter is so massive that it is more than twice as heavy as all the other planets combined. [1] Its most famous feature is the Great Red Spot, a giant storm larger than Earth that has been observed for at least two centuries.
Citations:
  [1] jupiter#0 (score 0.720): Jupiter is the fifth planet from the Sun and the largest in the Solar System. It is a gas giant composed mainly of hydrogen and helium, with no solid surface t…

==============================================================================
Q: Where is the asteroid belt and what is its largest object?
A: [1] The asteroid belt is a region of the Solar System that lies between the orbits of Mars and Jupiter. [1] The largest body in the belt is Ceres, which is round enough to be classified as a dwarf planet. [4] Jupiter is the fifth planet from the Sun and the largest in the Solar System.
Citations:
  [1] asteroid_belt#0 (score 0.772): The asteroid belt is a region of the Solar System that lies between the orbits of Mars and Jupiter. It contains a great many rocky bodies called asteroids, whi…
  [4] jupiter#0 (score 0.424): Jupiter is the fifth planet from the Sun and the largest in the Solar System. It is a gas giant composed mainly of hydrogen and helium, with no solid surface t…

==============================================================================
Q: What is the capital city of France?
A: I don't know based on the provided documents.
Citations: (none — answer not grounded in the corpus)

Saved retrieval figure to:
  examples/outputs/retrieval_scores.png
  docs/assets/retrieval_scores.png
```

## References

1. Nils Reimers and Iryna Gurevych. 2019. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*. https://doi.org/10.18653/v1/D19-1410
2. Jaime Carbonell and Jade Goldstein. 1998. The use of MMR, diversity-based reranking for reordering documents and producing summaries. In *Proceedings of the 21st Annual International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR '98)*. https://doi.org/10.1145/290941.291025

## Citation

If you use this software, please cite it via [`CITATION.cff`](CITATION.cff):

```bibtex
@software{alnuaimi2026ragdocqa,
  author  = {Alnuaimi, Khaled},
  title   = {RAG Document QA: Provider-Agnostic Retrieval-Augmented Generation},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/khshalnuaimi/rag-document-qa}
}
```

## License

MIT. See [`LICENSE`](LICENSE).

---

*A clean-room implementation of a retrieval-augmented document-QA system I first built during my PhD studies, rebuilt from scratch to be provider-agnostic and to run fully offline. The methods are standard and public — chunking, dense retrieval, maximal marginal relevance (Carbonell & Goldstein), and sentence embeddings (Reimers & Gurevych); no claim of inventing them, and not a course submission.*

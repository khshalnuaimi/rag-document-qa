"""Load documents from files into plain text for the pipeline.

The pipeline works on ``{source_name: text}`` mappings; this module turns files
into that text. Today it covers PDFs (the one binary format worth a loader for a
document-QA system); plain-text files need no loader. The PDF reader is gated:
``pypdf`` is imported lazily so the core install stays dependency-light, and a
missing dependency raises a clear error pointing at the ``pdf`` extra.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

__all__ = ["load_pdf", "load_pdfs"]


def load_pdf(path: str | Path) -> str:
    """Extract the text of a PDF into a single string.

    Each page's extracted text is joined with blank lines between pages, so the
    sentence-aware chunker sees natural paragraph-like breaks. Pages with no
    extractable text (e.g. scanned images with no text layer) contribute
    nothing — this loader does not perform OCR.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the PDF file.

    Returns
    -------
    str
        The concatenated page text. May be empty if the PDF has no text layer.

    Raises
    ------
    ImportError
        If ``pypdf`` is not installed. Install it with the ``pdf`` extra:
        ``uv sync --extra pdf``.
    FileNotFoundError
        If ``path`` does not exist.
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise ImportError(
            "load_pdf requires the 'pdf' extra. "
            "Install it with: uv sync --extra pdf"
        ) from exc

    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(p for p in pages if p)


def load_pdfs(paths: Iterable[str | Path]) -> dict[str, str]:
    """Load several PDFs into a ``{source_name: text}`` mapping.

    The source name for each document is the file's stem (filename without the
    ``.pdf`` suffix), suitable for passing straight to
    :meth:`rag_qa.RagPipeline.from_documents`.

    Parameters
    ----------
    paths : Iterable[str or pathlib.Path]
        PDF file paths.

    Returns
    -------
    dict[str, str]
        Mapping from each PDF's stem to its extracted text.

    Raises
    ------
    ImportError
        If ``pypdf`` is not installed (see :func:`load_pdf`).
    ValueError
        If two paths share the same stem.
    """
    out: dict[str, str] = {}
    for path in paths:
        p = Path(path)
        if p.stem in out:
            raise ValueError(f"duplicate PDF name {p.stem!r}: {p}")
        out[p.stem] = load_pdf(p)
    return out

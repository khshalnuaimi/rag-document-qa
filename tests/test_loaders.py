"""Tests for the PDF loader.

A tiny valid PDF with a real text content stream is built in-memory (no extra
test dependency) so the extraction path is exercised when ``pypdf`` is installed
(it is, via the ``dev`` extra). Tests that need pypdf are skipped individually
when it is absent; the ImportError-without-extra path and the
imports-without-pypdf test run regardless, so the missing-extra behavior stays
covered in a core install.
"""

from __future__ import annotations

import builtins
import importlib
import importlib.util

import pytest

from rag_qa.loaders import load_pdf, load_pdfs

_HAS_PYPDF = importlib.util.find_spec("pypdf") is not None
# Gate only the tests that actually parse a PDF; do NOT skip the whole module.
needs_pypdf = pytest.mark.skipif(
    not _HAS_PYPDF, reason="real PDF extraction needs the 'pdf' extra"
)


def _make_pdf(pages: list[str]) -> bytes:
    """Build a minimal multi-page PDF whose pages carry extractable text."""
    objs: list[bytes] = []
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")  # 1: catalog

    n_pages = len(pages)
    # Page objects start at id 4; each page has a content stream right after it.
    page_ids = [4 + 2 * i for i in range(n_pages)]
    kids = b" ".join(f"{pid} 0 R".encode() for pid in page_ids)
    objs.append(
        b"<< /Type /Pages /Kids [" + kids + b"] /Count "
        + str(n_pages).encode()
        + b" >>"
    )  # 2: pages
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")  # 3: font

    for i, text in enumerate(pages):
        content_id = page_ids[i] + 1
        objs.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents "
            + str(content_id).encode()
            + b" 0 R >>"
        )
        stream = f"BT /F1 24 Tf 72 700 Td ({text}) Tj ET".encode("latin-1")
        objs.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
            + stream
            + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += str(i).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    xref_pos = len(out)
    out += b"xref\n0 " + str(len(objs) + 1).encode() + b"\n"
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += b"trailer\n<< /Size " + str(len(objs) + 1).encode() + b" /Root 1 0 R >>\n"
    out += b"startxref\n" + str(xref_pos).encode() + b"\n%%EOF"
    return bytes(out)


@needs_pypdf
def test_load_pdf_extracts_text(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "doc.pdf"
    path.write_bytes(_make_pdf(["Mars is the Red Planet."]))
    text = load_pdf(path)
    assert "Mars is the Red Planet." in text


@needs_pypdf
def test_load_pdf_joins_pages_with_blank_lines(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "multi.pdf"
    path.write_bytes(_make_pdf(["First page text.", "Second page text."]))
    text = load_pdf(path)
    assert "First page text." in text
    assert "Second page text." in text
    assert "\n\n" in text  # pages joined with a blank line


@needs_pypdf
def test_load_pdf_missing_file_raises(tmp_path) -> None:  # type: ignore[no-untyped-def]
    # The lazy pypdf import happens before the existence check, so this asserts
    # the FileNotFoundError path only when the extra is present.
    with pytest.raises(FileNotFoundError):
        load_pdf(tmp_path / "nope.pdf")


@needs_pypdf
def test_load_pdfs_maps_stems_to_text(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p1 = tmp_path / "alpha.pdf"
    p2 = tmp_path / "beta.pdf"
    p1.write_bytes(_make_pdf(["Alpha document body."]))
    p2.write_bytes(_make_pdf(["Beta document body."]))
    docs = load_pdfs([p1, p2])
    assert set(docs) == {"alpha", "beta"}
    assert "Alpha document body." in docs["alpha"]
    assert "Beta document body." in docs["beta"]


def test_load_pdfs_rejects_duplicate_stems(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # Two files with the same name must not silently overwrite each other.
    monkeypatch.setattr("rag_qa.loaders.load_pdf", str)
    with pytest.raises(ValueError, match="report"):
        load_pdfs(["2023/report.pdf", "2024/report.pdf"])


def test_load_pdf_without_extra_raises_importerror(
    tmp_path, monkeypatch  # type: ignore[no-untyped-def]
) -> None:
    # Simulate the 'pdf' extra being absent: force the lazy `from pypdf import
    # PdfReader` inside load_pdf to fail, regardless of whether pypdf is actually
    # installed, and confirm the error points at the extra.
    path = tmp_path / "doc.pdf"
    path.write_bytes(_make_pdf(["irrelevant"]))

    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "pypdf" or name.startswith("pypdf."):
            raise ImportError("No module named 'pypdf'")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError) as exc:
        load_pdf(path)
    assert "pdf" in str(exc.value).lower()


def test_loaders_module_imports_without_pypdf() -> None:
    # The module itself must import even when pypdf is absent (lazy import only).
    mod = importlib.import_module("rag_qa.loaders")
    assert hasattr(mod, "load_pdf")
    assert hasattr(mod, "load_pdfs")

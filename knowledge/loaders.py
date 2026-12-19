"""
Document loaders → plain text / markdown for the shared chunk + retrieve path.

PDF: industry default cascade (2025–2026 RAG practice)
  1. Docling  — layout, tables, headings, reading order (best open self-host)
  2. pymupdf4llm — fast Markdown from born-digital PDFs
  3. pypdf     — last-resort plain text

All backends return str; chunking/embed/vector-DB stay unchanged.
Env:
  KNOWLEDGE_PDF_BACKEND=auto|docling|pymupdf|pypdf  (default auto)
  KNOWLEDGE_PREFER_PDF=1  when both foo.md and foo.pdf exist, skip the .md
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# Disk cache for expensive PDF→text (Docling). Keyed by path + mtime + size.
_CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "pdf_extract"


def _pdf_cache_path(path: Path) -> Path:
    try:
        st = path.stat()
        key = f"{path.resolve()}::{int(st.st_mtime)}::{st.st_size}"
    except OSError:
        key = str(path.resolve())
    import hashlib
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return _CACHE_DIR / f"{h}.md"


def _read_pdf_cache(path: Path) -> str | None:
    cp = _pdf_cache_path(path)
    if not cp.is_file():
        return None
    try:
        text = cp.read_text(encoding="utf-8")
        if len(text.strip()) >= 40:
            return text
    except Exception:
        return None
    return None


def _write_pdf_cache(path: Path, text: str) -> None:
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _pdf_cache_path(path).write_text(text, encoding="utf-8")
    except Exception:
        logger.debug("pdf cache write failed", exc_info=True)


_TEXT_SUFFIXES = {".md", ".txt", ".markdown"}
_PDF_SUFFIXES = {".pdf"}


def pdf_backend() -> str:
    v = (os.environ.get("KNOWLEDGE_PDF_BACKEND") or "auto").strip().lower()
    if v in ("docling", "pymupdf", "pymupdf4llm", "pypdf", "auto"):
        return "pymupdf" if v == "pymupdf4llm" else v
    return "auto"


def prefer_pdf_over_md() -> bool:
    v = (os.environ.get("KNOWLEDGE_PREFER_PDF") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def load_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        logger.exception("load_text_file failed %s", path)
        return ""


def _pdf_docling(path: Path) -> str | None:
    try:
        from docling.document_converter import DocumentConverter
    except Exception as ex:
        logger.debug("docling not available: %s", ex)
        return None
    try:
        # Prefer text-layer PDFs without OCR spam (born-digital papers).
        # Fall back to plain DocumentConverter if pipeline options API differs.
        conv = None
        try:
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.datamodel.base_models import InputFormat
            from docling.document_converter import PdfFormatOption
            opts = PdfPipelineOptions()
            # do_ocr=False avoids RapidOCR/CUDA noise on digital PDFs
            if hasattr(opts, "do_ocr"):
                opts.do_ocr = False
            conv = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
            )
        except Exception:
            conv = DocumentConverter()
        result = conv.convert(str(path))
        doc = result.document
        # Markdown preserves headings + tables for chunking / BM25
        if hasattr(doc, "export_to_markdown"):
            md = doc.export_to_markdown() or ""
        else:
            md = str(doc)
        md = (md or "").strip()
        if len(md) < 40:
            return None
        logger.info("pdf loader=docling path=%s chars=%d", path.name, len(md))
        return md
    except Exception:
        logger.exception("docling convert failed %s", path)
        return None


def _pdf_pymupdf(path: Path) -> str | None:
    try:
        import pymupdf4llm
    except Exception:
        try:
            import fitz  # PyMuPDF
        except Exception as ex:
            logger.debug("pymupdf not available: %s", ex)
            return None
        try:
            doc = fitz.open(str(path))
            parts = []
            for page in doc:
                parts.append(page.get_text("text"))
            doc.close()
            text = "\n\n".join(parts).strip()
            if len(text) < 40:
                return None
            logger.info("pdf loader=pymupdf path=%s chars=%d", path.name, len(text))
            return text
        except Exception:
            logger.exception("pymupdf extract failed %s", path)
            return None
    try:
        md = pymupdf4llm.to_markdown(str(path))
        md = (md or "").strip()
        if len(md) < 40:
            return None
        logger.info("pdf loader=pymupdf4llm path=%s chars=%d", path.name, len(md))
        return md
    except Exception:
        logger.exception("pymupdf4llm failed %s", path)
        return None


def _pdf_pypdf(path: Path) -> str | None:
    try:
        from pypdf import PdfReader
    except Exception as ex:
        logger.debug("pypdf not available: %s", ex)
        return None
    try:
        reader = PdfReader(str(path))
        parts = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        text = "\n\n".join(parts).strip()
        if len(text) < 40:
            return None
        logger.info("pdf loader=pypdf path=%s chars=%d", path.name, len(text))
        return text
    except Exception:
        logger.exception("pypdf extract failed %s", path)
        return None


def load_pdf(path: Path) -> str:
    """
    Convert PDF → markdown/text. Cascade depends on KNOWLEDGE_PDF_BACKEND.
    Returns "" on total failure (caller skips empty docs).

    Results are cached under knowledge/.cache/pdf_extract/ (mtime+size keyed)
    so reindex / search never re-run Docling on unchanged files.
    """
    path = Path(path)
    cached = _read_pdf_cache(path)
    if cached is not None:
        logger.debug("pdf cache hit %s chars=%d", path.name, len(cached))
        return cached
    backend = pdf_backend()
    order: list[str]
    if backend == "docling":
        order = ["docling", "pymupdf", "pypdf"]
    elif backend == "pymupdf":
        order = ["pymupdf", "pypdf"]
    elif backend == "pypdf":
        order = ["pypdf"]
    else:
        order = ["docling", "pymupdf", "pypdf"]

    for name in order:
        if name == "docling":
            out = _pdf_docling(path)
        elif name == "pymupdf":
            out = _pdf_pymupdf(path)
        else:
            out = _pdf_pypdf(path)
        if out:
            _write_pdf_cache(path, out)
            return out
    logger.warning("pdf: no backend produced text for %s", path)
    return ""


def load_document(path: Path) -> str:
    """Load any supported path to a single text/markdown string."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf in _TEXT_SUFFIXES:
        return load_text_file(path)
    if suf in _PDF_SUFFIXES:
        return load_pdf(path)
    logger.warning("unsupported suffix %s (%s)", suf, path)
    return ""


def is_supported_path(path: Path) -> bool:
    return path.suffix.lower() in _TEXT_SUFFIXES | _PDF_SUFFIXES

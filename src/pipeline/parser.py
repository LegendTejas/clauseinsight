"""
ClauseInsight — PDF Parser
============================

Extracts structured, page-aware text from legal contract PDFs.

This module is the entry point of the ingestion pipeline. Every other
module (chunker, embedder, risk_scanner) depends on the page-accurate
text this module produces, because clause citations downstream are
only as correct as the page numbers we attach here.

Design decisions (see also docs/adr/ADR-001.md):
    - PyMuPDF (fitz) is used over pypdf/pdfplumber for speed and because
      it gives reliable page-level metadata in one pass.
    - Accepts both a file path AND raw bytes, because Streamlit's
      `st.file_uploader` returns an in-memory buffer, not a path on disk.
    - Returns a ParsedDocument dataclass rather than a raw dict/list, so
      downstream code gets type-checked, IDE-autocompletable structure
      instead of guessing dict keys.
    - Detects scanned (image-only) PDFs by checking how many pages have
      near-zero extractable text, so the user learns *why* a document came
      back thin instead of just getting an empty result.
    - OCR is per-page and lazy (see ocr.py): a page is only sent through
      Tesseract when its text layer yielded nothing. Pages that already
      carry text are never OCR'd, so a partly-scanned contract keeps
      lossless text where it exists and only pays OCR cost where it must.
    - OCR confidence is recorded per page rather than as one document-wide
      number, because quality varies wildly page to page — a crisp typed
      page 1 next to a smudged faxed page 9 should not share a score.
"""

from __future__ import annotations

import logging
import io
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import pymupdf as fitz  # PyMuPDF 1.27+ uses pymupdf instead of fitz

try:
    import docx
except ImportError:
    docx = None

try:
    from PIL import Image
    import pytesseract
except ImportError:
    Image = None
    pytesseract = None

# Allow `python src/pipeline/parser.py <pdf>` (the smoke test below) to
# resolve the absolute `src.` imports used everywhere else.
_root_dir = str(Path(__file__).resolve().parent.parent.parent)
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)

from src.pipeline.ocr import (  # noqa: E402
    DEFAULT_OCR_DPI,
    DEFAULT_OCR_LANGUAGE,
    DEFAULT_OCR_TIMEOUT,
    LOW_CONFIDENCE_THRESHOLD,
    MAX_OCR_PAGES,
    OCR_MIN_TEXT_CHARS,
    OCRError,
    is_ocr_available,
    ocr_availability_note,
    ocr_page,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────
# Custom exceptions
# ──────────────────────────────────────────────────────────────────
# Why custom exceptions instead of letting fitz's raw errors bubble up:
# the Streamlit UI needs to show a human a useful message
# ("this PDF is password protected") rather than a stack trace.


class ParsingError(Exception):
    """Base exception for any failure in the parsing pipeline."""


class PasswordProtectedError(ParsingError):
    """Raised when a PDF is encrypted and cannot be opened without a password."""


class CorruptedPDFError(ParsingError):
    """Raised when the file is not a valid / readable PDF at all."""


class ScannedPDFWarning(UserWarning):
    """
    Not an error — raised as a warning when a PDF has little to no
    extractable text layer (i.e. it's likely a scanned image).
    OCR is a known limitation of this project (see README §9).
    """


# ──────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────


@dataclass
class PageContent:
    """Text and metadata for a single page of a parsed PDF."""

    page_number: int  # 1-indexed — matches what a human sees in a PDF viewer
    text: str
    word_count: int = field(init=False)
    char_count: int = field(init=False)

    # "text_layer" when the PDF's own text was used verbatim; "ocr" when the
    # page had no usable text and Tesseract supplied it. Kept per page so
    # callers can explain a weak citation ("that clause came from OCR").
    extraction_method: str = "text_layer"

    # Mean Tesseract word confidence (0-100) for OCR'd pages, else None.
    # 0.0 is meaningful here — OCR ran and recognised nothing.
    ocr_confidence: float | None = None

    # Populated only when OCR was attempted and failed for this page, so a
    # single bad page is diagnosable without aborting the whole document.
    ocr_error: str | None = None

    def __post_init__(self) -> None:
        # Computed once at creation rather than recomputed every time
        # something downstream needs to check "is this page basically empty?"
        self.word_count = len(self.text.split())
        self.char_count = len(self.text)

    @property
    def is_empty(self) -> bool:
        """True if the page has effectively no extractable text."""
        return self.word_count < 3

    @property
    def needs_ocr(self) -> bool:
        """
        True when the text layer is too thin to trust as this page's content.

        Measured in non-whitespace characters (OCR_MIN_TEXT_CHARS), not
        words: a scan often leaks a page number or a stray header into the
        text layer, and that must still be treated as a scanned page.
        """
        return sum(1 for c in self.text if not c.isspace()) < OCR_MIN_TEXT_CHARS

    @property
    def was_ocr(self) -> bool:
        """True if this page's text came from OCR rather than the text layer."""
        return self.extraction_method == "ocr"


@dataclass
class ParsedDocument:
    """
    The full structured output of parsing one contract PDF.

    This is what every downstream module (chunker.py, embedder.py)
    consumes. Keeping this as a dataclass — not a dict — means typos
    in field access fail at development time, not silently at runtime.
    """

    source_name: str
    pages: list[PageContent]
    total_pages: int
    title: str | None = None
    author: str | None = None
    file_size_bytes: int = 0

    # True when the PDF itself had no text layer (a scan). This describes
    # the *source document*, not the outcome: a scanned PDF whose pages were
    # recovered by OCR still reports likely_scanned=True plus ocr_used=True.
    likely_scanned: bool = False

    # Whether OCR was requested for this parse and whether an engine existed.
    ocr_requested: bool = False
    ocr_available: bool = False

    # 1-indexed pages whose text came from OCR.
    ocr_page_numbers: list[int] = field(default_factory=list)

    # Human-facing, non-fatal notes produced during parsing (OCR unavailable,
    # page cap reached, low confidence, per-page failures). The ingest layer
    # logs these and the caller can surface them without parsing log output.
    warnings: list[str] = field(default_factory=list)

    @property
    def ocr_used(self) -> bool:
        """True if at least one page was recovered by OCR."""
        return bool(self.ocr_page_numbers)

    @property
    def ocr_page_count(self) -> int:
        return len(self.ocr_page_numbers)

    @property
    def ocr_mean_confidence(self) -> float | None:
        """Mean confidence across OCR'd pages, or None if OCR never ran."""
        scores = [p.ocr_confidence for p in self.pages if p.ocr_confidence is not None]
        if not scores:
            return None
        return round(sum(scores) / len(scores), 1)

    @property
    def low_confidence_pages(self) -> list[int]:
        """1-indexed OCR'd pages whose mean confidence is below the threshold."""
        return [
            p.page_number
            for p in self.pages
            if p.ocr_confidence is not None
            and p.word_count > 0
            and p.ocr_confidence < LOW_CONFIDENCE_THRESHOLD
        ]

    @property
    def full_text(self) -> str:
        """Concatenated text of all pages — useful for quick previews / debugging."""
        return "\n\n".join(p.text for p in self.pages)

    @property
    def total_word_count(self) -> int:
        return sum(p.word_count for p in self.pages)

    def get_page(self, page_number: int) -> PageContent:
        """1-indexed page lookup, matching how citations are shown to the user."""
        for page in self.pages:
            if page.page_number == page_number:
                return page
        raise IndexError(
            f"Page {page_number} not found. Document has {self.total_pages} pages."
        )


# ──────────────────────────────────────────────────────────────────
# Core parsing logic
# ──────────────────────────────────────────────────────────────────

# Threshold used to flag a document as "likely scanned": if more than
# this fraction of pages come back with essentially no text, the PDF
# almost certainly has no text layer (it's a raster scan).
_SCANNED_PAGE_RATIO_THRESHOLD = 0.8


def _ocr_default_enabled() -> bool:
    """OCR is on by default; OCR_ENABLED=0 disables it process-wide."""
    return os.environ.get("OCR_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}


# ──────────────────────────────────────────────────────────────────
# Multi-format parsing (DOCX, TXT, images)
# ──────────────────────────────────────────────────────────────────


def _parse_txt(source, source_name=None):
    """Parse plain text files."""
    resolved_name = source_name or "document.txt"
    if isinstance(source, (str, Path)):
        path = Path(source)
        resolved_name = source_name or path.name
        text = path.read_text(encoding='utf-8', errors='ignore')
        file_size = path.stat().st_size
    else:
        resolved_name = source_name or "document.txt"
        if isinstance(source, bytes):
            text = source.decode('utf-8', errors='ignore')
            file_size = len(source)
        else:
            text = str(source)
            file_size = len(text.encode('utf-8'))
    
    # Create a single page document
    cleaned = _clean_text(text)
    page = PageContent(page_number=1, text=cleaned)
    return ParsedDocument(
        source_name=resolved_name,
        pages=[page],
        total_pages=1,
        file_size_bytes=file_size,
    )
def _parse_docx(source, source_name=None):
    """Parse Microsoft Word documents."""
    if docx is None:
        raise ParsingError("python-docx is not installed. Cannot parse DOCX files.")
    
    resolved_name = source_name or "document.docx"
    if isinstance(source, (str, Path)):
        path = Path(source)
        resolved_name = source_name or path.name
        file_size = path.stat().st_size
        doc = docx.Document(str(path))
    else:
        resolved_name = source_name or "document.docx"
        if isinstance(source, bytes):
            file_size = len(source)
            doc = docx.Document(io.BytesIO(source))
        else:
            raise ParsingError("Unsupported source type for DOCX")
    
    # Extract all paragraphs
    paragraphs = []
    for para in doc.paragraphs:
        if para.text.strip():
            paragraphs.append(para.text)
    
    text = "\n\n".join(paragraphs)
    cleaned = _clean_text(text)
    page = PageContent(page_number=1, text=cleaned)
    return ParsedDocument(
        source_name=resolved_name,
        pages=[page],
        total_pages=1,
        file_size_bytes=file_size,
    )

def _parse_image(source, source_name=None, ocr_dpi=300, ocr_language='eng'):
    """Parse image files using OCR."""
    if Image is None or pytesseract is None:
        raise ParsingError("Pillow/pytesseract not available for image OCR")
    
    resolved_name = source_name or "image.png"
    if isinstance(source, (str, Path)):
        path = Path(source)
        resolved_name = source_name or path.name
        file_size = path.stat().st_size
        img = Image.open(path)
    elif isinstance(source, bytes):
        resolved_name = source_name or "image.png"
        file_size = len(source)
        img = Image.open(io.BytesIO(source))
    else:
        raise ParsingError("Unsupported source type for image")
    
    try:
        # Use pytesseract to extract text
        text = pytesseract.image_to_string(img, lang=ocr_language)
        cleaned = _clean_text(text)
        page = PageContent(page_number=1, text=cleaned)
        if cleaned:
            page.extraction_method = 'ocr'
        return ParsedDocument(
            source_name=resolved_name,
            pages=[page],
            total_pages=1,
            file_size_bytes=file_size,
        )
    finally:
        img.close()


def parse_document(source: str | Path | bytes, source_name: str | None = None, **kwargs) -> ParsedDocument:
    """
    Parse a document of any supported format (PDF, DOCX, TXT, images).
    """
    # Determine format from source_name or file extension
    name = source_name
    if name is None and isinstance(source, (str, Path)):
        name = Path(source).name
    
    if name is None:
        name = "document"
    
    ext = Path(name).suffix.lower()
    
    if ext == '.pdf':
        return parse_pdf(source, source_name=source_name, **kwargs)
    elif ext in ('.docx', '.doc'):
        return _parse_docx(source, source_name=source_name)
    elif ext in ('.txt', '.text', '.md', '.csv'):
        return _parse_txt(source, source_name=source_name)
    elif ext in ('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.tif', '.webp'):
        return _parse_image(source, source_name=source_name, **kwargs)
    else:
        # Try to guess - default to PDF for backward compat
        try:
            return parse_pdf(source, source_name=source_name, **kwargs)
        except Exception:
            # Try as text
            try:
                return _parse_txt(source, source_name=source_name)
            except Exception:
                raise ParsingError(f"Unsupported file format: {ext}")


# Alias for compatibility
parse = parse_document


def parse_pdf(
    source: str | Path | bytes,
    source_name: str | None = None,
    *,
    ocr: bool | None = None,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    ocr_language: str = DEFAULT_OCR_LANGUAGE,
    ocr_timeout: float = DEFAULT_OCR_TIMEOUT,
) -> ParsedDocument:
    """
    Parse a contract PDF into a structured, page-aware ParsedDocument.

    Args:
        source: Either a file path (str/Path) or raw PDF bytes. Bytes
            input is what you get from Streamlit's `st.file_uploader`
            via `.getvalue()` — this function supports both so the same
            code path works whether you're testing from disk or running
            the live app.
        source_name: Human-readable name for logging/citations (e.g.
            the original uploaded filename). If not given, derived from
            the path, or set to "uploaded_document.pdf" for bytes input.
        ocr: Force OCR on or off. None (the default) follows the
            OCR_ENABLED env var, which defaults to on. Even when enabled,
            OCR only runs on pages whose text layer came back empty, so
            text-layer PDFs are never slowed down by it.
        ocr_dpi: Render resolution handed to Tesseract. Higher finds smaller
            text at the cost of time.
        ocr_language: Tesseract language code ("eng" ships with every build).
        ocr_timeout: Per-page Tesseract timeout in seconds.

    Returns:
        ParsedDocument with page-by-page text and document metadata.

    Raises:
        PasswordProtectedError: PDF requires a password we don't have.
        CorruptedPDFError: File is not a valid/readable PDF.
        ParsingError: Any other unexpected failure during parsing.
    """
    doc, resolved_name, file_size = _open_pdf(source, source_name)

    if doc.needs_pass:
        doc.close()
        raise PasswordProtectedError(
            f"'{resolved_name}' is password-protected. "
            "ClauseInsight cannot read encrypted PDFs — please upload an unlocked copy."
        )

    ocr_requested = _ocr_default_enabled() if ocr is None else bool(ocr)
    ocr_available = is_ocr_available() if ocr_requested else False

    try:
        # Pass 1 — the PDF's own text layer, for every page. Cheap and exact,
        # so nothing that has real text ever goes near Tesseract.
        pages = [_extract_page(doc, i) for i in range(doc.page_count)]
        metadata = doc.metadata or {}

        # Judged on the text layer alone: this describes the source document.
        likely_scanned = _detect_scanned(pages)
        ocr_page_numbers: list[int] = []
        warnings: list[str] = []

        # Pass 2 — per-page hybrid. A page is OCR'd only when its own text
        # layer is too thin to be the page's real content, so digital pages in
        # a mixed PDF are never touched.
        needs_ocr_pages = [p for p in pages if p.needs_ocr]

        if ocr_requested and ocr_available and needs_ocr_pages:
            for page_content in needs_ocr_pages[:MAX_OCR_PAGES]:
                error = _ocr_page_into(
                    doc, page_content,
                    dpi=ocr_dpi, language=ocr_language, timeout=ocr_timeout,
                )
                if error:
                    warnings.append(
                        f"OCR failed on page {page_content.page_number}: {error}"
                    )
                if page_content.was_ocr:
                    ocr_page_numbers.append(page_content.page_number)

            skipped = len(needs_ocr_pages) - MAX_OCR_PAGES
            if skipped > 0:
                message = (
                    f"OCR stopped after {MAX_OCR_PAGES} pages "
                    f"(OCR_MAX_PAGES); {skipped} page(s) were left as-is."
                )
                warnings.append(message)
                logger.warning("'%s': %s", resolved_name, message)

        if likely_scanned:
            if ocr_page_numbers:
                logger.info(
                    "'%s' has no text layer on %.0f%% of pages — OCR recovered "
                    "%d page(s) at %.1f mean confidence.",
                    resolved_name,
                    _empty_page_ratio([p for p in pages if not p.was_ocr]) * 100,
                    len(ocr_page_numbers),
                    _mean_confidence(pages) or 0.0,
                )
            elif ocr_requested and not ocr_available:
                logger.warning(
                    "'%s' appears to be a scanned PDF (%.0f%% of pages have "
                    "near-zero extractable text) and OCR is unavailable. %s",
                    resolved_name,
                    _empty_page_ratio(pages) * 100,
                    ocr_availability_note(),
                )
            else:
                logger.warning(
                    "'%s' appears to be a scanned PDF (%.0f%% of pages have "
                    "near-zero extractable text); OCR produced no text.",
                    resolved_name,
                    _empty_page_ratio(pages) * 100,
                )

        # OCR unavailability is a warning in its own right, even for a mixed
        # PDF that is not predominantly scanned: the user needs to know some
        # pages could not be recovered, and what to install.
        if ocr_requested and not ocr_available and needs_ocr_pages:
            warnings.append(ocr_availability_note())

        low_confidence_pages = [
            p.page_number for p in pages
            if p.ocr_confidence is not None
            and p.word_count > 0
            and p.ocr_confidence < LOW_CONFIDENCE_THRESHOLD
        ]
        if low_confidence_pages:
            listed = ", ".join(str(n) for n in low_confidence_pages)
            message = (
                f"Low OCR confidence on page(s) {listed} "
                f"(below {LOW_CONFIDENCE_THRESHOLD:.0f}%): numbers, dates and "
                "clause references may be misread — verify against the original."
            )
            warnings.append(message)
            logger.warning("'%s': %s", resolved_name, message)

        return ParsedDocument(
            source_name=resolved_name,
            pages=pages,
            total_pages=doc.page_count,
            title=metadata.get("title") or None,
            author=metadata.get("author") or None,
            file_size_bytes=file_size,
            likely_scanned=likely_scanned,
            ocr_requested=ocr_requested,
            ocr_available=ocr_available,
            ocr_page_numbers=ocr_page_numbers,
            warnings=warnings,
        )
    finally:
        # Always close the document handle, even if extraction raised.
        doc.close()


def _ocr_page_into(
    doc: fitz.Document,
    page_content: PageContent,
    *,
    dpi: int,
    language: str,
    timeout: float,
) -> str | None:
    """
    OCR one page in place.

    Failures are recorded on the page, never raised: a single unreadable
    page (a smear, a rotated photo, a Tesseract crash) must not throw away
    the other 30 pages the user just uploaded.

    Returns the failure message (also stored on the page) or None on success.
    """
    try:
        result = ocr_page(
            doc.load_page(page_content.page_number - 1),
            dpi=dpi, language=language, timeout=timeout,
        )
    except OCRError as exc:
        page_content.ocr_error = str(exc)
        logger.warning(
            "OCR failed on page %d: %s", page_content.page_number, exc
        )
        return str(exc)

    if not result.text:
        # OCR ran and found nothing — page really is blank.
        page_content.ocr_confidence = result.confidence
        return None

    page_content.text = result.text
    page_content.extraction_method = "ocr"
    page_content.ocr_confidence = result.confidence
    page_content.word_count = len(result.text.split())
    page_content.char_count = len(result.text)
    return None


def _mean_confidence(pages: list[PageContent]) -> float | None:
    scores = [p.ocr_confidence for p in pages if p.ocr_confidence is not None]
    if not scores:
        return None
    return round(sum(scores) / len(scores), 1)


def _open_pdf(
    source: str | Path | bytes, source_name: str | None
) -> tuple[fitz.Document, str, int]:
    """
    Opens the PDF regardless of whether the caller gave us a path or bytes.
    Returns the open document, a resolved display name, and the file size.
    """
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            resolved_name = source_name or path.name
            file_size = path.stat().st_size
            doc = fitz.open(path)
        else:
            # bytes input — e.g. from Streamlit's uploader.getvalue()
            resolved_name = source_name or "uploaded_document.pdf"
            file_size = len(source)
            doc = fitz.open(stream=source, filetype="pdf")
    except fitz.FileDataError as exc:
        raise CorruptedPDFError(
            f"'{source_name or source}' could not be read as a valid PDF. "
            f"It may be corrupted or not actually a PDF file."
        ) from exc
    except Exception as exc:  # noqa: BLE001 — re-raised as our own typed error
        raise ParsingError(f"Unexpected error opening PDF: {exc}") from exc

    return doc, resolved_name, file_size


def _extract_page(doc: fitz.Document, index: int) -> PageContent:
    """Extract text-layer text from a single page. index is 0-based (PyMuPDF convention)."""
    page = doc.load_page(index)
    # sort=True respects column borders and prevents text jumbling in signature blocks or side-by-side structures.
    raw_text = cast(str, page.get_text("text", sort=True))
    cleaned = _clean_text(raw_text)
    return PageContent(page_number=index + 1, text=cleaned)  # store as 1-indexed


def _clean_text(raw_text: str) -> str:
    """
    Light normalization only — we deliberately do NOT aggressively strip
    content here. Header/footer stripping and structural cleanup belongs
    in chunker.py, which has the section-level context to do it safely.
    """
    # Collapse runs of 3+ blank lines down to a double newline, and strip
    # trailing whitespace per line. PyMuPDF sometimes emits irregular
    # spacing around multi-column text.
    lines = [line.rstrip() for line in raw_text.splitlines()]
    text = "\n".join(lines)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def _empty_page_ratio(pages: list[PageContent]) -> float:
    if not pages:
        return 0.0
    return sum(1 for p in pages if p.is_empty) / len(pages)


def _detect_scanned(pages: list[PageContent]) -> bool:
    """
    Heuristic: if most pages have effectively no extractable text, the
    PDF almost certainly has no text layer (it's an image scan).
    This is intentionally simple — see pdf-reading skill's note that a
    `pdffonts` check would be the more rigorous version of this signal.
    """
    return _empty_page_ratio(pages) >= _SCANNED_PAGE_RATIO_THRESHOLD


# ──────────────────────────────────────────────────────────────────
# Manual smoke test — run this file directly during development:
#   python src/parser.py path/to/sample_contract.pdf
# ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if len(sys.argv) != 2:
        print("Usage: python src/pipeline/parser.py <path_to_pdf>")
        sys.exit(1)

    result = parse_pdf(sys.argv[1])

    print(f"\nParsed: {result.source_name}")
    print(f"  Pages: {result.total_pages}")
    print(f"  Title: {result.title or '(none)'}")
    print(f"  Author: {result.author or '(none)'}")
    print(f"  File size: {result.file_size_bytes:,} bytes")
    print(f"  Total words: {result.total_word_count:,}")
    print(f"  Likely scanned: {result.likely_scanned}")
    if result.ocr_used:
        print(
            f"  OCR: {result.ocr_page_count} page(s) recovered, "
            f"mean confidence {result.ocr_mean_confidence}"
        )
    elif result.likely_scanned:
        print(f"  OCR: {ocr_availability_note()}")
    print(f"\n  Page 1 preview ({result.pages[0].word_count} words):")
    print(f"  {result.pages[0].text[:300]}...")

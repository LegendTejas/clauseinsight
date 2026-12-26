"""
Tests for per-page hybrid OCR: page selection, caps, reporting and metadata.

The fixture PDFs here are generated at test time — a "scanned" page is real
text that has been rasterised and pasted back into a page with no text layer,
so the decision the parser makes is the decision it would make on a fax. No
binary fixture is committed, and nothing in this file needs Tesseract until
`TestRealTesseract`, which skips cleanly when the binary is absent.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import pymupdf as fitz

from src.pipeline import ocr as ocr_mod
from src.pipeline import parser as parser_mod
from src.pipeline.chunker import _apply_ocr_confidence, chunk_document
from src.pipeline.embedder import _chunk_metadata
from src.pipeline.ocr import OCRResult, ocr_available
from src.pipeline.parser import PageContent, ParsedDocument, parse_pdf

# ──────────────────────────────────────────────────────────────────
# Fixtures — generated PDFs
# ──────────────────────────────────────────────────────────────────

LONG_TEXT = (
    "Section 1. Payment Terms. The Customer shall pay each invoice within "
    "thirty days of receipt, in the currency stated on the invoice."
)
SHORT_TEXT = "Section 1. Payment."


def _make_pdf(path: Path, pages: list[tuple[str, str]]) -> Path:
    """
    Build a PDF from ('text' | 'scan' | 'blank', content) page specs.

    'scan' renders the content to a bitmap and places only that bitmap on the
    page, so PyMuPDF's text layer is genuinely empty — the same situation as a
    paper contract fed through a scanner.
    """
    doc = fitz.open()
    try:
        for kind, content in pages:
            page = doc.new_page(width=595, height=842)
            if kind == "text":
                page.insert_text((60, 90), content, fontsize=12)
            elif kind == "scan":
                source = fitz.open()
                try:
                    source_page = source.new_page(width=595, height=842)
                    source_page.insert_text((60, 90), content, fontsize=14)
                    pix = source_page.get_pixmap(dpi=200)
                    png = pix.tobytes("png")
                    del pix
                finally:
                    source.close()
                page.insert_image(page.rect, stream=png)
            elif kind == "blank":
                continue
            else:  # pragma: no cover — guards against a typo in a test spec
                raise ValueError(f"unknown page kind: {kind}")
        doc.save(str(path))
    finally:
        doc.close()
    return path


@pytest.fixture
def digital_pdf(tmp_dir) -> Path:
    return _make_pdf(tmp_dir / "digital.pdf", [("text", LONG_TEXT)])


@pytest.fixture
def scanned_pdf(tmp_dir) -> Path:
    return _make_pdf(tmp_dir / "scanned.pdf", [("scan", LONG_TEXT)])


@pytest.fixture
def mixed_pdf(tmp_dir) -> Path:
    """Page 1 has a text layer, page 2 is a scan, page 3 is typed again."""
    return _make_pdf(
        tmp_dir / "mixed.pdf",
        [("text", LONG_TEXT), ("scan", SHORT_TEXT), ("text", LONG_TEXT)],
    )


@pytest.fixture
def engine(monkeypatch):
    """A fake, always-available OCR engine that records which pages it saw."""

    class Engine:
        def __init__(self) -> None:
            self.pages: list[int] = []
            self.text = (
                "Section 2. The Company shall indemnify the Agent against all "
                "losses and claims arising out of this agreement, including "
                "reasonable legal costs."
            )
            self.confidence = 91.5

        def __call__(self, page, **kwargs):
            self.pages.append(page.number + 1)  # 0-based fitz -> 1-based page
            return OCRResult(
                text=self.text,
                confidence=self.confidence,
                word_count=len(self.text.split()),
            )

        def install(self, monkeypatch) -> None:
            monkeypatch.setattr(parser_mod, "is_ocr_available", lambda: True)
            monkeypatch.setattr(parser_mod, "ocr_page", self)

    return Engine()


@pytest.fixture
def live_engine(engine, monkeypatch):
    engine.install(monkeypatch)
    return engine


# ──────────────────────────────────────────────────────────────────
# The hybrid decision — which pages get OCR
# ──────────────────────────────────────────────────────────────────


class TestHybridPageSelection:
    def test_scanned_page_is_ocrd_and_marked(self, scanned_pdf, live_engine):
        doc = parse_pdf(scanned_pdf, ocr=True)

        assert live_engine.pages == [1]
        assert doc.ocr_used is True
        assert doc.ocr_page_numbers == [1]
        assert doc.pages[0].extraction_method == "ocr"
        assert doc.pages[0].ocr_confidence == 91.5
        assert doc.likely_scanned is True

    def test_digital_page_is_never_ocrd(self, digital_pdf, live_engine):
        doc = parse_pdf(digital_pdf, ocr=True)

        assert live_engine.pages == []
        assert doc.ocr_used is False
        assert doc.pages[0].extraction_method == "text_layer"
        assert doc.pages[0].ocr_confidence is None
        assert doc.likely_scanned is False
        assert doc.warnings == []

    def test_mixed_pdf_ocrs_only_the_scanned_page(self, mixed_pdf, live_engine):
        doc = parse_pdf(mixed_pdf, ocr=True)

        assert live_engine.pages == [2]
        assert [p.extraction_method for p in doc.pages] == [
            "text_layer",
            "ocr",
            "text_layer",
        ]
        assert doc.ocr_page_numbers == [2]
        # One scanned page out of three is not a scanned document.
        assert doc.likely_scanned is False

    def test_page_numbers_survive_ocr(self, mixed_pdf, live_engine):
        """Citations depend on this: the OCR'd page is still page 2."""
        doc = parse_pdf(mixed_pdf, ocr=True)

        assert [p.page_number for p in doc.pages] == [1, 2, 3]
        assert doc.pages[1].page_number == 2
        assert doc.get_page(2) is doc.pages[1]

    def test_short_text_layer_counts_as_scanned(
        self, tmp_dir, live_engine, monkeypatch
    ):
        """
        A page that leaks a stray header into its text layer is still a scan.

        With a high threshold even decent-looking text is OCR'd; the point is
        that the decision follows OCR_MIN_TEXT_CHARS, not a word count.
        """
        path = _make_pdf(tmp_dir / "stray.pdf", [("text", SHORT_TEXT)])
        doc = parse_pdf(path, ocr=True, ocr_dpi=150)
        # ~20 non-whitespace characters is below the default 50-char floor.
        assert live_engine.pages == [1]
        assert doc.pages[0].extraction_method == "ocr"

        live_engine.pages.clear()
        monkeypatch.setattr(parser_mod, "OCR_MIN_TEXT_CHARS", 5)
        doc = parse_pdf(path, ocr=True, ocr_dpi=150)
        assert live_engine.pages == []
        assert doc.pages[0].extraction_method == "text_layer"

    def test_ocr_can_be_disabled_per_call(self, scanned_pdf, live_engine):
        doc = parse_pdf(scanned_pdf, ocr=False)

        assert live_engine.pages == []
        assert doc.ocr_requested is False
        assert doc.pages[0].extraction_method == "text_layer"


# ──────────────────────────────────────────────────────────────────
# Limits and failure handling
# ──────────────────────────────────────────────────────────────────


class TestLimitsAndFailures:
    def test_page_cap_stops_ocr_and_warns(self, tmp_dir, live_engine, monkeypatch):
        path = _make_pdf(
            tmp_dir / "long_scan.pdf",
            [("scan", SHORT_TEXT), ("scan", SHORT_TEXT), ("scan", SHORT_TEXT)],
        )
        monkeypatch.setattr(parser_mod, "MAX_OCR_PAGES", 1)

        doc = parse_pdf(path, ocr=True, ocr_dpi=150)

        assert live_engine.pages == [1]
        assert doc.ocr_page_count == 1
        assert any("OCR stopped after 1 pages" in w for w in doc.warnings)
        assert any("2 page(s)" in w for w in doc.warnings)

    def test_missing_tesseract_degrades_with_install_instructions(
        self, scanned_pdf, monkeypatch
    ):
        monkeypatch.setattr(parser_mod, "is_ocr_available", lambda: False)
        monkeypatch.setattr(
            parser_mod,
            "ocr_availability_note",
            lambda: "OCR is unavailable: Tesseract is not installed. "
            "Install it or set TESSERACT_CMD to the tesseract executable.",
        )

        doc = parse_pdf(scanned_pdf, ocr=True)

        assert doc.ocr_requested is True
        assert doc.ocr_available is False
        assert doc.ocr_used is False
        assert doc.total_word_count == 0
        joined = " ".join(doc.warnings)
        assert "Tesseract" in joined
        assert "TESSERACT_CMD" in joined

    def test_digital_pdf_still_parses_without_tesseract(self, digital_pdf, monkeypatch):
        monkeypatch.setattr(parser_mod, "is_ocr_available", lambda: False)

        doc = parse_pdf(digital_pdf)

        assert "Payment Terms" in doc.pages[0].text
        assert doc.warnings == []

    def test_per_page_failure_is_recorded_and_others_continue(
        self, tmp_dir, monkeypatch
    ):
        path = _make_pdf(
            tmp_dir / "mixed_fail.pdf",
            [("scan", SHORT_TEXT), ("scan", SHORT_TEXT)],
        )
        seen: list[int] = []

        def fake_ocr(page, **kwargs):
            seen.append(page.number + 1)
            if page.number == 0:
                raise ocr_mod.OCRError("tesseract crashed")
            return OCRResult(
                text="Recovered second page text", confidence=80.0, word_count=4
            )

        monkeypatch.setattr(parser_mod, "is_ocr_available", lambda: True)
        monkeypatch.setattr(parser_mod, "ocr_page", fake_ocr)

        doc = parse_pdf(path, ocr=True, ocr_dpi=150)

        assert seen == [1, 2]
        assert doc.pages[0].ocr_error == "tesseract crashed"
        assert doc.pages[0].extraction_method == "text_layer"
        assert doc.pages[1].extraction_method == "ocr"
        assert doc.ocr_page_numbers == [2]
        assert any("OCR failed on page 1" in w for w in doc.warnings)

    def test_blank_scanned_page_is_not_an_error(self, tmp_dir, monkeypatch):
        path = _make_pdf(tmp_dir / "blank.pdf", [("scan", SHORT_TEXT)])
        monkeypatch.setattr(parser_mod, "is_ocr_available", lambda: True)
        monkeypatch.setattr(
            parser_mod,
            "ocr_page",
            lambda *a, **k: OCRResult(text="", confidence=0.0, word_count=0),
        )

        doc = parse_pdf(path, ocr=True, ocr_dpi=150)

        assert doc.pages[0].ocr_confidence == 0.0
        assert doc.pages[0].extraction_method == "text_layer"
        assert doc.ocr_used is False
        # A page with no words is not "low confidence" — there is nothing there.
        assert doc.low_confidence_pages == []


# ──────────────────────────────────────────────────────────────────
# Reporting — confidence, warnings and metadata
# ──────────────────────────────────────────────────────────────────


class TestReporting:
    def test_low_confidence_page_is_flagged(self, scanned_pdf, live_engine):
        live_engine.confidence = 42.0

        doc = parse_pdf(scanned_pdf, ocr=True)

        assert doc.ocr_mean_confidence == 42.0
        assert doc.low_confidence_pages == [1]
        assert any("Low OCR confidence on page(s) 1" in w for w in doc.warnings)

    def test_confident_page_is_not_flagged(self, scanned_pdf, live_engine):
        live_engine.confidence = 96.0

        doc = parse_pdf(scanned_pdf, ocr=True)

        assert doc.low_confidence_pages == []
        assert not any("Low OCR confidence" in w for w in doc.warnings)

    def test_confidence_reaches_chunk_metadata(self, scanned_pdf, live_engine):
        doc = parse_pdf(scanned_pdf, ocr=True)
        chunks = chunk_document(doc, scanned_pdf, include_sub_clauses=False)
        _apply_ocr_confidence(chunks, doc)

        assert chunks, "the OCR'd page should still produce at least one chunk"
        metadata = _chunk_metadata("scanned.pdf", chunks[0])
        assert metadata["page_start"] == 1
        assert metadata["source_name"] == "scanned.pdf"
        assert metadata["ocr_confidence"] == 91.5

    def test_text_layer_chunk_metadata_uses_sentinel(self, digital_pdf):
        doc = parse_pdf(digital_pdf)
        chunks = chunk_document(doc, digital_pdf, include_sub_clauses=False)

        metadata = _chunk_metadata("digital.pdf", chunks[0])
        assert metadata["ocr_confidence"] == -1.0

    def test_chunks_from_a_mixed_pdf_keep_their_own_pages(self, mixed_pdf, live_engine):
        doc = parse_pdf(mixed_pdf, ocr=True)
        chunks = chunk_document(doc, mixed_pdf, include_sub_clauses=False)

        for chunk in chunks:
            assert 1 <= chunk.page_start <= chunk.page_end <= 3


# ──────────────────────────────────────────────────────────────────
# Real Tesseract — skipped when the binary is absent
# ──────────────────────────────────────────────────────────────────

requires_tesseract = pytest.mark.skipif(
    not ocr_available(force_refresh=True),
    reason="Tesseract binary not installed — install tesseract-ocr or set TESSERACT_CMD",
)


@requires_tesseract
class TestRealTesseract:
    def test_scanned_page_is_read_and_scored(self, scanned_pdf):
        doc = parse_pdf(scanned_pdf, ocr=True, ocr_dpi=200)

        page = doc.pages[0]
        assert page.extraction_method == "ocr"
        assert page.ocr_confidence is not None
        assert 0.0 <= page.ocr_confidence <= 100.0
        assert "payment" in page.text.lower()
        assert doc.ocr_page_numbers == [1]

    def test_digital_page_bypasses_the_real_engine(self, digital_pdf, monkeypatch):
        """Even with Tesseract installed, a text-layer page must not be OCR'd."""

        def _boom(*args, **kwargs):
            raise AssertionError("OCR ran on a page that had a text layer")

        monkeypatch.setattr(parser_mod, "ocr_page", _boom)

        doc = parse_pdf(digital_pdf)

        assert doc.ocr_used is False
        assert "Payment Terms" in doc.pages[0].text


# ──────────────────────────────────────────────────────────────────
# Small unit coverage for the page-level rule itself
# ──────────────────────────────────────────────────────────────────


class TestPageNeedsOcr:
    def test_threshold_counts_non_whitespace_characters(self):
        page = PageContent(page_number=1, text="a b c " * 12)  # 36 non-space chars
        original = parser_mod.OCR_MIN_TEXT_CHARS
        try:
            parser_mod.OCR_MIN_TEXT_CHARS = 50
            assert page.needs_ocr is True
            parser_mod.OCR_MIN_TEXT_CHARS = 10
            assert page.needs_ocr is False
        finally:
            parser_mod.OCR_MIN_TEXT_CHARS = original

    def test_empty_page_needs_ocr(self):
        assert PageContent(page_number=1, text="").needs_ocr is True

    def test_parsed_document_reports_pages_and_confidence(self):
        doc = ParsedDocument(
            source_name="scan.pdf",
            pages=[
                PageContent(page_number=1, text="typed page", ocr_confidence=None),
                PageContent(
                    page_number=2,
                    text="recovered page",
                    extraction_method="ocr",
                    ocr_confidence=88.0,
                ),
            ],
            total_pages=2,
        )
        assert doc.ocr_page_count == 0  # ocr_page_numbers was not populated here
        assert doc.ocr_mean_confidence == 88.0
        assert doc.low_confidence_pages == []

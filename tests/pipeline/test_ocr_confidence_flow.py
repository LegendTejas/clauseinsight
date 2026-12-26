"""
Tests that OCR confidence survives the trip from page -> chunk -> ingestion log.

Per-page confidence is only useful if it is still attached to the thing the
user actually sees (a clause citation) and to the audit row that records the
ingest. These tests cover that propagation without touching Tesseract, an
OpenAI key, or ChromaDB.
"""

from __future__ import annotations

from src.pipeline.chunker import Chunk, _apply_ocr_confidence
from src.pipeline.embedder import _ocr_summary
from src.pipeline.parser import PageContent, ParsedDocument


def _doc(*page_specs: tuple[int, str, float | None]) -> ParsedDocument:
    pages = [
        PageContent(
            page_number=n,
            text=text,
            ocr_confidence=conf,
            extraction_method="ocr" if conf is not None else "text_layer",
        )
        for n, text, conf in page_specs
    ]
    return ParsedDocument(
        source_name="scan.pdf",
        pages=pages,
        total_pages=len(pages),
        likely_scanned=any(p.ocr_confidence is not None for p in pages),
        ocr_page_numbers=[p.page_number for p in pages if p.ocr_confidence is not None],
    )


def _chunk(page_start: int, page_end: int) -> Chunk:
    return Chunk(
        clause_id=f"Section {page_start}",
        heading="Indemnification",
        text="The Company shall indemnify the Agent against all losses.",
        page_start=page_start,
        page_end=page_end,
        format_used="section_n",
    )


class TestChunkConfidence:
    def test_chunk_spanning_an_ocr_page_gets_its_confidence(self):
        doc = _doc((1, "typed page text here", None), (2, "recovered text", 91.5))
        chunk = _chunk(1, 2)

        _apply_ocr_confidence([chunk], doc)

        assert chunk.ocr_confidence == 91.5

    def test_chunk_averages_confidence_across_its_pages(self):
        doc = _doc((1, "recovered a", 90.0), (2, "recovered b", 70.0))
        chunk = _chunk(1, 2)

        _apply_ocr_confidence([chunk], doc)

        assert chunk.ocr_confidence == 80.0

    def test_text_layer_chunk_keeps_none(self):
        """None means 'this came from real text' — not 'unknown confidence'."""
        doc = _doc((1, "typed page text here", None), (2, "typed too", None))
        chunk = _chunk(1, 2)

        _apply_ocr_confidence([chunk], doc)

        assert chunk.ocr_confidence is None

    def test_pages_outside_the_chunk_are_not_counted(self):
        doc = _doc((1, "typed", None), (2, "recovered", 50.0))
        chunk = _chunk(1, 1)

        _apply_ocr_confidence([chunk], doc)

        assert chunk.ocr_confidence is None

    def test_no_ocr_anywhere_leaves_chunks_untouched(self):
        doc = _doc((1, "typed", None))
        chunk = _chunk(1, 1)

        _apply_ocr_confidence([chunk], doc)

        assert chunk.ocr_confidence is None


class TestIngestionSummary:
    def test_reports_pages_and_mean_confidence(self):
        chunks = [_chunk(1, 2), _chunk(3, 3)]
        chunks[0].ocr_confidence = 90.0
        chunks[1].ocr_confidence = 80.0

        pages, confidence = _ocr_summary(chunks)

        assert pages == 3  # pages 1, 2, 3
        assert confidence == 85.0

    def test_text_layer_contract_reports_no_ocr(self):
        pages, confidence = _ocr_summary([_chunk(1, 5)])

        assert pages == 0
        assert confidence is None

    def test_empty_chunk_list_is_safe(self):
        assert _ocr_summary([]) == (0, None)

"""
Tests for src/pipeline/ocr.py

These tests never require Tesseract to be installed. Anything that would
shell out is either driven through a fixture's fake install (so discovery is
exercised honestly) or monkeypatched at the seam where the real binary would
be invoked. That keeps the suite runnable on CI and on any dev machine while
still covering the parsing and decision logic that actually breaks.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import pymupdf as fitz

from src.pipeline import ocr as ocr_mod
from src.pipeline.ocr import (
    DEFAULT_OCR_DPI,
    LOW_CONFIDENCE_THRESHOLD,
    OCRError,
    OCRResult,
    OCRUnavailableError,
    TesseractInstall,
    _parse_tsv,
    find_tesseract,
    is_ocr_available,
    ocr_availability_note,
    ocr_page,
)

TSV_HEADER = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\t"
    "left\ttop\twidth\theight\tconf\ttext"
)


def _tsv_row(block: int, par: int, line: int, word_no: int, conf: str, text: str) -> str:
    """Build one level-5 (word) TSV row with the columns that matter."""
    return f"5\t1\t{block}\t{par}\t{line}\t{word_no}\t10\t10\t30\t10\t{conf}\t{text}"


TSV_SAMPLE = "\n".join(
    [
        TSV_HEADER,
        "1\t1\t0\t0\t0\t0\t0\t0\t100\t100\t-1\t",
        _tsv_row(1, 1, 1, 1, "96.5", "Section"),
        _tsv_row(1, 1, 1, 2, "94.0", "4."),
        _tsv_row(1, 1, 1, 3, "88.0", "Indemnification"),
        _tsv_row(2, 1, 1, 1, "72.0", "The"),
        _tsv_row(2, 1, 1, 2, "70.0", "Company"),
    ]
)


# ──────────────────────────────────────────────────────────────────
# TSV parsing — the part that turns Tesseract output into text + score
# ──────────────────────────────────────────────────────────────────


class TestParseTsv:
    def test_reconstructs_text_in_reading_order(self):
        text, _, _ = _parse_tsv(TSV_SAMPLE)
        assert "Section 4. Indemnification" in text
        assert "The Company" in text

    def test_mean_confidence_is_average_of_word_scores(self):
        _, confidence, _ = _parse_tsv(TSV_SAMPLE)
        expected = (96.5 + 94.0 + 88.0 + 72.0 + 70.0) / 5
        assert confidence == pytest.approx(expected, abs=0.05)

    def test_word_count_excludes_header_and_structural_rows(self):
        _, _, word_count = _parse_tsv(TSV_SAMPLE)
        assert word_count == 5

    def test_structural_rows_with_confidence_minus_one_are_ignored(self):
        """Tesseract emits conf=-1 rows for blocks/lines — they are not words."""
        text, confidence, _ = _parse_tsv(TSV_SAMPLE)
        assert "-1" not in text
        assert confidence > 0

    def test_empty_output_returns_zero_confidence(self):
        text, confidence, word_count = _parse_tsv(TSV_HEADER + "\n")
        assert text == ""
        assert confidence == 0.0
        assert word_count == 0

    def test_malformed_rows_are_skipped_not_fatal(self):
        """Short rows, bad floats and blanks must not crash ingestion."""
        output = "\n".join(
            [
                TSV_HEADER,
                "garbage",
                "5\t1\t1\t1",
                _tsv_row(1, 1, 1, 1, "not-a-number", "Ignore"),
                _tsv_row(1, 1, 1, 2, "90.0", ""),
                _tsv_row(1, 1, 1, 3, "90.0", "Kept"),
            ]
        )
        text, confidence, word_count = _parse_tsv(output)
        assert text == "Kept"
        assert confidence == 90.0
        assert word_count == 1

    def test_paragraph_break_between_blocks(self):
        text, _, _ = _parse_tsv(TSV_SAMPLE)
        # Block 2 is a new paragraph, so it starts on its own line.
        assert "Indemnification\n\nThe Company" in text

    def test_multiple_words_on_one_line_joined_with_spaces(self):
        text, _, _ = _parse_tsv(TSV_SAMPLE)
        assert "Section 4. Indemnification" in text
        assert "Section\n4." not in text


# ──────────────────────────────────────────────────────────────────
# Discovery — finding the native binary
# ──────────────────────────────────────────────────────────────────


@pytest.fixture
def no_tesseract(monkeypatch):
    """Make discovery see a machine with no Tesseract anywhere."""
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    monkeypatch.delenv("TESSDATA_PREFIX", raising=False)
    monkeypatch.setattr(ocr_mod, "_WINDOWS_TESSERACT_CANDIDATES", ())
    monkeypatch.setattr(ocr_mod.shutil, "which", lambda _name: None)
    ocr_mod._discovery_cache.clear()
    yield
    ocr_mod._discovery_cache.clear()


@pytest.fixture
def fake_install(tmp_dir) -> TesseractInstall:
    """A real file on disk standing in for the tesseract executable."""
    exe = tmp_dir / "tesseract.exe"
    exe.write_bytes(b"")
    tessdata = tmp_dir / "tessdata"
    tessdata.mkdir()
    (tessdata / "eng.traineddata").write_bytes(b"")
    return TesseractInstall(executable=str(exe), tessdata_dir=str(tessdata))


class TestDiscovery:
    def test_returns_none_when_nothing_installed(self, no_tesseract):
        assert find_tesseract(force_refresh=True) is None
        assert is_ocr_available(force_refresh=True) is False

    def test_finds_explicit_tesseract_cmd(self, monkeypatch, tmp_dir, no_tesseract):
        """TESSERACT_CMD lets a user point at a portable build outside PATH."""
        exe = tmp_dir / "tesseract"
        exe.write_bytes(b"")
        monkeypatch.setenv("TESSERACT_CMD", str(exe))
        monkeypatch.setattr(ocr_mod, "_WINDOWS_TESSERACT_CANDIDATES", ())

        found = find_tesseract(force_refresh=True)
        assert found is not None
        assert found.executable == str(exe)

    def test_finds_sibling_tessdata_dir(self, monkeypatch, tmp_dir, no_tesseract):
        exe = tmp_dir / "tesseract"
        exe.write_bytes(b"")
        tessdata = tmp_dir / "tessdata"
        tessdata.mkdir()
        (tessdata / "eng.traineddata").write_bytes(b"")
        monkeypatch.setenv("TESSERACT_CMD", str(exe))

        found = find_tesseract(force_refresh=True)
        assert found is not None
        assert found.tessdata_dir == str(tessdata)

    def test_tessdata_prefix_accepts_parent_directory(self, monkeypatch, tmp_dir, no_tesseract):
        """TESSDATA_PREFIX is documented as pointing at either tessdata or its parent."""
        exe = tmp_dir / "tesseract"
        exe.write_bytes(b"")
        tessdata = tmp_dir / "tessdata"
        tessdata.mkdir()
        (tessdata / "eng.traineddata").write_bytes(b"")
        monkeypatch.setenv("TESSERACT_CMD", str(exe))
        monkeypatch.setenv("TESSDATA_PREFIX", str(tmp_dir))

        found = find_tesseract(force_refresh=True)
        assert found is not None
        assert found.tessdata_dir == str(tessdata)

    def test_availability_note_explains_how_to_install(self, no_tesseract):
        note = ocr_availability_note()
        assert "Tesseract" in note
        assert "TESSERACT_CMD" in note

    def test_availability_note_names_executable_when_present(self, monkeypatch, tmp_dir, no_tesseract):
        exe = tmp_dir / "tesseract"
        exe.write_bytes(b"")
        monkeypatch.setenv("TESSERACT_CMD", str(exe))
        find_tesseract(force_refresh=True)
        assert "OCR ready" in ocr_availability_note()


# ──────────────────────────────────────────────────────────────────
# ocr_page — page-level orchestration
# ──────────────────────────────────────────────────────────────────


@pytest.fixture
def blank_page(tmp_dir):
    """A one-page PDF with no text layer, opened for OCR."""
    path = tmp_dir / "blank.pdf"
    doc = fitz.open()
    doc.new_page(width=595, height=842)  # A4
    doc.save(str(path))
    doc.close()

    opened = fitz.open(str(path))
    yield opened[0]
    opened.close()


class TestOcrPage:
    def test_uses_tsv_text_and_confidence_as_primary(self, blank_page, monkeypatch, fake_install):
        monkeypatch.setattr(ocr_mod, "require_tesseract", lambda: fake_install)
        monkeypatch.setattr(
            ocr_mod, "_tesseract_tsv",
            lambda *a, **k: ("Section 4. Indemnification of the Company", 84.1, 6),
        )
        monkeypatch.setattr(
            ocr_mod, "_text_via_pymupdf",
            lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("PyMuPDF pass must not run when TSV succeeded")
            ),
        )

        result = ocr_page(blank_page)
        assert isinstance(result, OCRResult)
        assert "Indemnification" in result.text
        assert result.confidence == 84.1
        assert result.word_count == 6
        assert result.engine == "tesseract-tsv"

    def test_falls_back_to_pymupdf_when_tsv_is_empty(self, blank_page, monkeypatch, fake_install):
        """If TSV yields nothing, ask PyMuPDF's OCR bridge before giving up."""
        monkeypatch.setattr(ocr_mod, "require_tesseract", lambda: fake_install)
        monkeypatch.setattr(ocr_mod, "_tesseract_tsv", lambda *a, **k: ("", 0.0, 0))
        monkeypatch.setattr(
            ocr_mod, "_text_via_pymupdf",
            lambda *a, **k: "Recovered clause text",
        )

        result = ocr_page(blank_page)
        assert result.text == "Recovered clause text"
        assert result.engine == "pymupdf+tesseract"

    def test_blank_page_yields_empty_result_not_an_error(self, blank_page, monkeypatch, fake_install):
        monkeypatch.setattr(ocr_mod, "require_tesseract", lambda: fake_install)
        monkeypatch.setattr(ocr_mod, "_text_via_pymupdf", lambda *a, **k: "")
        monkeypatch.setattr(ocr_mod, "_tesseract_tsv", lambda *a, **k: ("", 0.0, 0))

        result = ocr_page(blank_page)
        assert result.is_empty
        assert result.text == ""
        assert result.confidence == 0.0

    def test_raises_when_both_passes_fail(self, blank_page, monkeypatch, fake_install):
        monkeypatch.setattr(ocr_mod, "require_tesseract", lambda: fake_install)
        monkeypatch.setattr(
            ocr_mod, "_text_via_pymupdf",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        monkeypatch.setattr(ocr_mod, "_tesseract_tsv", lambda *a, **k: ("", 0.0, 0))

        with pytest.raises(OCRError, match="no text"):
            ocr_page(blank_page)

    def test_raises_unavailable_when_tesseract_missing(self, blank_page, monkeypatch):
        def _raise() -> TesseractInstall:
            raise OCRUnavailableError("Tesseract is not installed")

        monkeypatch.setattr(ocr_mod, "require_tesseract", _raise)
        with pytest.raises(OCRUnavailableError):
            ocr_page(blank_page)

    def test_renders_at_requested_dpi(self, blank_page):
        """The render must happen at DEFAULT_OCR_DPI so confidence and text agree."""
        png = ocr_mod._render_page_png(blank_page, dpi=DEFAULT_OCR_DPI)
        assert png.startswith(b"\x89PNG")

    def test_low_confidence_flag(self):
        assert OCRResult(text="x", confidence=LOW_CONFIDENCE_THRESHOLD - 1, word_count=1).is_low_confidence
        assert not OCRResult(text="x", confidence=95.0, word_count=1).is_low_confidence

    def test_low_confidence_flag_ignores_blank_pages(self):
        """A genuinely blank page is not 'low confidence' — there is nothing to trust."""
        assert not OCRResult(text="", confidence=0.0, word_count=0).is_low_confidence

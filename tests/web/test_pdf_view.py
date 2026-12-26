"""Tests for the PDF viewer's page rendering and clause highlighting."""

from __future__ import annotations

import base64

import pymupdf as fitz
import pytest

from src.web import pdf_view

PAGE_ONE = (
    "1. TERMINATION\n"
    "Either party may terminate this Agreement upon thirty (30) days written "
    "notice to the other party.\n\n"
    "2. PAYMENT\n"
    "Invoices are due within fifteen days of receipt.\n"
)
PAGE_TWO = (
    "3. CONFIDENTIALITY\n"
    "Each party shall keep the terms of this Agreement confidential and shall "
    "not disclose them to any third party.\n"
)


def _make_pdf(path, pages=(PAGE_ONE, PAGE_TWO)):
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(72, 72, 540, 760), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def _yellow_pixels(data_url: str) -> int:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    pix = fitz.Pixmap(raw)
    samples = pix.samples
    count = 0
    for i in range(0, len(samples), pix.n):
        r, g, b = samples[i], samples[i + 1], samples[i + 2]
        if r > 220 and g > 190 and b < 170:
            count += 1
    return count


def test_render_page_draws_highlight_for_clause(tmp_path):
    pdf = _make_pdf(tmp_path / "contract.pdf")
    clause = "Either party may terminate this Agreement upon thirty (30) days written notice"
    result = pdf_view.render_page(pdf, 1, clause_text=clause, zoom=1.0)

    assert result["page"] == 1
    assert result["pages"] == 2
    assert result["highlighted"] is True
    assert result["highlight_rects"] >= 1
    assert result["message"] == "Clause highlighted on page 1."
    assert result["image"].startswith("data:image/png;base64,")
    assert _yellow_pixels(result["image"]) > 20


def test_render_page_without_clause_has_no_highlight(tmp_path):
    pdf = _make_pdf(tmp_path / "contract.pdf")
    result = pdf_view.render_page(pdf, 1)

    assert result["highlighted"] is False
    assert result["highlight_rects"] == 0
    assert result["message"] == ""
    assert result["image"].startswith("data:image/png;base64,")


def test_render_page_reports_missing_clause_text(tmp_path):
    pdf = _make_pdf(tmp_path / "contract.pdf")
    result = pdf_view.render_page(pdf, 1, clause_text="wording that is not on this page")

    assert result["highlighted"] is False
    assert "not found" in result["message"].lower()


def test_render_page_clamps_page_number(tmp_path):
    pdf = _make_pdf(tmp_path / "contract.pdf")

    assert pdf_view.render_page(pdf, 99)["page"] == 2
    assert pdf_view.render_page(pdf, 0)["page"] == 1
    assert pdf_view.render_page(pdf, -4)["page"] == 1


def test_highlight_spans_wrapped_lines(tmp_path):
    pdf = _make_pdf(tmp_path / "contract.pdf")
    doc = fitz.open(pdf)
    page = doc.load_page(0)
    rects = pdf_view.find_highlight_rects(
        page,
        "Either party may terminate this Agreement upon thirty (30) days written notice "
        "to the other party. 2. PAYMENT Invoices are due within fifteen days of receipt.",
    )
    doc.close()

    assert len(rects) >= 2
    tops = [r.y0 for r in rects]
    assert tops == sorted(tops)
    assert len(set(tops)) == len(tops)


def test_highlight_finds_clause_that_continues_on_later_page(tmp_path):
    pdf = _make_pdf(tmp_path / "contract.pdf")
    clause = "1. TERMINATION Either party may terminate ... 3. CONFIDENTIALITY Each party shall keep the terms of this Agreement confidential"
    result = pdf_view.render_page(pdf, 2, clause_text=clause, zoom=1.0)

    assert result["highlighted"] is True
    assert result["page"] == 2


def test_resolve_pdf_only_serves_pdf_files_inside_its_roots(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    pdf = _make_pdf(root / "contract.pdf")
    outside = _make_pdf(tmp_path / "outside.pdf")

    assert pdf_view.resolve_pdf("contract.pdf", roots=(root,)) == pdf.resolve()
    assert pdf_view.resolve_pdf("../outside.pdf", roots=(root,)) is None
    assert pdf_view.resolve_pdf(str(outside), roots=(root,)) is None
    assert pdf_view.resolve_pdf("notes.txt", roots=(root,)) is None
    assert pdf_view.resolve_pdf("", roots=(root,)) is None


def test_safe_name_strips_directories():
    assert pdf_view.safe_name("..\\..\\secret.pdf") == "secret.pdf"
    assert pdf_view.safe_name("/etc/passwd") == "passwd"


def test_save_upload_then_resolve_and_delete(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    monkeypatch.setattr(pdf_view, "UPLOAD_DIR", uploads)
    raw = b"%PDF-1.4 test bytes"

    stored = pdf_view.save_upload("My Contract.pdf", raw)
    assert stored.read_bytes() == raw
    assert pdf_view.resolve_pdf("My Contract.pdf", roots=(uploads,)) == stored.resolve()

    assert pdf_view.delete_upload("My Contract.pdf") is True
    assert not stored.exists()
    assert pdf_view.delete_upload("My Contract.pdf") is False


def test_save_upload_rejects_non_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(pdf_view, "UPLOAD_DIR", tmp_path / "uploads")
    with pytest.raises(ValueError):
        pdf_view.save_upload("notes.txt", b"hello")

"""Tests for document-level Q&A context (src/retrieval/qa_context.py)."""
import pytest

from src.retrieval.qa_context import (
    build_overview_context,
    document_overview_chunks,
    is_document_question,
)


@pytest.mark.parametrize("query", [
    "what is this document",
    "What type of document is this?",
    "summarise this agreement",
    "What does this contract cover?",
    "Tell me about this PDF",
    "Is this a contract?",
    "Who are the parties?",
])
def test_document_questions_detected(query):
    assert is_document_question(query) is True


@pytest.mark.parametrize("query", [
    "What is the termination notice period?",
    "How much is the liability cap?",
    "What is the governing law?",
    "Which section covers indemnification?",
    "",
])
def test_clause_questions_are_not_document_questions(query):
    assert is_document_question(query) is False


def _insert(conn, name, clause_id, page, text):
    conn.execute(
        "INSERT INTO chunks (id, source_name, clause_id, heading, full_text,"
        " page_start, page_end, format_used, char_count)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        (f"{name}::{clause_id}", name, clause_id, "", text, page, page, "body", len(text)),
    )


def test_overview_returns_chunks_in_reading_order(tmp_sqlite):
    _insert(tmp_sqlite, "a.pdf", "2", 3, "third page text")
    _insert(tmp_sqlite, "a.pdf", "1", 1, "first page text")
    tmp_sqlite.commit()

    chunks = document_overview_chunks(["a.pdf"], tmp_sqlite)

    assert [c.page_start for c in chunks] == [1, 3]
    assert chunks[0].clause_id == "1"


def test_overview_scopes_to_requested_contract(tmp_sqlite):
    _insert(tmp_sqlite, "a.pdf", "1", 1, "alpha")
    _insert(tmp_sqlite, "b.pdf", "1", 1, "beta")
    tmp_sqlite.commit()

    chunks = document_overview_chunks(["b.pdf"], tmp_sqlite)

    assert [c.source_name for c in chunks] == ["b.pdf"]


def test_overview_uses_all_contracts_when_unscoped(tmp_sqlite):
    _insert(tmp_sqlite, "a.pdf", "1", 1, "alpha")
    _insert(tmp_sqlite, "b.pdf", "1", 1, "beta")
    tmp_sqlite.commit()

    assert len(document_overview_chunks(None, tmp_sqlite)) == 2


def test_overview_empty_without_chunks(tmp_sqlite):
    assert document_overview_chunks(None, tmp_sqlite) == []
    assert build_overview_context("what is this document", None, tmp_sqlite).is_empty


def test_overview_context_has_no_relevance_tag(tmp_sqlite):
    _insert(tmp_sqlite, "a.pdf", "1", 1, "alpha")
    tmp_sqlite.commit()

    ctx = build_overview_context("what is this document", ["a.pdf"], tmp_sqlite)

    assert ctx.chunk_count == 1
    assert "relevance:" not in ctx.context_text
    assert "QUESTION: what is this document" in ctx.context_text
    assert ctx.citations == ["1 (a.pdf, p. 1)"]

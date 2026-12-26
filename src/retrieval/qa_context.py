"""
ClauseInsight — Document-level Q&A context
==========================================

Similarity search answers "which clause covers X?". It cannot answer
"what is this document?" — that question has very low embedding
similarity to every individual clause (nothing in the text is phrased
as a document-type statement), so every candidate falls under
MIN_SIMILARITY_THRESHOLD and the retriever returns nothing. The LLM
then receives an empty context and refuses.

This module supplies the missing context for those questions:

  * is_document_question()     — cheap intent check for "what is this
                                 document / summarise this agreement /
                                 what does it cover" style questions.
  * document_overview_chunks() — the contract's chunks in reading order
                                 (page 1 first, where titles live) as
                                 RetrievedChunk objects with
                                 similarity_score=0.0 (not a similarity hit).

Used by src/web/server.py for /api/ask, both when the question is
document-level and as a fallback when similarity retrieval finds
nothing at all.
"""
from __future__ import annotations

import logging
import re
import sqlite3

from .context_builder import BuiltContext, build_qa_context
from .retriever import RetrievedChunk

logger = logging.getLogger(__name__)

# Max chunks pulled for an overview — build_qa_context still enforces
# the token budget, this just bounds the SQLite read.
MAX_OVERVIEW_CHUNKS = 24

# Questions about the document as a whole rather than about one clause.
# Deliberately phrase-based so clause questions like "what is the
# termination notice period" never match.
_DOCUMENT_QUESTION_PATTERNS = (
    r"\bthis (document|contract|agreement|file|pdf|paper)s?\b",
    r"\bthese (documents|contracts|agreements|files)s?\b",
    r"\bwhat (kind|type|sort) of (document|contract|agreement|file|pdf)\b",
    r"\bwhat am i (looking at|reading)\b",
    r"\bwhat (does|do) (this|the|these) (document|documents|contract|contracts|agreement|agreements) (say|cover|contain|do|about)\b",
    r"\b(summari[sz]e|summary of|overview of|walk me through|describe)\b",
    r"\bwhat('s| is| are) (in|inside) (this|the|these)\b",
    r"\b(is|are) (this|these) (a |an )?(contract|agreement|document|legal)\b",
    r"\b(what|who) (is|are) the (parties|signatories|purpose|subject|title)\b",
)


def is_document_question(query: str) -> bool:
    """
    True when the user is asking about the document itself rather than
    searching for a specific clause.

    This is a routing hint only: a False result still goes through
    hybrid retrieval, and an empty retrieval result falls back to the
    document overview anyway, so a missed pattern degrades gracefully.
    """
    if not query or not query.strip():
        return False
    text = re.sub(r"\s+", " ", query.lower()).strip()
    return any(re.search(pattern, text) for pattern in _DOCUMENT_QUESTION_PATTERNS)


def document_overview_chunks(
    source_names: list[str] | None,
    conn: sqlite3.Connection,
    max_chunks: int = MAX_OVERVIEW_CHUNKS,
) -> list[RetrievedChunk]:
    """
    Every chunk of the given contracts, in reading order, as RetrievedChunk
    objects the context builder can consume.

    Args:
        source_names: contracts to include. None or empty = all ingested
                      contracts.
        conn:         open SQLite connection.
        max_chunks:   hard cap on chunks returned.

    Returns:
        Page-ordered list, best-effort. Empty when nothing is ingested.
    """
    from src.utils.store import get_all_chunks_for_contract

    names = [n for n in (source_names or []) if n]
    if not names:
        names = [
            row["source_name"]
            for row in conn.execute(
                "SELECT DISTINCT source_name FROM chunks ORDER BY source_name"
            ).fetchall()
        ]
    if not names:
        return []

    chunks: list[RetrievedChunk] = []
    for name in names:
        for row in get_all_chunks_for_contract(name, conn, include_text=True):
            if len(chunks) >= max_chunks:
                break
            chunks.append(
                RetrievedChunk(
                    chunk_id=row["id"],
                    clause_id=row["clause_id"],
                    source_name=name,
                    heading=row.get("heading") or "",
                    full_text=row.get("full_text") or "",
                    page_start=row["page_start"],
                    page_end=row["page_end"],
                    format_used=row.get("format_used") or "",
                    # Not a similarity selection — context_builder omits the
                    # relevance tag when this is 0.
                    similarity_score=0.0,
                    mmr_rank=len(chunks) + 1,
                )
            )
        if len(chunks) >= max_chunks:
            break

    logger.info("document_overview_chunks: %d chunks from %s", len(chunks), names)
    return chunks


def build_overview_context(
    query: str,
    source_names: list[str] | None,
    conn: sqlite3.Connection,
) -> BuiltContext:
    """Build Q&A context from the document overview instead of a similarity search."""
    return build_qa_context(document_overview_chunks(source_names, conn), query)

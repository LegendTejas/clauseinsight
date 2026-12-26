"""ClauseInsight's browser-first web application and JSON API."""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, is_dataclass
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
WEB = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "50"))
_lock = threading.RLock()


def _stores():
    from src.utils.store import get_chroma_collection, get_sqlite_connection
    return get_chroma_collection(), get_sqlite_connection()


def _clause_text_for(conn, name, clause_id):
    """The stored clause text and start page for one citation."""
    if not clause_id:
        return None, 0
    row = conn.execute(
        "SELECT full_text, page_start FROM chunks WHERE source_name = ? AND clause_id = ? "
        "ORDER BY page_start LIMIT 1",
        (name, clause_id),
    ).fetchone()
    if row is None:
        return None, 0
    return row["full_text"], int(row["page_start"] or 0)


def _document_summaries(conn, names):
    """Per-contract filename, page count and clause count for the QA prompt."""
    if names:
        placeholders = ",".join("?" * len(names))
        rows = conn.execute(
            "SELECT source_name, COUNT(*) AS clauses, COALESCE(MAX(page_end), 0) AS pages "
            f"FROM chunks WHERE source_name IN ({placeholders}) GROUP BY source_name",
            list(names),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT source_name, COUNT(*) AS clauses, COALESCE(MAX(page_end), 0) AS pages "
            "FROM chunks GROUP BY source_name ORDER BY source_name"
        ).fetchall()
    return [
        {"name": row["source_name"], "pages": row["pages"], "clauses": row["clauses"]}
        for row in rows
    ]


def _jsonable(value):
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {k: _jsonable(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    return value


# ── Long-running analysis jobs ──────────────────────────────────────
# Scans run in a background thread so the page can poll progress, cancel,
# or navigate away and come back to the finished result.

_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
JOB_TTL_SECONDS = 60 * 60


def _prune_jobs() -> None:
    now = time.time()
    with _jobs_lock:
        stale = [job_id for job_id, job in _jobs.items()
                 if job.get("finished_at") and now - job["finished_at"] > JOB_TTL_SECONDS]
        for job_id in stale:
            _jobs.pop(job_id, None)


def _job_snapshot(job_id: str) -> dict:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return {"state": "missing"}
        finished = job["finished_at"] or time.time()
        return {
            "id": job["id"],
            "kind": job["kind"],
            "state": job["state"],
            "name": job["name"],
            "completed_batches": job["completed_batches"],
            "total_batches": job["total_batches"],
            "percent": job["percent"],
            "cancel_requested": job["cancel_requested"],
            "elapsed_seconds": round(finished - job["started_at"], 1),
            "error": job["error"],
            "result": job["result"] if job["state"] in ("done", "cancelled") else None,
        }


def _run_job(job: dict, options: dict) -> None:
    from src.utils.api_key import reset_override, set_override

    # A visitor may have sent their own OpenAI key with the job request;
    # reuse it for every model call this background thread makes.
    key_token = set_override(options.get("api_key", ""))

    def progress(completed: int, total: int) -> None:
        with _jobs_lock:
            job["completed_batches"] = int(completed)
            job["total_batches"] = int(total)
            job["percent"] = int(round(completed * 100 / total)) if total else 0

    def cancelled() -> bool:
        return bool(job["cancel_requested"])

    try:
        from src.obligations.extractor import extract_obligations
        from src.risk.scanner import scan_contract
        _, conn = _stores()
        batch_size = max(3, min(10, int(options.get("batch_size", 5))))
        skip_sub = bool(options.get("skip_sub_clauses", True))
        if job["kind"] == "scan":
            result = scan_contract(job["name"], conn=conn, batch_size=batch_size,
                                   skip_sub_clauses=skip_sub,
                                   progress_callback=progress, is_cancelled=cancelled)
        else:
            result = extract_obligations(job["name"], conn=conn, batch_size=batch_size,
                                         skip_sub_clauses=skip_sub,
                                         progress_callback=progress, is_cancelled=cancelled)
        with _jobs_lock:
            job["result"] = _jsonable(result)
            unfinished = bool(job["total_batches"]) and job["completed_batches"] < job["total_batches"]
            if job["cancel_requested"] and unfinished:
                job["state"] = "cancelled"
            else:
                job["state"] = "done"
                job["percent"] = 100
        print(f"[job {job['id']}] {job['kind']} {job['state']} for '{job['name']}'")
    except Exception as exc:  # keep the failure visible to the polling page
        with _jobs_lock:
            job["state"] = "error"
            job["error"] = str(exc)
        print(f"[job {job['id']}] failed: {exc}")
    finally:
        reset_override(key_token)
        with _jobs_lock:
            job["finished_at"] = time.time()
            if job["total_batches"]:
                job["completed_batches"] = min(job["completed_batches"], job["total_batches"])


def _start_job(kind: str, name: str, options: dict) -> dict:
    if kind not in ("scan", "obligations"):
        raise ValueError("Unknown job kind.")
    if not name:
        raise ValueError("Choose a contract first.")
    _prune_jobs()
    job = {
        "id": uuid.uuid4().hex[:12],
        "kind": kind,
        "name": name,
        "state": "running",
        "completed_batches": 0,
        "total_batches": 0,
        "percent": 0,
        "cancel_requested": False,
        "result": None,
        "error": None,
        "started_at": time.time(),
        "finished_at": None,
    }
    with _jobs_lock:
        _jobs[job["id"]] = job
    threading.Thread(target=_run_job, args=(job, options), daemon=True).start()
    return _job_snapshot(job["id"])


def _cancel_job(job_id: str) -> dict:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is not None:
            job["cancel_requested"] = True
    return _job_snapshot(job_id)


def _dispatch(path: str, payload: dict):
    from src.utils.store import list_ingested_contracts, delete_contract
    if path == "/api/contracts" and payload.get("method", "GET") == "GET":
        _, conn = _stores()
        return {"contracts": list_ingested_contracts(conn), "max_upload_mb": MAX_UPLOAD_MB}
    if path == "/api/ingest":
        from src.pipeline.parser import parse_document
        from src.pipeline.chunker import chunk_document
        from src.pipeline.embedder import embed_and_store
        name = Path(str(payload.get("name", ""))).name
        raw = base64.b64decode(payload.get("content", ""), validate=True)
        if not name or Path(name).suffix.lower() != ".pdf":
            raise ValueError("Upload a PDF contract. Clause extraction currently supports PDF documents.")
        if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
            raise ValueError(f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.")
        from src.web.pdf_view import save_upload
        # Keep the original PDF so the browser can view it again later.
        save_upload(name, raw)
        with _lock:
            collection, conn = _stores()
            parsed = parse_document(raw, source_name=name)
            chunks = chunk_document(parsed, source=raw)
            result = embed_and_store(chunks, source_name=name, collection=collection, conn=conn)
        return {"name": name, "pages": parsed.total_pages, "words": parsed.total_word_count,
                "ocr_used": parsed.ocr_used, "ocr_page_count": parsed.ocr_page_count,
                "ocr_mean_confidence": parsed.ocr_mean_confidence,
                "likely_scanned": parsed.likely_scanned, "clauses": len(chunks),
                "embedded": result.embedded_count, "skipped": result.skipped_count,
                "failed": result.failed_count, "elapsed_seconds": result.elapsed_seconds}
    if path == "/api/delete":
        from src.web.pdf_view import delete_upload
        collection, conn = _stores()
        name = Path(str(payload.get("name", ""))).name
        deleted = delete_contract(name, collection, conn)
        delete_upload(name)
        return {"deleted_chunks": deleted}
    if path == "/api/ask":
        from src.retrieval.retriever import retrieve
        from src.retrieval.context_builder import build_qa_context
        from src.retrieval.qa_context import build_overview_context, is_document_question
        from src.web.qa import generate_answer
        query = str(payload.get("query", "")).strip()
        if not query:
            raise ValueError("Enter a question about your contract.")
        collection, conn = _stores()
        names = payload.get("contracts") or None
        if isinstance(names, str):
            names = [names]
        chunks = retrieve(query, top_k=max(1, min(10, int(payload.get("top_k", 5)))),
                          source_name=names, collection=collection, db_path=conn.execute("PRAGMA database_list").fetchone()[2])
        # Document-level questions ("what is this document?") and questions where
        # similarity search found nothing still get grounded context: the whole
        # document in reading order, so the model can read the title and structure
        # instead of receiving an empty prompt and refusing.
        retrieval_mode = "similarity"
        context = build_qa_context(chunks, query)
        if is_document_question(query) or context.is_empty:
            overview = build_overview_context(query, names, conn)
            if not overview.is_empty:
                context = overview
                retrieval_mode = "overview"
        if context.is_empty:
            return {"answer": "I don't have any ingested document text to answer from yet. "
                              "Upload a PDF on the ingest page (or select a contract that has been "
                              "ingested) and ask again.",
                    "citations": [], "chunks": [], "token_estimate": 0,
                    "retrieval_mode": "none"}
        answer = generate_answer(context.context_text, query,
                                 documents=_document_summaries(conn, names))
        return {"answer": answer, "citations": context.citations,
                "chunks": [_jsonable(c) for c in context.chunks],
                "token_estimate": context.token_estimate,
                "retrieval_mode": retrieval_mode}
    if path == "/api/jobs":
        from src.utils.api_key import current_override
        return _start_job(
            str(payload.get("kind", "")),
            Path(str(payload.get("name", ""))).name,
            {"batch_size": payload.get("batch_size", 5),
             "skip_sub_clauses": payload.get("skip_sub_clauses", True),
             "api_key": current_override()},
        )
    if path == "/api/jobs/cancel":
        return _cancel_job(str(payload.get("id", "")))
    if path == "/api/ground":
        # Interactive DuckDuckGo grounding for one flagged clause — backs the
        # "Search web" button on the risk table. One clause per request keeps
        # the click responsive; the batch pass (ground_flagged_clauses) is
        # still unused by the UI.
        from src.risk.risk_labels import ClauseCategory, RiskLabel, RiskLevel
        from src.risk.web_grounding import ground_clause
        clause_id = str(payload.get("clause_id", "")).strip()
        if not clause_id:
            raise ValueError("Which clause should be looked up?")
        raw_category = str(payload.get("category", "")).strip()
        category = next(
            (c for c in ClauseCategory
             if raw_category and raw_category.lower() in (c.value.lower(), c.name.lower())),
            ClauseCategory.GENERAL,
        )
        level = RiskLevel.__members__.get(str(payload.get("risk_level", "HIGH")).strip().upper(),
                                          RiskLevel.HIGH)
        try:
            page = int(payload.get("page_start") or 0)
        except (TypeError, ValueError):
            page = 0
        label = RiskLabel(
            clause_id=clause_id,
            source_name=Path(str(payload.get("name", ""))).name,
            risk_level=level,
            category=category,
            reason=str(payload.get("reason", "")).strip(),
            recommended_action="",
            page_start=page,
            page_end=page,
            heading=str(payload.get("heading", "")).strip(),
        )
        grounded = ground_clause(label)
        return {
            "clause_id": grounded.clause_id,
            "query_used": grounded.query_used,
            "sources": [_jsonable(source) for source in grounded.sources],
            "error": grounded.error,
        }
    if path == "/api/scan":
        from src.risk.scanner import scan_contract
        _, conn = _stores()
        result = scan_contract(str(payload.get("name", "")), conn=conn,
                               batch_size=max(3, min(10, int(payload.get("batch_size", 5)))),
                               skip_sub_clauses=bool(payload.get("skip_sub_clauses", True)))
        return _jsonable(result)
    if path == "/api/obligations":
        from src.obligations.extractor import extract_obligations
        _, conn = _stores()
        result = extract_obligations(str(payload.get("name", "")), conn=conn,
                                     batch_size=max(3, min(10, int(payload.get("batch_size", 5)))),
                                     skip_sub_clauses=bool(payload.get("skip_sub_clauses", True)))
        return _jsonable(result)
    if path == "/api/sessions":
        from src.utils.store import list_chat_sessions
        _, conn = _stores()
        return {"sessions": list_chat_sessions(conn)}
    if path == "/api/session":
        from src.utils.store import save_chat_session, load_chat_session, delete_chat_session
        _, conn = _stores()
        sid = str(payload.get("id", ""))
        action = payload.get("action")
        if action == "load":
            return {"messages": load_chat_session(conn, sid)}
        if action == "delete":
            delete_chat_session(conn, sid)
            return {"deleted": True}
        return {"id": save_chat_session(conn, sid, str(payload.get("title", "Contract question")), payload.get("messages", []))}
    raise ValueError("Unknown API route.")


class Handler(BaseHTTPRequestHandler):
    server_version = "ClauseInsight/1.0"

    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def _send(self, status, body, content_type="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store" if self.path.startswith("/api/") else "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/pdf":
            return self._send_pdf_file(parsed.query)
        if path == "/api/pdf/page":
            return self._send_pdf_page(parsed.query)
        if path.startswith("/api/"):
            route = "/api/contracts" if path == "/api/contracts" else path
            try:
                if path == "/api/jobs":
                    job_id = parse_qs(parsed.query).get("id", [""])[0]
                    return self._send(200, json.dumps(_job_snapshot(job_id)))
                result = _dispatch(route, {"method": "GET"})
                return self._send(200, json.dumps(_jsonable(result)))
            except Exception as exc:
                return self._send(500, json.dumps({"error": str(exc)}))
        relative = unquote(path.lstrip("/")) or "index.html"
        target = (WEB / relative).resolve()
        if not target.is_relative_to(WEB.resolve()) or not target.is_file():
            return self._send(404, "Not found", "text/plain; charset=utf-8")
        mime = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        return self._send(200, target.read_bytes(), mime + ("; charset=utf-8" if mime.startswith("text/") else ""))

    def _send_pdf_file(self, query):
        """Serve the stored original PDF inline for the \"Open original\" link."""
        from src.web.pdf_view import resolve_pdf, safe_name
        name = safe_name(parse_qs(query).get("name", [""])[0])
        target = resolve_pdf(name)
        if target is None:
            return self._send(404, json.dumps({"error": f"No PDF is stored for '{name or 'this contract'}'."}))
        data = target.read_bytes()
        ascii_name = re.sub(r"[^A-Za-z0-9._ -]", "_", name) or "contract.pdf"
        self.send_response(200)
        self.send_header("Content-Type", "application/pdf")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", f'inline; filename="{ascii_name}"')
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_pdf_page(self, query):
        """Render one PDF page to a PNG and highlight the cited clause."""
        from src.web.pdf_view import render_page, resolve_pdf, safe_name
        params = parse_qs(query)
        name = safe_name(params.get("name", [""])[0])
        clause_id = params.get("clause", [""])[0].strip()
        try:
            target = resolve_pdf(name)
            if target is None:
                return self._send(404, json.dumps({
                    "error": f"No PDF is stored for '{name or 'this contract'}'. "
                             "Re-upload the contract to view its PDF.",
                }))
            try:
                page = int(params.get("page", ["0"])[0] or 0)
            except ValueError:
                page = 0
            try:
                zoom = float(params.get("zoom", ["1.5"])[0])
            except ValueError:
                zoom = 1.5
            clause_text, start_page = None, 0
            if clause_id:
                _, conn = _stores()
                clause_text, start_page = _clause_text_for(conn, name, clause_id)
            if page <= 0:
                page = start_page or 1
            result = render_page(target, page, clause_text=clause_text, zoom=zoom)
            return self._send(200, json.dumps(result))
        except Exception as exc:
            return self._send(500, json.dumps({"error": str(exc)}))

    def do_POST(self):
        from src.utils.api_key import reset_override, set_override

        key_token = None
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_UPLOAD_MB * 1024 * 1024 * 2 + 1_000_000:
                return self._send(413, json.dumps({"error": "Request exceeds upload limit."}))
            payload = json.loads(self.rfile.read(length) or b"{}")
            # Optional per-visitor OpenAI key (home page button). It applies to
            # this request only; without it the .env key is used.
            header_key = (self.headers.get("X-OpenAI-Key") or "").strip()
            if header_key:
                key_token = set_override(header_key)
            result = _dispatch(urlparse(self.path).path, payload)
            self._send(200, json.dumps(_jsonable(result)))
        except Exception as exc:
            self._send(400, json.dumps({"error": str(exc)}))
        finally:
            if key_token is not None:
                reset_override(key_token)


def main():
    from src.utils.logger import setup_logging
    setup_logging()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8765"))
    print(f"ClauseInsight is ready at http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()

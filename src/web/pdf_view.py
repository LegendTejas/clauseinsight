"""ClauseInsight — PDF page viewer with clause highlighting.

Backs the web app's "View PDF" button and clickable citations. Uploaded
PDFs are kept in ``data/uploads`` so the browser can open the original
file again. A citation opens the stored PDF at the clause's page and the
matching clause text is outlined with a yellow highlight before the page
is rendered to a PNG.

Highlighting works on the PDF's text layer only. A page recovered by OCR
has no position data for its words, so the viewer still shows the page and
explains why no highlight is drawn.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = ROOT / "data" / "uploads"
LEGAL_DIR = ROOT / "legal_contracts"

DEFAULT_ZOOM = 1.5
MIN_ZOOM = 0.75
MAX_ZOOM = 3.0
HIGHLIGHT_FILL = (1.0, 0.92, 0.25)

# The smallest matched run of words that still counts as "the clause".
# Short clauses (a heading only) match in full instead.
_MIN_RUN = 6


def safe_name(name: str | None) -> str:
    """Reduce a client-supplied file name to a bare basename."""
    return Path(str(name or "").replace("\\", "/")).name


def resolve_pdf(name: str | None, roots: tuple[Path, ...] | None = None) -> Path | None:
    """Find a stored PDF by file name. Uploads win over the sample folder."""
    safe = safe_name(name)
    if not safe or Path(safe).suffix.lower() != ".pdf":
        return None
    for root in roots or (UPLOAD_DIR, LEGAL_DIR):
        base = Path(root).resolve()
        candidate = (base / safe).resolve()
        if candidate.is_relative_to(base) and candidate.is_file():
            return candidate
    return None


def save_upload(name: str | None, raw: bytes) -> Path:
    """Store an uploaded PDF under data/uploads so it can be viewed again."""
    safe = safe_name(name)
    if not safe or Path(safe).suffix.lower() != ".pdf":
        raise ValueError("Upload a PDF contract.")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    base = UPLOAD_DIR.resolve()
    target = (base / safe).resolve()
    if not target.is_relative_to(base):
        raise ValueError("Invalid file name.")
    target.write_bytes(raw)
    return target


def delete_upload(name: str | None) -> bool:
    """Remove a stored upload when its contract is removed from the library."""
    safe = safe_name(name)
    if not safe:
        return False
    base = UPLOAD_DIR.resolve()
    target = (base / safe).resolve()
    if target.is_relative_to(base) and target.is_file():
        target.unlink()
        return True
    return False


def _norm_token(word: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", word.lower())


def _page_tokens(page: "fitz.Page"):
    """Words on the page with punctuation and case folded away."""
    tokens = []
    for x0, y0, x1, y1, word, block, line, _no in page.get_text("words", sort=True):
        token = _norm_token(word)
        if token:
            tokens.append((token, (x0, y0, x1, y1, block, line)))
    return tokens


def find_highlight_rects(page: "fitz.Page", clause_text: str | None) -> list:
    """Rectangles (one per text line) covering the clause text on this page.

    The clause is matched as a contiguous run of words after case and
    punctuation are folded. The longest run wins, and a run may start at any
    word of the clause, so a clause that continues onto this page still
    highlights where it continues.
    """
    clause = [t for t in (_norm_token(w) for w in re.split(r"\s+", clause_text or "")) if t]
    page_tokens = _page_tokens(page)
    if not clause or not page_tokens:
        return []

    needed = min(_MIN_RUN, len(clause))
    positions: dict[str, list[int]] = {}
    for index, (token, _word) in enumerate(page_tokens):
        positions.setdefault(token, []).append(index)

    best: tuple[int, int, int, int] | None = None  # (run, clause offset, start, end)
    for offset, token in enumerate(clause):
        if len(clause) - offset < needed:
            break
        for start in positions.get(token, ()):
            run = 0
            while (
                offset + run < len(clause)
                and start + run < len(page_tokens)
                and clause[offset + run] == page_tokens[start + run][0]
            ):
                run += 1
            if run < needed:
                continue
            if best is None or run > best[0] or (run == best[0] and offset < best[1]):
                best = (run, offset, start, start + run)

    if best is None:
        return []

    _, _, start, end = best
    rows: dict[tuple[int, int], list[float]] = {}
    order: list[tuple[int, int]] = []
    for _token, (x0, y0, x1, y1, block, line) in page_tokens[start:end]:
        key = (block, line)
        if key not in rows:
            rows[key] = [x0, y0, x1, y1]
            order.append(key)
        else:
            box = rows[key]
            box[0] = min(box[0], x0)
            box[1] = min(box[1], y0)
            box[2] = max(box[2], x1)
            box[3] = max(box[3], y1)
    return [fitz.Rect(rows[key]) for key in order]


def render_page(
    pdf_path: str | Path,
    page_number: int = 1,
    clause_text: str | None = None,
    zoom: float = DEFAULT_ZOOM,
) -> dict:
    """Render one page to a base64 PNG, highlighting the clause when found."""
    try:
        zoom_value = float(zoom)
    except (TypeError, ValueError):
        zoom_value = DEFAULT_ZOOM
    zoom_value = max(MIN_ZOOM, min(MAX_ZOOM, zoom_value))

    doc = fitz.open(pdf_path)
    try:
        if doc.needs_pass:
            raise ValueError("This PDF is password protected and cannot be shown.")
        total = doc.page_count
        try:
            requested = int(page_number or 1)
        except (TypeError, ValueError):
            requested = 1
        number = max(1, min(total, requested))
        page = doc.load_page(number - 1)

        rects = find_highlight_rects(page, clause_text) if clause_text else []
        if rects:
            # Draw on the in-memory page only — the stored file is untouched.
            shape = page.new_shape()
            for rect in rects:
                shape.draw_rect(fitz.Rect(rect.x0 - 1, rect.y0 - 1, rect.x1 + 1, rect.y1 + 1))
            shape.finish(color=None, fill=HIGHLIGHT_FILL, fill_opacity=0.45, width=0)
            shape.commit()

        pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom_value, zoom_value), alpha=False)
        image = base64.b64encode(pixmap.tobytes("png")).decode("ascii")

        if clause_text and rects:
            message = f"Clause highlighted on page {number}."
        elif clause_text:
            message = (
                "This clause's text was not found on this page. The PDF may be a scan "
                "without a text layer, so there is nothing to highlight."
            )
        else:
            message = ""

        return {
            "name": Path(pdf_path).name,
            "page": number,
            "pages": total,
            "zoom": zoom_value,
            "width": pixmap.width,
            "height": pixmap.height,
            "image": "data:image/png;base64," + image,
            "highlight_rects": len(rects),
            "highlighted": bool(rects),
            "message": message,
        }
    finally:
        doc.close()

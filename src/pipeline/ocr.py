"""
ClauseInsight — Page OCR
=========================

Tesseract OCR for PDF pages that have no usable embedded text layer.

WHY THIS MODULE EXISTS
----------------------
Roughly half the contracts a real user uploads are scans: a signature page
photographed, a vendor agreement exported from a fax machine, an NDA that
was printed and re-scanned. Those PDFs have *no* text layer, so
parser.py saw zero words and the whole pipeline had nothing to cite.
This module fills that gap, one page at a time.

DESIGN: PER-PAGE HYBRID, NOT ALL-OR-NOTHING
--------------------------------------------
OCR is slow (seconds per page) and degrades accuracy, so we never run it on
a page that already has a text layer. parser.py asks one question per page:
"did the text layer give me words?" If yes, use them verbatim — that is the
ground truth the PDF author intended. If no, spend the time on OCR for that
single page. A 40-page contract where only pages 12 and 33 are scans costs
two OCR calls, not forty.

That per-page decision is the "hybrid" in the task description. It also
means a partly-scanned contract keeps lossless text where it exists and
only falls back to OCR where it must.

HOW TESSERACT IS DRIVEN
-----------------------
PyMuPDF renders the page (so we control DPI once, for every engine pass),
and Tesseract is then run in `tsv` mode on that rendering. TSV gives us both
of the things we need in a single engine call:

  1. Text, in reading order — Tesseract's own block/paragraph/line indices
     let us rebuild the page exactly, with paragraph breaks preserved.
  2. Confidence — Tesseract's per-word `conf` column, averaged.

The obvious-looking alternative is PyMuPDF's `Page.get_textpage_ocr()`,
which runs Tesseract internally and hands back a normal TextPage. It is
kept here as a fallback (useful when TSV output is unavailable), but it is
not the primary path, for a measured reason. On a scanned Stripe agreement:

    PyMuPDF:  'stripe\n\n\n Stripea   Servicesa   Agreement—'
    TSV:      'stripe\n\nStripe Services Agreement—\nGeneral Terms'

The PyMuPDF version duplicated characters at word ends, dropped a heading,
and inserted blank lines between every line of body text — which would make
chunker.py split one paragraph per line. Preferring TSV costs nothing (it
is the same single Tesseract invocation) and fixes all three.

Why store confidence at all: OCR output is not equally trustworthy
everywhere. "Section 9.3" misread as "Section 9.8" produces a confidently
wrong citation. Persisting mean word confidence per page lets the UI flag
low-quality extractions (see LOW_CONFIDENCE_THRESHOLD) instead of silently
presenting garbage as a contract clause.

TESSERACT IS A SYSTEM DEPENDENCY
--------------------------------
Tesseract is a native binary, not a Python package, so it cannot go in
requirements.txt. Every function here therefore degrades gracefully:
`is_ocr_available()` returns False, parser.py keeps the page as-is and
warns once, and the rest of the pipeline still works on text-layer PDFs.
"""

from __future__ import annotations

import logging
import os
import shutil
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pymupdf as fitz  # PyMuPDF 1.27+ uses pymupdf instead of fitz

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────


def _env_int(name: str, default: int) -> int:
    """Read an int from the environment, keeping `default` on bad input."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Ignoring %s=%r — expected an integer.", name, raw)
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Ignoring %s=%r — expected a number.", name, raw)
        return default


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


# 300 DPI is Tesseract's own documented sweet spot for 10-12pt body text:
# high enough to resolve serifs and comma/period differences, low enough
# that a single page stays a ~1-2 second job.
DEFAULT_OCR_DPI = _env_int("OCR_DPI", 300)

# Tesseract language pack name. "eng" ships with every build; additional
# languages are installed separately as <lang>.traineddata.
DEFAULT_OCR_LANGUAGE = _env_str("OCR_LANGUAGE", "eng")

# A whole page at 300 DPI can take a few seconds on a slow laptop; anything
# beyond this means something is wedged and we should move on rather than
# hang the ingestion spinner forever.
DEFAULT_OCR_TIMEOUT = _env_float("OCR_TIMEOUT", 180.0)

# A page whose text layer yields fewer than this many non-whitespace
# characters is treated as scanned. Real contract pages carry hundreds of
# characters, so 50 separates "a stray page number in the text layer" from
# "this page has actual prose" without ever OCR'ing a typed page.
OCR_MIN_TEXT_CHARS = _env_int("OCR_MIN_TEXT_CHARS", 50)

# Mean word confidence below this is worth surfacing to the user — the text
# is probably still readable but numbers, names and clause references may
# have been misread.
LOW_CONFIDENCE_THRESHOLD = _env_float("OCR_LOW_CONFIDENCE_THRESHOLD", 70.0)

# Hard ceiling on OCR work per document. A 200-page scan at ~2s/page would
# otherwise hold the request open for minutes; the remaining pages keep
# whatever (usually empty) text layer they had, and the caller is warned.
MAX_OCR_PAGES = _env_int("OCR_MAX_PAGES", 30)

# Installer locations checked when tesseract is not on PATH. The UB-Mannheim
# build (the de-facto Windows distribution) defaults to "Program Files".
_WINDOWS_TESSERACT_CANDIDATES = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe",
)


# ──────────────────────────────────────────────────────────────────
# Errors
# ──────────────────────────────────────────────────────────────────


class OCRError(Exception):
    """Base exception for any OCR failure."""


class OCRUnavailableError(OCRError):
    """Raised when Tesseract is not installed or cannot be executed."""


# ──────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class TesseractInstall:
    """A located Tesseract executable plus its language-data directory."""

    executable: str
    tessdata_dir: str | None = None

    def __str__(self) -> str:
        return self.executable


@dataclass(frozen=True)
class OCRResult:
    """
    OCR output for a single page.

    confidence is the mean Tesseract word confidence on a 0-100 scale.
    0.0 means "no words were recognised", which is a legitimate outcome
    for a genuinely blank page — not an error.
    """

    text: str
    confidence: float
    word_count: int
    engine: str = "tesseract"

    @property
    def is_empty(self) -> bool:
        return self.word_count == 0

    @property
    def is_low_confidence(self) -> bool:
        """True when OCR ran but the result is probably not trustworthy."""
        return self.word_count > 0 and self.confidence < LOW_CONFIDENCE_THRESHOLD


# ──────────────────────────────────────────────────────────────────
# Discovery
# ──────────────────────────────────────────────────────────────────
# Discovery is cached: `shutil.which()` walks every PATH entry, and parser
# would otherwise do that once per page. Tests that monkeypatch the
# environment pass force_refresh=True.

_discovery_cache: dict[str, TesseractInstall | None] = {}
_version_logged: set[str] = set()


def _candidate_executables() -> list[str]:
    """Every place we look for the Tesseract binary, in priority order."""
    candidates: list[str] = []

    # 1. Explicit override always wins — lets a user point at a portable
    #    build that lives outside PATH (the only option on a locked-down
    #    machine where they cannot install system-wide).
    explicit = os.environ.get("TESSERACT_CMD", "").strip()
    if explicit:
        candidates.append(explicit)

    # 2. Anything on PATH.
    on_path = shutil.which("tesseract")
    if on_path:
        candidates.append(on_path)

    # 3. Well-known installer locations (Windows).
    for raw in _WINDOWS_TESSERACT_CANDIDATES:
        candidates.append(os.path.expandvars(raw))

    return candidates


def find_tesseract(force_refresh: bool = False) -> TesseractInstall | None:
    """
    Locate a working Tesseract installation.

    Returns None when Tesseract is not installed anywhere we know about —
    callers should treat that as "OCR is unavailable", not as an error.
    """
    tessdata_hint = os.environ.get("TESSDATA_PREFIX", "").strip()
    cache_key = f"{tessdata_hint}|{os.environ.get('TESSERACT_CMD', '')}"

    if not force_refresh and cache_key in _discovery_cache:
        return _discovery_cache[cache_key]

    found: TesseractInstall | None = None
    for candidate in _candidate_executables():
        if not candidate or not Path(candidate).is_file():
            continue
        tessdata = _resolve_tessdata_dir(Path(candidate), tessdata_hint)
        found = TesseractInstall(executable=candidate, tessdata_dir=tessdata)
        logger.info(
            "Tesseract found at %s (tessdata: %s)", candidate, tessdata or "default"
        )
        _log_version_once(found)
        break

    if found is None:
        logger.info(
            "Tesseract not found — pages without a text layer will stay empty. "
            "Install Tesseract (or set TESSERACT_CMD) to enable OCR."
        )

    _discovery_cache[cache_key] = found
    return found


def _log_version_once(install: TesseractInstall) -> None:
    """
    Log the engine version the first time a given binary is discovered.

    Version skew explains most "it works on my machine" OCR bug reports, so
    it belongs in the logs once per process — not once per page.
    """
    if install.executable in _version_logged:
        return
    _version_logged.add(install.executable)
    try:
        proc = subprocess.run(
            [install.executable, "--version"],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except Exception:  # noqa: BLE001 — version reporting must never break OCR
        logger.debug("Could not read the Tesseract version", exc_info=True)
        return

    output = (proc.stdout or proc.stderr).decode("utf-8", errors="replace").strip()
    first_line = output.splitlines()[0] if output else "version unknown"
    logger.info("Tesseract version: %s", first_line)


def _resolve_tessdata_dir(executable: Path, hint: str) -> str | None:
    """
    Find the tessdata folder for a given Tesseract build.

    Order matters: an explicit TESSDATA_PREFIX is the user's stated intent,
    so it beats auto-detection even if auto-detection finds something.
    """
    if hint:
        # TESSDATA_PREFIX may point at either the tessdata folder itself or
        # its parent; normalise so both spellings work.
        hinted = Path(hint)
        if (hinted / "eng.traineddata").is_file():
            return str(hinted)
        if (hinted / "tessdata" / "eng.traineddata").is_file():
            return str(hinted / "tessdata")
        return hint

    # Standard layout: <install>/tessdata next to the executable.
    sibling = executable.parent / "tessdata"
    if (sibling / "eng.traineddata").is_file():
        return str(sibling)

    return None


def is_ocr_available(force_refresh: bool = False) -> bool:
    """True when a usable Tesseract install can be found."""
    return find_tesseract(force_refresh=force_refresh) is not None


def ocr_available(force_refresh: bool = False) -> bool:
    """
    Public spelling used by the ingest layer and health checks.

    Same answer as is_ocr_available() — kept as a named function rather than
    an alias so documentation can point at one obvious entry point.
    """
    return is_ocr_available(force_refresh=force_refresh)


def ocr_availability_note() -> str:
    """Human-facing explanation used by the UI and by parser warnings."""
    install = find_tesseract()
    if install is None:
        return (
            "OCR is unavailable: Tesseract is not installed. "
            "Install it (https://github.com/UB-Mannheim/tesseract/wiki) or set "
            "TESSERACT_CMD to the tesseract executable, then re-upload."
        )
    return f"OCR ready via {install.executable}"


def require_tesseract() -> TesseractInstall:
    """Return the install or raise with actionable instructions."""
    install = find_tesseract()
    if install is None:
        raise OCRUnavailableError(ocr_availability_note())
    return install


# ──────────────────────────────────────────────────────────────────
# Page OCR
# ──────────────────────────────────────────────────────────────────


def ocr_page(
    page: fitz.Page,
    *,
    dpi: int = DEFAULT_OCR_DPI,
    language: str = DEFAULT_OCR_LANGUAGE,
    timeout: float = DEFAULT_OCR_TIMEOUT,
    install: TesseractInstall | None = None,
) -> OCRResult:
    """
    OCR a single PDF page into text plus confidence.

    Args:
        page: An opened PyMuPDF page (caller owns the document lifetime).
        dpi: Render resolution. Higher finds smaller text but costs more.
        language: Tesseract language code, e.g. "eng".
        timeout: Seconds before the Tesseract subprocess is killed.
        install: Pre-resolved install, to skip repeated discovery.

    Returns:
        OCRResult with reading-order text and mean word confidence.

    Raises:
        OCRUnavailableError: Tesseract is not installed.
        OCRError: Tesseract ran but produced nothing usable.
    """
    found = install or require_tesseract()

    # Render once. Every engine pass below reuses this single rendering, so
    # text and confidence are always derived from identical pixels.
    png_bytes = _render_page_png(page, dpi=dpi)

    # Primary pass — TSV gives text and per-word confidence in one call.
    tsv_text, confidence, _ = _tesseract_tsv(
        png_bytes, found, language=language, timeout=timeout
    )
    text = tsv_text
    engine = "tesseract-tsv"
    native_error: str | None = None

    # Fallback — if Tesseract's TSV produced nothing usable, ask PyMuPDF's
    # OCR bridge for a text layer before declaring the page blank.
    if not text:
        try:
            text = _text_via_pymupdf(page, found, dpi=dpi, language=language)
            if text:
                engine = "pymupdf+tesseract"
        except Exception as exc:  # noqa: BLE001 — fallback failed, page stays blank
            native_error = f"{type(exc).__name__}: {exc}"
            logger.debug("PyMuPDF OCR fallback failed: %s", native_error)

    cleaned = _normalise(text)

    if not cleaned and native_error:
        raise OCRError(f"OCR produced no text on this page ({native_error})")

    return OCRResult(
        text=cleaned,
        confidence=confidence,
        word_count=len(cleaned.split()),
        engine=engine,
    )


def _render_page_png(page: fitz.Page, *, dpi: int) -> bytes:
    """Render a page to PNG bytes at the requested resolution."""
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    try:
        return cast(bytes, pix.tobytes("png"))
    finally:
        # Free the rasterised page immediately — a 300 DPI A4 pixmap is ~34 MB
        # of uncompressed pixels, and only one page is ever in flight.
        del pix


def _text_via_pymupdf(
    page: fitz.Page,
    install: TesseractInstall,
    *,
    dpi: int,
    language: str,
) -> str:
    """
    Extract OCR text through PyMuPDF's Tesseract bridge.

    full=True is deliberate: these pages have no text layer worth keeping,
    so we want the whole page read by Tesseract rather than merged with
    whatever few characters the text layer happened to contain (which are
    often stray glyphs that would corrupt the reading order).
    """
    kwargs: dict[str, Any] = {
        "flags": 3,
        "language": language,
        "dpi": dpi,
        "full": True,
    }
    if install.tessdata_dir:
        kwargs["tessdata"] = install.tessdata_dir

    textpage = page.get_textpage_ocr(**kwargs)
    return cast(str, page.get_text("text", textpage=textpage, sort=True))


def _tesseract_tsv(
    png_bytes: bytes,
    install: TesseractInstall,
    *,
    language: str,
    timeout: float,
) -> tuple[str, float, int]:
    """
    Run Tesseract in TSV mode and return (reconstructed text, mean confidence, words).

    Tesseract's TSV is a flat table — one row per word, with the block /
    paragraph / line / word index in the first columns so reading order can
    be rebuilt exactly. The `conf` column is the per-word confidence (0-100,
    or -1 for structural rows that aren't words).

    Reading from stdin avoids a temp file per page, which matters when a
    scan has forty of them.
    """
    cmd = [install.executable, "stdin", "stdout", "-l", language, "--psm", "3"]
    if install.tessdata_dir:
        cmd += ["--tessdata-dir", install.tessdata_dir]
    cmd.append("tsv")

    try:
        proc = subprocess.run(
            cmd,
            input=png_bytes,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise OCRUnavailableError(
            f"Tesseract at '{install.executable}' could not be executed."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise OCRError(
            f"Tesseract timed out after {timeout:.0f}s on this page."
        ) from exc

    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise OCRError(f"Tesseract exited {proc.returncode}: {stderr[:300]}")

    output = proc.stdout.decode("utf-8", errors="replace")
    return _parse_tsv(output)


def _parse_tsv(output: str) -> tuple[str, float, int]:
    """
    Turn Tesseract TSV into (text, mean confidence, word count).

    The parser is tolerant on purpose: Tesseract versions differ slightly in
    column count and in whether they emit a trailing newline, and a crash
    here would take down ingestion of an otherwise fine contract.
    """
    lines_out: list[str] = []
    confidences: list[float] = []
    current_line_key: tuple[str, str, str, str] | None = None
    current_words: list[str] = []
    last_par_key: tuple[str, str] | None = None

    rows = output.splitlines()
    for row in rows[1:]:  # row 0 is the header
        cols = row.split("\t")
        if len(cols) < 12:
            continue

        level, block, par, line = cols[0], cols[2], cols[3], cols[4]
        conf_raw, word = cols[10], cols[11].strip()

        if level != "5" or not word:
            continue

        try:
            conf = float(conf_raw)
        except ValueError:
            continue

        if conf >= 0:
            confidences.append(conf)

        line_key = (block, par, line, "")
        par_key = (block, par)

        if current_line_key is not None and line_key != current_line_key:
            lines_out.append(" ".join(current_words))
            current_words = []
            # A new paragraph starts a new visual block of text.
            if par_key != last_par_key:
                lines_out.append("")

        current_line_key = line_key
        last_par_key = par_key
        current_words.append(word)

    if current_words:
        lines_out.append(" ".join(current_words))

    # Collapse the doubled blank lines the paragraph rule can emit.
    text = "\n".join(lines_out)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")

    word_count = len(" ".join(lines_out).split())
    confidence = round(statistics.fmean(confidences), 1) if confidences else 0.0
    return text.strip(), confidence, word_count


def _normalise(raw_text: str) -> str:
    """
    Same light cleanup parser._clean_text applies to native text, kept in
    sync deliberately: OCR output and text-layer output feed the same
    chunker regexes, so they must arrive in the same shape.
    """
    lines = [line.rstrip() for line in raw_text.splitlines()]
    text = "\n".join(lines)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


# ──────────────────────────────────────────────────────────────────
# Manual smoke test — run directly during development:
#   python src/pipeline/ocr.py path/to/scanned_contract.pdf
# ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if len(sys.argv) != 2:
        print("Usage: python src/pipeline/ocr.py <path_to_pdf>")
        sys.exit(1)

    if not is_ocr_available():
        print(ocr_availability_note())
        sys.exit(1)

    document = fitz.open(sys.argv[1])
    try:
        for index in range(document.page_count):
            result = ocr_page(document[index])
            print(
                f"page {index + 1}: {result.word_count:4d} words, "
                f"confidence {result.confidence:5.1f}, engine {result.engine}"
            )
            print(f"  {result.text[:160]!r}")
    finally:
        document.close()

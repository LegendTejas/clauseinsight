# ADR-004: OCR for Scanned PDFs

**Status:** Accepted
**Date:** November 2026
**Author:** Tejas T. P.
**Context:** ClauseInsight — Foundations of Applied Machine Learning Internship

---

## 1. Context

ClauseInsight's ingestion pipeline starts with a PDF text layer: PyMuPDF
extracts each page's text, the chunker splits it on clause boundaries, and
every citation downstream is a `(clause_id, page)` pair. A scanned contract
— a signed page photographed, a vendor agreement exported from a fax, an NDA
printed and re-scanned — has **no** text layer. Before this decision, such a
PDF parsed to zero words: nothing to chunk, nothing to embed, nothing to
cite. Roughly half of the real documents a legal-tool user has on hand are
scans, so this was not an edge case.

Three requirements shaped the decision:

1. Digital PDFs must behave exactly as before — no accuracy loss, no visible
   slowdown, no re-processing of text that is already perfect.
2. Mixed documents (typed pages with a scanned exhibit or signature page)
   must work per page, not all-or-nothing.
3. The pipeline downstream of parsing must not change at all: OCR output is
   ordinary page text and must flow through the same chunk → embed → store →
   retrieve → scan path.

A fourth, practical requirement: the tool runs on a free/student budget and
must also work on a laptop with no GPU.

---

## 2. Decision

### 2.1 Tesseract as the engine

Tesseract is used through PyMuPDF for rendering and a direct `tesseract`
subprocess call for recognition.

Alternatives considered:

| Option | Why not |
|---|---|
| PyMuPDF's built-in `Page.get_textpage_ocr()` | Kept as a fallback, but as the primary path it duplicated characters at word ends, dropped headings, and inserted a blank line between every line of body text — which made the chunker split one paragraph per line. |
| Cloud OCR (Google Vision, AWS Textract, Azure Document Intelligence) | Best raw accuracy on bad scans, but adds a paid API key, per-page billing, and a network round-trip per page to a project whose embeddings already depend on one paid API. Also ships contract text to a third party, which is a poor default for legal documents. |
| EasyOCR / PaddleOCR | Pure-Python and GPU-friendly, but pulls ~1 GB of torch — the same reason the local sentence-transformers fallback is commented out in `requirements.txt`. |
| Docling / unstructured | Excellent structure recovery, but a large dependency tree and a second opinion on chunking, which would compete with the project's own clause chunker. |

Tesseract is ~1 second per page on CPU, free, offline, and installable from
every package manager. For typed-but-scanned contracts (the common case) its
accuracy is good; the limitations section is explicit about where it is not.

### 2.2 Per-page hybrid, not all-or-nothing

The parser makes the decision **per page**: if a page's text layer yields at
least `OCR_MIN_TEXT_CHARS` (default 50) non-whitespace characters, those
characters are the page's content and Tesseract is never invoked. Only pages
below that floor are rendered and OCR'd.

Why a character floor rather than "is the page empty": scans frequently leak
a page number, a running header, or a single word into the text layer. Treating
"some text" as "usable text" would silently keep three characters of a
forty-line page. Why 50 rather than a word count: a page of real contract
prose has hundreds of characters, so the threshold only fires on genuinely
thin pages.

Consequence: a 40-page contract with two scanned pages costs two OCR calls.
Digital pages keep the exact glyphs the author intended, which matters for
clause numbering (`9.3` vs `9.8`) that citations depend on.

### 2.3 Confidence via Tesseract TSV

`pytesseract` and the CLI both expose per-word confidence only in TSV mode.
The OCR module runs Tesseract once in TSV mode and derives both outputs from
that single call:

- **Text** — rebuilt from Tesseract's block/paragraph/line/word indices, so
  reading order and paragraph breaks are preserved (unlike a flat string).
- **Confidence** — mean of the per-word `conf` column, ignoring the `-1`
  structural rows, on the 0–100 scale Tesseract already uses.

Confidence is stored **per page** (`PageContent.ocr_confidence`), propagated
to every chunk that spans the page (`Chunk.ocr_confidence`), carried into
ChromaDB metadata and the SQLite `chunks`/`ingestions` columns, and surfaced
as a warning when a page falls below `OCR_LOW_CONFIDENCE_THRESHOLD`
(default 70). A page-level score is the right granularity: a crisp typed page
1 next to a smudged faxed page 9 should not share one document-wide number.

### 2.4 The binary is a system package, installed on the host

`pytesseract` is a wrapper; the engine is a native binary and cannot be a pip
dependency. Therefore:

- Discovery goes through `shutil.which("tesseract")`, then well-known Windows
  install locations, with `TESSERACT_CMD` as an explicit override and
  `TESSDATA_PREFIX` for non-standard language-data layouts.
- The version is logged once per process, because version skew explains most
  "works on my machine" OCR reports.
- `ocr_available()` reports whether an engine was found, and its absence is a
  **warning, never an exception**: text-layer PDFs keep working, scanned pages
  stay empty, and the caller gets install instructions.
- The `Dockerfile` installs `tesseract-ocr` with `--no-install-recommends`
  and clears apt lists (Render builds from this image). CI does the same so
  real-OCR tests run instead of skipping.

---

## 3. Consequences

**Positive**

- Scanned and mixed PDFs ingest, chunk, embed and cite like any other
  contract; nothing downstream knows OCR happened except the metadata.
- Digital documents are untouched: same text, same page numbers, no OCR cost.
- Quality is measurable: low-confidence pages are named in the ingest
  warnings instead of being presented as trustworthy clause text.
- Zero cost, zero extra API keys, fully offline.

**Negative / accepted trade-offs**

- Tesseract is weak on handwriting, skewed photos, low-DPI scans, stamps and
  non-Latin scripts; those need a different engine (see §2.1).
- OCR is CPU-bound: ~1–2 s/page at 300 DPI. A 30-page scan is therefore tens of
  seconds, which is why OCR runs under a cap (`OCR_MAX_PAGES`, default 30) and
  behind the existing background-job UI.
- Page confidence is an average, so a page with one badly-read number can
  still score in the 80s. Confidence is a hint, not a guarantee.
- The scanner binary must exist in every environment. The Docker image
  installs it; on a bare server you install it yourself, or OCR degrades to
  a warning.

**Terminology**

`ocr_confidence = -1.0` in ChromaDB metadata means "not OCR" (Chroma cannot
store `None`); SQLite stores `NULL` for the same meaning, and `0.0` means OCR
ran and recognised nothing.

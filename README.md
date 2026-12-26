<div align="center">

<p>
  <img src="src/ui/title.svg" alt="ClauseInsight" width="900">
</p>

<h3>Upload a contract. Understand every clause. Know every risk.</h3>

<p><i>Your AI legal assistant — reads the fine print so you don't have to.</i></p>

<br>

[![CI](https://github.com/LegendTejas/ClauseInsight/actions/workflows/ci.yml/badge.svg)](https://github.com/LegendTejas/ClauseInsight/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.13+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Deploy](https://img.shields.io/badge/Deploy-Render-46E3B7?logo=render&logoColor=white)](https://render.com/)
[![OpenAI](https://img.shields.io/badge/OpenAI-412991?logo=openai&logoColor=white)](https://platform.openai.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-6851FB)](https://www.trychroma.com/)
[![MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/420%2B%20Tests-Passing-success)](tests/)

</div>

---

## ▶️ Demo

- **Live App**: [clauseinsight.onrender.com](https://clauseinsight.onrender.com/)
- **Video Walkthrough**: Coming soon

> Hosted on the Render free plan. The app sleeps after 15 minutes with no
> traffic, so the first visit can take about a minute. Uploaded contracts are
> cleared on restart or redeploy.

---

## 🧩 The Problem

People often sign contracts they don't fully understand. A fresh hire signs an employment agreement without noticing that Section 9.3 assigns every personal side-project to the company. A freelancer agrees to an NDA with a five-year non-compete buried on page 14. Nobody re-reads a thirty-page contract to check when the auto-renewal notice period expires.

The issue isn't carelessness — legal language is deliberately dense, contracts are long, and most people don't know what to look for.

**ClauseInsight** solves this by acting as your personal AI legal assistant. It reads the whole contract the moment it's uploaded: it flags risky clauses before you ask, extracts every deadline onto a timeline, backs its risk calls with real web sources, and answers plain-English questions with exact clause + page citations.

---

## ✨ What It Can Do

| | Feature | What it actually does |
|---|---|---|
| ⚡ | **Proactive Risk Scanner** | Classifies *every* clause as `HIGH` / `MEDIUM` / `LOW` risk against a 20-category legal taxonomy — before you've asked a single question. |
| 💬 | **Cited Q&A** | Ask plain-English questions, get answers grounded in the contract with exact clause + page citations. Two-stage retrieval: 15 candidates → MMR rerank (λ=0.7) → top-5. |
| ⚖️ | **Multi-Contract Reasoning** | Select more than one ingested contract and ask *"what's different about the termination clause?"* — retrieval runs across all selected documents at once. |
| 📅 | **Obligations & Deadlines** | Pulls every renewal date, notice period, termination window, and payment deadline into one sortable timeline, so nothing quietly expires. |
| 🌐 | **Web-Grounded Risk Validation** | For every `HIGH` and `MEDIUM` risk clause, searches the live web (DuckDuckGo, zero cost, no API key) for supporting sources — so a risk flag isn't just the model's opinion. |
| 🕒 | **Persistent Chat History** | Every Q&A session is saved to SQLite with an auto-generated title. Close the tab, come back tomorrow, pick up exactly where you left off. |
| 🔄 | **Self-Healing Vector Store** | A background thread reconciles SQLite and ChromaDB on startup — switch embedding models or lose your `data/chroma/` folder, and it quietly re-syncs. |
| 🔎 | **Scanned PDF Support (OCR)** | Pages with no text layer are rendered and read with Tesseract, so scanned contracts still get citations, risk levels, and deadlines. |
| 🎨 | **Browser Workspace** | Obsidian and lime interface for contract ingestion, cited Q&A, risk review, and obligation extraction. Each visitor can also paste their own OpenAI key. |

---

## 🖥️ See It In Action


```text
┌────────────────────────────────────────────────────────────────────┐
│ 1. Upload           2. Ask                 3. Get Flagged          │
│ ─────────           ──────                 ─────────────           │
│ Drop in a PDF  →    "What happens"    →    [HIGH RISK]             │
│ Parsed, chunked,    if I terminate         Section 9.3             │
│ embedded in         early?                Unlimited                │
│ seconds             Ref: Section 9.3      Indemnification          │
│                     p.12                 3 sources found online    │
└────────────────────────────────────────────────────────────────────┘
```

---

## 🏗️ Architecture

```mermaid
flowchart TD
    U(["👤 User"]) --> UI["🖥️ Browser Workspace<br/>Upload · Q&A · Risk Scanner · Obligations"]

    UI -->|PDF| PARSE["📄 Parser<br/>PyMuPDF · page-accurate text"]
    PARSE --> OCR["🔎 OCR<br/>Tesseract · scanned pages only"]
    OCR --> CHUNK["✂️ Chunker<br/>4 format strategies:<br/>section_n · bare_n · onenda_table · fallback_prose"]
    CHUNK --> EMBED["🧬 Embedder<br/>text-embedding-3-small · 1536-dim"]

    EMBED --> CHROMA[("ChromaDB<br/>vector store")]
    EMBED --> SQLITE[("SQLite<br/>chunks · sessions · metadata")]

    UI -->|question| RETRIEVE["🔍 Retriever<br/>15 candidates → MMR rerank → top-5"]
    RETRIEVE --> CHROMA
    RETRIEVE --> CTX["📦 Context Builder<br/>dedupe · token budget · citations"]
    CTX --> LLM_QA["🤖 GPT-4o-mini<br/>cited answer"]
    LLM_QA --> UI

    UI -->|"scan contract"| SCANNER["⚠️ Risk Scanner<br/>batched LLM calls · 20 categories"]
    SCANNER --> LLM_RISK["🤖 GPT-4o-mini<br/>HIGH/MEDIUM/LOW + reason"]
    SCANNER -->|flagged clauses| GROUND["🌐 Web Grounding<br/>DuckDuckGo · free · zero-key"]

    UI -->|"extract"| OBLIG["📅 Obligation Extractor<br/>renewal · notice · payment deadlines"]
    OBLIG --> LLM_OBLIG["🤖 GPT-4o-mini<br/>structured JSON"]

    SQLITE --> CHAT["🕒 Chat Sessions<br/>save · list · load · delete"]
    CHAT --> UI

    BG["🔄 Background Sync Thread"] -.->|on startup| SQLITE
    BG -.-> CHROMA

    classDef ui fill:#e0e7ff,stroke:#3730a3,color:#000
    classDef pipe fill:#ccfbf1,stroke:#0d9488,color:#000
    classDef store fill:#dcfce7,stroke:#15803d,color:#000
    classDef risk fill:#fee2e2,stroke:#b91c1c,color:#000
    classDef ext fill:#e2e8f0,stroke:#475569,color:#000

    class UI ui
    class PARSE,OCR,CHUNK,EMBED,RETRIEVE,CTX pipe
    class CHROMA,SQLITE store
    class SCANNER,GROUND,OBLIG risk
    class LLM_QA,LLM_RISK,LLM_OBLIG ext
```

An architecture diagram can also be found in **[​docs/architecture_clauseinsight.pdf](​docs/architecture_clauseinsight.pdf)**

---

## 🛠️ Tech Stack

| Layer | Choice | Why |
|---|---|---|
| **PDF Parsing** | PyMuPDF (`fitz`) | Fast, reliable, returns exact page numbers for real citations. |
| **OCR** | Tesseract (`pytesseract` / CLI) | Free, offline, CPU-only — recovers scanned pages without shipping contracts to a cloud OCR API. |
| **Chunking** | Custom Python, 4 strategies | Legal contracts have natural section headers — splitting on them beats arbitrary character counts. |
| **Embeddings** | OpenAI `text-embedding-3-small` | 1536-dim, strong semantic quality on dense legal text. |
| **Vector Store** | ChromaDB | Zero-config, fully local, perfect for a single-machine deployment. |
| **Relational DB** | SQLite (WAL mode) | Thread-safe local storage for chunks, metadata, and chat sessions. |
| **LLM** | OpenAI `gpt-4o-mini` | Reliable structured JSON output at a good speed/cost balance. |
| **Web Search** | DuckDuckGo via `ddgs` | Grounds risk flags in real sources — free, no API key, no signup. |
| **Frontend** | HTML, CSS, and JavaScript served by the Python application | Browser-native interactions with no frontend build step. |
| **Hosting** | Render (Docker, free plan) | Runs the Python server and Tesseract in one container; auto-deploys on every push to `main`. |

---

## 📁 Project Structure

```text
ClauseInsight/
│
├── src/
│   ├── pipeline/              # Ingestion: parse → chunk → embed
│   │   ├── parser.py              PDF text + page extraction (PyMuPDF)
│   │   ├── ocr.py                 Tesseract OCR for pages with no text layer
│   │   ├── chunker.py             Clause-aware chunking, 4 format strategies
│   │   └── embedder.py            Embeddings + idempotent upsert + background sync
│   │
│   ├── retrieval/              # Search + context assembly
│   │   ├── retriever.py           Vector search + MMR reranking
│   │   └── context_builder.py     Dedup, token budget, citation formatting
│   │
│   ├── risk/                   # Risk classification + validation
│   │   ├── scanner.py             Batched LLM clause classification
│   │   ├── risk_labels.py         RiskLevel / ClauseCategory taxonomy
│   │   └── web_grounding.py       Free DuckDuckGo grounding for flagged clauses
│   │
│   ├── obligations/             # Deadline extraction
│   │   ├── extractor.py           Batched LLM obligation/deadline extraction
│   │   └── obligation_labels.py   ObligationType taxonomy + data schema
│   │
│   ├── web/                    # Browser application and JSON API
│   │   ├── server.py               HTTP server, jobs, upload and PDF endpoints
│   │   ├── qa.py                   Cited Q&A with the OpenAI model
│   │   ├── pdf_view.py             Renders PDF pages with clause highlights
│   │   └── static/                 index.html, app.js, styles.css, other pages, vendor/
│   └── utils/
│       ├── store.py                ChromaDB + SQLite connection helpers
│       ├── api_key.py              Per-request OpenAI key override
│       └── logger.py               Centralised logging
├── docs/                       # Architecture notes and ADRs (docs/adr/)
├── data/                           Local storage (created at runtime, gitignored)
│   ├── chroma/                     Vector database storage
│   ├── uploads/                    Uploaded PDFs for the viewer
│   └── metadata.db                 SQLite metadata
├── tests/                      # 420+ tests, mirrors src/ structure
├── legal_contracts/            # Sample contracts for dev/testing
├── .github/workflows/ci.yml    # Lint + typecheck + test on every push
├── Dockerfile                  # Python 3.13-slim + Tesseract, runs the web server
├── render.yaml                 # Render Blueprint: free Docker web service
├── requirements.txt / pyproject.toml
└── README.md
```

---

## 🚀 Quickstart

### Prerequisites
- Python 3.13+
- Git
- An OpenAI API key → [platform.openai.com](https://platform.openai.com/)
- *(Optional)* **Tesseract OCR** — only needed for scanned / image-only PDFs
  (see [OCR for scanned PDFs](#-ocr-for-scanned-pdfs-pymupdf--tesseract)).
  Without it the app still works for PDFs that already contain a text layer.

### Setup

```bash
# 1. Clone
git clone https://github.com/LegendTejas/ClauseInsight.git
cd ClauseInsight

# 2. Virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install
pip install -r requirements.txt

# 4. Configure
echo "OPENAI_API_KEY=your_api_key_here" > .env
```

You can also skip local setup and use the live app at
[clauseinsight.onrender.com](https://clauseinsight.onrender.com/).

### Run

```bash
python -m src.web.server
```

Open http://127.0.0.1:8765 in your browser. The browser workspace supports PDF
ingestion, multi-contract Q&A with citations, risk scanning, obligation and
deadline extraction, contract selection, and removal. Configure `OPENAI_API_KEY`
in `.env` before running analysis features. For scanned PDFs, install
Tesseract as shown below (the Docker image already includes it).

### Test

```bash
pytest -m "not integration"     # unit tests only, no API calls
pytest                          # everything, including live OpenAI calls
```

There are 424 tests in total. 393 run offline with mocked API calls; 31 are
integration tests that need a real `OPENAI_API_KEY`.

---

## 🔍 OCR for scanned PDFs (PyMuPDF + Tesseract)

Plenty of real contracts are scans — a signed page photographed, a vendor
agreement exported from a fax, an NDA printed and re-scanned. Those PDFs have
no text layer, so without OCR they parse to zero words and produce nothing to
cite. ClauseInsight runs OCR **per page**, only where it is needed.

### How hybrid mode works

```text
for each PDF page:
    text = PyMuPDF text layer
    if len(non-whitespace chars) >= OCR_MIN_TEXT_CHARS (50):
        use this text                  # digital page, Tesseract never runs
    else:
        render the page at OCR_DPI     # 300 by default, one page at a time
        run Tesseract in TSV mode  ->  text + mean word confidence (0-100)
        record source="ocr" and ocr_confidence for that page
```

The recovered text then flows through the **same** chunk to embed to store to
retrieve to scan pipeline as any other page, so citations, risk levels and
obligations work unchanged. Page numbers are preserved, which is what keeps
`p. 12` honest. Because the decision is per page, a partly-scanned contract
keeps lossless text where it exists and only pays OCR cost where it must.

Each OCR'd page keeps its own confidence, which travels into chunk metadata and
the ingest report: pages landing below `OCR_LOW_CONFIDENCE_THRESHOLD` (70) are
named in a warning, because OCR can confidently misread `9.3` as `9.8`.

### Install Tesseract

Tesseract is a **system binary**, not a pip package.

```bash
# Windows: install the UB-Mannheim build, then add it to PATH or point at it
# https://github.com/UB-Mannheim/tesseract/wiki
set TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe

# macOS
brew install tesseract            # extra languages: brew install tesseract-lang

# Debian / Ubuntu
sudo apt-get update && sudo apt-get install -y --no-install-recommends tesseract-ocr
```

Check it with `tesseract --version`. The app logs the detected version once at
startup and exposes `ocr_available()` for a health check. If Tesseract is
missing, nothing breaks: digital PDFs parse exactly as before, scanned pages
stay empty, and the ingest result carries an actionable warning (install
Tesseract, or set `TESSERACT_CMD`).

### Configuration

All OCR tunables are read from the environment (see [`.env.example`](.env.example)):

| Variable | Default | What it does |
|---|---|---|
| `OCR_ENABLED` | `1` | `0` disables OCR process-wide. |
| `OCR_DPI` | `300` | Rasterisation resolution. Higher finds smaller text, costs more time. |
| `OCR_LANGUAGE` | `eng` | Tesseract language pack, e.g. `eng+deu`. |
| `OCR_MIN_TEXT_CHARS` | `50` | Below this many non-whitespace characters a page counts as scanned. |
| `OCR_LOW_CONFIDENCE_THRESHOLD` | `70` | Pages scoring under this are reported as low confidence. |
| `OCR_MAX_PAGES` | `30` | Hard cap on pages OCR'd per document, with a warning when hit. |
| `OCR_TIMEOUT` | `180` | Per-page Tesseract timeout, in seconds. |
| `TESSERACT_CMD` | unset | Explicit path to the binary, the usual fix on Windows. |
| `TESSDATA_PREFIX` | unset | Language-data directory for non-standard installs. |

### OCR limitations

- **Handwriting**: Tesseract is a print recogniser; signatures and handwritten
  amendments will not come through.
- **Poor scans**: skewed photos, stamps, low-DPI faxes and smudges reduce
  accuracy. Watch the confidence warning rather than trusting the text blindly.
- **Non-English**: works, but each language needs its pack installed
  (`apt-get install tesseract-ocr-deu`, `brew install tesseract-lang`).
- **Speed**: roughly 1-2 s per page at 300 DPI on CPU, hence the page cap and
  the background-job UI.

---

## 🚢 Deployment

The app is a standard-library HTTP server (`python -m src.web.server`) that
reads `HOST` and `PORT` from the environment. The `Dockerfile` installs
Python 3.13 and Tesseract, so scanned-PDF OCR works on the host.
The `render.yaml` blueprint deploys it as a free Render web service.

### Live deployment

The app is live at **https://clauseinsight.onrender.com/** on the Render free
plan (Singapore region, Docker runtime). Render redeploys automatically on
every push to `main`. You can also start a deploy by hand: open the service in
the Render dashboard and click **Manual Deploy > Deploy latest commit**.

Visitors can paste their own OpenAI key in the app. If they do not, the app
uses the service's `OPENAI_API_KEY`, so give that key a spending limit.

### Deploy your own copy on Render (free plan, Docker)

1. Fork or push this repo to GitHub.
2. In the Render dashboard choose **New > Blueprint** and pick the repo.
   Render reads `render.yaml` and creates the `clauseinsight` web service.
3. When asked, enter `OPENAI_API_KEY`. Do not upload the local `.env` file.
4. Click **Apply**. The first build takes a few minutes.
5. Open the service URL, for example `https://clauseinsight.onrender.com`.

Or create it by hand: **New > Web Service**, runtime **Docker**, root
directory empty, Dockerfile path `./Dockerfile`, health check path `/`,
and set the env vars below.

Render's free plan gives 512 MB RAM, 0.1 CPU, sleeps after 15 minutes
without traffic, and has **no persistent disk**. `data/` (ChromaDB, SQLite,
uploaded PDFs) resets on every restart or deploy, so re-upload contracts
after a cold start. Slow first request after sleep is normal.

### Run the image locally

```bash
docker build -t clauseinsight .
docker run --rm -p 10000:10000 --env-file .env clauseinsight
```

Open http://127.0.0.1:10000. The image listens on `0.0.0.0:10000`;
`.dockerignore` keeps `.env`, `data/`, tests and sample PDFs out of the build.

### Environment variables

| Variable | Required | Notes |
|---|---|---|
| `OPENAI_API_KEY` | yes | Embeddings, Q&A, risk scanning. Never commit it. |
| `PORT` | no | Default `8765` locally; the Docker image and Render use `10000`. |
| `HOST` | no | Default `127.0.0.1`; the Docker image and Render use `0.0.0.0`. |
| `MAX_UPLOAD_MB` | no | Upload guard, default `50`. |
| `TESSERACT_CMD` / `OCR_*` | no | See the configuration table above. |

Copy [`.env.example`](.env.example) to `.env` for local runs; on a platform,
set the same keys as secrets or environment variables.

### Storage is ephemeral on free hosts

ChromaDB (`data/chroma/`) and SQLite (`data/metadata.db`) live on the local
filesystem. Render's free plan has an ephemeral disk, so **ingested contracts
disappear on restart or redeploy**: re-ingest after a cold start. OCR itself
needs no temporary files: pages are rendered and recognised in memory, one
at a time.

### Post-deploy checklist

1. Open the app (`https://clauseinsight.onrender.com/`). After a sleep, the
   first load can take about a minute.
2. Ingest a **scanned** (image-only) PDF, for example a typed contract
   photographed or re-exported as page images.
3. Confirm the ingest result reports pages OCR'd and an average confidence,
   with no "Tesseract is not installed" warning.
4. Ask a question and run a risk scan on that contract; check the citations
   point at the right page numbers.
5. Ingest a normal digital PDF and confirm no OCR ran (text layer untouched).

---

## 📜 Architecture Decision Records

Key technical trade-offs are documented in [`docs/adr/`](docs/adr/):

- **[ADR-001](docs/adr/ADR-001-chromadb.md)** — Why ChromaDB over other vector stores
- **[ADR-002](docs/adr/ADR-002-clause-chunking.md)** — Clause-aware chunking strategy
- **[ADR-003](docs/adr/ADR-003-llm-choice.md)** — Choice of LLM provider
- **[ADR-004](docs/adr/ADR-004-ocr.md)** — OCR for scanned PDFs (Tesseract, per-page hybrid)

---

## 🧪 Testing

- **420+ tests** (424 total): 393 offline unit tests and 31 live integration tests
- Unit tests run with mocked LLM/search calls — fast, free, run in CI on every push
- Integration tests (`pytest -m integration`) hit the real OpenAI API and are run manually
- CI runs ruff, black, pyright (non-blocking), unit tests per module, and a coverage floor of 55% via GitHub Actions

---

## 🎯 Mini-Extensions

Beyond the core parse → embed → retrieve → cite pipeline, ClauseInsight ships three standalone extensions:

1. **Multi-Contract Reasoning** — select multiple ingested contracts in the Q&A page and ask cross-document questions; retrieval runs against all of them at once.
2. **Obligations & Deadlines Extractor** — a second LLM pass, independent of the risk scanner, that turns buried dates into a sortable action list.
3. **Web-Grounded Risk Validation** — every flagged clause gets checked against live web sources, so "this looks risky" comes with receipts.

---

## ⚠️ Known Limitations

- **Scanned PDFs**: OCR runs per page via Tesseract, only on pages whose text layer yields fewer than `OCR_MIN_TEXT_CHARS` characters — text-layer pages are never re-OCR'd, so a partly-scanned contract keeps lossless text where it exists. OCR needs Tesseract installed; without it, image-only pages are reported as unscannable rather than silently returning nothing. Each OCR'd page records a mean word confidence, carried into chunk metadata and the ingest report, and pages below 70% are flagged — because OCR can misread a clause number or a figure while still returning plausible prose. Handwriting and badly skewed photos remain out of scope; see [ADR-004](docs/adr/ADR-004-ocr.md).
- **Non-standard formatting**: contracts without numbered section headers fall back to paragraph-splitting, which can reduce citation precision slightly.
- **Large contracts take longer**: a 100-page contract means a lot of batched LLM calls — scanning is safely rate-limited, so expect it to take longer, not to fail.
- **Free hosting limits**: on the Render free plan, the app sleeps after 15 minutes without traffic, and `data/` resets on every restart or redeploy, so uploaded contracts must be added again after a cold start.
---

## 📄 License & Acknowledgements

- **License**: MIT — see [LICENSE](LICENSE)
- **Acknowledgements**: Developed as part of the 2nd Year B.Tech CSE-AIDE Summer Internship (2026).

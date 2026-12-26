# ClauseInsight — System Architecture

ClauseInsight serves a browser workspace and JSON API from the Python application. The browser uses native HTML, CSS, and JavaScript; the legal document pipeline remains in Python.

```mermaid
flowchart TD
    USER[User's browser] --> WEB[Browser workspace<br>src/web/static]
    WEB --> API[Local HTTP server + JSON API<br>src/web/server.py]
    API --> PARSE[PDF parsing<br>src/pipeline/parser.py]
    PARSE --> OCR[Scanned-page OCR<br>src/pipeline/ocr.py]
    OCR --> CHUNK[Clause detection<br>src/pipeline/chunker.py]
    CHUNK --> EMBED[Embedding + persistence<br>src/pipeline/embedder.py]
    EMBED --> CHROMA[(ChromaDB)]
    EMBED --> SQLITE[(SQLite metadata + clause text)]
    API --> RETRIEVE[Clause retrieval + citations]
    RETRIEVE --> CHROMA
    RETRIEVE --> SQLITE
    API --> RISK[Risk scanner]
    API --> OBLIGATIONS[Obligation extractor]
    API --> LLM[OpenAI API]
    RISK --> SQLITE
    OBLIGATIONS --> SQLITE
    RETRIEVE --> LLM
```

## Browser workflows

- Upload and index PDF contracts, including text extraction and available OCR.
- Search one or multiple contracts with Q&A answers tied to retrieved clauses and page citations.
- Scan a contract for risk levels, plain-English reasons, and recommended actions.
- Extract obligations, renewal terms, notice periods, and deadlines.
- Select or remove contracts in the shared local library.

## Storage and runtime

The Python server uses the standard library HTTP server, so the browser workspace does not require Streamlit or a frontend build system. ChromaDB stores vectors; SQLite stores source text, clause metadata, and chat sessions. OpenAI powers embeddings and analysis and requires `OPENAI_API_KEY` in `.env` or as an environment variable on the host. A visitor can also send their own key from the browser, and the server uses it for that request only.

The app runs on Render as a Docker web service (`render.yaml`, free plan) at `https://clauseinsight.onrender.com/`. The image includes Tesseract for OCR. On the free plan the disk is temporary, so `data/` resets on restart or redeploy, and the service sleeps after 15 minutes with no traffic.

Start the local application with:

```bash
python -m src.web.server
```

Then open `http://127.0.0.1:8765`.

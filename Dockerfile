# ClauseInsight — container image for Render (Docker runtime).
#
# Tesseract is a system program, not a pip package, so it is installed here.
# The app listens on HOST=0.0.0.0 and the port in PORT (Render uses 10000).
#
# Build:  docker build -t clauseinsight .
# Run:    docker run --rm -p 10000:10000 --env-file .env clauseinsight
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=10000

# OCR engine for scanned PDF pages (pytesseract only wraps it).
# Clear the apt lists afterwards so the image stays small.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Runtime data (ChromaDB, SQLite, uploaded PDFs) lives on the container disk.
# On Render's free plan this disk is temporary and resets on every restart.
RUN mkdir -p data/uploads

EXPOSE 10000

CMD ["python", "-m", "src.web.server"]

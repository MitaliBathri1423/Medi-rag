
#!/usr/bin/env bash
set -e

echo "Checking ChromaDB persistent storage..."

CHROMA_PATH="${CHROMA_PATH:-/var/data/chromadb}"

if [ ! -f "$CHROMA_PATH/chroma.sqlite3" ]; then
    echo "Initializing ChromaDB from repository..."

    mkdir -p "$CHROMA_PATH"

    cp -a backend/chromadb/. "$CHROMA_PATH/"
else
    echo "Existing persistent ChromaDB found."
fi

echo "Starting FastAPI..."

cd backend

exec uvicorn main:app --host 0.0.0.0 --port "${PORT:-10000}"

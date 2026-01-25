#!/bin/bash
set -e

cd "$(dirname "$0")/.."

export DB_BACKEND=${DB_BACKEND:-mcp}
export EMBEDDINGS_BACKEND=${EMBEDDINGS_BACKEND:-mcp}

echo "Running ingestion with MCP backends..."
echo "  DB_BACKEND=$DB_BACKEND"
echo "  EMBEDDINGS_BACKEND=$EMBEDDINGS_BACKEND"
echo ""

python -m data.ingest.ingest_reactome "$@"

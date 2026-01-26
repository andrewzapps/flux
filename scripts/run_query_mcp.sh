#!/bin/bash
set -e

cd "$(dirname "$0")/.."

export DB_BACKEND=${DB_BACKEND:-mcp}
export EMBEDDINGS_BACKEND=${EMBEDDINGS_BACKEND:-mcp}
export LLM_BACKEND=${LLM_BACKEND:-mcp}

echo "Running query with MCP backends..."
echo "  DB_BACKEND=$DB_BACKEND"
echo "  EMBEDDINGS_BACKEND=$EMBEDDINGS_BACKEND"
echo "  LLM_BACKEND=$LLM_BACKEND"
echo ""

python tests/agent/answer.py

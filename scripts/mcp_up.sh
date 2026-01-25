#!/bin/bash
set -e

cd "$(dirname "$0")/.."

echo "Starting MCP infrastructure..."
docker-compose -f config/docker-compose.mcp.yml up -d

echo "Waiting for services to be ready..."
sleep 5

echo "Checking PostgreSQL..."
docker exec misky_postgres pg_isready -U misky || echo "PostgreSQL not ready yet"

echo "Checking Redis..."
docker exec misky_redis redis-cli ping || echo "Redis not ready yet"

echo "Building SwiftOpenAI MCP (this may take a few minutes)..."
docker-compose -f config/docker-compose.mcp.yml build swift-openai-mcp || echo "SwiftOpenAI MCP build failed - check Swift installation"

echo "Starting SwiftOpenAI MCP..."
docker-compose -f config/docker-compose.mcp.yml up -d swift-openai-mcp || echo "SwiftOpenAI MCP start failed"

echo ""
echo "MCP infrastructure started!"
echo "Note: pg-mcp-server runs via npx when DB_BACKEND=mcp"
echo "SwiftOpenAI MCP is running in Docker container"
echo "See docs/mcp_integration.md for details."

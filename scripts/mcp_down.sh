#!/bin/bash
set -e

cd "$(dirname "$0")/.."

echo "Stopping MCP infrastructure..."
docker-compose -f config/docker-compose.mcp.yml down

echo "MCP infrastructure stopped!"

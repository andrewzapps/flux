# Misky

A corrective RAG agent for biological pathway Q&A, powered by LangGraph.

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

---

## Overview

Misky is a Retrieval-Augmented Generation (RAG) system designed for answering questions about biological pathways. It ingests data from Reactome, KEGG, and OpenAlex into a hybrid retrieval system combining PostgreSQL vector search with Neo4j knowledge graphs with redis caching for faster queries.

### Key Features

- **Corrective RAG** — Judges retrieval quality and re-retrieves if needed
- **Hybrid Search** — Combines dense vectors, BM25 keywords, and cross-encoder reranking
- **Knowledge Graph** — Neo4j integration for pathway relationships
- **Semantic Caching** — Redis-backed caching for embeddings and answers
- **Structured Output** — JSON responses with citations and confidence scores

---

## Architecture

![RAG Pipeline](graph.png)

The pipeline follows a corrective RAG pattern:

1. **Query Enhancement** — Compresses or expands queries based on complexity
2. **Parallel Retrieval** — Searches both PostgreSQL (documents) and Neo4j (pathways)
3. **Quality Judge** — LLM evaluates if retrieved documents answer the question
4. **Re-retrieval Loop** — Generates subqueries and re-searches if quality is poor
5. **Answer Generation** — Synthesizes final answer with citations

---

## Quick Start

### Prerequisites

- Python 3.10+
- Docker (for PostgreSQL, Redis, Neo4j)
- OpenAI API key

### Setup

```bash
# Clone and setup
git clone https://github.com/andrewzapps/misky.git
cd misky
python -m venv venv
source venv/bin/activate
pip install -e .

# Configure environment
cp config/env.example .env
# Edit .env and add your MCP_OPENAI_API_KEY

# Start services
docker compose -f config/docker-compose.mcp.yml up -d

# Run the agent
python scripts/ask_question.py
```

### Example

```
Q: How does the PI3K-AKT pathway regulate cell survival?

============================================================
ANSWER
============================================================

The PI3K-AKT signaling pathway regulates cell survival through 
multiple mechanisms:

- AKT phosphorylates and inactivates pro-apoptotic proteins (BAD, BAX)
- Activates NF-κB which promotes survival gene expression
- Inhibits FOXO transcription factors that drive apoptosis
- Promotes cell cycle progression via cyclin D1

----------------------------------------
Citations:
  [D1] reactome
  [D3] reactome

[85% confidence | good | 3.2s]
```

---

## Project Structure

```
misky/
├── src/core/
│   ├── orchestration/     # LangGraph pipeline
│   │   ├── graph.py       # Main workflow
│   │   ├── nodes.py       # Pipeline steps
│   │   ├── edges.py       # Conditional routing
│   │   └── state.py       # State management
│   ├── retrieval/         # Search components
│   │   ├── search/        # Hybrid retriever + reranker
│   │   └── query_ingestion/  # Query preprocessing
│   ├── generation/        # Answer synthesis
│   ├── crag/              # Judge + subquery generation
│   ├── providers/         # DB/LLM clients
│   └── cache/             # Redis caching
├── data/
│   ├── ingest/            # Data ingestion pipelines
│   └── processed/         # Chunked documents
├── scripts/
│   ├── ask_question.py    # Interactive CLI
│   └── visualize_graph.py # Generate pipeline diagram
└── config/
    └── docker-compose.mcp.yml
```

---

## Caching with Redis

Misky uses Redis for multi-layer semantic caching to reduce latency and API costs:

| Cache Layer | TTL | Purpose |
|-------------|-----|---------|
| **Embeddings** | 7 days | Query vectors are expensive to compute |
| **Retrieval** | 1 hour | Document rankings for similar queries |
| **Rerank Scores** | 1 hour | Cross-encoder results |
| **Semantic Answers** | 30 days | Full answers for semantically similar questions |

The semantic answer cache uses cosine similarity (threshold 0.95) to match new queries against cached answers, so slight rephrasing still hits the cache.

```python
# Cache is automatic, but can be disabled per-query
from core.cache import RAGCache
cache = RAGCache()
cache.get_semantic_answer(query_embedding)  # Returns cached answer if similar query exists
```

---

## Data Sources

| Source | Type | Content |
|--------|------|---------|
| [Reactome](https://reactome.org/) | Pathways | Biological pathway descriptions and relationships |
| [KEGG](https://www.kegg.jp/) | Pathways | Metabolic and signaling pathway data |
| [OpenAlex](https://openalex.org/) | Papers | Academic literature abstracts |

---

## Configuration

Key environment variables in `.env`:

```bash
# Required
MCP_OPENAI_API_KEY=sk-proj-...

# Models (defaults shown)
MCP_CHAT_MODEL=gpt-4o-mini
MCP_EMBEDDING_MODEL=text-embedding-3-small

# Services
POSTGRES_HOST=localhost
REDIS_HOST=localhost
NEO4J_URI=bolt://localhost:7687
```

---

## License

MIT

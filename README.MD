# misky

a corrective RAG agent for biological pathway Q&A, powered by LangGraph.

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)


## overview

misky is a retrieval-augmented generation (RAG) system designed for answering questions about biological pathways. It ingests data from Reactome, KEGG, and OpenAlex into a hybrid retrieval system combining PostgreSQL vector search with Neo4j knowledge graphs with redis caching for faster queries.

-corrective rag: judge(llm) determines the quality of the retrieved documents and re-retrieves if needed

-hybrid search: combines dense vectors and bm25 keyword search, rereanked by cross encoder

-knowledge graph: neo4j graph for pathway relationships, about 15k nodes and 40k relationships

-caching: redis caching for embedding, retreival, reranking, answers, etc. redis caching allows for faster queries as query vectors and embeddings are expensive and take time to compute. answers are also cached to answer similar quesitons.

-structured output: generation is enforced by a structred json which includes scores, citation, response time, etc


## architecture

![RAG Pipeline](graph.png)




### prerequisites

- python 3.10+
- docker (for PostgreSQL, Redis, Neo4j)
- openAI API key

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

### example query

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


-caching
semantic answer cache uses cosine similarity (threshold 0.95) to match new queries against cached answers, so slight rephrasing still hits the cache

```python
# Cache is automatic, but can be disabled per-query
from core.cache import RAGCache
cache = RAGCache()
cache.get_semantic_answer(query_embedding)  # Returns cached answer if similar query exists
```


## data sources

Reactome(https://reactome.org/) contains pathways, biological pathway descriptions and relationships

KEGG(https://www.kegg.jp/) pathways, metabolic and signaling pathway data

OpenAlex(https://openalex.org/) papers, academic literature abstracts 



## configuration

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



## license

MIT

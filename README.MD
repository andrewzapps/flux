# Misky

a knowledge ingestion and retrieval system for biological pathways, designed to ingest Reactome pathways into a PostgreSQL database with redis caching for fast queries

-adaptive rag
-corrective rag
-local persistant memory
-multiagent

-note sources are limited for retrieval because semantically embedding each sentence locally takes up a lot of compute and time


 Project Structure

```
misky/
├── data/
│   ├── pathways/          # Source pathway files
│   ├── raw/               # Raw API responses (JSON)
│   └── processed/         # Normalized documents and chunks (JSONL)
├── db/
│   └── init.sql           # Database schema initialization
├── src/
│   └── ingest/            # Ingestion pipeline modules
│       ├── ingest_reactome.py      # Main orchestration script
│       ├── reactome_parser.py      # Parses pathway files
│       ├── pathway_selector.py     # Selects important pathways
│       ├── reactome_api.py          # Reactome API client
│       ├── document_normalizer.py  # Normalizes and chunks documents
│       ├── db_loader.py             # Loads documents to DB
│       ├── chunk_loader.py          # Loads chunks with embeddings
│       └── keywords.json            # Priority keywords for selection
├── docker-compose.yml     # PostgreSQL with pgvector
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## Performance Notes



## License


## Contributing



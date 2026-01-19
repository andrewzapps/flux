import json
import os
from pathlib import Path
from typing import List, Dict
import psycopg2
from psycopg2.extras import execute_values


def get_db_connection():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        database=os.getenv("POSTGRES_DB", "misky"),
        user=os.getenv("POSTGRES_USER", "misky"),
        password=os.getenv("POSTGRES_PASSWORD", "misky")
    )


def get_document_id_by_external_id(cur, source: str, external_id: str) -> int:
    cur.execute(
        "SELECT id FROM documents WHERE source = %s AND external_id = %s",
        (source, external_id)
    )
    result = cur.fetchone()
    return result[0] if result else None


def generate_embeddings(texts: List[str]) -> List[List[float]]:
    try:
        from langchain_ollama import OllamaEmbeddings
        
        embeddings_model = OllamaEmbeddings(model="mistral:7b")
        embeddings = embeddings_model.embed_documents(texts)
        return embeddings
    except Exception as e:
        raise ValueError(f"Error generating embeddings with Ollama: {e}. Make sure Ollama is running and mistral:7b is available.")


def load_chunks(chunks_file: Path, batch_size: int = 100, generate_embeddings_flag: bool = True) -> tuple:
    conn = get_db_connection()
    cur = conn.cursor()
    
    inserted = 0
    skipped = 0
    batch = []
    
    with open(chunks_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            try:
                chunk = json.loads(line)
                batch.append(chunk)
                
                if len(batch) >= batch_size:
                    count, skip_count = _insert_chunk_batch(cur, conn, batch, generate_embeddings_flag)
                    inserted += count
                    skipped += skip_count
                    batch = []
            except Exception as e:
                print(f"Error parsing chunk: {e}")
                continue
    
    if batch:
        count, skip_count = _insert_chunk_batch(cur, conn, batch, generate_embeddings_flag)
        inserted += count
        skipped += skip_count
    
    cur.close()
    conn.close()
    
    return inserted, skipped


def _insert_chunk_batch(cur, conn, batch: List[Dict], generate_embeddings: bool) -> tuple:
    values = []
    
    for chunk in batch:
        source = chunk.get("metadata", {}).get("source", "reactome")
        external_id = chunk.get("metadata", {}).get("external_id", "")
        
        document_id = get_document_id_by_external_id(cur, source, external_id)
        if document_id is None:
            print(f"Warning: Document not found for {source}:{external_id}, skipping chunk")
            continue
        
        chunk_index = chunk.get("chunk_index")
        content = chunk.get("content", "")
        metadata = json.dumps(chunk.get("metadata", {}))
        
        embedding = None
        if generate_embeddings:
            try:
                embeddings = generate_embeddings([content])
                if embeddings:
                    embedding = embeddings[0]
            except Exception as e:
                print(f"Error generating embedding for chunk {chunk_index}: {e}")
                continue
        
        values.append((
            document_id,
            chunk_index,
            content,
            json.dumps(embedding) if embedding else None,
            metadata
        ))
    
    if not values:
        return 0, len(batch)
    
    insert_query = """
        INSERT INTO chunks (document_id, chunk_index, content, embedding, metadata)
        VALUES %s
        ON CONFLICT (document_id, chunk_index) DO UPDATE SET
            content = EXCLUDED.content,
            embedding = EXCLUDED.embedding,
            metadata = EXCLUDED.metadata
        RETURNING id
    """
    
    try:
        result = execute_values(cur, insert_query, values, fetch=True)
        inserted = len(result)
        conn.commit()
        skipped = len(batch) - inserted
    except Exception as e:
        conn.rollback()
        print(f"Error inserting chunk batch: {e}")
        skipped = len(batch)
        inserted = 0
    
    return inserted, skipped


if __name__ == "__main__":
    chunks_file = Path("data/processed/chunks.jsonl")
    
    if not chunks_file.exists():
        print(f"Chunks file not found: {chunks_file}")
        exit(1)
    
    generate_embeds = True
    
    print(f"Loading chunks from {chunks_file}...")
    print("Generating embeddings with Ollama (mistral:7b)...")
    
    inserted, skipped = load_chunks(chunks_file, generate_embeddings_flag=generate_embeds)
    print(f"Inserted {inserted} chunks")
    if skipped > 0:
        print(f"Skipped {skipped} chunks")

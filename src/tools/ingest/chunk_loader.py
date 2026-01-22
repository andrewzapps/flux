import json
import os
import time
from pathlib import Path
from typing import List, Dict
import numpy as np
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

load_dotenv()


def get_db_connection():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        database=os.getenv("POSTGRES_DB", "misky"),
        user=os.getenv("POSTGRES_USER", "misky"),
        password=os.getenv("POSTGRES_PASSWORD", "")
    )


def get_document_id_by_external_id(cur, source: str, external_id: str) -> int:
    cur.execute(
        "SELECT id FROM documents WHERE source = %s AND external_id = %s",
        (source, external_id)
    )
    result = cur.fetchone()
    return result[0] if result else None


def generate_embeddings(texts: List[str]) -> np.ndarray:
    from langchain_ollama import OllamaEmbeddings
    
    embeddings_model = OllamaEmbeddings(model="nomic-embed-text")
    embeddings_list = embeddings_model.embed_documents(texts)
    return np.array(embeddings_list)


def load_chunks(chunks_file: Path, batch_size: int = 100, generate_embeddings_flag: bool = True) -> tuple:
    start_time = time.time()
    
    with open(chunks_file, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for line in f if line.strip())
    
    conn = get_db_connection()
    cur = conn.cursor()
    
    inserted = 0
    skipped = 0
    batch = []
    total_chunks = 0
    embedding_time = 0
    db_time = 0
    last_progress_time = time.time()
    
    with open(chunks_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                chunk = json.loads(line)
                batch.append(chunk)
                total_chunks += 1
                
                if len(batch) >= batch_size:
                    count, skip_count, emb_time, insert_time = _insert_chunk_batch(
                        cur, conn, batch, generate_embeddings_flag, 
                        total_chunks, total_lines, start_time
                    )
                    inserted += count
                    skipped += skip_count
                    embedding_time += emb_time
                    db_time += insert_time
                    batch = []
            except json.JSONDecodeError:
                continue
    
    if batch:
        count, skip_count, emb_time, insert_time = _insert_chunk_batch(
            cur, conn, batch, generate_embeddings_flag,
            total_chunks, total_lines, start_time
        )
        inserted += count
        skipped += skip_count
        embedding_time += emb_time
        db_time += insert_time
    
    total_time = time.time() - start_time
    cur.close()
    conn.close()
    
    print(f"\n{'='*60}")
    print("Benchmark Results:")
    print(f"{'='*60}")
    print(f"Total chunks processed: {total_chunks}")
    print(f"Chunks inserted: {inserted}")
    print(f"Chunks skipped: {skipped}")
    print(f"\nTiming:")
    print(f"  Total time: {total_time:.2f}s")
    if generate_embeddings_flag:
        print(f"  Embedding generation: {embedding_time:.2f}s ({embedding_time/total_time*100:.1f}%)")
    print(f"  Database operations: {db_time:.2f}s ({db_time/total_time*100:.1f}%)")
    print(f"  Other overhead: {total_time - embedding_time - db_time:.2f}s")
    print(f"\nPerformance:")
    if generate_embeddings_flag and embedding_time > 0:
        print(f"  Embeddings per second: {total_chunks/embedding_time:.2f}")
    if total_time > 0:
        print(f"  Overall chunks per second: {total_chunks/total_time:.2f}")
    print(f"{'='*60}")
    
    return inserted, skipped


def _insert_chunk_batch(cur, conn, batch: List[Dict], should_generate_embeddings: bool, 
                       current_count: int, total_count: int, start_time: float) -> tuple:
    values = []
    embedding_time = 0
    db_time = 0
    
    for idx, chunk in enumerate(batch):
        source = chunk.get("metadata", {}).get("source", "reactome")
        external_id = chunk.get("metadata", {}).get("external_id", "")
        
        document_id = get_document_id_by_external_id(cur, source, external_id)
        if document_id is None:
            continue
        
        chunk_index = chunk.get("chunk_index")
        content = chunk.get("content", "")
        metadata = json.dumps(chunk.get("metadata", {}))
        
        embedding = None
        if should_generate_embeddings:
            emb_start = time.time()
            embeddings = generate_embeddings([content])
            embedding_time += time.time() - emb_start
            if embeddings.size > 0:
                embedding = embeddings[0]
            
            elapsed = time.time() - start_time
            progress = (current_count - len(batch) + idx + 1) / total_count * 100
            rate = (current_count - len(batch) + idx + 1) / elapsed if elapsed > 0 else 0
            eta = (total_count - (current_count - len(batch) + idx + 1)) / rate if rate > 0 else 0
            print(f"\r  [{current_count - len(batch) + idx + 1}/{total_count}] {progress:.1f}% | "
                  f"Rate: {rate:.2f} chunks/s | ETA: {eta:.0f}s", end='', flush=True)
        
        embedding_value = None
        if embedding is not None:
            embedding_list = embedding.tolist() if isinstance(embedding, np.ndarray) else embedding
            embedding_value = json.dumps(embedding_list)
        
        values.append((
            document_id,
            chunk_index,
            content,
            embedding_value,
            metadata
        ))
    
    if not values:
        return 0, len(batch), embedding_time, db_time
    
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
        db_start = time.time()
        result = execute_values(cur, insert_query, values, fetch=True)
        conn.commit()
        db_time = time.time() - db_start
        inserted = len(result)
        skipped = len(batch) - inserted
    except Exception as e:
        conn.rollback()
        print(f"\nError inserting batch: {e}")
        print(f"Sample values: document_id={values[0][0] if values else None}, chunk_index={values[0][1] if values else None}")
        skipped = len(batch)
        inserted = 0
    
    return inserted, skipped, embedding_time, db_time


if __name__ == "__main__":
    base_dir = Path(__file__).parent.parent.parent
    chunks_file = base_dir / "data/processed/chunks.jsonl"
    
    if not chunks_file.exists():
        print(f"Chunks file not found: {chunks_file}")
        exit(1)
    
    generate_embeds = True
    
    print(f"Loading chunks from {chunks_file}...")
    
    inserted, skipped = load_chunks(chunks_file, generate_embeddings_flag=generate_embeds)
    print(f"Inserted {inserted} chunks")
    if skipped > 0:
        print(f"Skipped {skipped} chunks")

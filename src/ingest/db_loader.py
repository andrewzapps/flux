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


def load_documents(documents_file: Path, batch_size: int = 100) -> tuple:
    conn = get_db_connection()
    cur = conn.cursor()
    
    inserted = 0
    skipped = 0
    batch = []
    
    with open(documents_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            try:
                document = json.loads(line)
                batch.append(document)
                
                if len(batch) >= batch_size:
                    count, skip_count = _insert_batch(cur, conn, batch)
                    inserted += count
                    skipped += skip_count
                    batch = []
            except Exception as e:
                print(f"Error parsing document: {e}")
                continue
    
    if batch:
        count, skip_count = _insert_batch(cur, conn, batch)
        inserted += count
        skipped += skip_count
    
    cur.close()
    conn.close()
    
    return inserted, skipped


def _insert_batch(cur, conn, batch: List[Dict]) -> tuple:
    values = []
    inserted = 0
    skipped = 0
    
    for doc in batch:
        values.append((
            doc.get("document_type"),
            doc.get("source"),
            doc.get("external_id"),
            doc.get("title"),
            doc.get("content"),
            json.dumps(doc.get("metadata", {}))
        ))
    
    insert_query = """
        INSERT INTO documents (document_type, source, external_id, title, content, metadata)
        VALUES %s
        ON CONFLICT (source, external_id) DO UPDATE SET
            title = EXCLUDED.title,
            content = EXCLUDED.content,
            metadata = EXCLUDED.metadata,
            updated_at = CURRENT_TIMESTAMP
        RETURNING id
    """
    
    try:
        result = execute_values(cur, insert_query, values, fetch=True)
        inserted = len(result)
        conn.commit()
    except Exception as e:
        conn.rollback()
        print(f"Error inserting batch: {e}")
        skipped = len(batch)
    
    return inserted, skipped


if __name__ == "__main__":
    documents_file = Path("data/processed/documents.jsonl")
    
    if not documents_file.exists():
        print(f"Documents file not found: {documents_file}")
        exit(1)
    
    print(f"Loading documents from {documents_file}...")
    inserted, skipped = load_documents(documents_file)
    print(f"Inserted {inserted} documents")
    if skipped > 0:
        print(f"Skipped {skipped} documents")

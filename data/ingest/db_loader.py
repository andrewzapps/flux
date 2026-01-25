import json
import os
import sys
from pathlib import Path
from typing import List, Dict
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
from tools.providers import get_db_client

load_dotenv()


def load_documents(documents_file: Path, batch_size: int = 100) -> tuple:
    db_client = get_db_client(read_only=False)
    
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
                    count, skip_count = _insert_batch(db_client, batch)
                    inserted += count
                    skipped += skip_count
                    batch = []
            except json.JSONDecodeError:
                continue
    
    if batch:
        count, skip_count = _insert_batch(db_client, batch)
        inserted += count
        skipped += skip_count
    
    return inserted, skipped


def _insert_batch(db_client, batch: List[Dict]) -> tuple:
    inserted = 0
    skipped = 0
    
    values = []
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
    """
    
    try:
        if hasattr(db_client, 'executemany'):
            db_client.executemany(insert_query, values)
            inserted = len(batch)
        else:
            for value_tuple in values:
                try:
                    db_client.execute(insert_query.replace("%s", "(%s, %s, %s, %s, %s, %s)"), value_tuple)
                    inserted += 1
                except Exception:
                    skipped += 1
    except Exception as e:
        skipped = len(batch) - inserted
    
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

import sys
from pathlib import Path
from typing import Tuple

base_dir = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(base_dir))
sys.path.insert(0, str(base_dir / "src"))

from data.ingest.postgres import documents, chunks


def load_openalex_papers(
    documents_file: Path,
    chunks_file: Path,
    generate_embeddings: bool = True
) -> Tuple[int, int, int, int]:
    print("\n[Step 5] Loading papers into PostgreSQL...")
    doc_inserted, doc_skipped = documents.load_documents(documents_file)
    print(f"✓ Inserted {doc_inserted} papers into documents table")
    if doc_skipped > 0:
        print(f"  (Skipped {doc_skipped} papers)")
    
    print("\n[Step 6] Loading paper chunks into PostgreSQL...")
    chunk_inserted, chunk_skipped = chunks.load_chunks(
        chunks_file,
        generate_embeddings_flag=generate_embeddings
    )
    print(f"✓ Inserted {chunk_inserted} chunks into chunks table")
    if chunk_skipped > 0:
        print(f"  (Skipped {chunk_skipped} chunks)")
    
    return doc_inserted, doc_skipped, chunk_inserted, chunk_skipped


if __name__ == "__main__":
    base_dir = Path(__file__).parent.parent.parent.parent
    documents_file = base_dir / "data/processed/openalex_documents.jsonl"
    chunks_file = base_dir / "data/processed/openalex_chunks.jsonl"
    
    if not documents_file.exists():
        print(f"Error: Documents file not found: {documents_file}")
        sys.exit(1)
    
    if not chunks_file.exists():
        print(f"Error: Chunks file not found: {chunks_file}")
        sys.exit(1)
    
    print("=" * 60)
    print("Loading OpenAlex Papers into PostgreSQL")
    print("=" * 60)
    
    doc_inserted, doc_skipped, chunk_inserted, chunk_skipped = load_openalex_papers(
        documents_file,
        chunks_file,
        generate_embeddings=True
    )
    
    print("\n" + "=" * 60)
    print("PostgreSQL loading complete!")
    print(f"Papers: {doc_inserted} inserted, {doc_skipped} skipped")
    print(f"Chunks: {chunk_inserted} inserted, {chunk_skipped} skipped")
    print("=" * 60)

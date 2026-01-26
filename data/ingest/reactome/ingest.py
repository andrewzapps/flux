
import sys
from pathlib import Path

base_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(base_dir))
sys.path.insert(0, str(base_dir / "src"))

from data.ingest.reactome import parser
from data.ingest.utils import selector
from data.ingest.reactome import api
from data.ingest.reactome import normalizer
from data.ingest.postgres import documents
from data.ingest.postgres import chunks
from data.ingest.reactome import loader
import langchain_community

parse_reactome_pathways = parser.parse_reactome_pathways
select_pathways = selector.select_pathways
ReactomeAPIClient = api.ReactomeAPIClient
save_pathway_data = api.save_pathway_data
normalize_pathways_from_files = normalizer.normalize_pathways_from_files
load_documents = documents.load_documents
load_chunks = chunks.load_chunks
load_pathways_to_neo4j = loader.load_pathways_to_neo4j


def main(
    max_pathways: int = 15,
    skip_fetch: bool = False,
    skip_normalize: bool = False,
    skip_load: bool = False
):
    base_dir = Path(__file__).parent.parent.parent
    
    pathways_file = base_dir / "data/pathways/reactome/ReactomePathways.txt"
    index_file = base_dir / "data/processed/reactome_pathways_index.jsonl"
    raw_dir = base_dir / "data/raw/reactome"
    documents_file = base_dir / "data/processed/documents.jsonl"
    chunks_file = base_dir / "data/processed/chunks.jsonl"
    
    print("=" * 60)
    print("Reactome Pathway Ingestion Pipeline")
    print("=" * 60)
    
    if not skip_fetch and not skip_normalize and not skip_load:
        print("\n[Step 1] Parsing Reactome pathways file...")
        parse_reactome_pathways(pathways_file, index_file)
        print(f"✓ Parsed pathways saved to {index_file}")
        
        print("\n[Step 2] Selecting seed pathways...")
        selected = select_pathways(index_file, max_pathways=max_pathways)
        print(f"✓ Selected {len(selected)} pathways")
        
        print("\n[Step 3] Fetching pathway data from Reactome API...")
        client = ReactomeAPIClient()
        fetched = 0
        failed = 0
        
        for i, pathway in enumerate(selected, 1):
            pathway_id = pathway["reactome_id"]
            print(f"  [{i}/{len(selected)}] Fetching {pathway_id}: {pathway['pathway_name'][:60]}...")
            
            data = client.fetch_pathway_data(pathway_id)
            if data:
                save_pathway_data(data, raw_dir)
                fetched += 1
            else:
                failed += 1
        
        print(f"✓ Fetched {fetched} pathways, {failed} failed")
        print(f"✓ Raw data saved to {raw_dir}")
        
        print("\n[Step 4] Normalizing pathway data and creating semantic chunks...")
        documents, chunks = normalize_pathways_from_files(
            raw_dir,
            documents_file,
            chunks_output_file=chunks_file,
            use_semantic_chunking=True
        )
        print(f"✓ Normalized {len(documents)} documents")
        print(f"✓ Documents saved to {documents_file}")
        print(f"✓ Created {len(chunks)} semantic chunks with Ollama (nomic-embed-text)")
        print(f"✓ Chunks saved to {chunks_file}")
        
        if documents_file.exists():
            print("\n[Step 5] Loading documents into PostgreSQL...")
            inserted, skipped = load_documents(documents_file)
            print(f"✓ Inserted {inserted} documents into database")
            if skipped > 0:
                print(f"  (Skipped {skipped} due to errors)")
        else:
            print(f"\n[Step 5] Skipped: documents file not found: {documents_file}")
        
        if chunks_file.exists():
            print("\n[Step 6] Loading chunks into PostgreSQL...")
            chunk_inserted, chunk_skipped = load_chunks(chunks_file, generate_embeddings_flag=True)
            print(f"✓ Inserted {chunk_inserted} chunks into database")
            if chunk_skipped > 0:
                print(f"  (Skipped {chunk_skipped} chunks)")
        
        if documents_file.exists():
            print("\n[Step 7] Loading pathways into Neo4j knowledge graph...")
            import json
            neo4j_documents = []
            with open(documents_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            neo4j_documents.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
            
            neo4j_inserted, neo4j_skipped = load_pathways_to_neo4j(neo4j_documents)
            print(f"✓ Inserted {neo4j_inserted} pathways into Neo4j")
            if neo4j_skipped > 0:
                print(f"  (Skipped {neo4j_skipped} pathways)")
        else:
            print(f"\n[Step 7] Skipped: documents file not found: {documents_file}")
    else:
        if not skip_fetch:
            print("\n[Step 3] Fetching pathway data from Reactome API...")
            selected = select_pathways(index_file, max_pathways=max_pathways)
            client = ReactomeAPIClient()
            fetched = 0
            for pathway in selected:
                data = client.fetch_pathway_data(pathway["reactome_id"])
                if data:
                    save_pathway_data(data, raw_dir)
                    fetched += 1
            print(f"✓ Fetched {fetched} pathways")
        
        if not skip_normalize:
            print("\n[Step 4] Normalizing pathway data and creating semantic chunks...")
            documents, chunks = normalize_pathways_from_files(
                raw_dir,
                documents_file,
                chunks_output_file=chunks_file,
                use_semantic_chunking=True
            )
            print(f"✓ Normalized {len(documents)} documents")
        
        if not skip_load:
            if documents_file.exists():
                print("\n[Step 5] Loading documents into PostgreSQL...")
                inserted, skipped = load_documents(documents_file)
                print(f"✓ Inserted {inserted} documents")
            else:
                print(f"\n[Step 5] Skipped: documents file not found: {documents_file}")
            
            if chunks_file.exists():
                print("\n[Step 6] Loading chunks into PostgreSQL...")
                chunk_inserted, chunk_skipped = load_chunks(chunks_file, generate_embeddings_flag=True)
                print(f"✓ Inserted {chunk_inserted} chunks")
            
            if documents_file.exists():
                print("\n[Step 7] Loading pathways into Neo4j knowledge graph...")
                import json
                neo4j_documents = []
                with open(documents_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                neo4j_documents.append(json.loads(line))
                            except json.JSONDecodeError:
                                continue
                
                neo4j_inserted, neo4j_skipped = load_pathways_to_neo4j(neo4j_documents)
                print(f"✓ Inserted {neo4j_inserted} pathways into Neo4j")
                if neo4j_skipped > 0:
                    print(f"  (Skipped {neo4j_skipped} pathways)")
            else:
                print(f"\n[Step 7] Skipped: documents file not found: {documents_file}")
    
    print("\n" + "=" * 60)
    print("Ingestion complete!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Ingest Reactome pathways into database")
    parser.add_argument("--max-pathways", type=int, default=15, help="Maximum pathways to fetch")
    parser.add_argument("--skip-fetch", action="store_true", help="Skip API fetching")
    parser.add_argument("--skip-normalize", action="store_true", help="Skip normalization")
    parser.add_argument("--skip-load", action="store_true", help="Skip database loading")
    
    args = parser.parse_args()
    
    main(
        max_pathways=args.max_pathways,
        skip_fetch=args.skip_fetch,
        skip_normalize=args.skip_normalize,
        skip_load=args.skip_load
    )

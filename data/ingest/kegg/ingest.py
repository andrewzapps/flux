import sys
from pathlib import Path

base_dir = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(base_dir))
sys.path.insert(0, str(base_dir / "src"))

from data.ingest.kegg import parser
from data.ingest.kegg import api
from data.ingest.kegg import normalizer
from data.ingest.kegg import loader

parse_kegg_pathways = parser.parse_kegg_pathways
KEGGAPIClient = api.KEGGAPIClient
save_pathway_data = api.save_pathway_data
normalize_pathways_from_files = normalizer.normalize_pathways_from_files
load_kegg_pathways_to_neo4j = loader.load_kegg_pathways_to_neo4j


def main(
    max_pathways: int = 15,
    skip_fetch: bool = False,
    skip_normalize: bool = False,
    skip_load: bool = False
):
    base_dir = Path(__file__).parent.parent.parent.parent
    
    pathways_file = base_dir / "data/pathways/kegg/hspathwaylist.txt"
    index_file = base_dir / "data/processed/kegg_pathways_index.jsonl"
    raw_dir = base_dir / "data/raw/kegg"
    documents_file = base_dir / "data/processed/kegg_documents.jsonl"
    
    print("=" * 60)
    print("KEGG Pathway Ingestion Pipeline")
    print("=" * 60)
    
    if not skip_fetch and not skip_normalize and not skip_load:
        print("\n[Step 1] Parsing KEGG pathways file...")
        parse_kegg_pathways(pathways_file, index_file)
        print(f"✓ Parsed pathways saved to {index_file}")
        
        print("\n[Step 2] Selecting pathways...")
        import json
        all_pathways = []
        with open(index_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        all_pathways.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        
        selected = all_pathways[:max_pathways]
        print(f"✓ Selected {len(selected)} pathways")
        
        print("\n[Step 3] Fetching pathway data from KEGG API...")
        client = KEGGAPIClient()
        fetched = 0
        failed = 0
        
        for i, pathway in enumerate(selected, 1):
            pathway_id = pathway.get("kegg_id", "")
            pathway_name = pathway.get("pathway_name", "")
            print(f"  [{i}/{len(selected)}] Fetching {pathway_id}: {pathway_name[:60]}...")
            
            data = client.fetch_pathway_data(pathway_id)
            if data:
                save_pathway_data(data, raw_dir)
                fetched += 1
            else:
                failed += 1
        
        print(f"✓ Fetched {fetched} pathways, {failed} failed")
        print(f"✓ Raw data saved to {raw_dir}")
        
        print("\n[Step 4] Normalizing KEGG pathway data...")
        documents = normalize_pathways_from_files(raw_dir, documents_file)
        print(f"✓ Normalized {len(documents)} documents")
        print(f"✓ Documents saved to {documents_file}")
        
        if documents_file.exists():
            print("\n[Step 5] Loading KEGG pathways into Neo4j knowledge graph...")
            import json
            kegg_documents = []
            with open(documents_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            kegg_documents.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
            
            neo4j_inserted, neo4j_skipped = load_kegg_pathways_to_neo4j(kegg_documents)
            print(f"✓ Inserted {neo4j_inserted} KEGG pathways into Neo4j")
            if neo4j_skipped > 0:
                print(f"  (Skipped {neo4j_skipped} pathways)")
        else:
            print(f"\n[Step 5] Skipped: documents file not found: {documents_file}")
    else:
        if not skip_fetch:
            print("\n[Step 3] Fetching pathway data from KEGG API...")
            import json
            all_pathways = []
            with open(index_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            all_pathways.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
            
            selected = all_pathways[:max_pathways]
            client = KEGGAPIClient()
            fetched = 0
            for pathway in selected:
                pathway_id = pathway.get("kegg_id", "")
                data = client.fetch_pathway_data(pathway_id)
                if data:
                    save_pathway_data(data, raw_dir)
                    fetched += 1
            print(f"✓ Fetched {fetched} pathways")
        
        if not skip_normalize:
            print("\n[Step 4] Normalizing KEGG pathway data...")
            documents = normalize_pathways_from_files(raw_dir, documents_file)
            print(f"✓ Normalized {len(documents)} documents")
        
        if not skip_load:
            if documents_file.exists():
                print("\n[Step 5] Loading KEGG pathways into Neo4j knowledge graph...")
                import json
                kegg_documents = []
                with open(documents_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                kegg_documents.append(json.loads(line))
                            except json.JSONDecodeError:
                                continue
                
                neo4j_inserted, neo4j_skipped = load_kegg_pathways_to_neo4j(kegg_documents)
                print(f"✓ Inserted {neo4j_inserted} KEGG pathways into Neo4j")
                if neo4j_skipped > 0:
                    print(f"  (Skipped {neo4j_skipped} pathways)")
            else:
                print(f"\n[Step 5] Skipped: documents file not found: {documents_file}")
    
    print("\n" + "=" * 60)
    print("KEGG Ingestion complete!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Ingest KEGG pathways into Neo4j knowledge graph")
    parser.add_argument("--max-pathways", type=int, default=15, help="Maximum pathways to fetch")
    parser.add_argument("--skip-fetch", action="store_true", help="Skip API fetching")
    parser.add_argument("--skip-normalize", action="store_true", help="Skip normalization")
    parser.add_argument("--skip-load", action="store_true", help="Skip Neo4j loading")
    
    args = parser.parse_args()
    
    main(
        max_pathways=args.max_pathways,
        skip_fetch=args.skip_fetch,
        skip_normalize=args.skip_normalize,
        skip_load=args.skip_load
    )

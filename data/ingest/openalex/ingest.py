import sys
from pathlib import Path

base_dir = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(base_dir))
sys.path.insert(0, str(base_dir / "src"))

from data.ingest.openalex import parser
from data.ingest.openalex import api
from data.ingest.openalex import normalizer
from data.ingest.openalex import loader

get_pathway_names = parser.get_pathway_names
generate_search_queries = parser.generate_search_queries
OpenAlexAPIClient = api.OpenAlexAPIClient
save_paper_data = api.save_paper_data
normalize_papers_from_files = normalizer.normalize_papers_from_files
load_openalex_papers = loader.load_openalex_papers


def main(
    max_papers: int = 100,
    pathway_sources: list = None,
    skip_fetch: bool = False,
    skip_normalize: bool = False,
    skip_load: bool = False
):
    if pathway_sources is None:
        pathway_sources = ["reactome", "kegg"]
    
    base_dir = Path(__file__).parent.parent.parent.parent
    
    raw_dir = base_dir / "data/raw/openalex"
    documents_file = base_dir / "data/processed/openalex_documents.jsonl"
    chunks_file = base_dir / "data/processed/openalex_chunks.jsonl"
    
    print("=" * 60)
    print("OpenAlex Paper Ingestion Pipeline")
    print("=" * 60)
    
    if not skip_fetch and not skip_normalize and not skip_load:
        print("\n[Step 1] Extracting pathway names from Reactome/KEGG...")
        pathway_names = get_pathway_names(base_dir, sources=pathway_sources)
        print(f"✓ Extracted {len(pathway_names)} pathway names")
        
        print("\n[Step 2] Generating search queries...")
        search_queries = generate_search_queries(pathway_names, max_queries=min(50, len(pathway_names)))
        print(f"✓ Generated {len(search_queries)} search queries")
        
        print("\n[Step 3] Searching OpenAlex for papers...")
        client = OpenAlexAPIClient()
        all_papers = []
        seen_paper_ids = set()
        
        papers_per_query = max(1, max_papers // len(search_queries)) if search_queries else max_papers
        
        for i, query in enumerate(search_queries, 1):
            if len(all_papers) >= max_papers:
                break
            
            print(f"  [{i}/{len(search_queries)}] Searching: '{query}'...")
            results = client.search_papers(query, limit=papers_per_query)
            
            for paper in results:
                paper_id = paper.get("id", "").replace("https://openalex.org/", "")
                if paper_id and paper_id not in seen_paper_ids:
                    seen_paper_ids.add(paper_id)
                    all_papers.append(paper)
                    
                    if len(all_papers) >= max_papers:
                        break
        
        print(f"✓ Found {len(all_papers)} unique papers")
        
        print("\n[Step 4] Fetching full paper details...")
        fetched = 0
        failed = 0
        
        for i, paper in enumerate(all_papers, 1):
            paper_id = paper.get("id", "").replace("https://openalex.org/", "")
            paper_title = paper.get("title", "Unknown")[:60]
            print(f"  [{i}/{len(all_papers)}] Fetching {paper_id}: {paper_title}...")
            
            full_paper = client.fetch_paper_data(paper_id)
            if full_paper:
                save_paper_data(full_paper, raw_dir)
                fetched += 1
            else:
                failed += 1
        
        print(f"✓ Fetched {fetched} papers, {failed} failed")
        print(f"✓ Raw data saved to {raw_dir}")
        
        print("\n[Step 5] Normalizing papers and creating semantic chunks...")
        documents, chunks = normalize_papers_from_files(
            raw_dir,
            documents_file,
            chunks_output_file=chunks_file,
            use_semantic_chunking=True
        )
        print(f"✓ Normalized {len(documents)} papers")
        print(f"✓ Documents saved to {documents_file}")
        print(f"✓ Created {len(chunks)} semantic chunks")
        print(f"✓ Chunks saved to {chunks_file}")
        
        if documents_file.exists() and chunks_file.exists():
            doc_inserted, doc_skipped, chunk_inserted, chunk_skipped = load_openalex_papers(
                documents_file,
                chunks_file,
                generate_embeddings=True
            )
        else:
            print(f"\n[Step 6] Skipped: files not found")
    else:
        if not skip_fetch:
            print("\n[Step 3] Searching OpenAlex for papers...")
            pathway_names = get_pathway_names(base_dir, sources=pathway_sources)
            search_queries = generate_search_queries(pathway_names, max_queries=min(50, len(pathway_names)))
            client = OpenAlexAPIClient()
            all_papers = []
            seen_paper_ids = set()
            
            papers_per_query = max(1, max_papers // len(search_queries)) if search_queries else max_papers
            
            for query in search_queries:
                if len(all_papers) >= max_papers:
                    break
                results = client.search_papers(query, limit=papers_per_query)
                for paper in results:
                    paper_id = paper.get("id", "").replace("https://openalex.org/", "")
                    if paper_id and paper_id not in seen_paper_ids:
                        seen_paper_ids.add(paper_id)
                        all_papers.append(paper)
                        if len(all_papers) >= max_papers:
                            break
            
            for paper in all_papers:
                paper_id = paper.get("id", "").replace("https://openalex.org/", "")
                full_paper = client.fetch_paper_data(paper_id)
                if full_paper:
                    save_paper_data(full_paper, raw_dir)
            print(f"✓ Fetched papers")
        
        if not skip_normalize:
            print("\n[Step 5] Normalizing papers and creating semantic chunks...")
            documents, chunks = normalize_papers_from_files(
                raw_dir,
                documents_file,
                chunks_output_file=chunks_file,
                use_semantic_chunking=True
            )
            print(f"✓ Normalized {len(documents)} papers")
        
        if not skip_load:
            if documents_file.exists() and chunks_file.exists():
                doc_inserted, doc_skipped, chunk_inserted, chunk_skipped = load_openalex_papers(
                    documents_file,
                    chunks_file,
                    generate_embeddings=True
                )
            else:
                print(f"\n[Step 6] Skipped: files not found")
    
    print("\n" + "=" * 60)
    print("OpenAlex Ingestion complete!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Ingest OpenAlex papers into PostgreSQL for RAG")
    parser.add_argument("--max-papers", type=int, default=100, help="Maximum papers to retrieve")
    parser.add_argument("--pathway-source", nargs="+", choices=["reactome", "kegg"], 
                       default=["reactome", "kegg"], help="Pathway sources to use for search queries")
    parser.add_argument("--skip-fetch", action="store_true", help="Skip API fetching")
    parser.add_argument("--skip-normalize", action="store_true", help="Skip normalization")
    parser.add_argument("--skip-load", action="store_true", help="Skip PostgreSQL loading")
    
    args = parser.parse_args()
    
    main(
        max_papers=args.max_papers,
        pathway_sources=args.pathway_source,
        skip_fetch=args.skip_fetch,
        skip_normalize=args.skip_normalize,
        skip_load=args.skip_load
    )

import json
from pathlib import Path
from typing import Dict, List, Optional
from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings


def normalize_openalex_paper(raw_data: Dict, chunker=None) -> Optional[Dict]:
    paper_id = raw_data.get("id", "")
    if not paper_id:
        return None
    
    paper_id_clean = paper_id.replace("https://openalex.org/", "")
    
    title = raw_data.get("title", "")
    abstract = raw_data.get("abstract", "")
    
    if isinstance(abstract, dict):
        inverted_index = abstract.get("inverted_index", {})
        if inverted_index:
            words = []
            for word, positions in inverted_index.items():
                for pos in positions:
                    words.append((pos, word))
            words.sort()
            abstract = " ".join([word for _, word in words])
        else:
            abstract = ""
    elif not isinstance(abstract, str):
        abstract = ""
    
    if not title:
        return None
    
    full_content = f"{title}\n\n{abstract}".strip()
    
    if not full_content or len(full_content) < 50:
        return None
    
    authors = []
    for author in raw_data.get("authorships", []):
        author_name = author.get("author", {}).get("display_name", "")
        if author_name:
            authors.append(author_name)
    
    concepts = []
    for concept in raw_data.get("concepts", []):
        concept_name = concept.get("display_name", "")
        if concept_name:
            concepts.append(concept_name)
    
    doi = raw_data.get("doi", "")
    if doi and doi.startswith("https://"):
        doi = doi.replace("https://doi.org/", "")
    
    publication_date = raw_data.get("publication_date", "")
    
    document = {
        "document_type": "paper",
        "source": "openalex",
        "external_id": paper_id_clean,
        "title": title,
        "content": full_content,
        "metadata": {
            "doi": doi,
            "authors": authors,
            "publication_date": publication_date,
            "concepts": concepts,
            "cited_by_count": raw_data.get("cited_by_count", 0),
            "openalex_id": paper_id_clean,
            "url": raw_data.get("primary_location", {}).get("landing_page_url", ""),
            "venue": raw_data.get("primary_location", {}).get("source", {}).get("display_name", "")
        }
    }
    
    return document


def create_chunks_from_document(document: Dict, chunker) -> List[Dict]:
    content = document.get("content", "")
    if not content:
        return []
    
    text_chunks = chunker.create_documents([content])
    
    chunks = []
    for idx, chunk in enumerate(text_chunks):
        chunk_dict = {
            "document_id": None,
            "chunk_index": idx,
            "content": chunk.page_content,
            "embedding": None,
            "metadata": {
                "source": document.get("source"),
                "external_id": document.get("external_id"),
                "paper_title": document.get("title")
            }
        }
        chunks.append(chunk_dict)
    
    return chunks


def normalize_papers_from_files(
    raw_dir: Path,
    output_file: Path,
    chunks_output_file: Optional[Path] = None,
    use_semantic_chunking: bool = True
) -> tuple[List[Dict], List[Dict]]:
    documents = []
    all_chunks = []
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    if output_file.exists():
        output_file.unlink()
    
    if chunks_output_file:
        chunks_output_file.parent.mkdir(parents=True, exist_ok=True)
        if chunks_output_file.exists():
            chunks_output_file.unlink()
    
    chunker = None
    if use_semantic_chunking:
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        chunker = SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=75
        )
    
    json_files = sorted(raw_dir.glob("*.json"))
    total_files = len(json_files)
    
    for idx, json_file in enumerate(json_files, 1):
        with open(json_file, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        document = normalize_openalex_paper(raw_data)
        if document:
            documents.append(document)
            
            with open(output_file, 'a', encoding='utf-8') as out:
                out.write(json.dumps(document) + '\n')
            
            if use_semantic_chunking and chunker:
                paper_id = document.get("external_id", "unknown")
                print(f"  [{idx}/{total_files}] Chunking {paper_id}...", end='\r', flush=True)
                chunks = create_chunks_from_document(document, chunker)
                if chunks:
                    all_chunks.extend(chunks)
                    
                    if chunks_output_file:
                        with open(chunks_output_file, 'a', encoding='utf-8') as out:
                            for chunk in chunks:
                                out.write(json.dumps(chunk) + '\n')
    
    if use_semantic_chunking and chunker:
        print()
    
    return documents, all_chunks


if __name__ == "__main__":
    raw_dir = Path("data/raw/openalex")
    output_file = Path("data/processed/openalex_documents.jsonl")
    chunks_file = Path("data/processed/openalex_chunks.jsonl")
    
    documents, chunks = normalize_papers_from_files(
        raw_dir,
        output_file,
        chunks_output_file=chunks_file,
        use_semantic_chunking=True
    )
    print(f"Normalized {len(documents)} papers")
    print(f"Created {len(chunks)} chunks")

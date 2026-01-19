import json
from pathlib import Path
from typing import Dict, List, Optional
from langchain_text_splitters import SemanticChunker
from langchain_ollama import OllamaEmbeddings


def normalize_reactome_pathway(raw_data: Dict, chunker: Optional[SemanticChunker] = None) -> Optional[Dict]:
    pathway_id = raw_data.get("pathway_id")
    details = raw_data.get("details", {})
    contained_events = raw_data.get("contained_events", [])
    
    if not pathway_id or not details:
        return None
    
    display_name = details.get("displayName", "")
    species = details.get("speciesName", "")
    
    summary = details.get("summation", [])
    description = ""
    if summary:
        description = summary[0].get("text", "") if isinstance(summary, list) else str(summary)
    
    full_content = f"{display_name}\n\n{description}".strip()
    
    document = {
        "document_type": "pathway",
        "source": "reactome",
        "external_id": pathway_id,
        "title": display_name,
        "content": full_content,
        "metadata": {
            "species": species,
            "stId": details.get("stId", ""),
            "isInDisease": details.get("isInDisease", False),
            "hasDiagram": details.get("hasDiagram", False),
            "hasEHLD": details.get("hasEHLD", False),
            "releaseDate": details.get("releaseDate", ""),
            "releaseVersion": details.get("releaseVersion", ""),
            "contained_events_count": len(contained_events) if isinstance(contained_events, list) else 0,
            "compartment": details.get("compartment", []),
            "disease": details.get("disease", [])
        }
    }
    
    return document


def create_chunks_from_document(document: Dict, chunker: SemanticChunker) -> List[Dict]:
    content = document.get("content", "")
    if not content:
        return []
    
    try:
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
                    "pathway_name": document.get("title")
                }
            }
            chunks.append(chunk_dict)
        
        return chunks
    except Exception as e:
        print(f"Error chunking document {document.get('external_id')}: {e}")
        return []


def normalize_pathways_from_files(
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
        try:
            embeddings = OllamaEmbeddings(model="mistral:7b")
            chunker = SemanticChunker(
                embeddings=embeddings,
                breakpoint_threshold_type="percentile",
                breakpoint_threshold_amount=75
            )
        except Exception as e:
            print(f"Warning: Could not initialize semantic chunker: {e}")
            print("Falling back to simple chunking")
            use_semantic_chunking = False
    
    json_files = sorted(raw_dir.glob("*.json"))
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
            
            document = normalize_reactome_pathway(raw_data)
            if document:
                documents.append(document)
                
                with open(output_file, 'a', encoding='utf-8') as out:
                    out.write(json.dumps(document) + '\n')
                
                if use_semantic_chunking and chunker:
                    chunks = create_chunks_from_document(document, chunker)
                    if chunks:
                        all_chunks.extend(chunks)
                        
                        if chunks_output_file:
                            with open(chunks_output_file, 'a', encoding='utf-8') as out:
                                for chunk in chunks:
                                    out.write(json.dumps(chunk) + '\n')
        except Exception as e:
            print(f"Error processing {json_file}: {e}")
    
    return documents, all_chunks


if __name__ == "__main__":
    raw_dir = Path("data/raw/reactome")
    output_file = Path("data/processed/documents.jsonl")
    chunks_file = Path("data/processed/chunks.jsonl")
    
    documents, chunks = normalize_pathways_from_files(
        raw_dir,
        output_file,
        chunks_output_file=chunks_file,
        use_semantic_chunking=True
    )
    print(f"Normalized {len(documents)} documents")
    print(f"Created {len(chunks)} semantic chunks with Ollama (mistral:7b)")
    print(f"Chunks saved to {chunks_file}")
    print(f"Documents saved to {output_file}")

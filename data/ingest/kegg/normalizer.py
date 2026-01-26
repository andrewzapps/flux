import json
from pathlib import Path
from typing import Dict, List, Optional


def normalize_kegg_pathway(raw_data: Dict) -> Optional[Dict]:
    pathway_id = raw_data.get("pathway_id")
    
    if not pathway_id:
        return None
    
    name = raw_data.get("name", "")
    description = raw_data.get("description", "")
    
    full_content = f"{name}\n\n{description}".strip()
    
    if not full_content:
        return None
    
    document = {
        "document_type": "pathway",
        "source": "kegg",
        "external_id": pathway_id,
        "title": name,
        "content": full_content,
        "metadata": {
            "entry": raw_data.get("entry", ""),
            "classes": raw_data.get("classes", []),
            "genes": raw_data.get("genes", []),
            "compounds": raw_data.get("compounds", []),
            "reactions": raw_data.get("reactions", []),
            "species": "Homo sapiens"
        }
    }
    
    return document


def normalize_pathways_from_files(
    raw_dir: Path,
    output_file: Path
) -> List[Dict]:
    documents = []
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    if output_file.exists():
        output_file.unlink()
    
    json_files = sorted(raw_dir.glob("*.json"))
    total_files = len(json_files)
    
    for idx, json_file in enumerate(json_files, 1):
        with open(json_file, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        document = normalize_kegg_pathway(raw_data)
        if document:
            documents.append(document)
            
            with open(output_file, 'a', encoding='utf-8') as out:
                out.write(json.dumps(document) + '\n')
    
    return documents


if __name__ == "__main__":
    raw_dir = Path("data/raw/kegg")
    output_file = Path("data/processed/kegg_documents.jsonl")
    
    documents = normalize_pathways_from_files(raw_dir, output_file)
    print(f"Normalized {len(documents)} KEGG documents")
    print(f"Documents saved to {output_file}")

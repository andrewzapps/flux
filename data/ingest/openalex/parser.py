import json
from pathlib import Path
from typing import List, Dict, Set


def load_pathway_concepts(concepts_file: Path = None) -> List[str]:
    if concepts_file is None:
        concepts_file = Path(__file__).parent / "pathway_concepts.json"
    
    if not concepts_file.exists():
        return []
    
    with open(concepts_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    concepts = data.get("concepts", [])
    return [concept.get("id") for concept in concepts if concept.get("id")]


def get_pathway_concept_ids(concepts_file: Path = None) -> List[str]:
    return load_pathway_concepts(concepts_file)


def extract_pathway_names_from_reactome(index_file: Path) -> List[str]:
    pathway_names = []
    
    if not index_file.exists():
        return pathway_names
    
    with open(index_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            try:
                pathway = json.loads(line)
                pathway_name = pathway.get("pathway_name", "")
                if pathway_name:
                    pathway_names.append(pathway_name)
            except json.JSONDecodeError:
                continue
    
    return pathway_names


def extract_pathway_names_from_kegg(index_file: Path) -> List[str]:
    pathway_names = []
    
    if not index_file.exists():
        return pathway_names
    
    with open(index_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            try:
                pathway = json.loads(line)
                pathway_name = pathway.get("pathway_name", "")
                if pathway_name:
                    pathway_names.append(pathway_name)
            except json.JSONDecodeError:
                continue
    
    return pathway_names


def generate_search_queries(pathway_names: List[str], max_queries: int = 50) -> List[str]:
    queries = []
    seen = set()
    
    for pathway_name in pathway_names[:max_queries]:
        clean_name = pathway_name.strip()
        if not clean_name or clean_name in seen:
            continue
        
        seen.add(clean_name)
        
        if " - " in clean_name:
            clean_name = clean_name.split(" - ")[0].strip()
        
        if clean_name:
            queries.append(f"{clean_name} pathway")
            queries.append(f"{clean_name} mechanism")
    
    return queries


def get_pathway_names(base_dir: Path, sources: List[str] = None) -> List[str]:
    if sources is None:
        sources = ["reactome", "kegg"]
    
    all_pathway_names = []
    
    if "reactome" in sources:
        reactome_index = base_dir / "data/processed/reactome_pathways_index.jsonl"
        reactome_names = extract_pathway_names_from_reactome(reactome_index)
        all_pathway_names.extend(reactome_names)
    
    if "kegg" in sources:
        kegg_index = base_dir / "data/processed/kegg_pathways_index.jsonl"
        kegg_names = extract_pathway_names_from_kegg(kegg_index)
        all_pathway_names.extend(kegg_names)
    
    unique_names = list(dict.fromkeys(all_pathway_names))
    
    return unique_names


if __name__ == "__main__":
    base_dir = Path(__file__).parent.parent.parent.parent
    
    pathway_names = get_pathway_names(base_dir, sources=["reactome", "kegg"])
    print(f"Extracted {len(pathway_names)} unique pathway names")
    
    queries = generate_search_queries(pathway_names, max_queries=20)
    print(f"\nGenerated {len(queries)} search queries")
    print("\nSample queries:")
    for query in queries[:10]:
        print(f"  - {query}")

import json
from pathlib import Path
from typing import List, Dict


def load_keywords(keywords_file: Path = None) -> List[str]:
    if keywords_file is None:
        keywords_file = Path(__file__).parent / "keywords.json"
    
    if not keywords_file.exists():
        raise FileNotFoundError(f"Keywords file not found: {keywords_file}")
    
    with open(keywords_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data.get("keywords", [])


def select_pathways(
    input_file: Path,
    keywords: List[str] = None,
    keywords_file: Path = None,
    max_pathways: int = 200
) -> List[Dict[str, str]]:
    if keywords is None:
        keywords = load_keywords(keywords_file)
    
    keywords_lower = [kw.lower() for kw in keywords]
    selected = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            pathway = json.loads(line)
            pathway_name_lower = pathway["pathway_name"].lower()
            
            if any(keyword in pathway_name_lower for keyword in keywords_lower):
                selected.append(pathway)
                
                if len(selected) >= max_pathways:
                    break
    
    return selected


if __name__ == "__main__":
    input_file = Path("data/processed/reactome_pathways_index.jsonl")
    
    keywords = load_keywords()
    print(f"Loaded {len(keywords)} keywords from keywords.json")
    print(f"Sample keywords: {', '.join(keywords[:10])}...")
    
    selected = select_pathways(input_file)
    print(f"\nSelected {len(selected)} pathways matching keywords")
    
    print("\nSample pathways:")
    for pathway in selected[:10]:
        print(f"  {pathway['reactome_id']}: {pathway['pathway_name']}")

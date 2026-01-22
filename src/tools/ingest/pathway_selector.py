import json
from pathlib import Path
from typing import List, Dict


PRIORITY_KEYWORDS = [
    "apoptosis",
    "cell cycle",
    "DNA repair",
    "DNA damage",
    "p53",
    "MAPK",
    "transcription",
    "gene expression",
    "signal transduction",
    "cell death",
    "protein degradation",
    "ubiquitination",
    "autophagy",
    "immune response",
    "inflammation",
    "mitosis",
    "meiosis",
    "DNA replication",
    "checkpoint",
    "caspase",
    "transcription factor",
    "kinase",
    "phosphorylation",
    "stress response",
    "cell survival"
]


def load_keywords(keywords_file: Path = None) -> List[str]:
    if keywords_file is None:
        keywords_file = Path(__file__).parent / "keywords.json"
    
    if not keywords_file.exists():
        raise FileNotFoundError(f"Keywords file not found: {keywords_file}")
    
    with open(keywords_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data.get("keywords", [])


def score_pathway(pathway_name: str, priority_keywords: List[str]) -> int:
    pathway_name_lower = pathway_name.lower()
    score = 0
    
    for keyword in priority_keywords:
        if keyword.lower() in pathway_name_lower:
            score += priority_keywords.index(keyword) + 1
    
    return score


def select_pathways(
    input_file: Path,
    keywords: List[str] = None,
    keywords_file: Path = None,
    max_pathways: int = 15
) -> List[Dict[str, str]]:
    if keywords is None:
        keywords = load_keywords(keywords_file)
    
    keywords_lower = [kw.lower() for kw in keywords]
    priority_keywords_lower = [kw.lower() for kw in PRIORITY_KEYWORDS]
    
    candidate_pathways = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            pathway = json.loads(line)
            pathway_name_lower = pathway["pathway_name"].lower()
            
            if any(keyword in pathway_name_lower for keyword in keywords_lower):
                score = score_pathway(pathway["pathway_name"], PRIORITY_KEYWORDS)
                pathway["_score"] = score
                candidate_pathways.append(pathway)
    
    candidate_pathways.sort(key=lambda x: x["_score"], reverse=True)
    
    selected = []
    for pathway in candidate_pathways:
        if len(selected) >= max_pathways:
            break
        pathway_dict = {
            "reactome_id": pathway["reactome_id"],
            "pathway_name": pathway["pathway_name"]
        }
        selected.append(pathway_dict)
    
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

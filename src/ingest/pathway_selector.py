import json
from pathlib import Path
from typing import List, Dict


KEYWORDS = [
    "apoptosis",
    "intrinsic apoptosis",
    "extrinsic apoptosis",
    "caspase",
    "DNA damage",
    "p53",
    "cell cycle",
    "checkpoint",
    "MAPK",
    "DNA repair",
    "cell cycle checkpoint",
    "G1/S",
    "G2/M",
    "cyclin",
    "CDK",
    "p21",
    "ATM",
    "ATR",
    "MOMP",
    "mitochondrial",
    "death receptor"
]


def select_pathways(
    input_file: Path,
    keywords: List[str] = None,
    max_pathways: int = 200
) -> List[Dict[str, str]]:
    if keywords is None:
        keywords = KEYWORDS
    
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
    
    selected = select_pathways(input_file)
    print(f"Selected {len(selected)} pathways matching keywords")
    
    print("\nSample pathways:")
    for pathway in selected[:10]:
        print(f"  {pathway['reactome_id']}: {pathway['pathway_name']}")

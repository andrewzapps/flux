import json
from pathlib import Path
from typing import List, Dict


def parse_kegg_pathways(input_file: Path, output_file: Path) -> List[Dict[str, str]]:
    pathways = []
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    if output_file.exists():
        output_file.unlink()
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split('\t')
            if len(parts) < 2:
                continue
            
            kegg_id = parts[0].strip()
            pathway_name_full = parts[1].strip()
            
            if " - Homo sapiens" in pathway_name_full:
                pathway_name = pathway_name_full.replace(" - Homo sapiens", "").replace(" - Homo sapiens (human)", "").strip()
            else:
                pathway_name = pathway_name_full.strip()
            
            pathway = {
                "kegg_id": kegg_id,
                "pathway_name": pathway_name
            }
            pathways.append(pathway)
            
            with open(output_file, 'a', encoding='utf-8') as out:
                out.write(json.dumps(pathway) + '\n')
    
    return pathways


if __name__ == "__main__":
    input_file = Path("data/pathways/kegg/hspathwaylist.txt")
    output_file = Path("data/processed/kegg_pathways_index.jsonl")
    
    pathways = parse_kegg_pathways(input_file, output_file)
    print(f"Parsed {len(pathways)} KEGG pathways")
    print(f"Saved to {output_file}")

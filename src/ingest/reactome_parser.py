import json
from pathlib import Path
from typing import List, Dict
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document


def parse_reactome_pathways(input_file: Path, output_file: Path) -> List[Dict[str, str]]:
    pathways = []
    
    loader = TextLoader(str(input_file), encoding='utf-8')
    documents = loader.load()
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    if output_file.exists():
        output_file.unlink()
    
    for doc in documents:
        for line in doc.page_content.split('\n'):
            line = line.strip()
            if not line:
                continue
                
            parts = line.split('\t')
            if len(parts) < 3:
                continue
                
            reactome_id = parts[0].strip()
            pathway_name = parts[1].strip()
            species = parts[2].strip()
            
            if species == "Homo sapiens":
                pathway = {
                    "reactome_id": reactome_id,
                    "pathway_name": pathway_name
                }
                pathways.append(pathway)
                
                with open(output_file, 'a', encoding='utf-8') as out:
                    out.write(json.dumps(pathway) + '\n')
    
    return pathways


def parse(input_file: Path) -> List[Document]:
    loader = TextLoader(str(input_file), encoding='utf-8')
    all_docs = loader.load()
    
    pathway_docs = []
    
    for doc in all_docs:
        for line in doc.page_content.split('\n'):
            line = line.strip()
            if not line:
                continue
                
            parts = line.split('\t')
            if len(parts) < 3:
                continue
                
            reactome_id = parts[0].strip()
            pathway_name = parts[1].strip()
            species = parts[2].strip()
            
            if species == "Homo sapiens":
                pathway_doc = Document(
                    page_content=f"{reactome_id}: {pathway_name}",
                    metadata={
                        "reactome_id": reactome_id,
                        "pathway_name": pathway_name,
                        "species": species,
                        "source": "reactome"
                    }
                )
                pathway_docs.append(pathway_doc)
    
    return pathway_docs


if __name__ == "__main__":
    input_file = Path("data/pathways/reactome/ReactomePathways.txt")
    output_file = Path("data/processed/reactome_pathways_index.jsonl")
    
    pathways = parse_reactome_pathways(input_file, output_file)
    print(f"Parsed {len(pathways)} Homo sapiens pathways")
    print(f"Saved to {output_file}")
    
    docs = parse(input_file)
    print(f"Created {len(docs)} LangChain Document objects")
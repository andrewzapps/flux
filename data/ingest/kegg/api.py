import json
import time
import re
from pathlib import Path
from typing import Dict, Optional, List
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE_URL = "https://rest.kegg.jp"


class KEGGAPIClient:
    
    def __init__(self, base_url: str = BASE_URL, rate_limit: float = 0.1):
        self.base_url = base_url.rstrip('/')
        self.rate_limit = rate_limit
        self.last_request_time = 0
        
        session = requests.Session()
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        self.session = session
    
    def _rate_limit(self):
        elapsed = time.time() - self.last_request_time
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)
        self.last_request_time = time.time()
    
    def get_pathway_info(self, pathway_id: str) -> Optional[str]:
        self._rate_limit()
        
        url = f"{self.base_url}/get/{pathway_id}"
        
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            return response.text
        except requests.exceptions.RequestException:
            return None
    
    def parse_pathway_text(self, pathway_text: str) -> Dict:
        if not pathway_text:
            return {}
        
        lines = pathway_text.split('\n')
        parsed = {
            "entry": "",
            "name": "",
            "description": "",
            "genes": [],
            "compounds": [],
            "reactions": [],
            "classes": []
        }
        
        current_section = None
        description_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            if line.startswith("ENTRY"):
                parts = line.split()
                if len(parts) > 1:
                    parsed["entry"] = parts[1]
            elif line.startswith("NAME"):
                name = line.replace("NAME", "").strip()
                parsed["name"] = name
            elif line.startswith("DESCRIPTION"):
                current_section = "description"
                desc = line.replace("DESCRIPTION", "").strip()
                if desc:
                    description_lines.append(desc)
            elif line.startswith("CLASS"):
                classes = line.replace("CLASS", "").strip()
                if classes:
                    parsed["classes"] = [c.strip() for c in classes.split(";")]
            elif line.startswith("GENE"):
                current_section = "genes"
                gene_line = line.replace("GENE", "").strip()
                if gene_line:
                    parsed["genes"].append(gene_line)
            elif line.startswith("COMPOUND"):
                current_section = "compounds"
                compound_line = line.replace("COMPOUND", "").strip()
                if compound_line:
                    parsed["compounds"].append(compound_line)
            elif line.startswith("REACTION"):
                current_section = "reactions"
                reaction_line = line.replace("REACTION", "").strip()
                if reaction_line:
                    parsed["reactions"].append(reaction_line)
            elif line.startswith("REFERENCE") or line.startswith("PATHWAY_MAP") or line.startswith("ORTHOLOGY"):
                current_section = None
            elif current_section == "description" and not line.startswith(" "):
                desc = line.strip()
                if desc:
                    description_lines.append(desc)
            elif current_section == "genes" and line.startswith(" "):
                gene_line = line.strip()
                if gene_line:
                    parsed["genes"].append(gene_line)
            elif current_section == "compounds" and line.startswith(" "):
                compound_line = line.strip()
                if compound_line:
                    parsed["compounds"].append(compound_line)
            elif current_section == "reactions" and line.startswith(" "):
                reaction_line = line.strip()
                if reaction_line:
                    parsed["reactions"].append(reaction_line)
        
        parsed["description"] = " ".join(description_lines)
        
        return parsed
    
    def extract_genes_from_text(self, pathway_text: str) -> List[Dict]:
        genes = []
        in_gene_section = False
        
        for line in pathway_text.split('\n'):
            if line.startswith("GENE"):
                in_gene_section = True
                gene_line = line.replace("GENE", "").strip()
                if gene_line:
                    parts = gene_line.split()
                    if len(parts) >= 2:
                        gene_id = parts[0]
                        gene_name = " ".join(parts[1:])
                        genes.append({"id": gene_id, "name": gene_name})
            elif in_gene_section and line.startswith(" "):
                gene_line = line.strip()
                if gene_line:
                    parts = gene_line.split()
                    if len(parts) >= 2:
                        gene_id = parts[0]
                        gene_name = " ".join(parts[1:])
                        genes.append({"id": gene_id, "name": gene_name})
            elif line.startswith("REFERENCE") or line.startswith("PATHWAY_MAP") or line.startswith("ORTHOLOGY"):
                in_gene_section = False
        
        return genes
    
    def extract_compounds_from_text(self, pathway_text: str) -> List[Dict]:
        compounds = []
        in_compound_section = False
        compound_pattern = re.compile(r'C\d{5}')
        
        for line in pathway_text.split('\n'):
            if line.startswith("COMPOUND"):
                in_compound_section = True
                compound_line = line.replace("COMPOUND", "").strip()
                if compound_line:
                    parts = compound_line.split(None, 1)
                    if len(parts) >= 1:
                        compound_id = parts[0]
                        compound_name = parts[1] if len(parts) > 1 else ""
                        compounds.append({"id": compound_id, "name": compound_name})
            elif in_compound_section and line.startswith(" "):
                compound_line = line.strip()
                if compound_line:
                    parts = compound_line.split(None, 1)
                    if len(parts) >= 1:
                        compound_id = parts[0]
                        compound_name = parts[1] if len(parts) > 1 else ""
                        if compound_id not in [c.get("id") for c in compounds]:
                            compounds.append({"id": compound_id, "name": compound_name})
            elif line.startswith("REFERENCE") or line.startswith("PATHWAY_MAP") or line.startswith("ORTHOLOGY") or line.startswith("ENZYME"):
                in_compound_section = False
            else:
                matches = compound_pattern.findall(line)
                for match in matches:
                    if match not in [c.get("id") for c in compounds]:
                        compounds.append({"id": match, "name": ""})
        
        return compounds
    
    def extract_reactions_from_text(self, pathway_text: str) -> List[Dict]:
        reactions = []
        reaction_pattern = re.compile(r'R\d{5}')
        in_reaction_section = False
        
        for line in pathway_text.split('\n'):
            if line.startswith("REACTION"):
                in_reaction_section = True
                reaction_line = line.replace("REACTION", "").strip()
                if reaction_line:
                    parts = reaction_line.split(None, 1)
                    if len(parts) >= 1:
                        reaction_id = parts[0]
                        reaction_name = parts[1] if len(parts) > 1 else ""
                        reactions.append({"id": reaction_id, "name": reaction_name})
            elif in_reaction_section and line.startswith(" "):
                reaction_line = line.strip()
                if reaction_line:
                    parts = reaction_line.split(None, 1)
                    if len(parts) >= 1:
                        reaction_id = parts[0]
                        reaction_name = parts[1] if len(parts) > 1 else ""
                        if reaction_id not in [r.get("id") for r in reactions]:
                            reactions.append({"id": reaction_id, "name": reaction_name})
            elif line.startswith("REFERENCE") or line.startswith("PATHWAY_MAP") or line.startswith("ORTHOLOGY") or line.startswith("ENZYME"):
                in_reaction_section = False
            else:
                matches = reaction_pattern.findall(line)
                for match in matches:
                    if match not in [r.get("id") for r in reactions]:
                        reactions.append({"id": match, "name": ""})
        
        return reactions
    
    def fetch_pathway_data(self, pathway_id: str) -> Optional[Dict]:
        pathway_text = self.get_pathway_info(pathway_id)
        if pathway_text is None:
            return None
        
        parsed = self.parse_pathway_text(pathway_text)
        genes = self.extract_genes_from_text(pathway_text)
        compounds = self.extract_compounds_from_text(pathway_text)
        reactions = self.extract_reactions_from_text(pathway_text)
        
        return {
            "pathway_id": pathway_id,
            "entry": parsed.get("entry", pathway_id),
            "name": parsed.get("name", ""),
            "description": parsed.get("description", ""),
            "classes": parsed.get("classes", []),
            "genes": genes,
            "compounds": compounds,
            "reactions": reactions,
            "raw_text": pathway_text
        }


def save_pathway_data(pathway_data: Dict, output_dir: Path):
    pathway_id = pathway_data["pathway_id"]
    output_file = output_dir / f"{pathway_id}.json"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(pathway_data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    client = KEGGAPIClient()
    
    test_pathway = "hsa00010"
    print(f"Testing API with pathway: {test_pathway}")
    
    data = client.fetch_pathway_data(test_pathway)
    if data:
        print(f"Successfully fetched data for {test_pathway}")
        print(f"Pathway name: {data.get('name', 'N/A')}")
        print(f"Genes: {len(data.get('genes', []))}")
        print(f"Compounds: {len(data.get('compounds', []))}")
        print(f"Reactions: {len(data.get('reactions', []))}")
    else:
        print(f"Failed to fetch data for {test_pathway}")

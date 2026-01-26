import json
import time
from pathlib import Path
from typing import Dict, Optional, List
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE_URL = "https://api.openalex.org"


class OpenAlexAPIClient:
    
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
    
    def search_papers(self, query: str, limit: int = 100, per_page: int = 25) -> List[Dict]:
        self._rate_limit()
        
        all_results = []
        page = 1
        
        while len(all_results) < limit:
            url = f"{self.base_url}/works"
            params = {
                "search": query,
                "per_page": min(per_page, limit - len(all_results)),
                "page": page,
                "filter": "is_oa:true,type:article"
            }
            
            try:
                response = self.session.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()
                
                results = data.get("results", [])
                if not results:
                    break
                
                all_results.extend(results)
                
                if len(all_results) >= limit or len(results) < per_page:
                    break
                
                page += 1
                self._rate_limit()
            except requests.exceptions.RequestException:
                break
        
        return all_results[:limit]
    
    def search_by_concepts(self, concept_ids: List[str], limit: int = 100, per_page: int = 25) -> List[Dict]:
        self._rate_limit()
        
        all_results = []
        page = 1
        
        concept_filter = "|".join([f"concepts.id:{cid}" for cid in concept_ids])
        
        while len(all_results) < limit:
            url = f"{self.base_url}/works"
            params = {
                "filter": f"{concept_filter},is_oa:true,type:article",
                "per_page": min(per_page, limit - len(all_results)),
                "page": page
            }
            
            try:
                response = self.session.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()
                
                results = data.get("results", [])
                if not results:
                    break
                
                all_results.extend(results)
                
                if len(all_results) >= limit or len(results) < per_page:
                    break
                
                page += 1
                self._rate_limit()
            except requests.exceptions.RequestException:
                break
        
        return all_results[:limit]
    
    def get_paper_by_id(self, paper_id: str) -> Optional[Dict]:
        self._rate_limit()
        
        if not paper_id.startswith("W"):
            paper_id = f"W{paper_id}"
        
        url = f"{self.base_url}/works/{paper_id}"
        
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException:
            return None
    
    def fetch_paper_data(self, paper_id: str) -> Optional[Dict]:
        return self.get_paper_by_id(paper_id)


def save_paper_data(paper_data: Dict, output_dir: Path):
    paper_id = paper_data.get("id", "").replace("https://openalex.org/", "")
    if not paper_id:
        paper_id = paper_data.get("id", "unknown")
    
    output_file = output_dir / f"{paper_id.replace('/', '_')}.json"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(paper_data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    client = OpenAlexAPIClient()
    
    print("Testing OpenAlex API...")
    print("\n1. Searching for 'glycolysis pathway':")
    results = client.search_papers("glycolysis pathway", limit=5)
    print(f"   Found {len(results)} papers")
    if results:
        print(f"   First paper: {results[0].get('title', 'N/A')[:60]}...")
    
    print("\n2. Getting paper details:")
    if results:
        paper_id = results[0].get("id", "").replace("https://openalex.org/", "")
        paper = client.get_paper_by_id(paper_id)
        if paper:
            print(f"   Title: {paper.get('title', 'N/A')[:60]}...")
            print(f"   DOI: {paper.get('doi', 'N/A')}")
            print(f"   Citations: {paper.get('cited_by_count', 0)}")

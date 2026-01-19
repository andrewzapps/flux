import json
import time
from pathlib import Path
from typing import Dict, Optional
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE_URL = "https://reactome.org/ContentService"


class ReactomeAPIClient:
    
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
    
    def get_pathway_details(self, pathway_id: str) -> Optional[Dict]:
        self._rate_limit()
        
        url = f"{self.base_url}/query/enhanced/id/{pathway_id}"
        
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching pathway {pathway_id}: {e}")
            return None
    
    def get_contained_events(self, pathway_id: str) -> Optional[Dict]:
        self._rate_limit()
        
        url = f"{self.base_url}/query/enhanced/{pathway_id}/containedEvents"
        
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching contained events for {pathway_id}: {e}")
            return None
    
    def fetch_pathway_data(self, pathway_id: str) -> Optional[Dict]:
        details = self.get_pathway_details(pathway_id)
        if details is None:
            return None
        
        contained_events = self.get_contained_events(pathway_id)
        
        return {
            "pathway_id": pathway_id,
            "details": details,
            "contained_events": contained_events
        }


def save_pathway_data(pathway_data: Dict, output_dir: Path):
    pathway_id = pathway_data["pathway_id"]
    output_file = output_dir / f"{pathway_id}.json"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(pathway_data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    client = ReactomeAPIClient()
    
    test_pathway = "R-HSA-73857"
    print(f"Testing API with pathway: {test_pathway}")
    
    data = client.fetch_pathway_data(test_pathway)
    if data:
        print(f"Successfully fetched data for {test_pathway}")
        print(f"Pathway name: {data['details'].get('displayName', 'N/A')}")
    else:
        print(f"Failed to fetch data for {test_pathway}")

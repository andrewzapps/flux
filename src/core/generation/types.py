from dataclasses import dataclass
from typing import List, Dict, Optional
from core.retrieval.search.hybrid_retrieve_rerank import RetrievedChunk


@dataclass
class GenerationInput:
    question: str
    chunks: List[RetrievedChunk]
    kg_results: Optional[Dict] = None
    retrieval_metadata: Optional[Dict] = None
    
    def __post_init__(self):
        if self.retrieval_metadata is None:
            self.retrieval_metadata = {}

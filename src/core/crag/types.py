from dataclasses import dataclass
from typing import List, Dict, Optional, Literal


@dataclass
class Document:
    id: str
    text: str
    metadata: Dict
    score: Optional[float] = None
    source: Optional[str] = None
    
    def __post_init__(self):
        if self.source is None:
            self.source = self.metadata.get("source", "unknown")


@dataclass
class JudgeResult:
    verdict: Literal["good", "partial", "bad"]
    relevant_doc_ids: List[str]
    missing_aspects: List[str]
    unsupported_claims: List[str]
    confidence: float
    
    def to_dict(self) -> Dict:
        return {
            "verdict": self.verdict,
            "relevant_doc_ids": self.relevant_doc_ids,
            "missing_aspects": self.missing_aspects,
            "unsupported_claims": self.unsupported_claims,
            "confidence": self.confidence
        }

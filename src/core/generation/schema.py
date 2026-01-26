import os
from typing import List, Dict, Optional, Literal
from pydantic import BaseModel, Field, field_validator, model_serializer


class Citation(BaseModel):
    chunk_id: str
    source: Literal["neo4j", "postgres", "openalex"]
    reactome_stid: Optional[str] = None
    span: Optional[str] = None
    quote: Optional[str] = None


class Claim(BaseModel):
    text: str
    supporting_citation_ids: List[str] = Field(default_factory=list)


class UsedSources(BaseModel):
    kg_anchors: List[str] = Field(default_factory=list)
    chunk_ids: List[str] = Field(default_factory=list)
    source_breakdown: Dict[str, int] = Field(default_factory=dict)


class FinalAnswer(BaseModel):
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    claims: List[Claim] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    retrieval_quality: Literal["good", "partial", "bad"]
    used_sources: UsedSources = Field(default_factory=UsedSources)
    warnings: List[str] = Field(default_factory=list)
    reasoning_summary: str
    dataset_version: str = Field(default_factory=lambda: os.getenv("DATASET_VERSION", "1.0.0"))
    pipeline_version: str = Field(default_factory=lambda: os.getenv("PIPELINE_VERSION", "1.0.0"))
    
    @field_validator("reasoning_summary")
    @classmethod
    def validate_reasoning_summary(cls, v: str) -> str:
        if not v or len(v.strip()) < 10:
            raise ValueError("reasoning_summary must be at least 10 characters")
        sentences = v.split(".")
        if len(sentences) > 4:
            raise ValueError("reasoning_summary should be 1-3 sentences (max 4)")
        return v.strip()
    
    @model_serializer
    def serialize_model(self):
        return {
            "answer": self.answer,
            "citations": [c.model_dump() for c in sorted(self.citations, key=lambda x: x.chunk_id)],
            "claims": [c.model_dump() for c in self.claims],
            "confidence": self.confidence,
            "retrieval_quality": self.retrieval_quality,
            "used_sources": self.used_sources.model_dump(),
            "warnings": sorted(self.warnings),
            "reasoning_summary": self.reasoning_summary,
            "dataset_version": self.dataset_version,
            "pipeline_version": self.pipeline_version,
        }

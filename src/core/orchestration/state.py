import sys
from pathlib import Path
from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Optional, Any
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))
from core.retrieval.search.hybrid_retrieve_rerank import RetrievedChunk
from core.crag.types import JudgeResult
from core.generation.schema import FinalAnswer
from core.generation.tracing import TraceEvent


class GraphState(BaseModel):
    question: str = Field(..., description="Original user question")
    enhanced_query: Optional[str] = Field(None, description="Query after compression/expansion")
    decomposed_queries: List[str] = Field(default_factory=list, description="Sub-queries if decomposition used")
    query_embedding: Optional[List[float]] = Field(None, description="Embedded query vector (as list for JSON serialization)")
    kg_chunks: List[Any] = Field(default_factory=list, description="Neo4j knowledge graph results")
    postgres_chunks: List[Any] = Field(default_factory=list, description="PostgreSQL RAG results")
    merged_chunks: List[Any] = Field(default_factory=list, description="Combined KG + PostgreSQL results")
    judge_result: Optional[Dict] = Field(None, description="CRAG judge verdict")
    kg_results: Optional[Dict] = Field(None, description="KG pathway metadata")
    retrieval_metadata: Dict = Field(default_factory=dict, description="Retrieval stats, sources, etc.")
    final_answer: Optional[Dict] = Field(None, description="Generated final answer")
    cache_hits: Dict[str, bool] = Field(default_factory=dict, description="Track what was cached")
    errors: List[str] = Field(default_factory=list, description="Any errors encountered")
    trace_events: List[Dict] = Field(default_factory=list, description="Progress trace events")
    
    class Config:
        arbitrary_types_allowed = True
    
    @field_validator("kg_chunks", "postgres_chunks", "merged_chunks", mode="before")
    @classmethod
    def validate_chunks(cls, v):
        if v is None:
            return []
        if isinstance(v, list):
            result = []
            for item in v:
                if isinstance(item, RetrievedChunk):
                    result.append({
                        "text": item.text,
                        "metadata": item.metadata,
                        "doc_id": item.doc_id,
                        "dense_score": item.dense_score,
                        "bm25_score": item.bm25_score,
                        "cross_score": item.cross_score
                    })
                elif isinstance(item, dict):
                    result.append(item)
                else:
                    result.append(item)
            return result
        return v
    
    @field_validator("judge_result", mode="before")
    @classmethod
    def validate_judge_result(cls, v):
        if v is None:
            return None
        if isinstance(v, JudgeResult):
            return v.to_dict()
        if isinstance(v, dict):
            return v
        return None
    
    @field_validator("final_answer", mode="before")
    @classmethod
    def validate_final_answer(cls, v):
        if v is None:
            return None
        if isinstance(v, FinalAnswer):
            return v.model_dump()
        if isinstance(v, dict):
            return v
        return None
    
    @field_validator("trace_events", mode="before")
    @classmethod
    def validate_trace_events(cls, v):
        if v is None:
            return []
        if isinstance(v, list):
            result = []
            for item in v:
                if isinstance(item, TraceEvent):
                    result.append({
                        "type": item.type,
                        "message": item.message,
                        "metadata": item.metadata,
                        "timestamp": item.timestamp
                    })
                elif isinstance(item, dict):
                    result.append(item)
                else:
                    result.append(item)
            return result
        return v
    
    def get_query_embedding_array(self) -> Optional[np.ndarray]:
        if self.query_embedding:
            return np.array(self.query_embedding, dtype=np.float32)
        return None
    
    def set_query_embedding_array(self, embedding: np.ndarray):
        self.query_embedding = embedding.tolist()
    
    def get_retrieved_chunks(self, field_name: str) -> List[RetrievedChunk]:
        chunks_data = getattr(self, field_name, [])
        result = []
        for chunk_dict in chunks_data:
            if isinstance(chunk_dict, dict):
                result.append(RetrievedChunk(
                    text=chunk_dict.get("text", ""),
                    metadata=chunk_dict.get("metadata", {}),
                    doc_id=chunk_dict.get("doc_id", ""),
                    dense_score=chunk_dict.get("dense_score"),
                    bm25_score=chunk_dict.get("bm25_score"),
                    cross_score=chunk_dict.get("cross_score")
                ))
            elif isinstance(chunk_dict, RetrievedChunk):
                result.append(chunk_dict)
        return result
    
    def get_judge_result(self) -> Optional[JudgeResult]:
        if self.judge_result is None:
            return None
        if isinstance(self.judge_result, dict):
            return JudgeResult(
                verdict=self.judge_result.get("verdict", "bad"),
                relevant_doc_ids=self.judge_result.get("relevant_doc_ids", []),
                missing_aspects=self.judge_result.get("missing_aspects", []),
                unsupported_claims=self.judge_result.get("unsupported_claims", []),
                confidence=self.judge_result.get("confidence", 0.0)
            )
        return self.judge_result
    
    def get_final_answer(self) -> Optional[FinalAnswer]:
        if self.final_answer is None:
            return None
        if isinstance(self.final_answer, dict):
            return FinalAnswer(**self.final_answer)
        return self.final_answer

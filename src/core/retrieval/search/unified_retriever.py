import os
import sys
import logging
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent.parent / "src"))
from core.retrieval.search.hybrid_retrieve_rerank import HybridRetrieverReranker, RetrievedChunk
from core.retrieval.search.kg_retrieve import KnowledgeGraphRetriever
from core.crag.judge import judge_retrieval
from core.crag.subqueries import generate_subqueries
from core.crag.types import Document, JudgeResult
from core.retrieval.query_ingestion.expand import expand_query
from core.providers import get_embedding_provider

load_dotenv()

logger = logging.getLogger(__name__)


class UnifiedRetriever:
    
    def __init__(
        self,
        kg_retriever: KnowledgeGraphRetriever = None,
        postgres_retriever: HybridRetrieverReranker = None,
        kg_enabled: bool = None,
        max_reretrieval_attempts: int = 1
    ):
        self.kg_retriever = kg_retriever or KnowledgeGraphRetriever()
        self.postgres_retriever = postgres_retriever
        self.kg_enabled = kg_enabled if kg_enabled is not None else os.getenv("KG_RETRIEVAL_ENABLED", "true").lower() == "true"
        self.max_reretrieval_attempts = max_reretrieval_attempts
    
    def retrieve(self, query: str, question: str = None) -> tuple[List[RetrievedChunk], Dict]:
        judge_question = question or query
        
        metadata = {
            "retrieval_source": None,
            "judge_verdict": None,
            "judge_confidence": None,
            "missing_aspects": [],
            "reretrieval_attempts": 0
        }
        
        kg_chunks = []
        if self.kg_enabled:
            try:
                kg_chunks = self.kg_retriever.retrieve(query)
            except Exception as e:
                logger.warning(f"Knowledge graph retrieval failed: {e}")
                kg_chunks = []
        
        if not self.postgres_retriever:
            metadata["retrieval_source"] = "kg"
            return kg_chunks, metadata
        
        postgres_chunks = self.postgres_retriever.retrieve(query)
        
        if not postgres_chunks:
            metadata["retrieval_source"] = "kg" if kg_chunks else "postgres"
            return kg_chunks, metadata
        
        judge_result = judge_retrieval(judge_question, [
            Document(
                id=chunk.doc_id,
                text=chunk.text,
                metadata=chunk.metadata
            )
            for chunk in postgres_chunks
        ])
        
        metadata["judge_verdict"] = judge_result.verdict
        metadata["judge_confidence"] = judge_result.confidence
        metadata["missing_aspects"] = judge_result.missing_aspects
        
        if judge_result.verdict == "good" and judge_result.confidence >= 0.7:
            merged = self._merge_chunks(kg_chunks, postgres_chunks)
            metadata["retrieval_source"] = "both" if kg_chunks else "postgres"
            return merged, metadata
        
        reretrieval_attempts = 0
        current_query = query
        
        while reretrieval_attempts < self.max_reretrieval_attempts:
            reretrieval_attempts += 1
            metadata["reretrieval_attempts"] = reretrieval_attempts
            
            if judge_result.missing_aspects:
                subqueries = generate_subqueries(judge_question, judge_result.missing_aspects)
                if subqueries:
                    expanded_query = f"{current_query} {' '.join(subqueries)}"
                else:
                    expanded_query = expand_query(current_query, use_llm=True)
            else:
                expanded_query = expand_query(current_query, use_llm=True)
            
            reretrieved_chunks = self.postgres_retriever.retrieve(expanded_query)
            
            if not reretrieved_chunks:
                break
            
            reretrieve_judge_result = judge_retrieval(judge_question, [
                Document(
                    id=chunk.doc_id,
                    text=chunk.text,
                    metadata=chunk.metadata
                )
                for chunk in reretrieved_chunks
            ])
            
            if reretrieve_judge_result.verdict == "good" and reretrieve_judge_result.confidence >= 0.7:
                merged = self._merge_chunks(kg_chunks, reretrieved_chunks)
                metadata["retrieval_source"] = "both" if kg_chunks else "postgres"
                metadata["judge_verdict"] = reretrieve_judge_result.verdict
                metadata["judge_confidence"] = reretrieve_judge_result.confidence
                metadata["missing_aspects"] = reretrieve_judge_result.missing_aspects
                return merged, metadata
            
            judge_result = reretrieve_judge_result
            current_query = expanded_query
            postgres_chunks = reretrieved_chunks
        
        merged = self._merge_chunks(kg_chunks, postgres_chunks)
        metadata["retrieval_source"] = "both" if kg_chunks else "postgres"
        return merged, metadata
    
    def _merge_chunks(self, kg_chunks: List[RetrievedChunk], postgres_chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
        merged = {}
        
        for chunk in kg_chunks:
            merged[chunk.doc_id] = chunk
        
        for chunk in postgres_chunks:
            if chunk.doc_id not in merged:
                merged[chunk.doc_id] = chunk
        
        return list(merged.values())

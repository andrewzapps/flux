import hashlib
import os
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from collections import defaultdict
import psycopg2
from psycopg2.extras import RealDictCursor
import numpy as np
from dotenv import load_dotenv

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_ollama import OllamaEmbeddings

load_dotenv()


@dataclass
class RetrievedChunk:
    text: str
    metadata: Dict
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    cross_score: Optional[float] = None
    doc_id: str = field(default="")
    
    def __post_init__(self):
        if not self.doc_id:
            if "doc_id" in self.metadata:
                self.doc_id = self.metadata["doc_id"]
            else:
                self.doc_id = hashlib.md5(self.text.encode()).hexdigest()[:12]


class HybridRetrieverReranker:
    def __init__(
        self,
        documents: List[Dict],
        embedding_model: str = "nomic-embed-text",
        cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k_dense: int = 20,
        top_k_bm25: int = 20,
        top_k_final: int = 5
    ):
        self.top_k_dense = top_k_dense
        self.top_k_bm25 = top_k_bm25
        self.top_k_final = top_k_final
        
        self.embedding_model = embedding_model
        self.query_embeddings = OllamaEmbeddings(model=embedding_model)
        
        self.documents = documents
        self.chunks: List[RetrievedChunk] = []
        
        langchain_docs = []
        for doc in documents:
            text = doc.get("text", "")
            metadata = doc.get("metadata", {})
            
            if "doc_id" not in metadata or not metadata.get("doc_id"):
                source = metadata.get("source") or "unknown"
                external_id = metadata.get("external_id") or "unknown"
                chunk_index = metadata.get("chunk_index", 0)
                doc_id = f"{source}_{external_id}_{chunk_index}"
                metadata["doc_id"] = doc_id
            
            langchain_docs.append(Document(page_content=text, metadata=metadata))
        
        self.langchain_docs = langchain_docs
        
        self.bm25_retriever = BM25Retriever.from_documents(langchain_docs)
        self.bm25_retriever.k = top_k_bm25
        
        self.cross_encoder = HuggingFaceCrossEncoder(model_name=cross_encoder_model)
        
        self.db_conn_params = {
            "host": os.getenv("POSTGRES_HOST", "localhost"),
            "port": os.getenv("POSTGRES_PORT", "5432"),
            "database": os.getenv("POSTGRES_DB", "misky"),
            "user": os.getenv("POSTGRES_USER", "misky"),
            "password": os.getenv("POSTGRES_PASSWORD", "")
        }
    
    def _query_pgvector(self, query_embedding: np.ndarray, top_k: int) -> List[RetrievedChunk]:
        conn = psycopg2.connect(**self.db_conn_params)
        cur = conn.cursor(cursor_factory=RealDictCursor)
        
        embedding_list = query_embedding.tolist()
        
        cur.execute("""
            SELECT 
                c.id,
                c.chunk_index,
                c.content,
                c.metadata,
                d.source,
                d.external_id,
                d.title as pathway_name,
                1 - (c.embedding <=> %s::vector) as similarity
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            WHERE c.embedding IS NOT NULL
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        """, (embedding_list, embedding_list, top_k))
        
        results = cur.fetchall()
        cur.close()
        conn.close()
        
        dense_results = []
        for i, row in enumerate(results):
            metadata = row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {}
            
            source = row.get("source") or "unknown"
            external_id = row.get("external_id") or "unknown"
            chunk_index = row.get("chunk_index")
            if chunk_index is None:
                chunk_index = 0
            
            doc_id = f"{source}_{external_id}_{chunk_index}"
            
            metadata.update({
                "source": source,
                "doc_id": doc_id,
                "pathway_name": row.get("pathway_name", ""),
                "external_id": external_id
            })
            
            similarity = float(row.get("similarity", 0.0))
            dense_results.append(RetrievedChunk(
                text=row.get("content", ""),
                metadata=metadata,
                dense_score=similarity,
                doc_id=doc_id
            ))
        
        return dense_results
    
    def retrieve(self, query: str) -> List[RetrievedChunk]:
        query_embedding_array = np.array(self.query_embeddings.embed_query(query))
        dense_results = self._query_pgvector(query_embedding_array, self.top_k_dense)
        bm25_results = self.bm25_retriever.invoke(query)
        
        merged = {}
        
        for chunk in dense_results:
            doc_id = chunk.doc_id
            if doc_id not in merged:
                merged[doc_id] = chunk
            else:
                merged[doc_id].dense_score = chunk.dense_score
        
        for i, doc in enumerate(bm25_results):
            doc_id = doc.metadata.get("doc_id")
            if not doc_id:
                source = doc.metadata.get("source") or "unknown"
                external_id = doc.metadata.get("external_id") or "unknown"
                chunk_index = doc.metadata.get("chunk_index", 0)
                doc_id = f"{source}_{external_id}_{chunk_index}"
            
            if doc_id not in merged:
                merged[doc_id] = RetrievedChunk(
                    text=doc.page_content,
                    metadata=doc.metadata,
                    doc_id=doc_id
                )
            
            rank_score = 1.0 / (i + 1)
            if merged[doc_id].bm25_score is None or rank_score > merged[doc_id].bm25_score:
                merged[doc_id].bm25_score = rank_score
        
        candidates = list(merged.values())
        
        query_chunk_pairs = [(query, chunk.text) for chunk in candidates]
        cross_scores = self.cross_encoder.score(query_chunk_pairs)
        
        for chunk, score in zip(candidates, cross_scores):
            chunk.cross_score = float(score)
        
        candidates.sort(key=lambda x: x.cross_score if x.cross_score is not None else -1.0, reverse=True)
        
        return candidates[:self.top_k_final]



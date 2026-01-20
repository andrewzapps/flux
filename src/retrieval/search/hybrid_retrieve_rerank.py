import hashlib
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from collections import defaultdict

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.cross_encoders import HuggingFaceCrossEncoder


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
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k_dense: int = 20,
        top_k_bm25: int = 20,
        top_k_final: int = 5
    ):
        self.top_k_dense = top_k_dense
        self.top_k_bm25 = top_k_bm25
        self.top_k_final = top_k_final
        
        self.documents = documents
        self.chunks: List[RetrievedChunk] = []
        
        langchain_docs = []
        for doc in documents:
            text = doc.get("text", "")
            metadata = doc.get("metadata", {})
            doc_id = metadata.get("doc_id", hashlib.md5(text.encode()).hexdigest()[:12])
            metadata["doc_id"] = doc_id
            langchain_docs.append(Document(page_content=text, metadata=metadata))
        
        self.langchain_docs = langchain_docs
        texts = [doc.page_content for doc in langchain_docs]
        
        embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.vectorstore = FAISS.from_documents(langchain_docs, embeddings)
        self.dense_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": top_k_dense}
        )
        
        self.bm25_retriever = BM25Retriever.from_documents(langchain_docs)
        self.bm25_retriever.k = top_k_bm25
        
        self.cross_encoder = HuggingFaceCrossEncoder(model_name=cross_encoder_model)
        
        doc_id_to_chunk = {}
        for doc in langchain_docs:
            chunk = RetrievedChunk(
                text=doc.page_content,
                metadata=doc.metadata,
                doc_id=doc.metadata.get("doc_id", "")
            )
            doc_id_to_chunk[chunk.doc_id] = chunk
        
        self.doc_id_to_chunk = doc_id_to_chunk
    
    def retrieve(self, query: str) -> List[RetrievedChunk]:
        dense_results = self.dense_retriever.invoke(query)
        bm25_results = self.bm25_retriever.invoke(query)
        
        merged = defaultdict(lambda: RetrievedChunk(text="", metadata={}))
        
        for i, doc in enumerate(dense_results):
            doc_id = doc.metadata.get("doc_id", hashlib.md5(doc.page_content.encode()).hexdigest()[:12])
            if doc_id not in merged:
                merged[doc_id] = RetrievedChunk(
                    text=doc.page_content,
                    metadata=doc.metadata,
                    doc_id=doc_id
                )
            
            rank_score = 1.0 / (i + 1)
            merged[doc_id].dense_score = rank_score
        
        for i, doc in enumerate(bm25_results):
            doc_id = doc.metadata.get("doc_id", hashlib.md5(doc.page_content.encode()).hexdigest()[:12])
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



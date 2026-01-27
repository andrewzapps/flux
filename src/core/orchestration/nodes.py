import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))
from core.orchestration.state import GraphState
from core.retrieval.query_ingestion.compress import compress_query, should_compress_pre_retrieval
from core.retrieval.query_ingestion.expand import expand_query, should_expand_pre_retrieval
from core.retrieval.query_ingestion.embed_query import chunk_and_embed_query
from core.retrieval.search.kg_retrieve import KnowledgeGraphRetriever
from core.retrieval.search.hybrid_retrieve_rerank import HybridRetrieverReranker, RetrievedChunk
from core.crag.judge import judge_retrieval
from core.crag.subqueries import generate_subqueries
from core.crag.types import Document
from core.generation import FinalAnswerGenerator, GenerationInput
from core.generation.tracing import TraceEvent
from core.providers import get_embedding_provider, get_chat_provider
from core.cache import RAGCache, Cache

_rag_cache = None


def log_step(step_name: str, status: str = "start", details: str = None, elapsed: float = None):
    if status == "start":
        msg = f"  {step_name}..."
    elif status == "done":
        msg = f"  {step_name}"
        if details:
            msg += f" ({details})"
        if elapsed is not None and elapsed >= 0.5:
            msg += f" [{elapsed:.1f}s]"
    elif status == "cache":
        msg = f"  {step_name} (cached)"
        if elapsed is not None and elapsed >= 0.5:
            msg += f" [{elapsed:.1f}s]"
    elif status == "skip":
        msg = f"  {step_name} (skipped)"
    elif status == "error":
        msg = f"  {step_name} (error"
        if details:
            msg += f": {details}"
        msg += ")"
    else:
        msg = f"  {step_name}"
    
    print(msg, flush=True)


def get_rag_cache():
    global _rag_cache
    if _rag_cache is None:
        _rag_cache = RAGCache()
    return _rag_cache


def add_trace_event(state: Dict, event: TraceEvent):
    if "trace_events" not in state:
        state["trace_events"] = []
    state["trace_events"].append({
        "type": event.type,
        "message": event.message,
        "metadata": event.metadata,
        "timestamp": event.timestamp
    })


def enhance_query_node(state: dict) -> dict:
    start = time.time()
    log_step("Enhancing query")
    
    validated = GraphState(**state)
    query = validated.question
    
    should_compress = should_compress_pre_retrieval(query)
    should_expand = should_expand_pre_retrieval(query)
    
    if should_compress:
        enhanced = compress_query(query, use_llm=False)
        log_step("Enhancing query", "done", "compressed", time.time() - start)
        add_trace_event(state, TraceEvent(
            type="action",
            message=f"Compressed query: {query[:50]}...",
            metadata={"original_length": len(query), "compressed_length": len(enhanced)}
        ))
    elif should_expand:
        enhanced = expand_query(query, use_llm=False)
        log_step("Enhancing query", "done", "expanded", time.time() - start)
        add_trace_event(state, TraceEvent(
            type="action",
            message=f"Expanded query: {query[:50]}...",
            metadata={"original_length": len(query), "expanded_length": len(enhanced)}
        ))
    else:
        enhanced = query
        log_step("Enhancing query", "skip", None, time.time() - start)
    
    state["enhanced_query"] = enhanced
    return state


def decompose_query_node(state: dict) -> dict:
    start = time.time()
    log_step("Breaking down query")
    
    validated = GraphState(**state)
    query = validated.enhanced_query or validated.question
    
    system_prompt = """You are a query decomposition expert. Break down complex questions into simpler sub-queries that can be answered independently.

Given a question, generate 2-4 sub-queries that cover different aspects of the question.

Return a JSON object with a "subqueries" array containing the sub-queries.

Example:
{
  "subqueries": [
    "What is the function of protein X?",
    "What pathways involve protein X?",
    "What diseases are associated with protein X?"
  ]
}"""
    
    chat_provider = get_chat_provider(temperature=0.3)
    
    import json
    response = chat_provider.complete(
        system=system_prompt,
        messages=[{"role": "user", "content": f"Question: {query}"}]
    )
    
    if response.startswith("```json"):
        response = response[7:]
    if response.startswith("```"):
        response = response[3:]
    if response.endswith("```"):
        response = response[:-3]
    response = response.strip()
    
    result = json.loads(response)
    subqueries = result.get("subqueries", [])
    
    if isinstance(subqueries, list) and len(subqueries) > 0:
        state["decomposed_queries"] = [str(sq) for sq in subqueries if sq]
        log_step("Breaking down query", "done", f"{len(state['decomposed_queries'])} parts", time.time() - start)
        add_trace_event(state, TraceEvent(
            type="action",
            message=f"Decomposed query into {len(state['decomposed_queries'])} sub-queries",
            metadata={"subquery_count": len(state["decomposed_queries"])}
        ))
    else:
        state["decomposed_queries"] = []
        log_step("Breaking down query", "skip", None, time.time() - start)
    
    return state


def embed_query_node(state: dict) -> dict:
    start = time.time()
    log_step("Embedding query")
    
    validated = GraphState(**state)
    query = validated.enhanced_query or validated.question
    
    embedding_provider = get_embedding_provider()
    rag_cache = get_rag_cache()
    
    cached_embedding = None
    if rag_cache is not None:
        cached_embedding = rag_cache.get_embedding(query)
    
    if cached_embedding is not None:
        state["query_embedding"] = cached_embedding.tolist() if isinstance(cached_embedding, np.ndarray) else cached_embedding
        state.setdefault("cache_hits", {})["embedding"] = True
        log_step("Embedding query", "cache", "cached", time.time() - start)
        add_trace_event(state, TraceEvent(
            type="action",
            message="Retrieved query embedding from cache",
            metadata={"cache_hit": True}
        ))
    else:
        embedding = embedding_provider.embed_query(query)
        embedding_list = embedding.tolist() if isinstance(embedding, np.ndarray) else embedding
        state["query_embedding"] = embedding_list
        if rag_cache is not None:
            rag_cache.set_embedding(query, embedding)
        state.setdefault("cache_hits", {})["embedding"] = False
        log_step("Embedding query", "done", None, time.time() - start)
        add_trace_event(state, TraceEvent(
            type="action",
            message="Generated query embedding",
            metadata={"cache_hit": False, "embedding_dim": len(embedding_list)}
        ))
    
    return state


def retrieve_kg_node(state: dict) -> dict:
    start = time.time()
    log_step("Searching pathways")
    
    validated = GraphState(**state)
    query = validated.enhanced_query or validated.question
    query_embedding = validated.get_query_embedding_array()
    
    if query_embedding is None:
        state.setdefault("errors", []).append("No query embedding available for KG retrieval")
        state["kg_chunks"] = []
        log_step("Searching pathways", "skip", None, time.time() - start)
        return state
    
    kg_retriever = KnowledgeGraphRetriever()
    kg_chunks = kg_retriever.retrieve(query)
    
    kg_results = None
    if kg_chunks:
        pathways = []
        for chunk in kg_chunks:
            pathway_id = chunk.metadata.get("pathway_id") or chunk.metadata.get("external_id")
            if pathway_id:
                pathways.append({
                    "pathway_id": pathway_id,
                    "external_id": chunk.metadata.get("external_id", ""),
                    "name": chunk.metadata.get("pathway_name", "")
                })
        if pathways:
            kg_results = {"pathways": pathways}
    
    state["kg_chunks"] = [
        {
            "text": chunk.text,
            "metadata": chunk.metadata,
            "doc_id": chunk.doc_id,
            "dense_score": chunk.dense_score,
            "bm25_score": chunk.bm25_score,
            "cross_score": chunk.cross_score
        }
        for chunk in kg_chunks
    ]
    state["kg_results"] = kg_results
    
    log_step("Searching pathways", "done", f"{len(kg_chunks)} found", time.time() - start)
    add_trace_event(state, TraceEvent(
        type="action",
        message=f"Retrieved {len(kg_chunks)} chunks from knowledge graph",
        metadata={"kg_chunks": len(kg_chunks)}
    ))
    
    return state


def retrieve_postgres_node(state: dict) -> dict:
    start = time.time()
    log_step("Searching documents")
    
    validated = GraphState(**state)
    query = validated.enhanced_query or validated.question
    
    from core.providers import get_db_client
    db_client = get_db_client(read_only=True)
    sql = """
    SELECT 
        c.content as text, 
        c.metadata, 
        c.id as doc_id, 
        c.chunk_index, 
        d.source, 
        d.external_id
    FROM chunks c
    JOIN documents d ON c.document_id = d.id
    ORDER BY c.chunk_index
    LIMIT 1000
    """
    
    documents_data = db_client.query(sql)
    
    if not documents_data:
        state["postgres_chunks"] = []
        log_step("Searching documents", "done", "none found", time.time() - start)
        return state
    
    postgres_retriever = HybridRetrieverReranker(documents=documents_data)
    rag_cache = get_rag_cache()
    
    cached_result = None
    cached_chunks = []
    if rag_cache is not None:
        cached_result = rag_cache.get_retrieval(query, top_k=5)
    if cached_result is not None:
        doc_ids, scores = cached_result
        for doc_id, score in zip(doc_ids, scores):
            for doc in documents_data:
                if str(doc.get("doc_id")) == str(doc_id):
                    cached_chunks.append(RetrievedChunk(
                        text=doc.get("text", ""),
                        metadata=doc.get("metadata", {}),
                        doc_id=str(doc_id),
                        dense_score=score
                    ))
                    break
    
    if cached_chunks:
        state["postgres_chunks"] = [
            {
                "text": chunk.text,
                "metadata": chunk.metadata,
                "doc_id": chunk.doc_id,
                "dense_score": chunk.dense_score,
                "bm25_score": chunk.bm25_score,
                "cross_score": chunk.cross_score
            }
            for chunk in cached_chunks
        ]
        state.setdefault("cache_hits", {})["retrieval"] = True
        log_step("Searching documents", "cache", f"{len(cached_chunks)} found", time.time() - start)
        add_trace_event(state, TraceEvent(
            type="action",
            message=f"Retrieved {len(cached_chunks)} chunks from cache",
            metadata={"cache_hit": True, "chunks": len(cached_chunks)}
        ))
    else:
        chunks = postgres_retriever.retrieve(query)
        
        doc_ids = [chunk.doc_id for chunk in chunks]
        scores = [chunk.dense_score or 0.0 for chunk in chunks]
        if rag_cache is not None:
            rag_cache.set_retrieval(query, doc_ids, scores, top_k=5)
        
        state["postgres_chunks"] = [
            {
                "text": chunk.text,
                "metadata": chunk.metadata,
                "doc_id": chunk.doc_id,
                "dense_score": chunk.dense_score,
                "bm25_score": chunk.bm25_score,
                "cross_score": chunk.cross_score
            }
            for chunk in chunks
        ]
        state.setdefault("cache_hits", {})["retrieval"] = False
        log_step("Searching documents", "done", f"{len(chunks)} found", time.time() - start)
        add_trace_event(state, TraceEvent(
            type="action",
            message=f"Retrieved {len(chunks)} chunks from PostgreSQL",
            metadata={"cache_hit": False, "chunks": len(chunks)}
        ))
    
    return state


def merge_chunks_node(state: dict) -> dict:
    start = time.time()
    
    validated = GraphState(**state)
    
    kg_chunks = validated.get_retrieved_chunks("kg_chunks")
    postgres_chunks = validated.get_retrieved_chunks("postgres_chunks")
    
    merged = {}
    for chunk in kg_chunks:
        merged[chunk.doc_id] = chunk
    
    for chunk in postgres_chunks:
        if chunk.doc_id not in merged:
            merged[chunk.doc_id] = chunk
    
    merged_list = list(merged.values())
    
    state["merged_chunks"] = [
        {
            "text": chunk.text,
            "metadata": chunk.metadata,
            "doc_id": chunk.doc_id,
            "dense_score": chunk.dense_score,
            "bm25_score": chunk.bm25_score,
            "cross_score": chunk.cross_score
        }
        for chunk in merged_list
    ]
    
    add_trace_event(state, TraceEvent(
        type="action",
        message=f"Merged {len(merged_list)} chunks (KG: {len(kg_chunks)}, PostgreSQL: {len(postgres_chunks)})",
        metadata={"total_chunks": len(merged_list), "kg_chunks": len(kg_chunks), "postgres_chunks": len(postgres_chunks)}
    ))
    
    return state


def judge_retrieval_node(state: dict) -> dict:
    start = time.time()
    log_step("Evaluating results")
    
    validated = GraphState(**state)
    question = validated.question
    
    merged_chunks = validated.get_retrieved_chunks("merged_chunks")
    if not merged_chunks:
        postgres_chunks = validated.get_retrieved_chunks("postgres_chunks")
        kg_chunks = validated.get_retrieved_chunks("kg_chunks")
        merged_chunks = postgres_chunks + kg_chunks
    
    if not merged_chunks:
        state["judge_result"] = {
            "verdict": "bad",
            "relevant_doc_ids": [],
            "missing_aspects": ["No documents retrieved"],
            "unsupported_claims": [],
            "confidence": 1.0
        }
        state.setdefault("retrieval_metadata", {})["judge_verdict"] = "bad"
        state.setdefault("retrieval_metadata", {})["judge_confidence"] = 1.0
        log_step("Evaluating results", "done", "insufficient", time.time() - start)
        return state
    
    documents = [
        Document(
            id=chunk.doc_id,
            text=chunk.text,
            metadata=chunk.metadata
        )
        for chunk in merged_chunks
    ]
    
    judge_result = judge_retrieval(question, documents)
    
    state["judge_result"] = judge_result.to_dict()
    state.setdefault("retrieval_metadata", {})["judge_verdict"] = judge_result.verdict
    state.setdefault("retrieval_metadata", {})["judge_confidence"] = judge_result.confidence
    state.setdefault("retrieval_metadata", {})["missing_aspects"] = judge_result.missing_aspects
    
    log_step("Evaluating results", "done", judge_result.verdict, time.time() - start)
    add_trace_event(state, TraceEvent(
        type="validate",
        message=f"Judge verdict: {judge_result.verdict} (confidence: {judge_result.confidence:.2f})",
        metadata={"verdict": judge_result.verdict, "confidence": judge_result.confidence}
    ))
    
    return state


def generate_subqueries_node(state: dict) -> dict:
    start = time.time()
    log_step("Refining search")
    
    validated = GraphState(**state)
    question = validated.question
    judge_result = validated.get_judge_result()
    
    if judge_result is None or not judge_result.missing_aspects:
        state["enhanced_query"] = validated.enhanced_query or validated.question
        log_step("Refining search", "skip", None, time.time() - start)
        return state
    
    subqueries = generate_subqueries(question, judge_result.missing_aspects)
    
    if subqueries:
        current_query = validated.enhanced_query or validated.question
        expanded_query = f"{current_query} {' '.join(subqueries)}"
        state["enhanced_query"] = expanded_query
        log_step("Refining search", "done", f"{len(subqueries)} new queries", time.time() - start)
        add_trace_event(state, TraceEvent(
            type="action",
            message=f"Generated {len(subqueries)} sub-queries for re-retrieval",
            metadata={"subquery_count": len(subqueries)}
        ))
    else:
        expanded = expand_query(validated.enhanced_query or validated.question, use_llm=True)
        state["enhanced_query"] = expanded
        log_step("Generate Subqueries", "done", "expanded with LLM", time.time() - start)
        add_trace_event(state, TraceEvent(
            type="action",
            message="Expanded query using LLM for re-retrieval",
            metadata={}
        ))
    
    return state


def reretrieve_postgres_node(state: dict) -> dict:
    start = time.time()
    log_step("Searching again")
    
    validated = GraphState(**state)
    query = validated.enhanced_query or validated.question
    
    from core.providers import get_db_client
    db_client = get_db_client(read_only=True)
    
    sql = """
    SELECT 
        c.content as text, 
        c.metadata, 
        c.id as doc_id, 
        c.chunk_index, 
        d.source, 
        d.external_id
    FROM chunks c
    JOIN documents d ON c.document_id = d.id
    ORDER BY c.chunk_index
    LIMIT 1000
    """
    
    documents_data = db_client.query(sql)
    
    if not documents_data:
        state["postgres_chunks"] = []
        log_step("Searching again", "done", "none found", time.time() - start)
        return state
    
    postgres_retriever = HybridRetrieverReranker(documents=documents_data)
    chunks = postgres_retriever.retrieve(query)
    
    state["postgres_chunks"] = [
        {
            "text": chunk.text,
            "metadata": chunk.metadata,
            "doc_id": chunk.doc_id,
            "dense_score": chunk.dense_score,
            "bm25_score": chunk.bm25_score,
            "cross_score": chunk.cross_score
        }
        for chunk in chunks
    ]
    
    if "retrieval_metadata" not in state:
        state["retrieval_metadata"] = {}
    current_attempts = state["retrieval_metadata"].get("reretrieval_attempts", 0)
    state["retrieval_metadata"]["reretrieval_attempts"] = current_attempts + 1
    
    log_step("Re-retrieve PostgreSQL", "done", f"{len(chunks)} chunks (attempt {current_attempts + 1})", time.time() - start)
    add_trace_event(state, TraceEvent(
        type="action",
        message=f"Re-retrieved {len(chunks)} chunks from PostgreSQL",
        metadata={"chunks": len(chunks), "attempt": current_attempts + 1}
    ))
    
    return state


def generate_answer_node(state: dict) -> dict:
    start = time.time()
    log_step("Generate Answer", "start", "synthesizing final response with LLM")
    
    validated = GraphState(**state)
    question = validated.question
    merged_chunks = validated.get_retrieved_chunks("merged_chunks")
    query_embedding = validated.get_query_embedding_array()
    
    rag_cache = get_rag_cache()
    
    cached_answer = None
    if query_embedding is not None and rag_cache is not None:
        cached_answer = rag_cache.get_semantic_answer(query_embedding)
        if cached_answer is not None:
            required_fields = ["answer", "confidence", "retrieval_quality", "reasoning_summary"]
            if all(field in cached_answer for field in required_fields):
                state["final_answer"] = cached_answer
                state.setdefault("cache_hits", {})["answer"] = True
                log_step("Generating answer", "cache", "cached", time.time() - start)
                add_trace_event(state, TraceEvent(
                    type="final",
                    message="Retrieved final answer from cache",
                    metadata={"cache_hit": True}
                ))
                return state
            else:
                log_step("Generate Answer", "skip", "cached answer has invalid format, regenerating", time.time() - start)
    
    kg_results = validated.kg_results
    
    input_data = GenerationInput(
        question=question,
        chunks=merged_chunks,
        kg_results=kg_results,
        retrieval_metadata=validated.retrieval_metadata
    )
    
    generator = FinalAnswerGenerator()
    
    def trace_callback(event: TraceEvent):
        add_trace_event(state, event)
    
    answer = generator.generate(input_data, trace_cb=trace_callback)
    
    state["final_answer"] = answer.model_dump()
    
    if query_embedding is not None and rag_cache is not None:
        rag_cache.set_semantic_answer(
            query=question,
            query_embedding=query_embedding,
            answer=answer.answer,
            citations=[c.model_dump() for c in answer.citations] if answer.citations else None
        )
        state.setdefault("cache_hits", {})["answer"] = False
    
    log_step("Generating answer", "done", None, time.time() - start)
    add_trace_event(state, TraceEvent(
        type="final",
        message="Generated final answer",
        metadata={"cache_hit": False, "confidence": answer.confidence}
    ))
    
    return state

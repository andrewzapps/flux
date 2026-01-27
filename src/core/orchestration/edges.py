import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))
from core.orchestration.state import GraphState
from core.cache import RAGCache, Cache

_rag_cache = None

def get_rag_cache():
    global _rag_cache
    if _rag_cache is None:
        try:
            _rag_cache = RAGCache()
        except Exception:
            try:
                cache = Cache(decode_responses=False)
                _rag_cache = RAGCache(cache=cache)
            except Exception:
                _rag_cache = None
    return _rag_cache


def should_enhance_or_decompose(state: dict) -> str:
    validated = GraphState(**state)
    query = validated.question
    
    from core.retrieval.query_ingestion.compress import should_compress_pre_retrieval
    from core.retrieval.query_ingestion.expand import should_expand_pre_retrieval
    
    should_compress = should_compress_pre_retrieval(query)
    should_expand = should_expand_pre_retrieval(query)
    
    words = query.split()
    word_count = len(words)
    
    question_marks = query.count("?")
    complex_indicators = [
        " and ",
        " or ",
        " as well as ",
        " in addition to ",
        " also "
    ]
    query_lower = query.lower()
    is_complex = (
        word_count > 30 or
        question_marks > 1 or
        any(indicator in query_lower for indicator in complex_indicators)
    )
    
    if is_complex:
        return "decompose"
    elif should_compress or should_expand:
        return "enhance"
    else:
        return "skip"


def should_reretrieve(state: dict) -> str:
    validated = GraphState(**state)
    judge_result = validated.get_judge_result()
    
    retrieval_metadata = state.get("retrieval_metadata", {})
    reretrieval_attempts = retrieval_metadata.get("reretrieval_attempts", 0)
    max_attempts = 3
    
    if reretrieval_attempts >= max_attempts:
        return "generate"
    
    if judge_result is None:
        return "generate"
    
    if judge_result.verdict == "good" and judge_result.confidence >= 0.7:
        return "generate"
    
    if judge_result.verdict == "bad" or (judge_result.verdict == "partial" and judge_result.confidence < 0.7):
        return "reretrieve"
    
    return "generate"


def cache_check_embedding(state: dict) -> str:
    validated = GraphState(**state)
    query = validated.enhanced_query or validated.question
    rag_cache = get_rag_cache()
    
    if rag_cache is None:
        return "generate"
    
    cached = rag_cache.get_embedding(query)
    if cached is not None:
        return "use_cached"
    return "generate"


def cache_check_retrieval(state: dict) -> str:
    validated = GraphState(**state)
    query = validated.enhanced_query or validated.question
    rag_cache = get_rag_cache()
    
    if rag_cache is None:
        return "retrieve"
    
    cached = rag_cache.get_retrieval(query, top_k=5)
    if cached is not None:
        return "use_cached"
    return "retrieve"


def cache_check_answer(state: dict) -> str:
    validated = GraphState(**state)
    query_embedding = validated.get_query_embedding_array()
    
    if query_embedding is None:
        return "generate"
    
    rag_cache = get_rag_cache()
    if rag_cache is None:
        return "generate"
    
    cached = rag_cache.get_semantic_answer(query_embedding)
    if cached is not None:
        return "use_cached"
    return "generate"

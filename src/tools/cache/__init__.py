import json
import hashlib
import os
import logging
from typing import Optional, List, Dict, Any, Tuple
from functools import wraps
import numpy as np
from dotenv import load_dotenv

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None

load_dotenv()

logger = logging.getLogger(__name__)


class Cache:
    def __init__(
        self,
        host: str = None,
        port: int = None,
        db: int = 0,
        password: str = None,
        decode_responses: bool = False
    ):
        self.host = host or os.getenv("REDIS_HOST", "localhost")
        self.port = port or int(os.getenv("REDIS_PORT", "6379"))
        self.db = db or int(os.getenv("REDIS_DB", "0"))
        self.password = password or os.getenv("REDIS_PASSWORD")
        self.decode_responses = decode_responses
        
        self._client = None
        self._available = False
        
        if REDIS_AVAILABLE:
            try:
                self._client = redis.Redis(
                    host=self.host,
                    port=self.port,
                    db=self.db,
                    password=self.password,
                    decode_responses=decode_responses,
                    socket_connect_timeout=2,
                    socket_timeout=2
                )
                self._client.ping()
                self._available = True
                logger.info("Redis cache connected successfully")
            except Exception as e:
                logger.warning(f"Redis not available, caching disabled: {e}")
                self._available = False
        else:
            logger.warning("redis-py not installed, caching disabled")
    
    @property
    def available(self) -> bool:
        if self._available and self._client:
            try:
                self._client.ping()
                return True
            except Exception:
                self._available = False
                return False
        return False
    
    def get_json(self, key: str) -> Optional[Any]:
        if not self.available:
            return None
        try:
            value = self._client.get(key)
            if value is None:
                return None
            if isinstance(value, bytes):
                value = value.decode('utf-8')
            return json.loads(value)
        except Exception as e:
            logger.warning(f"Cache get_json error for key {key}: {e}")
            return None
    
    def set_json(self, key: str, value: Any, ttl: int = None) -> bool:
        if not self.available:
            return False
        try:
            serialized = json.dumps(value, default=str)
            if len(serialized.encode('utf-8')) > 512 * 1024 * 1024:
                logger.warning(f"Cache value too large for key {key}, skipping")
                return False
            return self._client.setex(key, ttl or 0, serialized)
        except Exception as e:
            logger.warning(f"Cache set_json error for key {key}: {e}")
            return False
    
    def get_bytes(self, key: str) -> Optional[bytes]:
        if not self.available:
            return None
        try:
            value = self._client.get(key)
            if value is None:
                return None
            if isinstance(value, str):
                return value.encode('utf-8')
            return value
        except Exception as e:
            logger.warning(f"Cache get_bytes error for key {key}: {e}")
            return None
    
    def set_bytes(self, key: str, value: bytes, ttl: int = None) -> bool:
        if not self.available:
            return False
        try:
            if len(value) > 512 * 1024 * 1024:
                logger.warning(f"Cache value too large for key {key}, skipping")
                return False
            return self._client.setex(key, ttl or 0, value)
        except Exception as e:
            logger.warning(f"Cache set_bytes error for key {key}: {e}")
            return False
    
    def delete(self, key: str) -> bool:
        if not self.available:
            return False
        try:
            return bool(self._client.delete(key))
        except Exception as e:
            logger.warning(f"Cache delete error for key {key}: {e}")
            return False
    
    def exists(self, key: str) -> bool:
        if not self.available:
            return False
        try:
            return bool(self._client.exists(key))
        except Exception as e:
            logger.warning(f"Cache exists error for key {key}: {e}")
            return False


def normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def stable_hash(text: str) -> str:
    normalized = normalize_text(text)
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()[:16]


def hash_doc_ids(doc_ids: List[str]) -> str:
    if not doc_ids:
        return "empty"
    sorted_ids = sorted(doc_ids)
    combined = "|".join(sorted_ids)
    return hashlib.sha256(combined.encode('utf-8')).hexdigest()[:16]


class RAGCache:
    def __init__(
        self,
        cache: Cache = None,
        index_version: str = "v1",
        reranker_version: str = "v1",
        compressor_version: str = "v1"
    ):
        self.cache = cache or Cache()
        self.index_version = index_version
        self.reranker_version = reranker_version
        self.compressor_version = compressor_version
        
        self.TTL_EMBEDDING = 7 * 24 * 60 * 60
        self.TTL_RETRIEVAL = 60 * 60
        self.TTL_RERANK = 60 * 60
        self.TTL_PACKED_CONTEXT = 6 * 60 * 60
        self.TTL_SEMANTIC_ANSWER = 30 * 24 * 60 * 60
    
    def _should_cache(self, filters: Dict = None) -> bool:
        if filters:
            private_keys = ['user_id', 'user_email', 'session_id', 'private']
            if any(key in filters for key in private_keys):
                return False
        return True
    
    def get_embedding(self, query: str) -> Optional[np.ndarray]:
        if not self._should_cache():
            return None
        
        query_hash = stable_hash(query)
        key = f"emb:{query_hash}"
        
        cached = self.cache.get_bytes(key)
        if cached:
            return np.frombuffer(cached, dtype=np.float32)
        return None
    
    def set_embedding(self, query: str, embedding: np.ndarray) -> bool:
        if not self._should_cache():
            return False
        
        query_hash = stable_hash(query)
        key = f"emb:{query_hash}"
        
        embedding_bytes = embedding.astype(np.float32).tobytes()
        return self.cache.set_bytes(key, embedding_bytes, ttl=self.TTL_EMBEDDING)
    
    def get_retrieval(
        self,
        query: str,
        filters: Dict = None,
        top_k: int = None
    ) -> Optional[Tuple[List[str], List[float]]]:
        if not self._should_cache(filters):
            return None
        
        query_hash = stable_hash(query)
        filter_str = json.dumps(filters or {}, sort_keys=True)
        filter_hash = hashlib.sha256(filter_str.encode()).hexdigest()[:8]
        key = f"ret:{self.index_version}:{query_hash}:{filter_hash}:{top_k}"
        
        cached = self.cache.get_json(key)
        if cached:
            return (cached.get("doc_ids", []), cached.get("scores", []))
        return None
    
    def set_retrieval(
        self,
        query: str,
        doc_ids: List[str],
        scores: List[float],
        filters: Dict = None,
        top_k: int = None
    ) -> bool:
        if not self._should_cache(filters):
            return False
        
        query_hash = stable_hash(query)
        filter_str = json.dumps(filters or {}, sort_keys=True)
        filter_hash = hashlib.sha256(filter_str.encode()).hexdigest()[:8]
        key = f"ret:{self.index_version}:{query_hash}:{filter_hash}:{top_k}"
        
        value = {"doc_ids": doc_ids, "scores": scores}
        return self.cache.set_json(key, value, ttl=self.TTL_RETRIEVAL)
    
    def get_rerank(
        self,
        query: str,
        doc_ids: List[str]
    ) -> Optional[Dict[str, float]]:
        if not self._should_cache():
            return None
        
        query_hash = stable_hash(query)
        doc_ids_hash = hash_doc_ids(doc_ids)
        key = f"rerank:{self.reranker_version}:{query_hash}:{doc_ids_hash}"
        
        cached = self.cache.get_json(key)
        if cached:
            return cached
        return None
    
    def set_rerank(
        self,
        query: str,
        doc_ids: List[str],
        scores: Dict[str, float]
    ) -> bool:
        if not self._should_cache():
            return False
        
        query_hash = stable_hash(query)
        doc_ids_hash = hash_doc_ids(doc_ids)
        key = f"rerank:{self.reranker_version}:{query_hash}:{doc_ids_hash}"
        
        return self.cache.set_json(key, scores, ttl=self.TTL_RERANK)
    
    def get_packed_context(
        self,
        query: str,
        doc_ids: List[str]
    ) -> Optional[str]:
        if not self._should_cache():
            return None
        
        query_hash = stable_hash(query)
        doc_ids_hash = hash_doc_ids(doc_ids)
        key = f"ctx:{self.compressor_version}:{query_hash}:{doc_ids_hash}"
        
        cached = self.cache.get_json(key)
        if cached:
            return cached.get("context")
        return None
    
    def set_packed_context(
        self,
        query: str,
        doc_ids: List[str],
        context: str
    ) -> bool:
        if not self._should_cache():
            return False
        
        query_hash = stable_hash(query)
        doc_ids_hash = hash_doc_ids(doc_ids)
        key = f"ctx:{self.compressor_version}:{query_hash}:{doc_ids_hash}"
        
        value = {"context": context}
        return self.cache.set_json(key, value, ttl=self.TTL_PACKED_CONTEXT)
    
    def get_semantic_answer(
        self,
        query_embedding: np.ndarray,
        threshold: float = 0.95
    ) -> Optional[Dict[str, Any]]:
        if not self._should_cache():
            return None
        
        try:
            if self.cache.available:
                key_pattern = "sem_ans:*"
                keys = self.cache._client.keys(key_pattern)
                
                if not keys:
                    return None
                
                best_match = None
                best_sim = 0.0
                
                for key in keys[:1000]:
                    cached = self.cache.get_json(key)
                    if cached:
                        cached_emb = np.array(cached.get("embedding", []), dtype=np.float32)
                        if cached_emb.shape == query_embedding.shape:
                            norm_q = np.linalg.norm(query_embedding)
                            norm_c = np.linalg.norm(cached_emb)
                            if norm_q > 0 and norm_c > 0:
                                similarity = np.dot(query_embedding, cached_emb) / (norm_q * norm_c)
                                if similarity > best_sim and similarity >= threshold:
                                    best_sim = similarity
                                    best_match = cached
                
                return best_match
        except Exception as e:
            logger.warning(f"Semantic answer cache lookup error: {e}")
        
        return None
    
    def set_semantic_answer(
        self,
        query: str,
        query_embedding: np.ndarray,
        answer: str,
        citations: List[Dict] = None
    ) -> bool:
        if not self._should_cache():
            return False
        
        query_hash = stable_hash(query)
        key = f"sem_ans:{query_hash}"
        
        embedding_bytes = query_embedding.astype(np.float32).tobytes()
        embedding_list = query_embedding.tolist()
        
        value = {
            "query": query,
            "embedding": embedding_list,
            "answer": answer,
            "citations": citations or []
        }
        
        return self.cache.set_json(key, value, ttl=self.TTL_SEMANTIC_ANSWER)
    
    def invalidate_index(self, new_version: str):
        self.index_version = new_version
    
    def invalidate_reranker(self, new_version: str):
        self.reranker_version = new_version
    
    def invalidate_compressor(self, new_version: str):
        self.compressor_version = new_version


def cache_embedding(rag_cache: RAGCache):
    def decorator(func):
        @wraps(func)
        def wrapper(query: str, *args, **kwargs):
            cached = rag_cache.get_embedding(query)
            if cached is not None:
                return cached
            embedding = func(query, *args, **kwargs)
            if embedding is not None:
                rag_cache.set_embedding(query, embedding)
            return embedding
        return wrapper
    return decorator


def cache_retrieval(rag_cache: RAGCache):
    def decorator(func):
        @wraps(func)
        def wrapper(query: str, filters: Dict = None, top_k: int = None, *args, **kwargs):
            cached = rag_cache.get_retrieval(query, filters, top_k)
            if cached is not None:
                doc_ids, scores = cached
                return doc_ids, scores
            result = func(query, filters=filters, top_k=top_k, *args, **kwargs)
            if isinstance(result, tuple) and len(result) == 2:
                doc_ids, scores = result
                rag_cache.set_retrieval(query, doc_ids, scores, filters, top_k)
            return result
        return wrapper
    return decorator


__all__ = [
    "Cache",
    "RAGCache",
    "normalize_text",
    "stable_hash",
    "hash_doc_ids",
    "cache_embedding",
    "cache_retrieval"
]

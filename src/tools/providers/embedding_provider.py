from abc import ABC, abstractmethod
from typing import List
import numpy as np
import os
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed multiple texts. Returns shape [N, 768], dtype float32."""
        pass
    
    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Embed single query text. Returns shape [768], dtype float32."""
        pass


class OllamaEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model: str = "nomic-embed-text"):
        from langchain_ollama import OllamaEmbeddings
        self.model = model
        self.embeddings = OllamaEmbeddings(model=model)
    
    def get_langchain_embeddings(self):
        return self.embeddings
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([], dtype=np.float32).reshape(0, 768)
        embeddings_list = self.embeddings.embed_documents(texts)
        return np.array(embeddings_list, dtype=np.float32)
    
    def embed_query(self, text: str) -> np.ndarray:
        embedding_list = self.embeddings.embed_query(text)
        return np.array(embedding_list, dtype=np.float32)


class MCPEmbeddingProvider(EmbeddingProvider):
    def __init__(self, mcp_client=None, model: str = None):
        if mcp_client is None:
            from src.tools.mcp.mcp_clients import get_openai_mcp_client
            self.mcp_client = get_openai_mcp_client()
        else:
            self.mcp_client = mcp_client
        
        self.model = model or os.getenv("MCP_EMBEDDING_MODEL", "text-embedding-3-small")
        expected_dims = int(os.getenv("MCP_EMBEDDING_DIMS", "768"))
        if expected_dims != 768:
            raise ValueError(f"MCP embedding model must produce 768 dimensions, got {expected_dims}")
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([], dtype=np.float32).reshape(0, 768)
        
        results = []
        for text in texts:
            embedding = self.embed_query(text)
            results.append(embedding)
        
        return np.array(results, dtype=np.float32)
    
    def embed_query(self, text: str) -> np.ndarray:
        import time
        start_time = time.time()
        try:
            result = self.mcp_client.call_tool_sync("create_embedding", {
                "model": self.model,
                "input": text
            })
            
            latency = time.time() - start_time
            logger.info(f"MCP embedding call took {latency:.3f}s")
            
            if isinstance(result, list) and len(result) > 0:
                content = result[0].get("content", [])
                if content and len(content) > 0:
                    embedding_data = content[0].get("text", "")
                    if isinstance(embedding_data, str):
                        import json
                        embedding_data = json.loads(embedding_data)
                    
                    if isinstance(embedding_data, dict):
                        embedding = embedding_data.get("data", [{}])[0].get("embedding", [])
                    elif isinstance(embedding_data, list):
                        embedding = embedding_data
                    else:
                        raise ValueError(f"Unexpected embedding data format: {type(embedding_data)}")
                    
                    if len(embedding) != 768:
                        raise ValueError(f"Expected 768 dimensions, got {len(embedding)}")
                    
                    return np.array(embedding, dtype=np.float32)
            
            raise ValueError("Invalid MCP embedding response")
        except Exception as e:
            logger.error(f"MCP embedding failed: {e}")
            raise RuntimeError(f"MCP embedding failed: {e}")


def get_embedding_provider() -> EmbeddingProvider:
    backend = os.getenv("EMBEDDINGS_BACKEND", "ollama").lower()
    
    if backend == "mcp":
        try:
            return MCPEmbeddingProvider()
        except Exception as e:
            logger.warning(f"MCP embedding provider failed, falling back to Ollama: {e}")
            return OllamaEmbeddingProvider()
    else:
        return OllamaEmbeddingProvider()

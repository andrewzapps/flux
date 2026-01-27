from abc import ABC, abstractmethod
from typing import List
import numpy as np
import os
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_DIMS = 768


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        pass
    
    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        pass


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model: str = None):
        from openai import OpenAI
        
        api_key = os.getenv("MCP_OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("MCP_OPENAI_API_KEY not set")
        
        self.client = OpenAI(api_key=api_key, timeout=30.0)
        self.model = model or os.getenv("MCP_EMBEDDING_MODEL", "text-embedding-3-small")
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([], dtype=np.float32).reshape(0, EMBEDDING_DIMS)
        
        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
            dimensions=EMBEDDING_DIMS
        )
        
        embeddings = [item.embedding for item in response.data]
        return np.array(embeddings, dtype=np.float32)
    
    def embed_query(self, text: str) -> np.ndarray:
        response = self.client.embeddings.create(
            model=self.model,
            input=text,
            dimensions=EMBEDDING_DIMS
        )
        
        return np.array(response.data[0].embedding, dtype=np.float32)


def get_embedding_provider() -> EmbeddingProvider:
    return OpenAIEmbeddingProvider()

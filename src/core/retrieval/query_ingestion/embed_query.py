import sys
from pathlib import Path
from typing import List, Dict
import numpy as np
from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent / "src"))
from core.providers import get_embedding_provider


def chunk_and_embed_query(query: str) -> List[Dict]:
    embedding_provider = get_embedding_provider()
    
    if hasattr(embedding_provider, 'get_langchain_embeddings'):
        embeddings_model = embedding_provider.get_langchain_embeddings()
        chunker = SemanticChunker(
            embeddings=embeddings_model,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=75
        )
        text_chunks = chunker.create_documents([query])
    else:
        text_chunks = [Document(page_content=query)]
    
    results = []
    for idx, chunk in enumerate(text_chunks):
        content = chunk.page_content
        embedding = embedding_provider.embed_query(content)
        
        results.append({
            "chunk_index": idx,
            "content": content,
            "embedding": embedding
        })
    
    return results

from typing import List, Dict
from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings


def chunk_and_embed_query(query: str) -> List[Dict]:
    embeddings_model = OllamaEmbeddings(model="nomic-embed-text")
    
    chunker = SemanticChunker(
        embeddings=embeddings_model,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=75
    )
    
    text_chunks = chunker.create_documents([query])
    
    results = []
    for idx, chunk in enumerate(text_chunks):
        content = chunk.page_content
        embedding = embeddings_model.embed_query(content)
        
        results.append({
            "chunk_index": idx,
            "content": content,
            "embedding": embedding
        })
    
    return results


if __name__ == "__main__":
    test_query = "What is apoptosis and how does it relate to cell death?"
    
    chunks = chunk_and_embed_query(test_query)
    print(f"Created {len(chunks)} chunks from query")
    for chunk in chunks:
        print(f"  Chunk {chunk['chunk_index']}: {chunk['content'][:80]}...")
        print(f"    Embedding dimensions: {len(chunk['embedding'])}")

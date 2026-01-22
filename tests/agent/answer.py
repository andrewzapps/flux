import time
import sys
import os
from typing import List, Dict, Optional
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

base_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(base_dir / "src"))
from retrieval.search.hybrid_retrieve_rerank import HybridRetrieverReranker, RetrievedChunk
from retrieval.query_ingestion.compress import compress_query, should_compress_pre_retrieval
from retrieval.query_ingestion.expand import expand_query, should_expand_pre_retrieval
from retrieval.query_ingestion.embed_query import chunk_and_embed_query

load_dotenv()


def load_agent_prompt() -> str:
    base_dir = Path(__file__).parent.parent.parent
    prompt_file = base_dir / "system_prompts" / "agent.md"
    with open(prompt_file, 'r', encoding='utf-8') as f:
        return f.read().strip()


def get_db_connection():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        database=os.getenv("POSTGRES_DB", "misky"),
        user=os.getenv("POSTGRES_USER", "misky"),
        password=os.getenv("POSTGRES_PASSWORD", "")
    )


def load_chunks_from_db() -> List[Dict]:
    conn = get_db_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    
    cur.execute("""
        SELECT 
            c.id,
            c.chunk_index,
            c.content,
            c.metadata,
            d.source,
            d.external_id,
            d.title as pathway_name
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE c.content IS NOT NULL AND c.content != ''
        ORDER BY c.id
    """)
    
    results = cur.fetchall()
    cur.close()
    conn.close()
    
    documents = []
    for row in results:
        metadata = row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {}
        metadata.update({
            "source": row.get("source", "unknown"),
            "doc_id": f"{row.get('source')}_{row.get('external_id')}_{row.get('chunk_index')}",
            "pathway_name": row.get("pathway_name", ""),
            "external_id": row.get("external_id", "")
        })
        
        documents.append({
            "text": row.get("content", ""),
            "metadata": metadata
        })
    
    return documents


def format_chunks_for_prompt(retrieved_chunks: List[RetrievedChunk]) -> str:
    formatted = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        content = chunk.text
        metadata = chunk.metadata
        source = metadata.get("source", "unknown")
        pathway_name = metadata.get("pathway_name", "")
        
        chunk_text = f"[Chunk {i}]"
        if pathway_name:
            chunk_text += f" Pathway: {pathway_name}"
        if source:
            chunk_text += f" (Source: {source})"
        chunk_text += f"\n{content}\n"
        
        formatted.append(chunk_text)
    
    return "\n".join(formatted)


def answer_query(query: str, retriever: HybridRetrieverReranker, model: str = "mistral:7b", verbose: bool = True) -> tuple[str, Dict, List, str]:
    start_time = time.time()
    timings = {}
    original_query = query
    processed_query = query
    
    if verbose:
        print("  [1/7] Pre-processing query (compress/expand)...", end='\r')
    step_start = time.time()
    
    if should_compress_pre_retrieval(query):
        processed_query = compress_query(query, use_llm=False)
        query_reason = "compressed"
    elif should_expand_pre_retrieval(query):
        processed_query = expand_query(query, use_llm=False)
        query_reason = "expanded"
    else:
        query_reason = "unchanged"
    
    timings["preprocess_query"] = time.time() - step_start
    
    if verbose:
        if processed_query != original_query:
            print(f"  [1/7] Query {query_reason}... ✓ ({timings['preprocess_query']:.2f}s)")
            print(f"        Original: {original_query}")
            print(f"        Processed: {processed_query}")
        else:
            print(f"  [1/7] Query unchanged... ✓ ({timings['preprocess_query']:.2f}s)")
    
    if verbose:
        print("  [2/7] Embedding query chunks...", end='\r')
    step_start = time.time()
    query_chunks = chunk_and_embed_query(processed_query)
    timings["embed_query"] = time.time() - step_start
    
    if verbose:
        print(f"  [2/7] Embedded {len(query_chunks)} query chunks... ✓ ({timings['embed_query']:.2f}s)")
        print("  [3/7] Loading agent prompt...", end='\r')
    step_start = time.time()
    system_prompt = load_agent_prompt()
    timings["load_prompt"] = time.time() - step_start
    
    if verbose:
        print(f"  [3/7] Loading agent prompt... ✓ ({timings['load_prompt']:.2f}s)")
        print(f"  [4/7] Retrieving & reranking chunks with hybrid retriever...", end='\r')
    step_start = time.time()
    retrieved_chunks = retriever.retrieve(processed_query)
    timings["retrieve_rerank"] = time.time() - step_start
    
    if verbose:
        print(f"  [4/7] Retrieved & reranked {len(retrieved_chunks)} chunks... ✓ ({timings['retrieve_rerank']:.2f}s)")
        if retrieved_chunks:
            print(f"\n  Retrieved chunks:")
            for i, chunk in enumerate(retrieved_chunks, 1):
                pathway = chunk.metadata.get("pathway_name", "unknown")
                cross_score = chunk.cross_score if chunk.cross_score else 0.0
                dense_score = chunk.dense_score if chunk.dense_score else 0.0
                bm25_score = chunk.bm25_score if chunk.bm25_score else 0.0
                print(f"    {i}. {pathway}")
                print(f"       Cross: {cross_score:.4f} | Dense: {dense_score:.4f} | BM25: {bm25_score:.4f}")
                content_preview = chunk.text[:100].replace("\n", " ") + "..." if len(chunk.text) > 100 else chunk.text.replace("\n", " ")
                print(f"       Preview: {content_preview}")
        print(f"  [5/7] Formatting chunks...", end='\r')
    step_start = time.time()
    chunks_text = format_chunks_for_prompt(retrieved_chunks)
    timings["format_chunks"] = time.time() - step_start
    
    if verbose:
        print(f"  [5/7] Formatting chunks... ✓ ({timings['format_chunks']:.2f}s)")
        print(f"  [6/7] Building prompt template...", end='\r')
    step_start = time.time()
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", """User Question: {query}

Retrieved Chunks:
{chunks}

Please answer the user's question using the information from the retrieved chunks above. If the chunks don't contain enough information to fully answer the question, please say so explicitly.""")
    ])
    timings["build_prompt"] = time.time() - step_start
    
    if verbose:
        print(f"  [6/7] Building prompt template... ✓ ({timings['build_prompt']:.2f}s)")
        print(f"  [7/7] Generating answer with {model}...", end='\r')
    step_start = time.time()
    llm = ChatOllama(model=model, temperature=0.3)
    chain = prompt | llm
    
    try:
        response = chain.invoke({
            "query": original_query,
            "chunks": chunks_text
        })
        timings["generate_answer"] = time.time() - step_start
        total_time = time.time() - start_time
        timings["total"] = total_time
        
        if verbose:
            print(f"  [7/7] Generating answer with {model}... ✓ ({timings['generate_answer']:.2f}s)")
        
        return response.content.strip(), timings, retrieved_chunks, query_reason
    except Exception as e:
        timings["total"] = time.time() - start_time
        return f"Error generating answer: {e}", timings, [], query_reason


if __name__ == "__main__":
    print("=" * 60)
    print("Biological Pathway Knowledge Assistant")
    print("=" * 60)
    print("\nConnecting to database...")
    
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL")
        chunk_count = cur.fetchone()[0]
        cur.close()
        conn.close()
        print(f"Found {chunk_count} chunks with embeddings in database")
        
        print("Initializing hybrid retriever + reranker...")
        print("  - Dense retrieval: Using pgvector directly from database ✓")
        print("  - BM25 retrieval: Loading chunks into memory for indexing...")
        documents = load_chunks_from_db()
        print(f"  - Loaded {len(documents)} chunks for BM25 indexing")
        
        retriever = HybridRetrieverReranker(
            documents=documents,
            top_k_dense=20,
            top_k_bm25=20,
            top_k_final=5
        )
        print("Retriever ready! (Dense retrieval queries pgvector on-demand)")
        
    except Exception as e:
        print(f"Error initializing retriever: {e}")
        print("Please ensure your database is running and contains chunks.")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\nEnter your question about biological pathways.")
    print("Type 'quit' or 'exit' to stop.\n")
    
    while True:
        try:
            query = input("Question: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            if not query:
                print("Please enter a question.\n")
                continue
            
            print("\nGenerating answer...")
            answer, timings, retrieved_chunks, query_reason = answer_query(query, retriever, verbose=True)
            
            print("\n" + "=" * 60)
            print("Benchmark Results:")
            print("=" * 60)
            print(f"  Preprocess query: {timings['preprocess_query']:.3f}s")
            print(f"  Embed query:      {timings['embed_query']:.3f}s")
            print(f"  Load prompt:      {timings['load_prompt']:.3f}s")
            print(f"  Retrieve & rerank: {timings['retrieve_rerank']:.3f}s")
            print(f"  Format chunks:    {timings['format_chunks']:.3f}s")
            print(f"  Build prompt:     {timings['build_prompt']:.3f}s")
            print(f"  Generate answer:  {timings['generate_answer']:.3f}s")
            print(f"  ──────────────────────")
            print(f"  Total time:       {timings['total']:.3f}s")
            print(f"\n  Query processing: {query_reason}")
            print("=" * 60)
            
            if retrieved_chunks:
                print(f"\nRetrieved {len(retrieved_chunks)} chunks (after reranking):")
                print("=" * 60)
                for i, chunk in enumerate(retrieved_chunks, 1):
                    pathway = chunk.metadata.get("pathway_name", "unknown")
                    source = chunk.metadata.get("source", "unknown")
                    cross_score = chunk.cross_score if chunk.cross_score else 0.0
                    dense_score = chunk.dense_score if chunk.dense_score else 0.0
                    bm25_score = chunk.bm25_score if chunk.bm25_score else 0.0
                    print(f"\nChunk {i}: {pathway} (Source: {source})")
                    print(f"  Scores - Cross: {cross_score:.4f} | Dense: {dense_score:.4f} | BM25: {bm25_score:.4f}")
                    print(f"  Content:")
                    print(f"  {chunk.text[:500]}" + ("..." if len(chunk.text) > 500 else ""))
                    print("-" * 60)
            
            print("\nAnswer:")
            print(answer)
            print("\n" + "-" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")
            import traceback
            traceback.print_exc()

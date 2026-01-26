import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent / "src"))
from core.retrieval.search.unified_retriever import UnifiedRetriever
from core.retrieval.search.hybrid_retrieve_rerank import HybridRetrieverReranker
from core.generation import FinalAnswerGenerator, GenerationInput, TraceEvent, render_trace
from core.generation.schema import FinalAnswer

load_dotenv()


def print_trace(event: TraceEvent):
    print(render_trace(event))


def answer_question(
    question: str,
    postgres_retriever: Optional[HybridRetrieverReranker] = None,
    kg_enabled: bool = True,
    trace_cb: Optional[callable] = None
) -> FinalAnswer:
    if trace_cb is None:
        trace_cb = print_trace
    
    unified_retriever = UnifiedRetriever(
        postgres_retriever=postgres_retriever,
        kg_enabled=kg_enabled
    )
    
    chunks, retrieval_metadata = unified_retriever.retrieve(question, question=question)
    
    kg_results = None
    if kg_enabled and chunks:
        kg_chunks = [c for c in chunks if c.metadata.get("source") == "neo4j"]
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
    
    input_data = GenerationInput(
        question=question,
        chunks=chunks,
        kg_results=kg_results,
        retrieval_metadata=retrieval_metadata
    )
    
    generator = FinalAnswerGenerator()
    answer = generator.generate(input_data, trace_cb=trace_cb)
    
    return answer


if __name__ == "__main__":
    import json
    
    question = input("Enter your question: ")
    
    answer = answer_question(question)
    
    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)
    print(answer.answer)
    print("\nReasoning Summary:", answer.reasoning_summary)
    print("\nConfidence:", answer.confidence)
    print("Retrieval Quality:", answer.retrieval_quality)
    
    if answer.citations:
        print(f"\nCitations ({len(answer.citations)}):")
        for i, citation in enumerate(answer.citations, 1):
            print(f"  {i}. [{citation.chunk_id}] {citation.source}")
            if citation.quote:
                print(f"     Quote: {citation.quote[:100]}...")
    
    if answer.warnings:
        print("\nWarnings:")
        for warning in answer.warnings:
            print(f"  - {warning}")
    
    print("\n" + "=" * 60)
    print("JSON OUTPUT")
    print("=" * 60)
    print(json.dumps(answer.model_dump(), indent=2))

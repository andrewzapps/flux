import sys
from pathlib import Path
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Any
from operator import add

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))
from core.orchestration.nodes import (
    enhance_query_node,
    decompose_query_node,
    embed_query_node,
    retrieve_kg_node,
    retrieve_postgres_node,
    merge_chunks_node,
    judge_retrieval_node,
    generate_subqueries_node,
    reretrieve_postgres_node,
    generate_answer_node
)
from core.orchestration.edges import (
    should_enhance_or_decompose,
    should_reretrieve
)


class GraphStateTyped(TypedDict):
    question: str
    enhanced_query: Any
    decomposed_queries: list
    query_embedding: Any
    kg_chunks: list
    postgres_chunks: list
    merged_chunks: list
    judge_result: Any
    kg_results: Any
    retrieval_metadata: dict
    final_answer: Any
    cache_hits: dict
    errors: list
    trace_events: list


def create_rag_graph() -> StateGraph:
    workflow = StateGraph(GraphStateTyped)
    
    workflow.add_node("enhance_query", enhance_query_node)
    workflow.add_node("decompose_query", decompose_query_node)
    workflow.add_node("embed_query", embed_query_node)
    workflow.add_node("retrieve_kg", retrieve_kg_node)
    workflow.add_node("retrieve_postgres", retrieve_postgres_node)
    workflow.add_node("merge_chunks", merge_chunks_node)
    workflow.add_node("judge_retrieval", judge_retrieval_node)
    workflow.add_node("generate_subqueries", generate_subqueries_node)
    workflow.add_node("reretrieve_postgres", reretrieve_postgres_node)
    workflow.add_node("generate_answer", generate_answer_node)
    
    workflow.add_node("route_query", lambda state: state)
    
    workflow.set_entry_point("route_query")
    
    workflow.add_conditional_edges(
        "route_query",
        should_enhance_or_decompose,
        {
            "enhance": "enhance_query",
            "decompose": "decompose_query",
            "skip": "embed_query"
        }
    )
    
    workflow.add_edge("enhance_query", "embed_query")
    
    workflow.add_edge("decompose_query", "embed_query")
    
    workflow.add_edge("embed_query", "retrieve_kg")
    workflow.add_edge("retrieve_kg", "retrieve_postgres")
    workflow.add_edge("retrieve_postgres", "merge_chunks")
    
    workflow.add_edge("merge_chunks", "judge_retrieval")
    
    workflow.add_conditional_edges(
        "judge_retrieval",
        should_reretrieve,
        {
            "reretrieve": "generate_subqueries",
            "generate": "generate_answer"
        }
    )
    
    workflow.add_edge("generate_subqueries", "reretrieve_postgres")
    workflow.add_edge("reretrieve_postgres", "merge_chunks")
    
    workflow.add_edge("generate_answer", END)
    
    compiled = workflow.compile()
    
    return compiled

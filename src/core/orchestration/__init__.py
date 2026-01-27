from .graph import create_rag_graph
from .state import GraphState
from .visualize import visualize_graph
from core.generation.schema import FinalAnswer

__all__ = [
    "create_rag_graph",
    "GraphState",
    "visualize_graph",
    "answer_question"
]


def answer_question(question: str, **kwargs) -> FinalAnswer:
    graph = create_rag_graph()
    initial_state = GraphState(question=question)
    final_state_dict = graph.invoke(initial_state.model_dump())
    final_state = GraphState(**final_state_dict)
    final_answer = final_state.get_final_answer()
    if final_answer is None:
        raise ValueError("No final answer generated")
    return final_answer

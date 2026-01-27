import os
import sys
from pathlib import Path
from typing import Optional, Callable
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent / "src"))
from core.providers import get_chat_provider
from core.retrieval.search.hybrid_retrieve_rerank import RetrievedChunk

from .schema import FinalAnswer
from .types import GenerationInput
from .prompts import SYSTEM_PROMPT_FINAL_JSON, format_user_prompt, format_repair_prompt
from .tracing import TraceEvent
from .validators import (
    validate_json_parse,
    validate_schema,
    validate_citations,
    create_fallback_answer
)

load_dotenv()


class FinalAnswerGenerator:
    
    def __init__(self, model: str = None, temperature: float = 0.3):
        self.model = model or os.getenv("GENERATION_MODEL", os.getenv("MCP_CHAT_MODEL", "gpt-4o-mini"))
        self.temperature = temperature
    
    def generate(
        self,
        input_data: GenerationInput,
        trace_cb: Optional[Callable[[TraceEvent], None]] = None
    ) -> FinalAnswer:
        def emit_trace(event: TraceEvent):
            if trace_cb:
                trace_cb(event)
        
        num_chunks = len(input_data.chunks)
        kg_pathways = 0
        if input_data.kg_results and "pathways" in input_data.kg_results:
            kg_pathways = len(input_data.kg_results["pathways"])
        
        emit_trace(TraceEvent(
            type="plan",
            message=f"Planning how to answer using {num_chunks} chunks and {kg_pathways} KG pathways",
            metadata={"chunks": num_chunks, "kg_pathways": kg_pathways}
        ))
        
        user_prompt = format_user_prompt(
            question=input_data.question,
            chunks=input_data.chunks,
            kg_results=input_data.kg_results,
            retrieval_metadata=input_data.retrieval_metadata
        )
        
        chat_provider = get_chat_provider(model=self.model, temperature=self.temperature)
        
        emit_trace(TraceEvent(
            type="action",
            message="Generating answer from retrieved evidence",
            metadata={"model": self.model}
        ))
        
        response = chat_provider.complete(
            system=SYSTEM_PROMPT_FINAL_JSON,
            messages=[{"role": "user", "content": user_prompt}]
        )
        
        json_valid, parsed, json_error = validate_json_parse(response)
        if not json_valid:
            return create_fallback_answer(input_data.question, json_error)
        
        schema_valid, answer, schema_error = validate_schema(parsed)
        if not schema_valid:
            return create_fallback_answer(input_data.question, schema_error)
        
        citations_valid, citation_warnings = validate_citations(answer, input_data.chunks)
        if not citations_valid:
            answer.warnings.extend(citation_warnings)
        
        emit_trace(TraceEvent(
            type="final",
            message=f"Answer ready with {len(answer.citations)} citations",
            metadata={
                "citations": len(answer.citations),
                "confidence": answer.confidence,
                "quality": answer.retrieval_quality
            }
        ))
        
        return answer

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
        self.model = model or os.getenv("GENERATION_MODEL", "mistral:7b")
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
        
        max_retries = 1
        last_error = None
        
        for attempt in range(max_retries + 1):
            if attempt > 0:
                emit_trace(TraceEvent(
                    type="retry",
                    message=f"Schema invalid; retrying generation (attempt {attempt + 1}/{max_retries + 1})",
                    metadata={"attempt": attempt + 1, "error": last_error[:100] if last_error else "unknown"}
                ))
                
                repair_prompt = format_repair_prompt(user_prompt, last_error)
                current_prompt = repair_prompt
            else:
                current_prompt = user_prompt
            
            try:
                emit_trace(TraceEvent(
                    type="action",
                    message="Generating answer from retrieved evidence",
                    metadata={"model": self.model}
                ))
                
                response = chat_provider.complete(
                    system=SYSTEM_PROMPT_FINAL_JSON,
                    messages=[{"role": "user", "content": current_prompt}]
                )
                
                emit_trace(TraceEvent(
                    type="validate",
                    message="Parsing and validating JSON response",
                    metadata={}
                ))
                
                json_valid, parsed, json_error = validate_json_parse(response)
                if not json_valid:
                    last_error = json_error or "Invalid JSON format"
                    continue
                
                emit_trace(TraceEvent(
                    type="validate",
                    message="Validating schema structure",
                    metadata={}
                ))
                
                schema_valid, answer, schema_error = validate_schema(parsed)
                if not schema_valid:
                    last_error = schema_error or "Schema validation failed"
                    continue
                
                emit_trace(TraceEvent(
                    type="validate",
                    message="Validating citations against retrieved chunks",
                    metadata={"citations": len(answer.citations)}
                ))
                
                citations_valid, citation_warnings = validate_citations(answer, input_data.chunks)
                if not citations_valid:
                    answer.warnings.extend(citation_warnings)
                
                num_citations = len(answer.citations)
                emit_trace(TraceEvent(
                    type="final",
                    message=f"Answer ready with {num_citations} citations",
                    metadata={
                        "citations": num_citations,
                        "confidence": answer.confidence,
                        "quality": answer.retrieval_quality
                    }
                ))
                
                return answer
                
            except Exception as e:
                last_error = f"Generation error: {str(e)}"
                if attempt >= max_retries:
                    break
        
        emit_trace(TraceEvent(
            type="final",
            message="Generation failed; returning fallback answer",
            metadata={"error": last_error[:100] if last_error else "unknown"}
        ))
        
        return create_fallback_answer(input_data.question, last_error)

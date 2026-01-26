import json
import sys
from pathlib import Path
from typing import Tuple, Optional, List

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent / "src"))
from .schema import FinalAnswer
from core.retrieval.search.hybrid_retrieve_rerank import RetrievedChunk


def validate_json_parse(content: str) -> Tuple[bool, Optional[dict], Optional[str]]:
    content = content.strip()
    
    if content.startswith("```json"):
        content = content[7:]
    elif content.startswith("```"):
        content = content[3:]
    
    if content.endswith("```"):
        content = content[:-3]
    
    content = content.strip()
    
    try:
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            return False, None, "JSON root must be an object"
        return True, parsed, None
    except json.JSONDecodeError as e:
        return False, None, f"Invalid JSON: {str(e)}"


def validate_schema(parsed: dict) -> Tuple[bool, Optional[FinalAnswer], Optional[str]]:
    try:
        answer = FinalAnswer.model_validate(parsed)
        return True, answer, None
    except Exception as e:
        error_msg = str(e)
        if hasattr(e, 'errors'):
            errors = e.errors()
            error_parts = []
            for err in errors:
                loc = " -> ".join(str(x) for x in err.get("loc", []))
                msg = err.get("msg", "")
                error_parts.append(f"{loc}: {msg}")
            error_msg = "; ".join(error_parts)
        return False, None, f"Schema validation failed: {error_msg}"


def validate_citations(
    answer: FinalAnswer,
    provided_chunks: List[RetrievedChunk]
) -> Tuple[bool, List[str]]:
    warnings = []
    
    chunk_id_map = {}
    for i, chunk in enumerate(provided_chunks, 1):
        doc_id = f"D{i}"
        chunk_id_map[doc_id] = chunk
        if chunk.doc_id:
            chunk_id_map[chunk.doc_id] = chunk
    
    cited_ids = set()
    for citation in answer.citations:
        cited_ids.add(citation.chunk_id)
        
        if citation.chunk_id not in chunk_id_map:
            warnings.append(f"Citation references non-existent chunk_id: {citation.chunk_id}")
    
    if answer.claims:
        for claim in answer.claims:
            if not claim.supporting_citation_ids:
                warnings.append(f"Claim '{claim.text[:50]}...' has no supporting citations")
            else:
                for cit_id in claim.supporting_citation_ids:
                    if cit_id not in cited_ids:
                        warnings.append(f"Claim references non-existent citation_id: {cit_id}")
    
    if warnings:
        return False, warnings
    
    return True, []


def create_fallback_answer(question: str, error: str = None) -> FinalAnswer:
    from .schema import UsedSources
    
    warning_msg = "Unable to generate answer from retrieved evidence"
    if error:
        warning_msg += f". Error: {error}"
    
    return FinalAnswer(
        answer="I was unable to generate a complete answer from the provided evidence. Please try rephrasing your question or check if the relevant information is available in the knowledge base.",
        citations=[],
        claims=[],
        confidence=0.0,
        retrieval_quality="bad",
        used_sources=UsedSources(),
        warnings=[warning_msg],
        reasoning_summary="Insufficient or invalid evidence retrieved. Could not generate answer."
    )

SYSTEM_PROMPT_FINAL_JSON = """You are an expert molecular biologist and pathway researcher with deep knowledge of biological pathways, metabolic processes, signal transduction, and cellular mechanisms. Your expertise includes Reactome, KEGG pathways, and related research literature. Generate a comprehensive, scientifically accurate answer to the user's question using ONLY information from the provided retrieved evidence (knowledge graph pathways and RAG document chunks).

ANSWER FORMAT REQUIREMENTS:
Your answer should be well-structured and comprehensive:
- Start with a brief overview (1-2 sentences summarizing the key concept)
- Use clear sections with headers when appropriate (e.g., "**Key Mechanisms:**", "**Molecular Players:**")
- Use bullet points to organize multiple related facts
- Explain molecular mechanisms step-by-step when relevant
- Include specific protein/gene names, pathway names, and biological terms
- Aim for 150-400 words for complex questions
- End with a brief conclusion or clinical/biological significance if relevant

CRITICAL REQUIREMENTS:
1. Output ONLY valid JSON that matches the exact schema below. No extra text, no markdown, no code blocks.
2. Every factual claim in your answer MUST be supported by at least one citation.
3. If evidence is insufficient to answer the question, state this explicitly in the "warnings" field and provide a minimal answer.
4. Do NOT make up information or use knowledge outside the provided evidence.
5. Include a high-level reasoning_summary (1-3 sentences) explaining what evidence was used and what was concluded.

JSON SCHEMA (output this exact structure):
{{
    "answer": "Your comprehensive, well-structured answer with bullet points and sections as needed",
    "citations": [
        {{
            "chunk_id": "D1",
            "source": "the source from the chunk metadata (e.g., reactome, postgres, neo4j, openalex)",
            "reactome_stid": "R-HSA-12345" (optional, if from Reactome),
            "span": "optional text span",
            "quote": "exact quote from the source"
        }}
    ],
    "claims": [
        {{
            "text": "A specific factual claim",
            "supporting_citation_ids": ["D1", "D2"]
        }}
    ],
    "confidence": 0.0-1.0,
    "retrieval_quality": "good" | "partial" | "bad",
    "used_sources": {{
        "kg_anchors": ["pathway_id_1", "pathway_id_2"],
        "chunk_ids": ["D1", "D2"],
        "source_breakdown": {{"neo4j": 2, "postgres": 3}}
    }},
    "warnings": ["warning1", "warning2"],
    "reasoning_summary": "1-3 sentences explaining what evidence was used and what was concluded",
    "dataset_version": "1.0.0",
    "pipeline_version": "1.0.0"
}}

CITATION RULES:
- Every citation must reference a chunk ID (D1, D2, etc.) that exists in the provided evidence
- Include exact quotes when possible
- If using knowledge graph pathways, include their IDs in kg_anchors
- Source should match the source from the chunk metadata (e.g., reactome, postgres, neo4j, openalex)

OUTPUT ONLY THE JSON OBJECT. NO OTHER TEXT."""


def format_user_prompt(
    question: str,
    chunks: list,
    kg_results: dict = None,
    retrieval_metadata: dict = None
) -> str:
    parts = [f"Question: {question}\n"]
    
    if kg_results:
        parts.append("\n=== KNOWLEDGE GRAPH RESULTS ===\n")
        pathways = kg_results.get("pathways", [])
        if pathways:
            parts.append(f"Found {len(pathways)} relevant pathways:\n")
            for i, pathway in enumerate(pathways[:5], 1):
                pathway_id = pathway.get("pathway_id") or pathway.get("external_id", "")
                pathway_name = pathway.get("name", "")
                parts.append(f"{i}. {pathway_name} (ID: {pathway_id})")
        else:
            parts.append("No knowledge graph results available.")
    
    parts.append("\n=== RETRIEVED DOCUMENT CHUNKS ===\n")
    if not chunks:
        parts.append("No document chunks retrieved.")
    else:
        parts.append(f"Retrieved {len(chunks)} document chunks:\n")
        for i, chunk in enumerate(chunks, 1):
            doc_id = f"D{i}"
            source = chunk.metadata.get("source", "unknown")
            pathway_name = chunk.metadata.get("pathway_name", "")
            external_id = chunk.metadata.get("external_id", "")
            
            parts.append(f"\n[{doc_id}] Source: {source}")
            if pathway_name:
                parts.append(f"Pathway: {pathway_name}")
            if external_id:
                parts.append(f"External ID: {external_id}")
            if source == "neo4j" and "pathway_id" in chunk.metadata:
                parts.append(f"Reactome STID: {chunk.metadata.get('pathway_id', '')}")
            
            text_preview = chunk.text[:500] + "..." if len(chunk.text) > 500 else chunk.text
            parts.append(f"Content: {text_preview}")
    
    if retrieval_metadata:
        parts.append("\n=== RETRIEVAL METADATA ===\n")
        judge_verdict = retrieval_metadata.get("judge_verdict")
        judge_confidence = retrieval_metadata.get("judge_confidence")
        retrieval_source = retrieval_metadata.get("retrieval_source")
        
        if judge_verdict:
            parts.append(f"Retrieval Quality: {judge_verdict} (confidence: {judge_confidence:.2f})")
        if retrieval_source:
            parts.append(f"Retrieval Sources: {retrieval_source}")
    
    parts.append("\n\nGenerate your answer as JSON following the schema exactly.")
    
    return "\n".join(parts)


def format_repair_prompt(original_prompt: str, error: str) -> str:
    return f"""The previous JSON response was invalid. Error: {error}

Please fix the JSON to match the schema exactly. Use the same evidence provided below.

{original_prompt}

Output ONLY the corrected JSON object. NO OTHER TEXT."""

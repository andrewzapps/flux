import json
import os
from pathlib import Path
from typing import List
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

from retrieval.crag.types import Document, JudgeResult

load_dotenv()


def load_judge_prompt() -> str:
    base_dir = Path(__file__).parent.parent.parent.parent.parent
    prompt_file = base_dir / "system_prompts" / "crag_prompts" / "judge.md"
    with open(prompt_file, 'r', encoding='utf-8') as f:
        return f.read().strip()


def format_documents_for_judge(documents: List[Document]) -> str:
    formatted = []
    for i, doc in enumerate(documents, 1):
        doc_id = f"D{i}"
        formatted.append(f"[{doc_id}] {doc.text}")
    return "\n".join(formatted)


def judge_retrieval(
    question: str,
    documents: List[Document],
    model: str = None
) -> JudgeResult:
    if model is None:
        model = os.getenv("JUDGE_MODEL", "qwen2.5:7b-instruct")
    
    if not documents:
        return JudgeResult(
            verdict="bad",
            relevant_doc_ids=[],
            missing_aspects=["No documents retrieved"],
            unsupported_claims=[],
            confidence=1.0
        )
    
    formatted_docs = format_documents_for_judge(documents)
    
    judge_prompt_template = load_judge_prompt()
    system_prompt = judge_prompt_template.format(question=question, documents=formatted_docs)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt)
    ])
    
    llm = ChatOllama(
        model=model,
        temperature=0,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    
    chain = prompt | llm
    
    try:
        response = chain.invoke({})
        content = response.content.strip()
        
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        
        result_dict = json.loads(content)
        
        doc_id_map = {f"D{i+1}": doc.id for i, doc in enumerate(documents)}
        
        relevant_doc_ids = []
        for doc_ref in result_dict.get("relevant_doc_ids", []):
            if doc_ref in doc_id_map:
                relevant_doc_ids.append(doc_id_map[doc_ref])
        
        return JudgeResult(
            verdict=result_dict.get("verdict", "bad"),
            relevant_doc_ids=relevant_doc_ids,
            missing_aspects=result_dict.get("missing_aspects", []),
            unsupported_claims=result_dict.get("unsupported_claims", []),
            confidence=float(result_dict.get("confidence", 0.0))
        )
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        return JudgeResult(
            verdict="bad",
            relevant_doc_ids=[],
            missing_aspects=["Judge evaluation failed"],
            unsupported_claims=[],
            confidence=0.0
        )

import json
import os
from pathlib import Path
from typing import List
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

load_dotenv()


def load_subquery_prompt() -> str:
    base_dir = Path(__file__).parent.parent.parent.parent.parent
    prompt_file = base_dir / "system_prompts" / "crag_prompts" / "subquery.md"
    with open(prompt_file, 'r', encoding='utf-8') as f:
        return f.read().strip()


def generate_subqueries(
    question: str,
    missing_aspects: List[str],
    model: str = None
) -> List[str]:
    if model is None:
        model = os.getenv("JUDGE_MODEL", "qwen2.5:7b-instruct")
    
    if not missing_aspects:
        return []
    
    missing_str = "\n".join(f"- {aspect}" for aspect in missing_aspects)
    
    subquery_prompt_template = load_subquery_prompt()
    system_prompt = subquery_prompt_template.format(question=question, missing_aspects=missing_str)
    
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
        subqueries = result_dict.get("subqueries", [])
        
        if not isinstance(subqueries, list):
            return []
        
        return [str(sq) for sq in subqueries if sq][:4]
    except (json.JSONDecodeError, KeyError, ValueError):
        return []

import json
import os
import sys
from pathlib import Path
from typing import List
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent / "src"))
from core.providers import get_chat_provider

load_dotenv()


def load_subquery_prompt() -> str:
    base_dir = Path(__file__).parent.parent.parent.parent
    prompt_file = base_dir / "system_prompts" / "crag_prompts" / "subquery.md"
    with open(prompt_file, 'r', encoding='utf-8') as f:
        return f.read().strip()


def generate_subqueries(
    question: str,
    missing_aspects: List[str],
    model: str = None
) -> List[str]:
    if model is None:
        model = os.getenv("JUDGE_MODEL", os.getenv("MCP_CHAT_MODEL", "gpt-4o-mini"))
    
    if not missing_aspects:
        return []
    
    missing_str = "\n".join(f"- {aspect}" for aspect in missing_aspects)
    
    subquery_prompt_template = load_subquery_prompt()
    system_prompt = subquery_prompt_template.format(question=question, missing_aspects=missing_str)
    
    chat_provider = get_chat_provider(model=model, temperature=0)
    
    try:
        content = chat_provider.complete(
            system=system_prompt,
            messages=[]
        ).strip()
        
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

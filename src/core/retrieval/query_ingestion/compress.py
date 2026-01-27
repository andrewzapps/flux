import json
import re
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent / "src"))
from core.providers import get_chat_provider


def load_fillers() -> dict:
    fillers_file = Path(__file__).parent / "fillers.json"
    with open(fillers_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def _project_root() -> Path:
    p = Path(__file__).resolve()
    for _ in range(15):
        p = p.parent
        if (p / "system_prompts").is_dir():
            return p
    raise FileNotFoundError("Could not find project root (directory containing system_prompts)")


def load_compression_prompt() -> str:
    prompt_file = _project_root() / "system_prompts" / "query_prompts" / "compression.md"
    with open(prompt_file, 'r', encoding='utf-8') as f:
        return f.read().strip()


FILLERS = load_fillers()
FILLER_PHRASES = FILLERS["filler_phrases"]
FILLER_WORDS = FILLERS["filler_words"]


def remove_filler_phrases(query: str) -> str:
    query_lower = query.lower()
    for phrase in FILLER_PHRASES:
        pattern = r'\b' + re.escape(phrase) + r'\b'
        query = re.sub(pattern, '', query, flags=re.IGNORECASE)
    return query


def remove_filler_words(query: str) -> str:
    words = query.split()
    filtered_words = [w for w in words if w.lower() not in FILLER_WORDS]
    return ' '.join(filtered_words)


def compress_query_deterministic(query: str) -> str:
    compressed = query.strip()
    compressed = remove_filler_phrases(compressed)
    compressed = remove_filler_words(compressed)
    compressed = re.sub(r'\s+', ' ', compressed)
    compressed = compressed.strip()
    return compressed if compressed else query


def compress_query_llm(query: str, model: str = None) -> str:
    import os
    model = model or os.getenv("MCP_CHAT_MODEL", "gpt-4o-mini")
    system_prompt = load_compression_prompt()
    chat_provider = get_chat_provider(model=model, temperature=0.1)
    
    compressed = chat_provider.complete(
        system=system_prompt,
        messages=[{"role": "user", "content": query}]
    ).strip()
    return compressed if compressed else query


def compress_query(query: str, use_llm: bool = False, model: str = None) -> str:
    if use_llm:
        return compress_query_llm(query, model)
    else:
        return compress_query_deterministic(query)


def should_compress_pre_retrieval(query: str) -> bool:
    words = query.split()
    token_count = len(words)
    
    if token_count > 25:
        return True
    
    code_patterns = [
        r'[{}()[\]<>]',
        r'[/\\]',
        r'error|exception|traceback|stack',
        r'\d+[+\-*/=]\d+',
        r'==|!=|<=|>=|&&|\|\|'
    ]
    
    for pattern in code_patterns:
        if re.search(pattern, query, re.IGNORECASE):
            return True
    
    query_lower = query.lower()
    for filler in FILLER_PHRASES:
        if filler in query_lower:
            return True
    
    return False

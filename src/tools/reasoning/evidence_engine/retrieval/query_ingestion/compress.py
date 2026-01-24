import json
import re
from pathlib import Path
from typing import List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama


def load_fillers() -> dict:
    fillers_file = Path(__file__).parent / "fillers.json"
    with open(fillers_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_compression_prompt() -> str:
    base_dir = Path(__file__).parent.parent.parent.parent
    prompt_file = base_dir / "system_prompts" / "query_prompts" / "compression.md"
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


def compress_query_llm(query: str, model: str = "mistral:7b") -> str:
    system_prompt = load_compression_prompt()
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{query}")
    ])
    
    llm = ChatOllama(model=model, temperature=0.1)
    chain = prompt | llm
    
    try:
        response = chain.invoke({"query": query})
        compressed = response.content.strip()
        return compressed if compressed else query
    except Exception:
        return compress_query_deterministic(query)


def compress_query(query: str, use_llm: bool = False, model: str = "mistral:7b") -> str:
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

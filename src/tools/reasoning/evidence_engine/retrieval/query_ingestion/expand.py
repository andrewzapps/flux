import json
import re
from pathlib import Path
from typing import List, Dict, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama


def load_fillers() -> dict:
    fillers_file = Path(__file__).parent / "fillers.json"
    with open(fillers_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_expansion_prompt() -> str:
    base_dir = Path(__file__).parent.parent.parent.parent
    prompt_file = base_dir / "system_prompts" / "query_prompts" / "expansion.md"
    with open(prompt_file, 'r', encoding='utf-8') as f:
        return f.read().strip()


FILLERS = load_fillers()
BIOLOGICAL_ACRONYMS = FILLERS["biological_acronyms"]
DOMAIN_CONTEXT = FILLERS.get("domain_context", {})


def expand_acronyms(query: str, acronyms: Dict[str, str]) -> str:
    result = query
    
    for acronym, expansion in sorted(acronyms.items(), key=lambda x: len(x[0]), reverse=True):
        pattern = r'\b' + re.escape(acronym) + r'\b'
        if re.search(pattern, result, re.IGNORECASE):
            replacement = f"{acronym} ({expansion})"
            result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    
    return result


def add_domain_context(query: str, context_map: Dict[str, str]) -> str:
    query_lower = query.lower()
    additions = []
    
    for term, context in context_map.items():
        if term.lower() in query_lower and context.lower() not in query_lower:
            additions.append(context)
    
    if additions:
        return f"{query} {' '.join(additions)}"
    
    return query


def expand_query_deterministic(query: str) -> str:
    expanded = query.strip()
    expanded = expand_acronyms(expanded, BIOLOGICAL_ACRONYMS)
    
    if len(query.split()) < 8:
        expanded = add_domain_context(expanded, DOMAIN_CONTEXT)
    
    expanded = re.sub(r'\s+', ' ', expanded)
    return expanded.strip()


def expand_query_llm(query: str, model: str = "mistral:7b") -> str:
    system_prompt = load_expansion_prompt()
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{query}")
    ])
    
    llm = ChatOllama(model=model, temperature=0.2)
    chain = prompt | llm
    
    try:
        response = chain.invoke({"query": query})
        expanded = response.content.strip()
        return expanded if expanded else query
    except Exception:
        return expand_query_deterministic(query)


def expand_query(query: str, use_llm: bool = False, model: str = "mistral:7b") -> str:
    if use_llm:
        return expand_query_llm(query, model)
    else:
        return expand_query_deterministic(query)


def should_expand_pre_retrieval(query: str) -> bool:
    words = query.split()
    token_count = len(words)
    
    if token_count < 8:
        return True
    
    query_upper = query.upper()
    for acronym in BIOLOGICAL_ACRONYMS.keys():
        if acronym.upper() in query_upper or acronym in query:
            return True
    
    unexplained_acronyms = [
        r'\b[A-Z]{2,5}\b',
        r'\bp\d+\b'
    ]
    
    for pattern in unexplained_acronyms:
        matches = re.findall(pattern, query)
        for match in matches:
            if match.upper() not in [k.upper() for k in BIOLOGICAL_ACRONYMS.keys()] and len(match) >= 2:
                return True
    
    return False

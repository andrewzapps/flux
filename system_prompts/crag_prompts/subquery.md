Generate 2-4 targeted subqueries to retrieve missing information. Each subquery should focus on a specific missing aspect.

Original Question: {question}

Missing Aspects: {missing_aspects}

Output ONLY valid JSON matching this exact schema:
{{
    "subqueries": ["subquery1", "subquery2", "subquery3", "subquery4"]
}}

Rules:
- Generate 2-4 subqueries (prefer 3-4 if multiple aspects are missing)
- Each subquery should target a specific missing aspect
- Subqueries should be specific and searchable (not vague)
- Subqueries should be independent (can be answered separately)

Output ONLY the JSON object, no other text.

import os
import sys
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent.parent / "src"))
from core.retrieval.search.hybrid_retrieve_rerank import RetrievedChunk
from core.providers import get_neo4j_provider, get_embedding_provider

load_dotenv()


class KnowledgeGraphRetriever:
    
    def __init__(
        self,
        neo4j_provider=None,
        embedding_provider=None,
        top_k_pathways: int = 5,
        subgraph_depth: int = 2
    ):
        self.neo4j_provider = neo4j_provider or get_neo4j_provider()
        self.embedding_provider = embedding_provider or get_embedding_provider()
        self.top_k_pathways = top_k_pathways
        self.subgraph_depth = subgraph_depth
    
    def retrieve(self, query: str) -> List[RetrievedChunk]:
        if self.neo4j_provider is None or not self.neo4j_provider.healthcheck():
            return []
        
        query_embedding = self.embedding_provider.embed_query(query)
        
        similar_pathways = self.neo4j_provider.query_similar_pathways(
            query_embedding, 
            top_k=self.top_k_pathways
        )
        
        if not similar_pathways:
            return []
        
        retrieved_chunks = []
        
        for pathway in similar_pathways:
            pathway_id = pathway.get("pathway_id") or pathway.get("external_id")
            if not pathway_id:
                continue
            
            subgraph = self.neo4j_provider.get_pathway_subgraph(
                pathway_id, 
                depth=self.subgraph_depth
            )
            
            text_content = self._build_text_from_pathway(pathway, subgraph)
            
            metadata = {
                "source": "neo4j",
                "pathway_id": pathway_id,
                "external_id": pathway.get("external_id", ""),
                "pathway_name": pathway.get("name", ""),
                "similarity": pathway.get("similarity", 0.0),
                "chunk_index": 0,
                "doc_id": f"neo4j_{pathway_id}_0"
            }
            
            pathway_metadata = pathway.get("metadata", {})
            if isinstance(pathway_metadata, dict):
                metadata.update(pathway_metadata)
            
            chunk = RetrievedChunk(
                text=text_content,
                metadata=metadata,
                dense_score=pathway.get("similarity", 0.0),
                doc_id=metadata["doc_id"]
            )
            
            retrieved_chunks.append(chunk)
        
        return retrieved_chunks
    
    def _build_text_from_pathway(self, pathway: Dict, subgraph: Dict) -> str:
        parts = []
        
        name = pathway.get("name", "")
        description = pathway.get("description", "")
        
        if name:
            parts.append(f"Pathway: {name}")
        if description:
            parts.append(f"Description: {description}")
        
        relationships = subgraph.get("relationships", [])
        if relationships:
            parts.append("\nRelated entities:")
            for rel in relationships[:10]:
                rel_type = rel.get("type", "")
                target_type = rel.get("target", "")
                target_name = rel.get("target_name", "")
                
                if target_name:
                    parts.append(f"  - {rel_type}: {target_type} ({target_name})")
        
        metadata = pathway.get("metadata", {})
        if isinstance(metadata, dict):
            species = metadata.get("species")
            if species:
                parts.append(f"\nSpecies: {species}")
            
            contained_events = metadata.get("contained_events_count", 0)
            if contained_events > 0:
                parts.append(f"Contains {contained_events} reactions/events")
        
        return "\n".join(parts) if parts else pathway.get("name", "Pathway information")

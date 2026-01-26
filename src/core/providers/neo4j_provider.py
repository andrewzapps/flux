from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any
import numpy as np
import os
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class Neo4jGraphProvider(ABC):
    @abstractmethod
    def execute_cypher(self, cypher: str, params: Optional[Dict] = None) -> List[Dict]:
        pass
    
    @abstractmethod
    def query_similar_pathways(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        pass
    
    @abstractmethod
    def get_pathway_subgraph(self, pathway_id: str, depth: int = 2) -> Dict:
        pass
    
    @abstractmethod
    def healthcheck(self) -> bool:
        pass


class DirectNeo4jProvider(Neo4jGraphProvider):
    
    def __init__(self, neo4j_client=None):
        if neo4j_client is None:
            from core.mcp.neo4j_client import get_neo4j_client
            self.neo4j_client = get_neo4j_client()
        else:
            self.neo4j_client = neo4j_client
    
    def execute_cypher(self, cypher: str, params: Optional[Dict] = None) -> List[Dict]:
        return self.neo4j_client.execute_cypher(cypher, params)
    
    def execute_write(self, cypher: str, params: Optional[Dict] = None) -> List[Dict]:
        return self.neo4j_client.execute_write(cypher, params)
    
    def query_similar_pathways(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        embedding_list = query_embedding.tolist()
        
        cypher = """
        MATCH (p:Pathway)
        WHERE p.embedding IS NOT NULL
        WITH p, 
             gds.similarity.cosine(p.embedding, $query_embedding) AS similarity
        ORDER BY similarity DESC
        LIMIT $top_k
        RETURN p.id AS pathway_id,
               p.name AS name,
               p.description AS description,
               p.external_id AS external_id,
               p.metadata AS metadata,
               similarity
        """
        
        results = self.neo4j_client.execute_cypher(cypher, {
            "query_embedding": embedding_list,
            "top_k": top_k
        })
        
        if results:
            for result in results:
                if "metadata" in result and isinstance(result["metadata"], str):
                    import json
                    result["metadata"] = json.loads(result["metadata"]) if result["metadata"] else {}
        
        return results
    
    def get_pathway_subgraph(self, pathway_id: str, depth: int = 2) -> Dict:
        cypher = """
        MATCH path = (p:Pathway {id: $pathway_id})-[*1..$depth]-(related)
        WITH p, 
             collect(DISTINCT {
                 type: type(relationships(path)[0]),
                 target: labels(related)[0],
                 target_id: related.id,
                 target_name: related.name,
                 target_properties: properties(related)
             }) AS relationships
        RETURN p.id AS pathway_id,
               p.name AS name,
               p.description AS description,
               p.external_id AS external_id,
               p.metadata AS metadata,
               relationships
        """
        
        try:
            results = self.neo4j_client.execute_cypher(cypher, {
                "pathway_id": pathway_id,
                "depth": depth
            })
            if results:
                result = results[0]
                if "metadata" in result and isinstance(result["metadata"], str):
                    import json
                    result["metadata"] = json.loads(result["metadata"]) if result["metadata"] else {}
                return result
        except Exception:
            pass
        return {}
    
    def healthcheck(self) -> bool:
        return self.neo4j_client.healthcheck()


def get_neo4j_provider() -> Neo4jGraphProvider:
    return DirectNeo4jProvider()

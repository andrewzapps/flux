import os
import logging
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_neo4j_client = None


class Neo4jClient:
    
    def __init__(self, uri: str = None, user: str = None, password: str = None, database: str = None):
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "neo4j")
        self.database = database or os.getenv("NEO4J_DATABASE", "neo4j")
        self._driver = None
        self._initialized = False
    
    def _initialize(self):
        if self._initialized:
            return
        
        from neo4j import GraphDatabase
        self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        self._initialized = True
    
    def execute_cypher(self, cypher: str, parameters: Dict[str, Any] = None) -> List[Dict]:
        if not self._initialized:
            self._initialize()
        
        with self._driver.session(database=self.database) as session:
            result = session.run(cypher, parameters or {})
            return [dict(record) for record in result]
    
    def execute_write(self, cypher: str, parameters: Dict[str, Any] = None) -> List[Dict]:
        if not self._initialized:
            self._initialize()
        
        with self._driver.session(database=self.database) as session:
            result = session.run(cypher, parameters or {})
            return [dict(record) for record in result]
    
    def execute_read(self, cypher: str, parameters: Dict[str, Any] = None) -> List[Dict]:
        return self.execute_cypher(cypher, parameters)
    
    def healthcheck(self) -> bool:
        if not self._initialized:
            self._initialize()
        
        try:
            with self._driver.session(database=self.database) as session:
                result = session.run("RETURN 1 as health")
                record = result.single()
                return record is not None and record["health"] == 1
        except:
            return False
    
    def close(self):
        if self._driver:
            self._driver.close()
            self._initialized = False


def get_neo4j_client() -> Neo4jClient:
    global _neo4j_client
    
    if _neo4j_client is None:
        _neo4j_client = Neo4jClient()
    
    return _neo4j_client

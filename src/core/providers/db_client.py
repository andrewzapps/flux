from abc import ABC, abstractmethod
from typing import List, Dict, Optional
import os
from dotenv import load_dotenv

load_dotenv()


class DBClient(ABC):
    @abstractmethod
    def query(self, sql: str, params: Optional[List | Dict] = None) -> List[Dict]:
        pass
    
    @abstractmethod
    def execute(self, sql: str, params: Optional[List | Dict] = None) -> None:
        pass
    
    @abstractmethod
    def executemany(self, sql: str, param_sets: List[List | Dict]) -> None:
        pass
    
    @abstractmethod
    def healthcheck(self) -> bool:
        pass


class DirectPostgresClient(DBClient):
    def __init__(self):
        import psycopg2
        from psycopg2.extras import RealDictCursor
        
        self.conn_params = {
            "host": os.getenv("POSTGRES_HOST", "localhost"),
            "port": os.getenv("POSTGRES_PORT", "5432"),
            "database": os.getenv("POSTGRES_DB", "misky"),
            "user": os.getenv("POSTGRES_USER", "misky"),
            "password": os.getenv("POSTGRES_PASSWORD", "")
        }
        self.RealDictCursor = RealDictCursor
        self.psycopg2 = psycopg2
    
    def _get_connection(self):
        return self.psycopg2.connect(**self.conn_params)
    
    def query(self, sql: str, params: Optional[List | Dict] = None) -> List[Dict]:
        conn = self._get_connection()
        try:
            cur = conn.cursor(cursor_factory=self.RealDictCursor)
            if params:
                cur.execute(sql, params)
            else:
                cur.execute(sql)
            results = cur.fetchall()
            cur.close()
            return [dict(row) for row in results]
        finally:
            conn.close()
    
    def execute(self, sql: str, params: Optional[List | Dict] = None) -> None:
        conn = self._get_connection()
        try:
            cur = conn.cursor()
            if params:
                cur.execute(sql, params)
            else:
                cur.execute(sql)
            conn.commit()
            cur.close()
        except Exception as e:
            conn.rollback()
            raise
        finally:
            conn.close()
    
    def executemany(self, sql: str, param_sets: List[List | Dict]) -> None:
        from psycopg2.extras import execute_values
        conn = self._get_connection()
        try:
            cur = conn.cursor()
            if "VALUES %s" in sql:
                execute_values(cur, sql, param_sets, fetch=False)
            else:
                for params in param_sets:
                    cur.execute(sql, params)
            conn.commit()
            cur.close()
        except Exception as e:
            conn.rollback()
            raise
        finally:
            conn.close()
    
    def healthcheck(self) -> bool:
        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute("SELECT 1")
        cur.fetchone()
        cur.close()
        conn.close()
        return True


class MCPPostgresClient(DBClient):
    def __init__(self, mcp_client=None, read_only: bool = False):
        if mcp_client is None:
            from core.mcp.mcp_clients import get_postgres_mcp_client
            self.mcp_client = get_postgres_mcp_client()
        else:
            self.mcp_client = mcp_client
        
        self._direct_client = None
    
    def _get_direct_client(self):
        if self._direct_client is None:
            self._direct_client = DirectPostgresClient()
        return self._direct_client
    
    def _is_read_only_query(self, sql: str) -> bool:
        sql_upper = sql.strip().upper()
        read_prefixes = ["SELECT", "WITH", "EXPLAIN", "SHOW"]
        return any(sql_upper.startswith(prefix) for prefix in read_prefixes)
    
    def query(self, sql: str, params: Optional[List | Dict] = None) -> List[Dict]:
        import json
        
        if not self._is_read_only_query(sql):
            return self._get_direct_client().query(sql, params)
        
        if params:
            return self._get_direct_client().query(sql, params)
        
        result = self.mcp_client.call_tool_sync("query", {"sql": sql})
        
        if isinstance(result, list) and len(result) > 0:
            first_item = result[0]
            if hasattr(first_item, 'text'):
                text = first_item.text
            elif isinstance(first_item, dict):
                text = first_item.get("text", "")
            else:
                text = str(first_item)
            
            if isinstance(text, str) and text:
                data = json.loads(text)
                if isinstance(data, list):
                    return data
                elif isinstance(data, dict) and "rows" in data:
                    return data["rows"]
        return []
    
    def execute(self, sql: str, params: Optional[List | Dict] = None) -> None:
        return self._get_direct_client().execute(sql, params)
    
    def executemany(self, sql: str, param_sets: List[List | Dict]) -> None:
        return self._get_direct_client().executemany(sql, param_sets)
    
    def healthcheck(self) -> bool:
        result = self.query("SELECT 1 as health")
        return len(result) > 0 and result[0].get("health") == 1


def get_db_client(read_only: bool = False) -> DBClient:
    backend = os.getenv("DB_BACKEND", "direct").lower()
    
    if backend == "mcp":
        return MCPPostgresClient(read_only=read_only)
    return DirectPostgresClient()

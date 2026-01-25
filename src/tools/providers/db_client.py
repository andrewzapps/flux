from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any
import os
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class DBClient(ABC):
    @abstractmethod
    def query(self, sql: str, params: Optional[List | Dict] = None) -> List[Dict]:
        """Execute SELECT query and return list of dict rows."""
        pass
    
    @abstractmethod
    def execute(self, sql: str, params: Optional[List | Dict] = None) -> None:
        """Execute INSERT/UPDATE/DELETE query."""
        pass
    
    @abstractmethod
    def executemany(self, sql: str, param_sets: List[List | Dict]) -> None:
        """Execute query with multiple parameter sets."""
        pass
    
    @abstractmethod
    def healthcheck(self) -> bool:
        """Check if database connection is healthy."""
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
        try:
            conn = self._get_connection()
            cur = conn.cursor()
            cur.execute("SELECT 1")
            cur.fetchone()
            cur.close()
            conn.close()
            return True
        except Exception:
            return False


class MCPPostgresClient(DBClient):
    def __init__(self, mcp_client=None, read_only: bool = False):
        if mcp_client is None:
            from src.tools.mcp.mcp_clients import get_postgres_mcp_client
            self.mcp_client = get_postgres_mcp_client()
        else:
            self.mcp_client = mcp_client
        
        self.read_only = read_only
    
    def _check_read_only(self, sql: str):
        if self.read_only:
            sql_upper = sql.strip().upper()
            allowed_prefixes = ["SELECT", "WITH", "EXPLAIN"]
            if not any(sql_upper.startswith(prefix) for prefix in allowed_prefixes):
                raise ValueError(f"Read-only mode: SQL must start with SELECT/WITH/EXPLAIN, got: {sql[:50]}")
    
    def query(self, sql: str, params: Optional[List | Dict] = None) -> List[Dict]:
        import time
        start_time = time.time()
        self._check_read_only(sql)
        
        try:
            tool_args = {"sql": sql}
            if params:
                tool_args["params"] = params
            
            result = self.mcp_client.call_tool_sync("execute_sql", tool_args)
            
            latency = time.time() - start_time
            logger.info(f"MCP PostgreSQL query took {latency:.3f}s")
            
            if isinstance(result, list) and len(result) > 0:
                content = result[0].get("content", [])
                if content and len(content) > 0:
                    text = content[0].get("text", "")
                    if isinstance(text, str):
                        import json
                        try:
                            data = json.loads(text)
                            if isinstance(data, list):
                                return data
                            elif isinstance(data, dict) and "rows" in data:
                                return data["rows"]
                        except:
                            pass
                    return []
            return []
        except Exception as e:
            logger.error(f"MCP PostgreSQL query failed: {e}")
            raise RuntimeError(f"MCP PostgreSQL query failed: {e}")
    
    def execute(self, sql: str, params: Optional[List | Dict] = None) -> None:
        import time
        start_time = time.time()
        
        try:
            tool_args = {"sql": sql}
            if params:
                tool_args["params"] = params
            
            result = self.mcp_client.call_tool_sync("execute_sql", tool_args)
            
            latency = time.time() - start_time
            logger.info(f"MCP PostgreSQL execute took {latency:.3f}s")
        except Exception as e:
            logger.error(f"MCP PostgreSQL execute failed: {e}")
            raise RuntimeError(f"MCP PostgreSQL execute failed: {e}")
    
    def executemany(self, sql: str, param_sets: List[List | Dict]) -> None:
        for params in param_sets:
            self.execute(sql, params)
    
    def healthcheck(self) -> bool:
        try:
            result = self.query("SELECT 1 as health")
            return len(result) > 0 and result[0].get("health") == 1
        except Exception:
            return False


def get_db_client(read_only: bool = False) -> DBClient:
    backend = os.getenv("DB_BACKEND", "direct").lower()
    
    if backend == "mcp":
        try:
            return MCPPostgresClient(read_only=read_only)
        except Exception as e:
            logger.warning(f"MCP PostgreSQL client failed, falling back to direct: {e}")
            return DirectPostgresClient()
    else:
        return DirectPostgresClient()

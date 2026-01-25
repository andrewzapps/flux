import asyncio
import os
import logging
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_postgres_client = None
_openai_client = None


class MCPClientWrapper:
    def __init__(self, server_name: str, command: str, args: List[str], env: Dict[str, str] = None):
        self.server_name = server_name
        self.command = command
        self.args = args
        self.env = env or {}
        self.session = None
        self._initialized = False
    
    async def _initialize(self):
        if self._initialized:
            return
        
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
            
            server_params = StdioServerParameters(
                command=self.command,
                args=self.args,
                env={**os.environ, **self.env}
            )
            
            read, write = await stdio_client(server_params)
            self.session = ClientSession(read, write)
            await self.session.initialize()
            self._initialized = True
            logger.info(f"MCP server {self.server_name} initialized")
        except Exception as e:
            logger.error(f"Failed to initialize MCP server {self.server_name}: {e}")
            raise
    
    async def list_tools(self) -> List[Dict]:
        if not self._initialized:
            await self._initialize()
        
        try:
            tools = await self.session.list_tools()
            return tools.tools if hasattr(tools, 'tools') else []
        except Exception as e:
            logger.error(f"Failed to list tools from {self.server_name}: {e}")
            return []
    
    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        if not self._initialized:
            await self._initialize()
        
        try:
            result = await self.session.call_tool(tool_name, arguments)
            return result.content if hasattr(result, 'content') else result
        except Exception as e:
            logger.error(f"Failed to call tool {tool_name} on {self.server_name}: {e}")
            raise
    
    def call_tool_sync(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, self.call_tool(tool_name, arguments))
                    return future.result()
            else:
                return loop.run_until_complete(self.call_tool(tool_name, arguments))
        except RuntimeError:
            return asyncio.run(self.call_tool(tool_name, arguments))


def get_postgres_mcp_client() -> MCPClientWrapper:
    global _postgres_client
    
    if _postgres_client is None:
        command = os.getenv("MCP_POSTGRES_COMMAND", "npx")
        args = os.getenv("MCP_POSTGRES_ARGS", "-y @modelcontextprotocol/server-postgres").split()
        
        env = {
            "POSTGRES_HOST": os.getenv("POSTGRES_HOST", "localhost"),
            "POSTGRES_PORT": os.getenv("POSTGRES_PORT", "5432"),
            "POSTGRES_DB": os.getenv("POSTGRES_DB", "misky"),
            "POSTGRES_USER": os.getenv("POSTGRES_USER", "misky"),
            "POSTGRES_PASSWORD": os.getenv("POSTGRES_PASSWORD", "")
        }
        
        _postgres_client = MCPClientWrapper("postgres", command, args, env)
    
    return _postgres_client


def get_openai_mcp_client() -> MCPClientWrapper:
    global _openai_client
    
    if _openai_client is None:
        use_docker = os.getenv("MCP_OPENAI_USE_DOCKER", "true").lower() == "true"
        
        if use_docker:
            command = "docker"
            args = ["exec", "-i", "misky_swift_openai_mcp", "swift", "run", "-c", "release", "SwiftOpenAIMCP"]
        else:
            command = os.getenv("MCP_OPENAI_COMMAND", "swift")
            args = os.getenv("MCP_OPENAI_ARGS", "run SwiftOpenAIMCP").split()
        
        env = {
            "OPENAI_API_KEY": os.getenv("MCP_OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", "")),
            "OPENAI_BASE_URL": os.getenv("MCP_OPENAI_URL", os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
        }
        
        _openai_client = MCPClientWrapper("openai", command, args, env)
    
    return _openai_client

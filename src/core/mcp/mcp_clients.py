import asyncio
import os
from typing import Dict, Any, List
from dotenv import load_dotenv

load_dotenv()

_postgres_client = None
_openai_client = None


class MCPClientWrapper:
    def __init__(self, server_name: str, command: str, args: List[str], env: Dict[str, str] = None):
        self.server_name = server_name
        self.command = command
        self.args = args
        self.env = env or {}
        self.session = None
        self._stdio_context = None
        self._read = None
        self._write = None
        self._initialized = False
    
    async def _initialize(self):
        if self._initialized:
            return
        
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        
        server_params = StdioServerParameters(
            command=self.command,
            args=self.args,
            env={**os.environ, **self.env}
        )
        
        self._stdio_context = stdio_client(server_params)
        self._read, self._write = await self._stdio_context.__aenter__()
        self.session = ClientSession(self._read, self._write)
        await self.session.initialize()
        self._initialized = True
    
    async def list_tools(self) -> List[Dict]:
        if not self._initialized:
            await self._initialize()
        
        tools = await self.session.list_tools()
        return tools.tools if hasattr(tools, 'tools') else []
    
    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        if not self._initialized:
            await self._initialize()
        
        result = await self.session.call_tool(tool_name, arguments)
        return result.content if hasattr(result, 'content') else result
    
    def call_tool_sync(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, self.call_tool(tool_name, arguments))
                return future.result()
        return loop.run_until_complete(self.call_tool(tool_name, arguments))


def get_postgres_mcp_client() -> MCPClientWrapper:
    global _postgres_client
    
    if _postgres_client is None:
        from urllib.parse import quote_plus
        
        host = os.getenv("POSTGRES_HOST", "localhost")
        port = os.getenv("POSTGRES_PORT", "5432")
        db = os.getenv("POSTGRES_DB", "misky")
        user = os.getenv("POSTGRES_USER", "misky")
        password = os.getenv("POSTGRES_PASSWORD", "")
        
        encoded_password = quote_plus(password) if password else ""
        connection_string = f"postgresql://{user}:{encoded_password}@{host}:{port}/{db}"
        
        _postgres_client = MCPClientWrapper("postgres", "npx", ["-y", "@modelcontextprotocol/server-postgres", connection_string], {})
    
    return _postgres_client


def get_openai_mcp_client() -> MCPClientWrapper:
    global _openai_client
    
    if _openai_client is None:
        api_key = os.getenv("MCP_OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("MCP_OPENAI_API_KEY not set")
        
        use_docker = os.getenv("MCP_OPENAI_USE_DOCKER", "true").lower() == "true"
        
        if use_docker:
            command = "docker"
            args = ["exec", "-i", "misky_swift_openai_mcp", "swift", "run", "-c", "release", "SwiftOpenAIMCP"]
        else:
            command = os.getenv("MCP_OPENAI_COMMAND", "swift")
            args = os.getenv("MCP_OPENAI_ARGS", "run SwiftOpenAIMCP").split()
        
        env = {
            "OPENAI_API_KEY": api_key,
            "OPENAI_BASE_URL": os.getenv("MCP_OPENAI_URL", os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
        }
        
        _openai_client = MCPClientWrapper("openai", command, args, env)
    
    return _openai_client

from abc import ABC, abstractmethod
from typing import List, Dict, Optional
import os
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class ChatProvider(ABC):
    @abstractmethod
    def complete(self, system: str, messages: List[Dict], **kwargs) -> str:
        """Generate chat completion. Returns response text."""
        pass


class OllamaChatProvider(ChatProvider):
    def __init__(self, model: str = "mistral:7b", temperature: float = 0.3, base_url: str = None):
        from langchain_ollama import ChatOllama
        self.model = model
        self.temperature = temperature
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.llm = ChatOllama(model=model, temperature=temperature, base_url=self.base_url)
    
    def complete(self, system: str, messages: List[Dict], **kwargs) -> str:
        from langchain_core.prompts import ChatPromptTemplate
        
        prompt_messages = [("system", system)]
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                prompt_messages.append(("human", content))
            elif role == "assistant":
                prompt_messages.append(("ai", content))
        
        prompt = ChatPromptTemplate.from_messages(prompt_messages)
        chain = prompt | self.llm
        
        response = chain.invoke({})
        return response.content.strip()


class MCPChatProvider(ChatProvider):
    def __init__(self, mcp_client=None, model: str = None, temperature: float = 0.3):
        if mcp_client is None:
            from src.tools.mcp.mcp_clients import get_openai_mcp_client
            self.mcp_client = get_openai_mcp_client()
        else:
            self.mcp_client = mcp_client
        
        self.model = model or os.getenv("MCP_CHAT_MODEL", "gpt-4o-mini")
        self.temperature = temperature
    
    def complete(self, system: str, messages: List[Dict], **kwargs) -> str:
        import time
        start_time = time.time()
        try:
            mcp_messages = [{"role": "system", "content": system}]
            for msg in messages:
                mcp_messages.append({
                    "role": msg.get("role", "user"),
                    "content": msg.get("content", "")
                })
            
            result = self.mcp_client.call_tool_sync("create_chat_completion", {
                "model": self.model,
                "messages": mcp_messages,
                "temperature": self.temperature,
                **kwargs
            })
            
            latency = time.time() - start_time
            logger.info(f"MCP chat completion call took {latency:.3f}s")
            
            if isinstance(result, list) and len(result) > 0:
                content = result[0].get("content", [])
                if content and len(content) > 0:
                    text = content[0].get("text", "")
                    if isinstance(text, str):
                        import json
                        try:
                            parsed = json.loads(text)
                            if isinstance(parsed, dict):
                                choices = parsed.get("choices", [])
                                if choices and len(choices) > 0:
                                    return choices[0].get("message", {}).get("content", "")
                            return text
                        except:
                            return text
                    return str(text)
            
            raise ValueError("Invalid MCP chat response")
        except Exception as e:
            logger.error(f"MCP chat completion failed: {e}")
            raise RuntimeError(f"MCP chat completion failed: {e}")


def get_chat_provider(model: str = None, temperature: float = None) -> ChatProvider:
    backend = os.getenv("LLM_BACKEND", "ollama").lower()
    
    if backend == "mcp":
        try:
            return MCPChatProvider(model=model, temperature=temperature)
        except Exception as e:
            logger.warning(f"MCP chat provider failed, falling back to Ollama: {e}")
            return OllamaChatProvider(model=model or "mistral:7b", temperature=temperature or 0.3)
    else:
        return OllamaChatProvider(model=model or "mistral:7b", temperature=temperature or 0.3)

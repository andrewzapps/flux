from abc import ABC, abstractmethod
from typing import List, Dict
import os
from dotenv import load_dotenv

load_dotenv()


class ChatProvider(ABC):
    @abstractmethod
    def complete(self, system: str, messages: List[Dict], **kwargs) -> str:
        pass


class OpenAIChatProvider(ChatProvider):
    def __init__(self, model: str = None, temperature: float = 0.3):
        from openai import OpenAI
        
        api_key = os.getenv("MCP_OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("MCP_OPENAI_API_KEY not set")
        
        self.client = OpenAI(api_key=api_key, timeout=30.0)
        self.model = model or os.getenv("MCP_CHAT_MODEL", "gpt-4o-mini")
        self.temperature = temperature
    
    def complete(self, system: str, messages: List[Dict], **kwargs) -> str:
        openai_messages = [{"role": "system", "content": system}]
        for msg in messages:
            openai_messages.append({
                "role": msg.get("role", "user"),
                "content": msg.get("content", "")
            })
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=openai_messages,
            temperature=self.temperature,
            **kwargs
        )
        
        return response.choices[0].message.content.strip()


def get_chat_provider(model: str = None, temperature: float = None) -> ChatProvider:
    return OpenAIChatProvider(model=model, temperature=temperature)

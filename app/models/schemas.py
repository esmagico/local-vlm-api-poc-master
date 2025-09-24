from pydantic import BaseModel
from typing import List, Optional

class ChatMessage(BaseModel):
    role: str
    content: str

class ModelConfig(BaseModel):
    temperature: float = 0.8
    max_tokens: int = 3000
    top_p: float = 0.95
    repeat_penalty: float = 1.1

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    config: Optional[ModelConfig] = ModelConfig()
    stream: bool = False

class SimpleChatRequest(BaseModel):
    system_prompt: str = "You are a helpful assistant."
    user_prompt: str
    images: Optional[List[str]] = None
    config: Optional[ModelConfig] = ModelConfig()

class ChatResponse(BaseModel):
    content: str

class ModelInfo(BaseModel):
    name: str
    path: str
    size: int
    loaded: bool

class LoadModelRequest(BaseModel):
    name: str

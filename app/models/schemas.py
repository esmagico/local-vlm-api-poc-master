from pydantic import BaseModel
from typing import List, Optional, Union
from fastapi import UploadFile

class ImageInput(BaseModel):
    type: str  # "url", "base64", or "binary"
    data: str  # URL, base64 encoded image, or binary data

class ChatMessage(BaseModel):
    role: str
    content: Union[str, List[Union[str, ImageInput]]]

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
    image_urls: Optional[List[str]] = None
    config: Optional[ModelConfig] = ModelConfig()

class VisionChatRequest(BaseModel):
    system_prompt: str = "You are a helpful assistant."
    user_prompt: str
    images: Optional[List[ImageInput]] = None
    config: Optional[ModelConfig] = ModelConfig()

class VisionUploadRequest(BaseModel):
    system_prompt: str = "You are a helpful assistant."
    user_prompt: str
    config: Optional[ModelConfig] = ModelConfig()

class ChatResponse(BaseModel):
    content: str

class ModelInfo(BaseModel):
    name: str
    path: str
    size: int
    loaded: bool
    is_vision: bool = False

class LoadModelRequest(BaseModel):
    name: str

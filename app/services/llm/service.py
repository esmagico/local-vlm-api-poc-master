import os
import sys
from contextlib import contextmanager
from typing import Dict, List, Optional, Iterator
from llama_cpp import Llama
from app.models.schemas import ModelInfo, ModelConfig

@contextmanager
def suppress_stderr():
    original_stderr = sys.stderr
    original_stderr_fd = original_stderr.fileno()
    saved_stderr_fd = os.dup(original_stderr_fd)
    try:
        devnull = open(os.devnull, 'w')
        os.dup2(devnull.fileno(), original_stderr_fd)
        sys.stderr = devnull
        yield
    finally:
        os.dup2(saved_stderr_fd, original_stderr_fd)
        sys.stderr = original_stderr
        os.close(saved_stderr_fd)
        devnull.close()

class LLMService:
    def __init__(self):
        # Use /app/models if running in Docker, otherwise ./models
        if os.path.exists("/app/models"):
            self.models_dir = "/app/models"
        else:
            self.models_dir = "./models"
        self.loaded_model: Optional[Llama] = None
        self.current_model_name: Optional[str] = None
        
    def list_models(self) -> List[ModelInfo]:
        models = []
        if os.path.exists(self.models_dir):
            for file in os.listdir(self.models_dir):
                if file.endswith('.gguf'):
                    path = os.path.join(self.models_dir, file)
                    size = os.path.getsize(path)
                    models.append(ModelInfo(
                        name=file,
                        path=path,
                        size=size,
                        loaded=file == self.current_model_name
                    ))
        return models
    
    def load_model(self, model_name: str) -> bool:
        model_path = os.path.join(self.models_dir, model_name)
        
        if not os.path.exists(model_path):
            print(f"Model file not found at: {model_path}")
            return False
            
        # Check file size and permissions
        try:
            file_size = os.path.getsize(model_path)
            print(f"Model file size: {file_size} bytes")
        except Exception as e:
            print(f"Error checking file: {e}")
            return False
            
        try:
            with suppress_stderr():
                self.loaded_model = Llama(
                    model_path=model_path,
                    n_ctx=2048,
                    n_threads=4,
                    verbose=False,
                    chat_format="gemma"
                )
            self.current_model_name = model_name
            print(f"Model {model_name} loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def chat_completion(self, messages: List[Dict], config: ModelConfig, stream: bool = False):
        if not self.loaded_model:
            raise ValueError("No model loaded")
        
        # Merge system prompt into user message for better Gemma compatibility
        formatted_messages = []
        system_content = ""
        
        for msg in messages:
            if msg["role"] == "system":
                system_content = msg["content"]
            elif msg["role"] == "user":
                if system_content:
                    # Combine system prompt with user message
                    combined_content = f"{system_content}\n\nUser: {msg['content']}"
                    formatted_messages.append({"role": "user", "content": combined_content})
                else:
                    formatted_messages.append(msg)
            else:
                formatted_messages.append(msg)
        
        response = self.loaded_model.create_chat_completion(
            messages=formatted_messages,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            repeat_penalty=config.repeat_penalty,
            stream=stream
        )
        
        if stream:
            return self._stream_response(response)
        else:
            return response['choices'][0]['message']['content']
    
    def _stream_response(self, stream) -> Iterator[str]:
        for chunk in stream:
            token = chunk['choices'][0]['delta'].get('content', '')
            if token:
                yield token

llm_service = LLMService()

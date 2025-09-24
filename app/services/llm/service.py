import os
import torch
from transformers import AutoProcessor, AutoModel
from typing import Dict, List, Optional, Iterator
from PIL import Image
import base64
import requests
from io import BytesIO
from app.models.schemas import ModelInfo, ModelConfig, ImageInput

class LLMService:
    def __init__(self):
        if os.path.exists("/app/models"):
            self.models_dir = "/app/models"
        else:
            self.models_dir = "./models"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = None
        self.model = None
        self.current_model_name = "google/gemma-3n-e4b"
        self.is_vision_model = True
        
    def list_models(self) -> List[ModelInfo]:
        model_path = os.path.join(self.models_dir, "gemma-3n-e4b")
        return [ModelInfo(
            name="gemma-3n-e4b",
            path=model_path,
            size=0,
            loaded=self.model is not None,
            is_vision=True
        )]
    
    def load_model(self, model_name: str = None) -> bool:
        """Load Gemma 3n E4B vision model"""
        model_name = "google/gemma-3n-e4b"
        model_path = os.path.join(self.models_dir, "gemma-3n-e4b")
        
        # Get HF token from environment
        hf_token = os.getenv("HF_TOKEN")
        
        # Check if model exists locally
        if not os.path.exists(model_path) or not os.path.exists(os.path.join(model_path, "config.json")):
            print(f"Gemma 3n E4B not found locally. Downloading to {model_path}...")
            try:
                os.makedirs(model_path, exist_ok=True)
                
                # Download directly to our models directory
                self.processor = AutoProcessor.from_pretrained(
                    model_name, 
                    trust_remote_code=True,
                    token=hf_token,
                    cache_dir=model_path
                )
                self.model = AutoModel.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    trust_remote_code=True,
                    token=hf_token,
                    cache_dir=model_path
                )
                
                # Explicitly save to our directory
                self.processor.save_pretrained(model_path)
                self.model.save_pretrained(model_path)
                
                print(f"Gemma 3n E4B downloaded and saved to {model_path}")
                
            except Exception as e:
                print(f"Error downloading Gemma 3n E4B: {e}")
                print("Make sure you have access to the model and HF_TOKEN is set")
                return False
        else:
            # Load from local path
            try:
                print(f"Loading Gemma 3n E4B from local path: {model_path}")
                self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
                self.model = AutoModel.from_pretrained(
                    model_path, 
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    trust_remote_code=True
                ).to(self.device)
                
                print(f"Gemma 3n E4B loaded from local path: {model_path}")
                
            except Exception as e:
                print(f"Error loading local Gemma 3n E4B: {e}")
                return False
        
        self.model.eval()
        print("Gemma 3n E4B loaded successfully!")
        return True
    
    def _process_image(self, image_input: ImageInput) -> Image.Image:
        """Process image input and return PIL Image"""
        try:
            if image_input.type == "url":
                response = requests.get(image_input.data, timeout=10)
                response.raise_for_status()
                image = Image.open(BytesIO(response.content))
            elif image_input.type == "base64":
                image_data = base64.b64decode(image_input.data)
                image = Image.open(BytesIO(image_data))
            else:
                raise ValueError(f"Unsupported image type: {image_input.type}")
            
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            return image
            
        except Exception as e:
            raise ValueError(f"Error processing image: {str(e)}")
    
    def chat_completion(self, messages: List[Dict], config: ModelConfig, images: Optional[List[ImageInput]] = None, stream: bool = False):
        if not self.model or not self.processor:
            raise ValueError("Gemma 3n E4B model not loaded")
        
        if not images:
            raise ValueError("Gemma 3n E4B requires images")
        
        # Extract text from messages
        text_content = ""
        for msg in messages:
            if msg["role"] == "system":
                text_content += f"System: {msg['content']}\n"
            elif msg["role"] == "user":
                text_content += f"User: {msg['content']}\n"
        
        # Process images
        processed_images = [self._process_image(img) for img in images]
        
        # Prepare inputs
        inputs = self.processor(
            text=text_content,
            images=processed_images,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=config.max_tokens,
                temperature=config.temperature,
                do_sample=True if config.temperature > 0 else False,
                pad_token_id=self.processor.tokenizer.eos_token_id
            )
        
        response = self.processor.decode(outputs[0], skip_special_tokens=True)
        
        # Clean response
        if text_content in response:
            response = response.replace(text_content, "").strip()
        
        if stream:
            return self._stream_response(response)
        else:
            return response
    
    def _stream_response(self, response: str) -> Iterator[str]:
        """Simulate streaming by yielding words"""
        words = response.split()
        for word in words:
            yield word + " "

llm_service = LLMService()

# Local VLM FastAPI

A FastAPI application for running local LLM and Vision Language Model (VLM) inference with support for both text and image inputs.

## Quick Start with Docker

### Build and Run
```bash
docker-compose up --build
```

### Or using Docker directly
```bash
docker build -t llm-api .
docker run -p 8000:8000 -v $(pwd)/models:/app/models llm-api
```

## API Endpoints

### Core Endpoints
- **Docs**: http://localhost:8000/docs
- **Health**: http://localhost:8000/health
- **Models**: GET http://localhost:8000/chat/models
- **Load Model**: POST http://localhost:8000/chat/models/load

### Text Chat Endpoints
- **Chat**: POST http://localhost:8000/chat/completions
- **Stream Chat**: POST http://localhost:8000/chat/completions/stream

### Vision Chat Endpoints
- **Vision Chat**: POST http://localhost:8000/chat/vision/completions
- **Vision Stream**: POST http://localhost:8000/chat/vision/completions/stream
- **Vision Upload**: POST http://localhost:8000/chat/vision/upload

## Vision API Usage

### 1. Vision Chat with Image URLs
```json
{
  "system_prompt": "You are a helpful assistant that can analyze images.",
  "user_prompt": "What do you see in this image?",
  "images": [
    {
      "type": "url",
      "data": "https://example.com/image.jpg"
    }
  ]
}
```

### 2. Vision Chat with Base64 Images
```json
{
  "system_prompt": "You are a helpful assistant that can analyze images.",
  "user_prompt": "Describe this image.",
  "images": [
    {
      "type": "base64",
      "data": "iVBORw0KGgoAAAANSUhEUgAA..."
    }
  ]
}
```

### 3. Vision Chat with File Upload
Use multipart/form-data with:
- `system_prompt`: System prompt text
- `user_prompt`: User question about the image
- `images`: One or more image files

## Model Support

The API automatically detects vision models based on filename keywords:
- `vision`, `vlm`, `vl`, `multimodal`, `llava`, `lfm`

Vision models use `llava-1-5` chat format, while text models use `gemma` format.

## Local Development
```bash
pip install -r requirements.txt
python run.py
```

## Testing Vision API
```bash
python test_vision.py
```

## Supported Image Formats
- JPEG, PNG, WebP, BMP
- Images are automatically resized to max 1024x1024 for optimization
- Both RGB and RGBA images are supported (converted to RGB)

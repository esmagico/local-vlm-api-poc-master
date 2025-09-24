from fastapi import APIRouter, HTTPException, Depends, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from typing import List, Optional
import json
import base64
from app.models.schemas import SimpleChatRequest, VisionChatRequest, VisionUploadRequest, ChatResponse, ModelInfo, LoadModelRequest, ImageInput, ModelConfig
from app.services.llm.service import llm_service
from app.auth import authenticate

router = APIRouter(prefix="/chat", tags=["chat"])

@router.post("/completions", response_model=ChatResponse)
async def chat_completion_sync(request: SimpleChatRequest, username: str = Depends(authenticate)):
    """Synchronous chat completion for text-only"""
    try:
        if llm_service.is_vision_model and not request.image_urls:
            raise HTTPException(status_code=400, detail="Vision model requires images")
            
        messages = [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": request.user_prompt}
        ]
        
        # Handle legacy image_urls field
        images = None
        if request.image_urls:
            images = [ImageInput(type="url", data=url) for url in request.image_urls]
        
        content = llm_service.chat_completion(messages, request.config, images=images, stream=False)
        return ChatResponse(content=content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/vision/completions", response_model=ChatResponse)
async def vision_chat_completion_sync(request: VisionChatRequest, username: str = Depends(authenticate)):
    """Vision chat with JSON payload (supports URL and base64 images)"""
    try:
        if not request.images:
            raise HTTPException(status_code=400, detail="Images are required for vision chat")
            
        messages = [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": request.user_prompt}
        ]
        
        content = llm_service.chat_completion(messages, request.config, images=request.images, stream=False)
        return ChatResponse(content=content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/vision/upload", response_model=ChatResponse)
async def vision_chat_with_binary_upload(
    system_prompt: str = Form("You are a helpful assistant."),
    user_prompt: str = Form(...),
    images: List[UploadFile] = File(..., description="Upload one or more image files (JPEG, PNG, WebP, BMP)"),
    temperature: float = Form(0.8),
    max_tokens: int = Form(3000),
    username: str = Depends(authenticate)
):
    """Vision chat with binary image file uploads"""
    try:
        # Process uploaded images
        image_inputs = []
        for image_file in images:
            content = await image_file.read()
            base64_image = base64.b64encode(content).decode('utf-8')
            image_inputs.append(ImageInput(type="base64", data=base64_image))
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        config = ModelConfig(temperature=temperature, max_tokens=max_tokens)
        
        content = llm_service.chat_completion(messages, config, images=image_inputs, stream=False)
        return ChatResponse(content=content)
    except ValueError as e:
        print("EXCEPTION 1 >> ", str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print("EXCEPTION 2 >> ", str(e))
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/completions/stream")
async def chat_completion_stream(request: SimpleChatRequest, username: str = Depends(authenticate)):
    """Server-Sent Events streaming chat completion"""
    try:
        messages = [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": request.user_prompt}
        ]
        
        images = None
        if request.image_urls:
            images = [ImageInput(type="url", data=url) for url in request.image_urls]
        
        def generate_sse():
            for token in llm_service.chat_completion(messages, request.config, images=images, stream=True):
                yield f"data: {json.dumps({'token': token})}\n\n"
            yield "data: [DONE]\n\n"
        
        return StreamingResponse(
            generate_sse(), 
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/vision/completions/stream")
async def vision_chat_completion_stream(request: VisionChatRequest, username: str = Depends(authenticate)):
    """Server-Sent Events streaming chat completion with vision"""
    try:
        messages = [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": request.user_prompt}
        ]
        
        def generate_sse():
            for token in llm_service.chat_completion(messages, request.config, images=request.images, stream=True):
                yield f"data: {json.dumps({'token': token})}\n\n"
            yield "data: [DONE]\n\n"
        
        return StreamingResponse(
            generate_sse(), 
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/models", response_model=List[ModelInfo])
async def list_models(username: str = Depends(authenticate)):
    return llm_service.list_models()

@router.post("/models/load")
async def load_model(username: str = Depends(authenticate)):
    """Load Gemma 3n E4B vision model"""
    success = llm_service.load_model()
    if not success:
        raise HTTPException(status_code=500, detail="Failed to load Gemma 3n E4B model")
    return {"message": "Gemma 3n E4B model loaded successfully"}

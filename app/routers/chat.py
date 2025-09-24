from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import StreamingResponse
from typing import List
import json
from app.models.schemas import SimpleChatRequest, ChatResponse, ModelInfo, LoadModelRequest
from app.services.llm.service import llm_service
from app.auth import authenticate

router = APIRouter(prefix="/chat", tags=["chat"])

@router.post("/completions", response_model=ChatResponse)
async def chat_completion_sync(request: SimpleChatRequest, username: str = Depends(authenticate)):
    """Synchronous chat completion"""
    try:
        user_content = request.user_prompt
        if request.images:
            user_content += f" [Images: {len(request.images)} image(s) provided]"
        
        messages = [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        content = llm_service.chat_completion(messages, request.config, stream=False)
        return ChatResponse(content=content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/completions/stream")
async def chat_completion_stream(request: SimpleChatRequest, username: str = Depends(authenticate)):
    """Server-Sent Events streaming chat completion"""
    try:
        user_content = request.user_prompt
        if request.images:
            user_content += f" [Images: {len(request.images)} image(s) provided]"
        
        messages = [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        def generate_sse():
            for token in llm_service.chat_completion(messages, request.config, stream=True):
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
async def load_model(request: LoadModelRequest, username: str = Depends(authenticate)):
    success = llm_service.load_model(request.name)
    if not success:
        raise HTTPException(status_code=404, detail="Model not found or failed to load")
    return {"message": f"Model {request.name} loaded successfully"}

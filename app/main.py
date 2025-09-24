from fastapi import FastAPI, Depends
from app.routers import chat
from app.auth import authenticate

app = FastAPI(title="Local LLM API", version="1.0.0")

app.include_router(chat.router)

@app.get("/")
async def root(username: str = Depends(authenticate)):
    return {"message": "Local LLM API is running"}

@app.get("/health")
async def health(username: str = Depends(authenticate)):
    return {"status": "healthy"}

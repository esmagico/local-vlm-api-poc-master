# Local LLM FastAPI

A FastAPI application for running local LLM inference with Gemma models.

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

- **Docs**: http://localhost:8000/docs
- **Health**: http://localhost:8000/health
- **Models**: GET http://localhost:8000/chat/models
- **Load Model**: POST http://localhost:8000/chat/models/load
- **Chat**: POST http://localhost:8000/chat/completions

## Local Development
```bash
pip install -r requirements.txt
python run.py
```

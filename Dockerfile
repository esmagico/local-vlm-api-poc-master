FROM python:3.12-slim

# Install build dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY run.py .
COPY .env* ./

# Create models directory but don't copy files (use volume mount)
RUN mkdir -p /app/models

EXPOSE 8080

CMD ["python", "run.py"]

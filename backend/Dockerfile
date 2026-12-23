FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py .

# Port 7860 works out of the box on Hugging Face Spaces (Docker)
EXPOSE 7860
ENV PURESTEM_WORK_DIR=/tmp/purestem_jobs

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]

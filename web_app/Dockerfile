FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    OMP_NUM_THREADS=4

# ffmpeg = H.264 encoding, libgl1 + libglib2.0-0 = OpenCV runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so Docker caches this layer
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN mkdir -p /app/outputs

EXPOSE 8000

# One worker only: the model + tracker state live in this process
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

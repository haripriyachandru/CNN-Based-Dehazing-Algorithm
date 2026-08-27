# Build:  docker build -t smoke-dehazing -f deployment/Dockerfile .
# Run:    docker run --gpus all -p 8000:8000 smoke-dehazing        (GPU host)
#         docker run -p 8000:8000 smoke-dehazing                    (CPU-only host)

FROM python:3.10-slim

# system deps for opencv
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Model weights (weights/aod_net_best.pth) should be baked in at build
# time (COPY above) or mounted at runtime via -v ./weights:/app/weights
EXPOSE 8000

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

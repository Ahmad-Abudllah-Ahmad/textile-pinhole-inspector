FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    PORT=10000

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 libxcb1 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scripts/06_inference_app.py ./scripts/06_inference_app.py
COPY runs/pinhole_yolo11s/weights/best.pt ./runs/pinhole_yolo11s/weights/best.pt

EXPOSE 10000

CMD ["python", "scripts/06_inference_app.py"]

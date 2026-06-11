FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/app/outputs/matplotlib \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p \
    outputs/web_app/uploads \
    outputs/web_app/results \
    outputs/matplotlib

EXPOSE 8001

CMD ["python", "src/web_app.py", "--host", "0.0.0.0", "--port", "8001", "--model", "models/dr_resnet50_best.keras", "--config", "config.yaml"]


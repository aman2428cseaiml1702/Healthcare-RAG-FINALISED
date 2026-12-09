FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    scipy>=1.11.0 matplotlib>=3.8.0 seaborn>=0.13.0 rank-bm25>=0.2.2 \
    openpyxl>=3.1.0 pyyaml>=6.0.0 psutil>=5.9.0 regex>=2023.12.25 \
    transformers>=4.38.0 safetensors>=0.4.2 tokenizers>=0.15.2

COPY . .

CMD ["python", "scripts/verify_environment.py"]

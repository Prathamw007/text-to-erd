FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TEXT_TO_ERD_INFERENCE_BACKEND=onnx \
    TEXT_TO_ERD_REL_MODEL=v2

WORKDIR /app

COPY requirements-onnx.txt .
RUN pip install --no-cache-dir -r requirements-onnx.txt

COPY pyproject.toml ./
COPY src/ ./src/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import json, sys, urllib.request; d = json.loads(urllib.request.urlopen('http://127.0.0.1:8000/api/health').read()); sys.exit(0 if d.get('status') == 'ok' and d.get('inference_backend') == 'onnx' else 1)"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

# Serves the FastAPI backend. Model weights under app/backend/models/*.onnx
# and the face-detector .tflite are DVC-tracked, not committed to git (see
# docs/MLOPS.md point 1) - this build copies whatever is on disk in the build
# context. A deployment build must run `dvc pull` first so the real weights
# are present; without them the image still serves /health, but /scan fails
# at first use (models.py has no classifier/detector fallback, only the
# face-crop step degrades gracefully if its .tflite is missing).
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY app/backend/requirements.txt ./app/backend/requirements.txt
RUN pip install --no-cache-dir -r app/backend/requirements.txt

COPY app/backend ./app/backend
COPY app/knowledge_base.json ./app/knowledge_base.json

# main.py imports mlops.monitoring at module load time (sys.path.insert up to
# /app), so without this the container crashes before it can serve /health -
# this is what was actually failing CD's smoke-test step.
COPY mlops ./mlops

ENV PYTHONUNBUFFERED=1
WORKDIR /app/app/backend
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

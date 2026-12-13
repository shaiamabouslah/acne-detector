
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY app/backend/requirements.txt ./app/backend/requirements.txt
RUN pip install --no-cache-dir -r app/backend/requirements.txt && pip install --no-cache-dir dvc

COPY app/backend ./app/backend
COPY app/knowledge_base.json ./app/knowledge_base.json

# main.py imports mlops.monitoring at module load time (sys.path.insert up to
# /app), so without this the container crashes before it can serve /health -
# this is what was actually failing CD's smoke-test step.
COPY mlops ./mlops

# Only .dvc/config (the remote URL) comes in, not .dvc/config.local (that's
# where credentials would go, never committed) - docker-entrypoint.sh sets
# the DagsHub credentials itself from env vars at container start. dvc needs
# *some* git repo to run at all, but not any actual commit history, so an
# empty one baked in at build time is enough - no .git checkout required.
COPY .dvc/config ./.dvc/config
RUN git init -q

COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

ENV PYTHONUNBUFFERED=1
WORKDIR /app/app/backend
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

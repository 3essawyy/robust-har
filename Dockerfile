FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY artifacts/ ./artifacts/
COPY infer.py .

# Fail fast at build time if model.pkl cannot be unpickled in this environment
RUN python -c "import pickle; from pathlib import Path; \
pickle.loads(Path('/app/artifacts/model.pkl').read_bytes()); print('model.pkl load OK')"

ENTRYPOINT ["python", "/app/infer.py"]

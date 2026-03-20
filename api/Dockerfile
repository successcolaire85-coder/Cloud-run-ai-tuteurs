# ---------- Base ----------
FROM python:3.11-slim

# ---------- Envs utiles (réduire taille / logs propres) ----------
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore \
    HF_HOME=/app/hf_cache \
    TRANSFORMERS_OFFLINE=1 \
    PORT=8080 \
    USE_MODELS=1 \
    AUTO_LOAD_MODELS_AT_BOOT=0 \
    ON_DEMAND_LOAD=1 \
    DEFAULT_THRESHOLD=0.5

# ---------- OS deps minimales ----------
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# ---------- Dossier de travail ----------
WORKDIR /app

# ---------- Dépendances Python ----------
COPY requirements.txt ./
RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ---------- Code + modèles (ne PAS exclure models/ dans .dockerignore) ----------
# Structure attendue :
# /app
#   ├─ main.py
#   ├─ models/
#   │    ├─ apprentissage/        (config.json, tokenizer.json, *.safetensors / *.bin, etc.)
#   │    └─ rendement-scolaire/   (idem)
#   └─ (autres fichiers .py)
COPY . .

# ---------- Réseau ----------
EXPOSE 8080

# ---------- Démarrage (shell-form pour expansion $PORT) ----------
#  - Gunicorn gthread = bonne compatibilité CPU
#  - Variables ajustables : GUNICORN_WORKERS / GUNICORN_THREADS
CMD ["bash","-lc","exec gunicorn -w ${GUNICORN_WORKERS:-2} -k gthread --threads ${GUNICORN_THREADS:-4} -b 0.0.0.0:${PORT:-8080} main:app --timeout 180"]

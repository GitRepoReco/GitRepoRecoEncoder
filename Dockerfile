# Service de vectorisation (multilingual-e5-base) : encode les dépôts nouveaux/modifiés
# et les insère directement dans la table d'embeddings.
#
# Build Intel GPU (XPU, valeur par défaut) :
#   docker build -t repo-embedder .
# Build CPU uniquement :
#   docker build -t repo-embedder --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu .
FROM python:3.12-slim

ARG TORCH_INDEX_URL="https://download.pytorch.org/whl/xpu"
ARG TORCH_VERSION=2.15.0
ARG MODEL_NAME=intfloat/multilingual-e5-base
ARG APP_VERSION=dev

ENV APP_VERSION=${APP_VERSION}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache \
    TOKENIZERS_PARALLELISM=false

# Intel GPU compute runtime — Level Zero GPU ICD (libze_intel_gpu.so)
# La roue PyTorch XPU embarque le loader (libze_loader) mais PAS l'ICD GPU.
# Sans ce paquet, Level Zero trouve 0 périphérique même si /dev/dri est monté.
# Les paquets Intel Noble fonctionnent sur Debian Bookworm (python:3.12-slim).
RUN apt-get update \
    && apt-get install -y --no-install-recommends gpg curl ca-certificates \
    && curl -fsSL https://repositories.intel.com/gpu/intel-gpg-public-key.asc \
       | gpg --dearmor -o /usr/share/keyrings/intel-graphics.gpg \
    && printf 'deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] \
https://repositories.intel.com/gpu/ubuntu noble unified\n' \
       > /etc/apt/sources.list.d/intel-gpu.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
       intel-level-zero-gpu \
       level-zero \
    && apt-get purge -y --auto-remove gpg curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# PyTorch d'abord, puis le reste (sentence-transformers ne le réinstalle pas).
RUN if [ -n "$TORCH_INDEX_URL" ]; then \
        python -m pip install "torch==${TORCH_VERSION}" --index-url "$TORCH_INDEX_URL"; \
    else \
        python -m pip install "torch==${TORCH_VERSION}"; \
    fi \
    && python -m pip install -r requirements.txt

# Le modèle est téléchargé à la construction : pas de téléchargement (ni de limite Hugging Face) au démarrage.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${MODEL_NAME}')"

COPY app ./app 

# --- Variables d'environnement NON secrètes (surchargeables au `docker run` / dans le compose) ---
ENV POSTGRES_HOST=postgres \
    POSTGRES_PORT=5432 \
    POSTGRES_DB=github_data \
    EMBEDER_DB_USER=embeder_user \
    MODEL_NAME=${MODEL_NAME} \
    DEVICE=xpu \
    BATCH_SIZE=64 \
    CHUNK_ROWS=2000 \
    MAX_SEQ_LENGTH=512 \
    README_MAX_CHARS=2000 \
    HALF=1 \
    SYNC_INTERVAL=3600 \
    LIMIT=0 \
    SHOW_PROGRESS=0 \
    ZE_AFFINITY_MASK=0 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# Les mots de passe (POSTGRES_PASSWORD, EMBEDER_DB_PASSWORD) ne sont PAS dans l'image :
# ils seraient lisibles par quiconque a l'image (docker history). Ils sont passés à l'exécution.

CMD ["python", "-m", "app.embed_repos", "sync"]

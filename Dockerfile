# Service de vectorisation (multilingual-e5-base) : encode les dépôts nouveaux/modifiés
# et les insère directement dans la table d'embeddings.
#
# Build Intel GPU (XPU, valeur par défaut) :
#   docker build -t repo-embedder .
# Build CPU uniquement :
#   docker build -t repo-embedder --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu .
FROM intel/pytorch:xpu-2.15.0-ubuntu26.04

ARG MODEL_NAME=intfloat/multilingual-e5-base
ARG APP_VERSION=dev

ENV APP_VERSION=${APP_VERSION}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

COPY requirements.txt .

RUN  python -m pip install -r requirements.txt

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

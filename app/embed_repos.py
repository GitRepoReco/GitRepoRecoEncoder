"""
Vectorisation des dépôts GitHub avec un modèle d'embeddings (par défaut multilingual-e5-base, 768 dim).
Connexions PostgreSQL via psycopg2.

  python embed_repos.py sync     -> mode Docker : encode les dépôts NOUVEAUX ou MODIFIÉS et les insère
                                    directement dans la table d'embeddings

Pipeline : pendant que le GPU encode le lot N, un thread lit en base et prépare le lot N+1
(requête + nettoyage + construction du texte) voir Prefetcher.py

Le nom du modèle (MODEL_NAME) est relu au début de CHAQUE passe de sync, et le modèle est rechargé s'il a changé.

IMPORTANT : le modèle, MAX_SEQ_LENGTH, README_MAX_CHARS, HALF et le nettoyage doivent rester
identiques pour tous les vecteurs de la table, sinon les anciens et les nouveaux ne sont plus comparables.
"""
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
import numpy as np
import psycopg2
from psycopg2 import sql
from psycopg2.extras import execute_values

if __package__:
    from . import Prefetcher
    from .device_utils import device_type, resolve_device
else:
    import Prefetcher
    from device_utils import device_type, resolve_device


# Configuration
def _int(name, default):
    return int(os.getenv(name, str(default)))


PG_HOST = os.getenv("POSTGRES_HOST", "localhost")
PG_PORT = _int("POSTGRES_PORT", 5432)
PG_DB = os.getenv("POSTGRES_DB", "github_data")
EMBEDER_DB_USER = os.getenv("EMBEDER_DB_USER", "embeder_user")
EMBEDER_DB_PASSWORD = os.getenv("EMBEDER_DB_PASSWORD", "embeder_password_change_me")
EMBEDDINGS_TABLE = "embedding.repo_embeddings"

DEFAULT_MODEL_NAME = "intfloat/multilingual-e5-base"
BATCH_SIZE = _int("BATCH_SIZE", 64)
CHUNK_ROWS = _int("CHUNK_ROWS", 2000)

# Nombre de lots préparés à l'avance
PREFETCH_CHUNKS = 1
MAX_SEQ_LENGTH = _int("MAX_SEQ_LENGTH", 512)
README_MAX_CHARS = _int("README_MAX_CHARS", 2000)

# on ne ramène de la base que le début du README
README_FETCH_CHARS = _int("README_FETCH_CHARS", 8000)
DEVICE = os.getenv("DEVICE") or None
HALF = os.getenv("HALF", "0") == "1"
LIMIT = _int("LIMIT", 0)
FULL_CHECK = os.getenv("FULL_CHECK", "0") == "1"
SYNC_INTERVAL = _int("SYNC_INTERVAL", 0)
SHOW_PROGRESS = os.getenv("SHOW_PROGRESS", "1") == "1"
LOCAL_FILES_ONLY = os.getenv("HF_HUB_OFFLINE", "0") == "1"

# Relecture du nom de modèle
def current_model_name():
    return os.getenv("MODEL_NAME") or DEFAULT_MODEL_NAME

def _connect():
    return psycopg2.connect(host=PG_HOST, port=PG_PORT, dbname=PG_DB,
                            user=EMBEDER_DB_USER, password=EMBEDER_DB_PASSWORD, connect_timeout=10)

def table_ident():
    """EMBEDDINGS_TABLE = 'schema.table' -> identifiant SQL correctement échappé."""
    return sql.Identifier(*EMBEDDINGS_TABLE.split("."))


def upsert_sql():
    # Le "%s" unique après VALUES est rempli par psycopg2.extras.execute_values
    return sql.SQL(
        "INSERT INTO {} (repository_id, embedding, text_hash, model_name) "
        "VALUES %s "
        "ON CONFLICT (repository_id) DO UPDATE SET "
        "embedding = EXCLUDED.embedding, text_hash = EXCLUDED.text_hash, "
        "model_name = EXCLUDED.model_name, embedded_at = now()"
    ).format(table_ident())


def upsert_rows(cur, rows):
    """rows : liste de (repository_id, embedding numpy, text_hash, model_name)."""
    execute_values(cur, upsert_sql(), rows, page_size=500)


# Dernier README de chaque dépôt (LEFT JOIN : on garde les dépôts sans README)
_SELECT = f"""
SELECT r.id, r.name, r.description, r.topics, r.languages,
       LEFT(m.content, {README_FETCH_CHARS}) AS readme
FROM github.repositories r
LEFT JOIN LATERAL (
    SELECT content FROM github.readmes
    WHERE repository_id = r.id
    ORDER BY collected_at DESC
    LIMIT 1
) m ON TRUE
"""
QUERY_BY_IDS = _SELECT + "WHERE r.id = ANY(%s)"

# Passe légère : uniquement des dates, pas de contenu de README
QUERY_CHANGES = """
SELECT r.id, GREATEST(r.updated_at, m.collected_at) AS changed_at
FROM github.repositories r
LEFT JOIN LATERAL (
    SELECT collected_at FROM github.readmes
    WHERE repository_id = r.id
    ORDER BY collected_at DESC
    LIMIT 1
) m ON TRUE
"""

# Nettoyage et construction du texte
def clean_readme(text):
    if not text:
        return ""

    """
    Nettoyage :
    - commentaires HTML
    - blocs de code
    - images / badges markdown
    - badges cliquables
    - [texte](url) -> texte
    - balises HTML
    - URLs nues
    - marqueurs markdown en début de ligne
    """

    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"^[#>\-\*\|=_~`\s]+", "", text, flags=re.M)
    text = re.sub(r"[|=_~`*]{2,}", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:README_MAX_CHARS]


def languages_to_text(languages, top=3):
    """languages est un JSONB : dict {nom: octets} ou liste de {name, size}."""
    if not languages:
        return ""
    if isinstance(languages, str):
        try:
            languages = json.loads(languages)
        except ValueError:
            return ""
    names = []
    if isinstance(languages, dict):
        names = [k for k, _ in sorted(languages.items(), key=lambda kv: -(kv[1] or 0))]
    elif isinstance(languages, list):
        items = []
        for it in languages:
            if isinstance(it, dict):
                items.append((it.get("name") or it.get("language"), it.get("size") or it.get("bytes") or 0))
            elif isinstance(it, str):
                items.append((it, 0))
        names = [n for n, _ in sorted(items, key=lambda x: -x[1]) if n]
    return ", ".join(names[:top])


def build_text(name, description, topics, languages, readme):
    parts = []
    if name:
        parts.append(name.strip())
    if description and description.strip():
        parts.append(description.strip())
    if topics:
        parts.append("Topics: " + ", ".join(topics))
    lang = languages_to_text(languages)
    if lang:
        parts.append("Langages: " + lang)
    body = clean_readme(readme)
    if body:
        parts.append(body)
    text = ". ".join(p.rstrip(".") for p in parts[:-1]) if body else ". ".join(p.rstrip(".") for p in parts)
    if body:
        text = (text + ". " if text else "") + body
    return "passage: " + text


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Modèle
_MODEL = None
_MODEL_NAME = None
_RUNTIME_DEVICE = None


def get_model(model_name):
    """Chargé à la demande ; rechargé automatiquement si `model_name` a changé depuis le dernier appel."""
    global _MODEL, _MODEL_NAME
    if _MODEL is not None and _MODEL_NAME != model_name:
        print(f"Changement de modèle : {_MODEL_NAME} -> {model_name}", flush=True)
        # Abandon de l'ancien modèle
        _MODEL = None
        gc.collect()
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        device = _RUNTIME_DEVICE or resolve_device(DEVICE)
        model = SentenceTransformer(model_name, device=device, local_files_only=LOCAL_FILES_ONLY)
        model.max_seq_length = MAX_SEQ_LENGTH
        use_half = HALF and device_type(device) in {"xpu", "cuda"}
        if use_half:
            model.half()
        print(f"Modèle chargé : {model_name} | périphérique={device} | batch={BATCH_SIZE} | fp16={use_half} "
              f"| max_seq_length={MAX_SEQ_LENGTH} | README_MAX_CHARS={README_MAX_CHARS}", flush=True)
        if device_type(device) == "cpu":
            print("ATTENTION : exécution sur CPU, l'encodage sera lent.", flush=True)
        _MODEL, _MODEL_NAME = model, model_name
    return _MODEL


def embed(texts, model_name):
    emb = get_model(model_name).encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True,
                                       show_progress_bar=SHOW_PROGRESS).astype(np.float32)
    # Renormalisation en float32 (utile si le modèle tourne en fp16)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    return emb

# Construit le chunk toujours exécuté dans le thread de préchargement
def _prepare_chunk(conn, batch, existing, model_name):
    with conn.cursor() as cur:
        cur.execute(QUERY_BY_IDS, (batch,))
        rows = cur.fetchall()

    ids, texts, hashes, same = [], [], [], []
    for rid, name, desc, topics, langs, readme in rows:
        text = build_text(name, desc, topics, langs, readme)
        h = text_hash(text)
        old = existing.get(rid)
        if old and old[0] == h and old[1] == model_name:
            # texte identique : inutile de ré-encoder
            same.append(rid)
            continue
        ids.append(rid)
        texts.append(text)
        hashes.append(h)
    return ids, texts, hashes, same

# Génère les chunk préparés via sa connexion (une connexion par thread)
def _chunk_source(todo, existing, model_name):
    conn = _connect()
    conn.autocommit = True
    try:
        for i in range(0, len(todo), CHUNK_ROWS):
            ids, texts, hashes, same = _prepare_chunk(conn, todo[i:i + CHUNK_ROWS], existing, model_name)
            yield i // CHUNK_ROWS + 1, ids, texts, hashes, same
    finally:
        conn.close()


# Sync vectorisation puis ingestion en base direct
def sync_once():
    from pgvector.psycopg2 import register_vector

    t0 = time.time()
    # Récupération du modèle a chaque passe
    model_name = current_model_name()
    conn = _connect()
    conn.autocommit = True
    try:
        register_vector(conn)

        # Ce qui est déjà vectorisé : {id: (hash, modèle, date)}
        with conn.cursor() as cur:
            cur.execute(sql.SQL("SELECT repository_id, text_hash, model_name, embedded_at FROM {}")
                        .format(table_ident()))
            existing = {rid: (h, m, at) for rid, h, m, at in cur.fetchall()}
        conn.commit()

        # Vérifie quels dépôts sont nouveaux ou ont changé depuis leur vectorisation 
        with conn.cursor() as cur:
            cur.execute(QUERY_CHANGES)
            changes = cur.fetchall()
        todo = []
        for rid, changed_at in changes:
            old = existing.get(rid)
            if (old is None
                    or FULL_CHECK
                    or old[1] != model_name
                    or (changed_at is not None and old[2] is not None and changed_at > old[2])):
                todo.append(rid)
        if LIMIT:
            todo = todo[:LIMIT]
        print(f"Modèle : {model_name} | {len(changes)} dépôts en base | {len(existing)} déjà vectorisés "
              f"| {len(todo)} à traiter.", flush=True)
        stale = sum(1 for v in existing.values() if v[1] != model_name)
        if stale:
            print(f"ATTENTION : {stale} dépôts ont été vectorisés avec un autre modèle et seront ré-encodés.",
                  flush=True)

        inserted = unchanged = 0
        if todo:
            n_chunks = math.ceil(len(todo) / CHUNK_ROWS)
            with Prefetcher.Prefetcher(lambda: _chunk_source(todo, existing, model_name), PREFETCH_CHUNKS) as chunks:
                # Le thread prépare le 1er lot pendant qu'on charge le modèle
                get_model(model_name)
                for n, ids, texts, hashes, same in chunks:
                    with conn.cursor() as cur:
                        if same:
                            # On met à jour embedded_at pour ne pas les retraiter à chaque passe
                            cur.execute(
                                sql.SQL("UPDATE {} SET embedded_at = now() WHERE repository_id = ANY(%s)")
                                .format(table_ident()),
                                (same,),
                            )
                        if ids:
                            emb = embed(texts, model_name)
                            upsert_rows(cur, [(rid, e, h, model_name) for rid, e, h in zip(ids, emb, hashes)])
                    # un commit par chunk pour perdre le moins possible lors d'une possible interuption
                    conn.commit()
                    inserted += len(ids)
                    unchanged += len(same)
                    print(f"  lot {n}/{n_chunks} : {len(ids)} vectorisés, {len(same)} inchangés "
                          f"(total {inserted + unchanged}/{len(todo)})", flush=True)
                print(f"  attente cumulée d'un lot préchargé : {chunks.wait_seconds:.1f} s ", flush=True)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    print(f"Passe terminée en {time.time() - t0:.0f} s : {inserted} insérés/mis à jour, {unchanged} inchangés.", flush=True)

def main():
    mode = sys.argv[1] if len(sys.argv) == 2 else None
    if mode == "sync":
        global _RUNTIME_DEVICE
        _RUNTIME_DEVICE = resolve_device(DEVICE)
        print(f"Périphérique vérifié : {_RUNTIME_DEVICE}", flush=True)
        if SYNC_INTERVAL <= 0:
            sync_once()
        else:
            # mode service : une passe toutes les SYNC_INTERVAL secondes
            while True:
                try:
                    sync_once()
                # on ne tue pas le service pour une erreur ponctuelle
                except Exception as exc:
                    print(f"Erreur pendant la passe : {exc}", flush=True)
                time.sleep(SYNC_INTERVAL)
    else:
        sys.exit("Usage : python embed_repos.py [sync]")


if __name__ == "__main__":
    main()
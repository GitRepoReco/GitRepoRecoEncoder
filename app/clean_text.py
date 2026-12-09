import hashlib
import re
import json
import os

README_MAX_CHARS = int(os.getenv("README_MAX_CHARS", "2000"))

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
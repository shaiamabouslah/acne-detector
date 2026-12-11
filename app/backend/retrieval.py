"""Loads the chunk index built by ingest_kb.py (if present) and does
cosine-similarity retrieval over it. Degrades gracefully to "no chunks" when
no source documents have been ingested yet, so the chat still works with
just the hand-written knowledge_base.json in that case."""
import json
from pathlib import Path

import numpy as np

INDEX_DIR = Path(__file__).parent / "kb_index"
SIMILARITY_THRESHOLD = 0.35

_model = None
_chunks = None
_embeddings = None
_unavailable = False


def _load():
    global _model, _chunks, _embeddings, _unavailable
    if _model is not None or _unavailable:
        return
    try:
        chunks_path = INDEX_DIR / "chunks.json"
        embeddings_path = INDEX_DIR / "embeddings.npy"
        model_name_path = INDEX_DIR / "model.txt"
        if not (chunks_path.exists() and embeddings_path.exists() and model_name_path.exists()):
            _unavailable = True
            return
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(model_name_path.read_text(encoding="utf-8").strip())
        _chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        _embeddings = np.load(embeddings_path)
    except Exception:
        _unavailable = True


def retrieve_chunks(query: str, top_k: int = 4) -> list[dict]:
    """Returns up to top_k {source, text, score} chunks relevant to query,
    or [] if no index has been built yet or nothing clears the similarity bar."""
    _load()
    if _model is None or not query.strip():
        return []
    query_vec = _model.encode([query], normalize_embeddings=True)[0]
    scores = _embeddings @ query_vec
    order = np.argsort(scores)[::-1][:top_k]
    return [
        {"source": _chunks[i]["source"], "text": _chunks[i]["text"], "score": float(scores[i])}
        for i in order if scores[i] >= SIMILARITY_THRESHOLD
    ]

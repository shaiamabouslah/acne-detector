"""Loads the chunk index built by ingest_kb.py (if present) and does hybrid
retrieval over it: dense (embedding cosine similarity) search catches
paraphrases and meaning, BM25 (lexical/keyword) search catches exact terms
a small multilingual embedding model can under-weight (precise medical
terms, numbers, product-ingredient names). The two rankings are combined
with Reciprocal Rank Fusion (RRF), which needs no score calibration between
the two very different scales. Degrades gracefully to "no chunks" when no
source documents have been ingested yet, so the chat still works with just
the hand-written knowledge_base.json in that case."""
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

INDEX_DIR = Path(__file__).parent / "kb_index"
SIMILARITY_THRESHOLD = 0.35
RRF_K = 60

_model = None
_chunks = None
_embeddings = None
_bm25 = None
_unavailable = False


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _load():
    global _model, _chunks, _embeddings, _bm25, _unavailable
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
        _bm25 = BM25Okapi([_tokenize(c["text"]) for c in _chunks])
    except Exception:
        _unavailable = True


def _dense_ranking(query_vec) -> tuple[list[int], np.ndarray]:
    scores = _embeddings @ query_vec
    order = list(np.argsort(scores)[::-1])
    return order, scores


def _bm25_ranking(query: str) -> list[int]:
    scores = _bm25.get_scores(_tokenize(query))
    return list(np.argsort(scores)[::-1])


def retrieve_chunks(query: str, top_k: int = 4, mode: str = "hybrid") -> list[dict]:
    """Returns up to top_k {source, text, score} chunks relevant to query, or
    [] if no index has been built yet or nothing clears the relevance bar.

    mode="hybrid" (default, what the chatbot uses): fuses the dense-cosine
    ranking and the BM25 ranking by Reciprocal Rank Fusion (score = sum of
    1/(RRF_K + rank) across methods), keeping only chunks that either clear
    the dense similarity threshold or get at least one real lexical term
    match, so an unrelated query (e.g. small talk) still returns nothing
    instead of forcing in weak context. mode="dense" or mode="bm25" isolates
    one half of that for retrieval-quality comparisons (see
    mlops/rag_retrieval_eval.py)."""
    _load()
    if _model is None or not query.strip():
        return []
    query_vec = _model.encode([query], normalize_embeddings=True)[0]
    dense_order, dense_scores = _dense_ranking(query_vec)
    bm25_order = _bm25_ranking(query)
    bm25_scores = _bm25.get_scores(_tokenize(query))

    if mode == "dense":
        fused = [i for i in dense_order if dense_scores[i] >= SIMILARITY_THRESHOLD][:top_k]
    elif mode == "bm25":
        fused = [i for i in bm25_order if bm25_scores[i] > 0][:top_k]
    else:
        dense_rank = {i: r for r, i in enumerate(dense_order)}
        bm25_rank = {i: r for r, i in enumerate(bm25_order)}
        candidates = [
            i for i in range(len(_chunks))
            if dense_scores[i] >= SIMILARITY_THRESHOLD or bm25_scores[i] > 0
        ]
        fused = sorted(
            candidates,
            key=lambda i: 1 / (RRF_K + dense_rank[i]) + 1 / (RRF_K + bm25_rank[i]),
            reverse=True,
        )[:top_k]
    return [
        {"source": _chunks[i]["source"], "text": _chunks[i]["text"], "score": float(dense_scores[i])}
        for i in fused
    ]

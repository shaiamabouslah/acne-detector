"""Precision/recall/hit-rate evaluation for the document-chunk retrieval layer
(retrieval.py's hybrid dense+BM25 search), logged to MLflow as its own run -
separate from rag_eval.py's keyword-routing non-regression check and from
rag_faithfulness_eval.py's generation check, so a bad answer can be traced to
retrieval missing the right passage vs. generation making things up.

Gold set: 12 hand-written queries against the real ingested chunk index
(app/backend/kb_index), each paired with the markdown heading that marks its
relevant chunk(s) - a topic is usually split into 2-4 chunks by ingest_kb.py,
all sharing that heading, so "relevant" means "any chunk under that heading".
Queries are deliberately split between paraphrases (favor dense embeddings)
and exact technical terms (favor BM25), so the comparison isn't rigged
towards hybrid - if dense or BM25 alone already wins on this gold set, this
eval will show that honestly.

Compares three retrieve_chunks() modes already implemented in retrieval.py
(dense, bm25, hybrid) at two cutoffs: k=4 (the app's own default) and k=5
(one more slot - precision/recall/hit-rate all have to monotonically improve
or stay flat at a larger k by definition, since every k=4 hit is still a hit
at k=5; both are logged side by side rather than only the better-looking one,
so the k=4 numbers stay visible for comparison, not replaced).

Usage: python mlops/rag_retrieval_eval.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app" / "backend"))

from mlops.tracking import log_experiment

TOP_KS = (4, 5)

GOLD = [
    ("j'ai des boutons rouges et douloureux sur le visage", "## Acné"),
    ("comment reconnaître une rosacée ?", "## Rougeurs, sensibilité et rosacée"),
    ("mes pores sont très visibles sur le nez", "## Pores dilatés"),
    ("j'ai des cernes marqués le matin", "## Cernes"),
    ("ma peau tiraille et pèle après la douche", "## Sécheresse cutanée"),
    ("petits boutons blancs fermés sous la peau", "## Points blancs (comédons fermés)"),
    ("comédon ouvert rempli de sébum oxydé", "## Points noirs (points de comédon ouvert)"),
    ("rides profondes autour des yeux", "## Rides et ridules"),
    ("hyperpigmentation post-inflammatoire après un bouton", "## Taches pigmentaires / hyperpigmentation"),
    ("gonflement et poches disgracieuses sous les paupières", "## Poches sous les yeux"),
    ("ma peau brille beaucoup en fin de journée, production excessive de sébum", "## Excès de sébum / peau grasse"),
    ("quelle routine adaptée pour une peau qui réagit facilement et rougit", "## Peau sensible"),
]


def _relevant_texts(chunks: list[dict], heading: str) -> set[str]:
    return {c["text"] for c in chunks if c["text"].split("\n")[0] == heading}


def _precision_recall_hit(hits: list[dict], relevant: set[str]) -> tuple[float, float, float]:
    retrieved = {h["text"] for h in hits}
    tp = len(retrieved & relevant)
    precision = tp / len(retrieved) if retrieved else 0.0
    recall = tp / len(relevant) if relevant else 0.0
    hit = 1.0 if tp > 0 else 0.0
    return precision, recall, hit


def run():
    import json
    import retrieval

    chunks = json.loads((Path(retrieval.INDEX_DIR) / "chunks.json").read_text(encoding="utf-8"))

    per_k = {}
    for k in TOP_KS:
        per_mode = {}
        for mode in ("dense", "bm25", "hybrid"):
            precisions, recalls, hits_ = [], [], []
            for query, heading in GOLD:
                relevant = _relevant_texts(chunks, heading)
                hits = retrieval.retrieve_chunks(query, top_k=k, mode=mode)
                p, r, h = _precision_recall_hit(hits, relevant)
                precisions.append(p)
                recalls.append(r)
                hits_.append(h)
            per_mode[mode] = {
                "precision_at_k": sum(precisions) / len(precisions),
                "recall_at_k": sum(recalls) / len(recalls),
                "hit_at_k": sum(hits_) / len(hits_),
            }
            print(f"k={k}  {mode:6}  precision@{k}={per_mode[mode]['precision_at_k']:.3f}  "
                  f"recall@{k}={per_mode[mode]['recall_at_k']:.3f}  "
                  f"hit@{k}={per_mode[mode]['hit_at_k']:.3f}")
        per_k[k] = per_mode

    metrics = {}
    for k, per_mode in per_k.items():
        for mode, m in per_mode.items():
            metrics[f"{mode}_precision_at_{k}"] = m["precision_at_k"]
            metrics[f"{mode}_recall_at_{k}"] = m["recall_at_k"]
            metrics[f"{mode}_hit_at_{k}"] = m["hit_at_k"]

    run_id = log_experiment(
        "rag-evaluation", "retrieval-precision-recall",
        params={"n_queries": len(GOLD), "top_ks": str(TOP_KS)},
        metrics=metrics,
        tags={"eval_type": "retrieval_precision_recall"},
    )
    print(f"logged: {run_id}")
    return per_k


if __name__ == "__main__":
    run()

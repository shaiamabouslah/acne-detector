"""Non-regression evaluation for the RAG retrieval layer: a fixed set of
scenarios with an expected outcome each, logged to MLflow like a model eval.
This only exercises retrieve()/retrieve_skin_type() (the deterministic
keyword-matching layer that grounds every answer) - it does not call Groq,
since generation is free-form text with no fixed expected output and would
burn API quota on every run. See docs/MLOPS.md for what this does and does
not cover.

Usage: python mlops/rag_eval.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app" / "backend"))

from mlops.tracking import log_experiment

SCENARIOS = [
    {"name": "acne_direct", "message": "J'ai beaucoup de boutons d'acné",
     "expect_concern": "acne"},
    {"name": "dryness_phrasing", "message": "ma peau est sèche et tiraille",
     "expect_concern": "secheresse"},
    {"name": "blackheads", "message": "j'ai des points noirs sur le nez",
     "expect_concern": "blackhead"},
    {"name": "dark_spots", "message": "j'ai des taches brunes sur les joues",
     "expect_concern": "dark_spots"},
    {"name": "wrinkles", "message": "je commence à avoir des rides",
     "expect_concern": "wrinkles"},
    {"name": "eye_bags", "message": "j'ai des poches sous les yeux",
     "expect_concern": "eye_bag"},
    {"name": "redness", "message": "j'ai des rougeurs sur le visage",
     "expect_concern": "rougeurs_sensibilite"},
    {"name": "oily_skin_type", "message": "quelle routine pour une peau grasse ?",
     "expect_skin_type": "grasse"},
    {"name": "sensitive_skin_type", "message": "quelle routine pour une peau sensible ?",
     "expect_skin_type": "sensible"},
    {"name": "small_talk_no_match", "message": "bonjour, comment ça va ?",
     "expect_concern": None},
]


def run():
    import rag
    results = []
    for s in SCENARIOS:
        passed = True
        detail = ""
        if "expect_concern" in s:
            hits = rag.retrieve(s["message"], None)
            ids = [cid for cid, _ in hits]
            if s["expect_concern"] is None:
                passed = ids == []
            else:
                passed = s["expect_concern"] in ids
            detail = f"got={ids}"
        else:
            hit = rag.retrieve_skin_type(s["message"], None)
            got = hit[0] if hit else None
            passed = got == s["expect_skin_type"]
            detail = f"got={got}"
        results.append({"name": s["name"], "passed": passed, "detail": detail})
        print(f"{'PASS' if passed else 'FAIL'}  {s['name']:<24}{detail}")

    n_pass = sum(r["passed"] for r in results)
    pass_rate = n_pass / len(results)
    print(f"\n{n_pass}/{len(results)} passed ({pass_rate:.0%})")

    run_id = log_experiment(
        "rag-evaluation", "retrieval-non-regression",
        params={"n_scenarios": len(results)},
        metrics={"pass_rate": pass_rate, "n_pass": n_pass, "n_total": len(results)},
        tags={"eval_type": "retrieval_non_regression"},
    )
    print(f"logged: {run_id}")
    return results


if __name__ == "__main__":
    results = run()
    if not all(r["passed"] for r in results):
        sys.exit(1)

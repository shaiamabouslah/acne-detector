"""Generation-quality evaluation for the chatbot's real Groq-generated
replies, scored with RAGAS faithfulness: for each claim in the generated
answer, an LLM judge checks whether the retrieved context actually supports
it. Logged to MLflow as its own run, separate from rag_eval.py's keyword-
routing check and rag_retrieval_eval.py's retrieval precision/recall - this
is the only one of the three that actually calls generation, so a low
faithfulness score points at the LLM adding unsupported claims, not at
retrieval having picked the wrong passage (see rag_retrieval_eval.py for
that).

Unlike rag_eval.py, this makes real Groq API calls (one for the chat
reply itself, one more per scenario for the RAGAS judge) - by design this is
a manually-run script, not wired into CI/CT, same reasoning rag_eval.py's
own docstring gives for not calling Groq there. Needs GROQ_API_KEY set.

Usage: python mlops/rag_faithfulness_eval.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app" / "backend"))

from dotenv import load_dotenv

load_dotenv(ROOT / "app" / "backend" / ".env")

from mlops.tracking import log_experiment

SCENARIOS = [
    "J'ai beaucoup de boutons d'acné, qu'est-ce que je peux faire ?",
    "Ma peau est sèche et tiraille, surtout en hiver",
    "J'ai des points noirs sur le nez, comment les enlever ?",
    "J'ai des taches brunes sur les joues depuis cet été",
    "Quelle routine pour une peau grasse qui brille beaucoup ?",
]


def _judge():
    from openai import OpenAI
    from ragas.llms import llm_factory

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set - needed for both the chat reply and the RAGAS judge call.")
    client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
    model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
    # max_tokens default is too low for the judge's own structured (JSON)
    # statement-decomposition output on longer answers/contexts - it was
    # getting cut off mid-JSON and failing the whole scenario.
    return llm_factory(model=model, provider="openai", client=client, max_tokens=2000)


def run():
    from ragas.metrics.collections import Faithfulness

    import rag

    faithfulness = Faithfulness(llm=_judge())

    results = []
    for message in SCENARIOS:
        reply, facts = rag.answer_with_context(message)
        if not facts:
            print(f"SKIP  (no retrieved context, nothing to score)  {message[:50]}")
            continue
        try:
            score = faithfulness.score(user_input=message, response=reply, retrieved_contexts=facts)
        except Exception as e:
            print(f"SKIP  (judge call failed: {type(e).__name__})  {message[:50]}")
            continue
        results.append({"message": message, "faithfulness": float(score.value)})
        print(f"{score.value:.3f}  {message[:50]}")

    if not results:
        raise RuntimeError("No scenario produced a scoreable (grounded) reply - check GROQ_API_KEY / the KB.")

    mean_faithfulness = sum(r["faithfulness"] for r in results) / len(results)
    print(f"\nmean faithfulness: {mean_faithfulness:.3f} over {len(results)} scenarios")

    run_id = log_experiment(
        "rag-evaluation", "generation-faithfulness",
        params={"n_scenarios": len(results), "judge_model": os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")},
        metrics={
            "faithfulness_mean": mean_faithfulness,
            **{f"faithfulness_{i}": r["faithfulness"] for i, r in enumerate(results)},
        },
        tags={"eval_type": "generation_faithfulness"},
    )
    print(f"logged: {run_id}")
    return results


if __name__ == "__main__":
    run()

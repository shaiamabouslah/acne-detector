"""Retrieval-augmented explanation chatbot.
Retrieval: matches the user's free-text description, plus any concerns already
found by the face scan, to entries of knowledge_base.json; skin-type routines
and a budget preference are retrieved the same way, from separate keyword
sets. On top of that, retrieval.py does semantic (embedding) search over real
source documents ingested by ingest_kb.py, when any have been added.
Generation: the Groq API turns the retrieved facts and document chunks into a
natural answer; if GROQ_API_KEY isn't set or the call fails (no network, rate
limit, etc.), falls back to a clear templated answer built straight from the
knowledge base, so the feature still works end to end without it."""
import json
import os
import re
from pathlib import Path

import retrieval

KB = json.loads((Path(__file__).parent.parent / "knowledge_base.json").read_text(encoding="utf-8"))
CONCERNS = KB["concerns"]
SKIN_TYPES = KB.get("skin_types", {})
ASSISTANT_NAME = "Sasha"

KEYWORDS = {
    "acne": ["acné", "acne", "bouton", "boutons", "bp"],
    "dark_spots": ["tache", "taches", "pigmentation", "marque brune", "marques brunes"],
    "wrinkles": ["ride", "rides", "ridule", "ridules"],
    "blackhead": ["point noir", "points noirs", "comédon ouvert"],
    "whitehead": ["point blanc", "points blancs", "comédon fermé", "comedon"],
    "eye_bag": ["poche", "poches", "yeux gonflés", "gonflement"],
    "dark_circle": ["cerne", "cernes"],
    "secheresse": ["sèche", "secheresse", "sécheresse", "tiraillement", "tiraille", "déshydraté", "deshydrate", "desquamation"],
    "peau_grasse": ["peau grasse", "grasse", "brillance", "sébum", "sebum", "trop gras"],
    "rougeurs_sensibilite": ["rougeur", "rougeurs", "sensible", "sensibilité", "rosacée", "rosacee", "irritée", "picotement"],
    "pores_dilates": ["pores dilatés", "pores dilates", "pores larges", "pores visibles"],
}

SKIN_TYPE_KEYWORDS = {
    "seche": ["peau sèche", "peau seche"],
    "grasse": ["peau grasse"],
    "mixte": ["peau mixte"],
    "sensible": ["peau sensible"],
    "normale": ["peau normale"],
}

BUDGET_KEYWORDS = {
    "economique": ["petit budget", "pas cher", "économique", "economique", "pas de moyens", "budget limité", "budget serré"],
    "premium": ["budget confortable", "peu importe le prix", "haut de gamme", "premium", "gros budget"],
}

GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
_groq_client = None
_groq_unavailable = False


def retrieve(message: str, scan_concerns=None):
    """Returns the KB entries relevant to this turn: keyword matches in the
    user's text first, then anything the scan already flagged as detected."""
    text = (message or "").lower()
    matched = [cid for cid, kws in KEYWORDS.items() if any(k in text for k in kws)]
    if scan_concerns:
        for c in scan_concerns:
            if c.get("detected") and c["id"] not in matched:
                matched.append(c["id"])
    if not matched:
        return []
    return [(cid, CONCERNS[cid]) for cid in matched if cid in CONCERNS]


def retrieve_skin_type(message: str, profile: dict | None):
    """Separately matches a skin-type-specific routine, either because the
    user names a skin type directly, or (when no concern was mentioned) the
    user's own profile already records one and asks for a routine."""
    text = (message or "").lower()
    for sid, kws in SKIN_TYPE_KEYWORDS.items():
        if any(k in text for k in kws) and sid in SKIN_TYPES:
            return sid, SKIN_TYPES[sid]
    general_ask = any(w in text for w in ["routine", "quoi utiliser", "quel soin", "que faire pour ma peau"])
    sid = (profile or {}).get("skin_type")
    if general_ask and sid in SKIN_TYPES:
        return sid, SKIN_TYPES[sid]
    return None


def detect_budget(message: str) -> str | None:
    text = (message or "").lower()
    for tier, kws in BUDGET_KEYWORDS.items():
        if any(k in text for k in kws):
            return tier
    return None


def opening_questions(scan_concerns) -> str:
    """Builds Sasha's proactive follow-up right after a scan: the photo alone
    misses things (its own metadata documents weak multi-concern recall, and
    it has no way at all to see dry vs. oily skin), so chat asks 1-2 quick
    questions to fill in what the scan structurally can't catch, before the
    assistant commits to any advice."""
    if not scan_concerns:
        return ""
    questions = [
        "Avant toute chose, une question que le scan ne peut pas voir : votre peau a-t-elle plutôt tendance "
        "à tirailler et sécher, ou à briller et devenir grasse au cours de la journée ?"
    ]
    gray_zone = [
        c for c in scan_concerns
        if not c.get("detected") and c.get("near_miss", 0) > 0.05 and c.get("status") in ("experimental", "fair")
    ]
    gray_zone.sort(key=lambda c: c["near_miss"], reverse=True)
    if gray_zone:
        top = gray_zone[0]
        label = CONCERNS.get(top["id"], {}).get("label_fr", top["id"])
        questions.append(
            f"Aussi, le scan n'est pas totalement sûr pour « {label} » (sa fiabilité sur photo est encore "
            "limitée) — en remarquez-vous de votre côté ?"
        )
    return " ".join(questions)


def _load_groq():
    global _groq_client, _groq_unavailable
    if _groq_client is not None or _groq_unavailable:
        return
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        _groq_unavailable = True
        return
    try:
        from groq import Groq
        _groq_client = Groq(api_key=api_key)
    except Exception:
        _groq_unavailable = True


def _call_groq(system_prompt: str, user_content: str) -> str | None:
    _load_groq()
    if _groq_client is None:
        return None
    try:
        resp = _groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            # gpt-oss-120b spends some of this budget on its own internal
            # reasoning before the visible answer (see completion_tokens_details
            # .reasoning_tokens on the response) - 500 was too tight once the
            # facts block included several KB entries plus document chunks, and
            # finish_reason=="length" was silently shipping answers cut off
            # mid-sentence instead of falling back to the safe template.
            max_tokens=1200,
            temperature=0.3,
        )
        if resp.choices[0].finish_reason == "length":
            return None
        return (resp.choices[0].message.content or "").strip()
    except Exception:
        return None


def _budget_line(entry: dict, budget: str | None) -> str:
    tips = entry.get("budget_tips") or {}
    if budget and budget in tips:
        return f"\nConseil budget : {tips[budget]}"
    return ""


def _medication_line(entry: dict) -> str:
    note = entry.get("medication_notes", "")
    if not note or note.startswith("Aucune"):
        return ""
    return f"\nÀ savoir côté médicaments : {note}"


def _template_answer(message, hits, skin_type_hit=None, budget=None):
    if not hits and not skin_type_hit:
        return ("Je n'ai pas reconnu de problème de peau précis dans votre message. "
                "Vous pouvez décrire ce que vous voyez (boutons, taches, rides, points noirs, sécheresse, "
                "rougeurs...) ou faire un scan du visage pour une analyse.")
    # Plain dashes, not markdown (**bold**, headers) - the chat UI renders this
    # text as-is with no markdown parser, so markdown syntax used to show up as
    # literal asterisks on screen instead of actual emphasis.
    parts = []
    for cid, entry in hits:
        tag = {"supported": "", "experimental": " (détection encore expérimentale)", "fair": ""}.get(entry["status"], "")
        lines = [f"{entry['label_fr']}{tag} :"]
        if entry.get("symptoms"):
            lines.append(f"- Symptômes : {entry['symptoms']}")
        lines.append(f"- Causes probables : {entry['causes']}")
        lines.append(f"- Conseils : {entry['care_general']}")
        lines.append(f"- Routine matin : {entry['routine']['matin']}")
        lines.append(f"- Routine soir : {entry['routine']['soir']}")
        budget_line = _budget_line(entry, budget).strip()
        if budget_line:
            lines.append(f"- {budget_line}")
        medication_line = _medication_line(entry).strip()
        if medication_line:
            lines.append(f"- {medication_line}")
        note = entry["warning"] + ((" " + entry["consequences"]) if entry.get("consequences") else "")
        lines.append(f"- À noter : {note}")
        parts.append("\n".join(lines))
    if skin_type_hit:
        sid, s_entry = skin_type_hit
        parts.append(
            f"Votre type de peau : {s_entry['label_fr']} :\n"
            f"- Comment le reconnaître : {s_entry['symptoms']}\n"
            f"- Routine matin : {s_entry['routine']['matin']}\n"
            f"- Routine soir : {s_entry['routine']['soir']}"
        )
    return "\n\n".join(parts) + f"\n\n{KB['disclaimer']}"


def _profile_line(profile: dict | None) -> str:
    """Turns the user's age/weight/skin type into one context line for the
    assistant, so advice can be adapted (e.g. a routine for oily teenage skin
    vs. mature dry skin) without ever being framed as a medical diagnosis."""
    if not profile:
        return ""
    bits = []
    if profile.get("age"):
        bits.append(f"{profile['age']} ans")
    if profile.get("skin_type"):
        bits.append(f"peau de type {profile['skin_type']}")
    if profile.get("weight_kg"):
        bits.append(f"{profile['weight_kg']} kg")
    return f"Profil utilisateur : {', '.join(bits)}." if bits else ""


def answer(message: str, scan_concerns=None, profile: dict | None = None) -> str:
    reply, _facts = answer_with_context(message, scan_concerns, profile)
    return reply


def answer_with_context(message: str, scan_concerns=None, profile: dict | None = None) -> tuple[str, list[str]]:
    """Same as answer(), but also returns the exact fact lines handed to the
    LLM as context - used by rag_faithfulness_eval.py to score the generated
    reply against what it was actually grounded on, not a guess at it."""
    hits = retrieve(message, scan_concerns)
    skin_type_hit = retrieve_skin_type(message, profile)
    budget = detect_budget(message)
    chunks = retrieval.retrieve_chunks(message)
    template = _template_answer(message, hits, skin_type_hit, budget)
    if not (hits or skin_type_hit or chunks):
        return template, []

    fact_lines = []
    n_routines = (1 if skin_type_hit else 0)
    for _, e in hits:
        line = f"- {e['label_fr']}: symptômes: {e.get('symptoms', '')} ; causes: {e['causes']} ; conseils: {e['care_general']}"
        if e.get("consequences"):
            line += f" ; conséquences si non traité: {e['consequences']}"
        tip = (e.get("budget_tips") or {}).get(budget) if budget else None
        if tip:
            line += f" ; conseil budget ({budget}): {tip}"
        if e.get("medication_notes") and not e["medication_notes"].startswith("Aucune"):
            line += f" ; attention médicaments: {e['medication_notes']}"
        if e.get("routine"):
            line += f" ; routine matin: {e['routine']['matin']} ; routine soir: {e['routine']['soir']}"
            n_routines += 1
        fact_lines.append(line)
    if skin_type_hit:
        sid, s_entry = skin_type_hit
        fact_lines.append(
            f"- Type de peau ({s_entry['label_fr']}): comment le reconnaître: {s_entry['symptoms']} ; "
            f"routine matin: {s_entry['routine']['matin']} ; routine soir: {s_entry['routine']['soir']}"
        )
    for c in chunks:
        fact_lines.append(f"- (source : {c['source']}) {c['text']}")
    facts = "\n".join(fact_lines)
    profile_line = _profile_line(profile)

    routine_instruction = (
        "Les faits peuvent contenir plusieurs routines (une par problème de peau et/ou par type de peau). "
        "Combine-les en une seule routine matin et une seule routine soir cohérentes : regroupe les étapes "
        "communes au lieu de les répéter, ordonne-les logiquement (nettoyage, traitements ciblés, hydratation, "
        "protection solaire le matin), et si deux routines se contredisent sur une même étape, garde la version "
        "la plus douce et mentionne brièvement l'ajustement. N'ajoute aucune étape, ingrédient ou produit qui ne "
        "figure pas explicitement dans les routines fournies - ta seule marge de manœuvre est l'ordre et le "
        "regroupement, jamais le contenu. "
    ) if n_routines > 1 else ""

    system_prompt = (
        f"Tu es {ASSISTANT_NAME}, une assistante qui explique des problèmes de peau de façon claire, "
        "bienveillante et prudente, en français, sans poser de diagnostic médical. Base ta réponse en priorité "
        "sur les extraits de documents sources fournis (plus fiables, à privilégier en cas de contradiction), "
        "sinon sur les autres faits donnés. N'utilise aucune autre connaissance. Adapte le ton à son profil "
        "s'il est fourni (âge, type de peau, poids) et à son budget si mentionné, sans jamais le citer comme un "
        "diagnostic. Signale les cautions médicamenteuses si elles sont fournies dans les faits. N'invente "
        "jamais de nom de marque, de produit précis ou de fait qui ne figure pas dans les faits fournis. "
        f"{routine_instruction}"
        "Réponds une seule fois, en 2 à 3 phrases maximum (sois concise), puis arrête-toi : jamais de "
        "commentaire sur ta propre réponse, jamais de tour de conversation supplémentaire. Dès que tu "
        "nommes plusieurs choses (étapes, produits, conseils, ingrédients...), mets-les en liste à puces "
        "- une par ligne, commençant par \"- \" - au lieu de les énumérer dans une phrase ; sinon reste en "
        "texte simple, sans aucun autre symbole de mise en forme (pas de markdown, pas de titres, pas de gras)."
    )
    user_content = f"{profile_line}\nMessage: {message}\n\nFaits à utiliser:\n{facts}".strip()

    generated = _call_groq(system_prompt, user_content)
    if not generated:
        return template, fact_lines
    generated = re.sub(r"\n{3,}", "\n\n", generated)
    if len(generated) < 20 or _looks_like_refusal(generated):
        return template, fact_lines
    return generated + f"\n\n{KB['disclaimer']}", fact_lines


_REFUSAL_PATTERNS = (
    "ne peux pas vous aider", "ne peux pas t'aider", "je ne peux pas répondre",
    "je suis désolé, mais", "en tant qu'ia", "en tant qu'assistant",
    "i cannot", "i'm sorry", "as an ai",
)


def _looks_like_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(p in lowered for p in _REFUSAL_PATTERNS)

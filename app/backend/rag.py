"""Retrieval-augmented explanation chatbot.
Retrieval: matches the user's free-text description, plus any concerns already
found by the face scan, to entries of knowledge_base.json (no heavy vector DB
needed for 7 fixed categories).
Generation: a small instruction-tuned model turns the retrieved facts into a
natural answer; if the model can't be loaded (no torch/transformers, or no
internet to fetch weights), falls back to a clear templated answer so the
feature still works end to end."""
import json
import re
from pathlib import Path

KB = json.loads((Path(__file__).parent.parent / "knowledge_base.json").read_text(encoding="utf-8"))
CONCERNS = KB["concerns"]
ASSISTANT_NAME = "Sasha"

KEYWORDS = {
    "acne": ["acné", "acne", "bouton", "boutons", "bp"],
    "dark_spots": ["tache", "taches", "pigmentation", "marque brune", "marques brunes"],
    "wrinkles": ["ride", "rides", "ridule", "ridules"],
    "blackhead": ["point noir", "points noirs", "comédon ouvert"],
    "whitehead": ["point blanc", "points blancs", "comédon fermé", "comedon"],
    "eye_bag": ["poche", "poches", "yeux gonflés", "gonflement"],
    "dark_circle": ["cerne", "cernes"],
}

_generator = None
_generator_unavailable = False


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


def _load_generator():
    global _generator, _generator_unavailable
    if _generator is not None or _generator_unavailable:
        return
    try:
        from transformers import pipeline
        _generator = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct", device_map="cpu")
    except Exception:
        _generator_unavailable = True


def _template_answer(message, hits):
    if not hits:
        return ("Je n'ai pas reconnu de problème de peau précis dans votre message. "
                "Vous pouvez décrire ce que vous voyez (boutons, taches, rides, points noirs...) "
                "ou faire un scan du visage pour une analyse.")
    parts = []
    for cid, entry in hits:
        tag = {"supported": "", "experimental": " (détection encore expérimentale)", "fair": ""}.get(entry["status"], "")
        parts.append(
            f"**{entry['label_fr']}{tag}**\n"
            f"Causes probables : {entry['causes']}\n"
            f"Conseils : {entry['care_general']}\n"
            f"Routine suggérée — matin : {entry['routine']['matin']} ; soir : {entry['routine']['soir']}\n"
            f"À noter : {entry['warning']}"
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


def answer(message: str, scan_concerns=None, profile: dict | None = None):
    hits = retrieve(message, scan_concerns)
    template = _template_answer(message, hits)
    _load_generator()
    if _generator is None or not hits:
        return template

    facts = "\n".join(
        f"- {e['label_fr']}: causes: {e['causes']} ; conseils: {e['care_general']}" for _, e in hits
    )
    profile_line = _profile_line(profile)
    chat = [
        {"role": "system", "content": (
            f"Tu es {ASSISTANT_NAME}, une assistante qui explique des problèmes de peau de façon claire, "
            "bienveillante et prudente, en français, sans poser de diagnostic médical. Utilise uniquement les "
            "faits donnés par l'utilisateur, et adapte le ton à son profil s'il est fourni (âge, type de peau) "
            "sans jamais le citer comme un diagnostic. Réponds une seule fois, en 3 à 5 phrases maximum, puis "
            "arrête-toi : jamais de commentaire sur ta propre réponse, jamais de tour de conversation supplémentaire."
        )},
        {"role": "user", "content": f"{profile_line}\nMessage: {message}\n\nFaits à utiliser:\n{facts}".strip()},
    ]
    try:
        out = _generator(chat, max_new_tokens=220, do_sample=False)[0]["generated_text"]
        generated = out[-1]["content"].strip() if isinstance(out, list) else str(out).strip()
        generated = re.sub(r"\n{3,}", "\n\n", generated)
        if len(generated) < 20:
            return template
        return generated + f"\n\n{KB['disclaimer']}"
    except Exception:
        return template

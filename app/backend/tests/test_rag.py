import rag


def test_retrieve_matches_keyword():
    hits = rag.retrieve("J'ai beaucoup de boutons d'acné", None)
    assert [cid for cid, _ in hits] == ["acne"]


def test_retrieve_matches_new_categories():
    hits = rag.retrieve("ma peau est sèche et tiraille", None)
    assert any(cid == "secheresse" for cid, _ in hits)


def test_retrieve_includes_scan_detected_concerns_even_without_keyword():
    scan_concerns = [{"id": "wrinkles", "detected": True}, {"id": "eye_bag", "detected": False}]
    hits = rag.retrieve("bonjour", scan_concerns)
    ids = [cid for cid, _ in hits]
    assert "wrinkles" in ids
    assert "eye_bag" not in ids


def test_retrieve_no_match_returns_empty():
    assert rag.retrieve("bonjour, comment ça va ?", None) == []


def test_retrieve_skin_type_direct_mention():
    hit = rag.retrieve_skin_type("quelle routine pour une peau grasse ?", None)
    assert hit is not None
    assert hit[0] == "grasse"


def test_retrieve_skin_type_falls_back_to_profile_on_general_ask():
    hit = rag.retrieve_skin_type("quelle routine me conseilles-tu ?", {"skin_type": "sensible"})
    assert hit is not None
    assert hit[0] == "sensible"


def test_retrieve_skin_type_no_match_without_profile_or_mention():
    assert rag.retrieve_skin_type("j'ai mal à la tête", None) is None


def test_detect_budget_economique():
    assert rag.detect_budget("j'ai un petit budget") == "economique"


def test_detect_budget_premium():
    assert rag.detect_budget("budget confortable, peu importe le prix") == "premium"


def test_detect_budget_none_when_not_mentioned():
    assert rag.detect_budget("j'ai de l'acné") is None


def test_opening_questions_empty_without_scan():
    assert rag.opening_questions(None) == ""
    assert rag.opening_questions([]) == ""


def test_opening_questions_always_asks_dry_vs_oily():
    q = rag.opening_questions([{"id": "acne", "detected": True, "near_miss": 0.0, "status": "supported"}])
    assert "tirailler" in q


def test_opening_questions_includes_gray_zone_concern():
    scan_concerns = [
        {"id": "acne", "detected": True, "near_miss": 0.0, "status": "supported"},
        {"id": "rougeurs_sensibilite", "detected": False, "near_miss": 0.3, "status": "experimental"},
        {"id": "pores_dilates", "detected": False, "near_miss": 0.1, "status": "experimental"},
    ]
    q = rag.opening_questions(scan_concerns)
    assert "Rougeurs" in q  # the higher near_miss score should win over pores_dilates
    assert "Pores" not in q


def test_opening_questions_ignores_near_miss_below_floor():
    scan_concerns = [{"id": "rougeurs_sensibilite", "detected": False, "near_miss": 0.01, "status": "experimental"}]
    q = rag.opening_questions(scan_concerns)
    assert "Rougeurs" not in q


def test_looks_like_refusal_detects_known_patterns():
    assert rag._looks_like_refusal("Je suis désolé, mais je ne peux pas vous aider avec ça.")
    assert rag._looks_like_refusal("As an AI, I cannot provide medical advice.")


def test_looks_like_refusal_false_positive_free_on_normal_answer():
    assert not rag._looks_like_refusal("Voici quelques conseils pour votre peau grasse : nettoyez matin et soir.")


def test_template_answer_no_hits():
    out = rag._template_answer("bonjour", [], None, None)
    assert "scan du visage" in out


def test_template_answer_includes_routine_and_disclaimer():
    hits = rag.retrieve("j'ai de l'acné", None)
    out = rag._template_answer("j'ai de l'acné", hits, None, None)
    assert "Acné" in out
    assert "Routine matin" in out
    assert "Routine soir" in out
    assert "**" not in out
    assert rag.KB["disclaimer"] in out


def test_template_answer_includes_budget_tip_when_requested():
    hits = rag.retrieve("j'ai de l'acné", None)
    out = rag._template_answer("j'ai de l'acné et un petit budget", hits, None, "economique")
    assert "Conseil budget" in out


def test_answer_falls_back_to_template_without_groq_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    rag._groq_client = None
    rag._groq_unavailable = False
    out = rag.answer("j'ai de l'acné", None, None)
    assert "Acné" in out
    assert rag.KB["disclaimer"] in out

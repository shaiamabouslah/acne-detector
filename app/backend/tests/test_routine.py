from routine import build_routine


def _concerns(**detected):
    """Builds a minimal concerns list with the given ids detected at the given confidence."""
    return [{"id": cid, "detected": True, "confidence": conf} for cid, conf in detected.items()]


def test_no_constraints_includes_base_steps_and_every_detected_concern():
    result = build_routine(_concerns(acne=0.9, wrinkles=0.5))
    ids = {p["id"] for p in result["products"]}
    assert "cleanser" in ids and "spf" in ids
    assert any(p["id"].startswith("acne_") for p in result["products"])
    assert any(p["id"].startswith("wrinkles_") for p in result["products"])
    assert result["skipped"] == []


def test_tight_budget_falls_back_to_cheaper_tier_and_skips_what_does_not_fit():
    result = build_routine(_concerns(acne=0.9, wrinkles=0.5), budget_tnd=70)
    # base steps (18+25=43) leave 27 remaining - enough for acne_eco (22) but not wrinkles_eco (35)
    ids = [p["id"] for p in result["products"]]
    assert ids == ["cleanser", "spf", "acne_eco"]
    assert any(s["skip_cause"] == "dépasse le budget restant" for s in result["skipped"])
    assert result["total_tnd"] <= 70


def test_max_products_caps_the_routine_most_severe_concern_first():
    result = build_routine(_concerns(acne=0.9, wrinkles=0.5), max_products=3)
    ids = [p["id"] for p in result["products"]]
    assert ids[:2] == ["cleanser", "spf"]
    assert len(ids) == 3
    assert ids[2].startswith("acne_")  # higher confidence than wrinkles, so picked first
    assert any(s["skip_cause"] == "limite de produits atteinte" for s in result["skipped"])


def test_generous_budget_prefers_premium_tier():
    result = build_routine(_concerns(acne=0.9), budget_tnd=1000)
    acne_pick = next(p for p in result["products"] if p["id"].startswith("acne_"))
    assert acne_pick["tier"] == "premium"


def test_no_detected_concerns_still_returns_base_steps():
    result = build_routine([])
    ids = {p["id"] for p in result["products"]}
    assert ids == {"cleanser", "spf"}

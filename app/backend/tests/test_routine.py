from routine import build_routine
from products import BASE_STEPS, CONCERN_PRODUCTS

BASE_IDS = {s["id"] for s in BASE_STEPS}
BASE_TOTAL = sum(s["price_tnd"] for s in BASE_STEPS)


def _concerns(**detected):
    """Builds a minimal concerns list with the given ids detected at the given confidence."""
    return [{"id": cid, "detected": True, "confidence": conf} for cid, conf in detected.items()]


def _ids_for(concern):
    return {o["id"] for o in CONCERN_PRODUCTS[concern]}


def test_no_constraints_includes_base_steps_and_every_detected_concern():
    result = build_routine(_concerns(acne=0.9, wrinkles=0.5))
    ids = {p["id"] for p in result["products"]}
    assert BASE_IDS <= ids
    assert ids & _ids_for("acne")
    assert ids & _ids_for("wrinkles")
    assert result["skipped"] == []


def test_tight_budget_falls_back_to_cheaper_tier_and_skips_what_does_not_fit():
    eco_acne = next(o for o in CONCERN_PRODUCTS["acne"] if o["tier"] == "economique")
    budget = BASE_TOTAL + eco_acne["price_tnd"] + 1
    result = build_routine(_concerns(acne=0.9, wrinkles=0.5), budget_tnd=budget)
    ids = {p["id"] for p in result["products"]}
    assert ids == BASE_IDS | {eco_acne["id"]}
    assert any(s["skip_cause"] == "dépasse le budget restant" for s in result["skipped"])
    assert result["total_tnd"] <= budget


def test_max_products_caps_the_routine_most_severe_concern_first():
    result = build_routine(_concerns(acne=0.9, wrinkles=0.5), max_products=3)
    ids = [p["id"] for p in result["products"]]
    assert set(ids[:2]) == BASE_IDS
    assert len(ids) == 3
    assert ids[2] in _ids_for("acne")  # higher confidence than wrinkles, so picked first
    assert any(s["skip_cause"] == "limite de produits atteinte" for s in result["skipped"])


def test_generous_budget_prefers_premium_tier():
    result = build_routine(_concerns(acne=0.9), budget_tnd=1000)
    acne_pick = next(p for p in result["products"] if p["id"] in _ids_for("acne"))
    assert acne_pick["tier"] == "premium"


def test_no_detected_concerns_still_returns_base_steps():
    result = build_routine([])
    ids = {p["id"] for p in result["products"]}
    assert ids == BASE_IDS


def test_overlapping_real_product_across_concerns_is_merged_not_duplicated():
    """acne and blackhead share the same real premium product (Effaclar Gel
    Exfoliant 400 ml) - it should appear once, with both reasons, not be
    bought (and counted) twice."""
    result = build_routine(_concerns(acne=0.9, blackhead=0.8), budget_tnd=1000)
    shared_id = "effaclar_exfoliant_400"
    matches = [p for p in result["products"] if p["id"] == shared_id]
    assert len(matches) == 1
    assert "," in matches[0]["reason"]
    assert result["total_tnd"] == sum(p["price_tnd"] for p in result["products"])

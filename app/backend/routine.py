"""Turns a scan's detected concerns into a concrete routine: a list of
generic product steps, picking the pricier ("premium") option for a concern
when the remaining budget allows it and the cheaper ("economique") one
otherwise, most severe concern first. A max product count or a total
budget can both cut the routine short - concerns that don't fit either
constraint are reported in `skipped`, not silently dropped."""
from products import BASE_STEPS, CONCERN_LABELS_FR, CONCERN_PRODUCTS


def _best_affordable(options, remaining_budget):
    affordable = [o for o in options if remaining_budget is None or o["price_tnd"] <= remaining_budget]
    if not affordable:
        return None
    return max(affordable, key=lambda o: o["price_tnd"])


def build_routine(concerns, budget_tnd=None, max_products=None):
    detected = sorted((c for c in concerns if c.get("detected")), key=lambda c: c["confidence"], reverse=True)

    chosen, skipped, total = [], [], 0.0
    chosen_by_id = {}

    def try_add(option, reason):
        nonlocal total
        existing = chosen_by_id.get(option["id"])
        if existing is not None:
            if reason not in existing["reason"]:
                existing["reason"] = f"{existing['reason']}, {reason}"
            return
        if max_products is not None and len(chosen) >= max_products:
            skipped.append({**option, "reason": reason, "skip_cause": "limite de produits atteinte"})
            return
        entry = {**option, "reason": reason}
        chosen.append(entry)
        chosen_by_id[option["id"]] = entry
        total += option["price_tnd"]

    for step in BASE_STEPS:
        try_add(step, "routine de base")

    for concern in detected:
        options = CONCERN_PRODUCTS.get(concern["id"])
        if not options:
            continue
        label = CONCERN_LABELS_FR.get(concern["id"], concern["id"])
        if max_products is not None and len(chosen) >= max_products:
            skipped.append({"id": f"{concern['id']}_skipped", "label": f"Soin pour {label}", "skip_cause": "limite de produits atteinte"})
            continue
        remaining = None if budget_tnd is None else round(budget_tnd - total, 2)
        pick = _best_affordable(options, remaining)
        if pick is None:
            skipped.append({"id": f"{concern['id']}_skipped", "label": f"Soin pour {label}", "skip_cause": "dépasse le budget restant"})
            continue
        try_add(pick, f"pour {label.lower()}")

    return {
        "products": chosen,
        "skipped": skipped,
        "total_tnd": round(total, 2),
        "budget_tnd": budget_tnd,
        "max_products": max_products,
    }

"""Generic routine-step catalog used to turn a scan into a concrete,
budget-aware routine. Item names are generic product categories with
estimated Tunisian parapharmacy price ranges (TND) - not real brand or
product data, since no such catalog exists for this project (same rule
rag.py already follows: never invent an unprovided brand name)."""

CONCERN_LABELS_FR = {
    "acne": "Acné", "blackhead": "Points noirs", "whitehead": "Points blancs",
    "dark_spots": "Taches", "pores_dilates": "Pores dilatés", "wrinkles": "Rides",
    "eye_bag": "Poches", "rougeurs_sensibilite": "Rougeurs", "dark_circle": "Cernes",
}

# always suggested regardless of detected concerns
BASE_STEPS = [
    {"id": "cleanser", "label": "Nettoyant doux visage", "price_tnd": 18.0, "tier": "economique"},
    {"id": "spf", "label": "Protection solaire SPF50", "price_tnd": 25.0, "tier": "economique"},
]

# one or two generic options per concern, cheap (economique) and pricier (premium)
CONCERN_PRODUCTS = {
    "acne": [
        {"id": "acne_eco", "label": "Gel nettoyant anti-imperfections", "price_tnd": 22.0, "tier": "economique"},
        {"id": "acne_premium", "label": "Sérum ciblé anti-acné (niacinamide)", "price_tnd": 55.0, "tier": "premium"},
    ],
    "blackhead": [
        {"id": "blackhead_eco", "label": "Exfoliant doux (acide salicylique)", "price_tnd": 28.0, "tier": "economique"},
        {"id": "blackhead_premium", "label": "Masque purifiant à l'argile", "price_tnd": 45.0, "tier": "premium"},
    ],
    "whitehead": [
        {"id": "whitehead_eco", "label": "Nettoyant exfoliant doux", "price_tnd": 24.0, "tier": "economique"},
        {"id": "whitehead_premium", "label": "Sérum exfoliant AHA/BHA", "price_tnd": 60.0, "tier": "premium"},
    ],
    "dark_spots": [
        {"id": "darkspots_eco", "label": "Crème à la vitamine C", "price_tnd": 30.0, "tier": "economique"},
        {"id": "darkspots_premium", "label": "Sérum concentré anti-taches", "price_tnd": 70.0, "tier": "premium"},
    ],
    "pores_dilates": [
        {"id": "pores_eco", "label": "Toner resserrant pores", "price_tnd": 20.0, "tier": "economique"},
        {"id": "pores_premium", "label": "Sérum niacinamide 10%", "price_tnd": 50.0, "tier": "premium"},
    ],
    "wrinkles": [
        {"id": "wrinkles_eco", "label": "Crème hydratante anti-âge", "price_tnd": 35.0, "tier": "economique"},
        {"id": "wrinkles_premium", "label": "Sérum au rétinol", "price_tnd": 80.0, "tier": "premium"},
    ],
    "eye_bag": [
        {"id": "eyebag_eco", "label": "Roll-on contour des yeux rafraîchissant", "price_tnd": 20.0, "tier": "economique"},
        {"id": "eyebag_premium", "label": "Crème contour des yeux à la caféine", "price_tnd": 48.0, "tier": "premium"},
    ],
    "rougeurs_sensibilite": [
        {"id": "redness_eco", "label": "Crème apaisante sans parfum", "price_tnd": 26.0, "tier": "economique"},
        {"id": "redness_premium", "label": "Sérum apaisant au centella asiatica", "price_tnd": 58.0, "tier": "premium"},
    ],
    "dark_circle": [
        {"id": "darkcircle_eco", "label": "Roll-on contour des yeux rafraîchissant", "price_tnd": 20.0, "tier": "economique"},
        {"id": "darkcircle_premium", "label": "Crème contour des yeux à la vitamine K", "price_tnd": 52.0, "tier": "premium"},
    ],
}

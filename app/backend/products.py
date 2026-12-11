"""Routine-step catalog used to turn a scan into a concrete, budget-aware
routine. Items are real products sold in Tunisian pharmacies/parapharmacies
(La Roche-Posay, Avène, Bioderma, Vichy, Cetaphil) - researched via Tunisian
price-comparison sites (primini.tn, spacenet.tn). Prices are approximate:
the same product's listed price varied by 20-40% across sites/dates during
research, so treat `price_tnd` as indicative, not a live quote - the user
should confirm the price in-store before buying. `kind` picks which
illustrated container shape the app draws for the item (bottle/tube/dropper/
jar/rollon); there are no product photos, to avoid implying a specific
pack design or promotion that isn't what's actually on the shelf."""

CONCERN_LABELS_FR = {
    "acne": "Acné", "blackhead": "Points noirs", "whitehead": "Points blancs",
    "dark_spots": "Taches", "pores_dilates": "Pores dilatés", "wrinkles": "Rides",
    "eye_bag": "Poches", "rougeurs_sensibilite": "Rougeurs", "dark_circle": "Cernes",
}

# always suggested regardless of detected concerns
BASE_STEPS = [
    {"id": "cleanser_eco", "label": "Cetaphil Lotion Nettoyante 236 ml", "price_tnd": 35.0, "tier": "economique", "kind": "bottle"},
    {"id": "spf_eco", "label": "La Roche-Posay Anthelios Dermo-Pediatrics SPF50+ 50 ml", "price_tnd": 33.0, "tier": "economique", "kind": "tube"},
]

# real eco/premium pair per concern; ids shared across concerns on purpose
# when the same real product treats both (routine.py merges duplicates)
CONCERN_PRODUCTS = {
    "acne": [
        {"id": "sebium_moussant", "label": "Bioderma Sébium Gel Moussant 200 ml", "price_tnd": 35.0, "tier": "economique", "kind": "bottle"},
        {"id": "effaclar_exfoliant_400", "label": "La Roche-Posay Effaclar Gel Exfoliant 400 ml", "price_tnd": 66.0, "tier": "premium", "kind": "bottle"},
    ],
    "blackhead": [
        {"id": "cetaphil_sa_236", "label": "Cetaphil Gel Nettoyant Exfoliant Doux SA 236 ml", "price_tnd": 38.0, "tier": "economique", "kind": "bottle"},
        {"id": "effaclar_exfoliant_400", "label": "La Roche-Posay Effaclar Gel Exfoliant 400 ml", "price_tnd": 66.0, "tier": "premium", "kind": "bottle"},
    ],
    "whitehead": [
        {"id": "sebium_moussant", "label": "Bioderma Sébium Gel Moussant 200 ml", "price_tnd": 35.0, "tier": "economique", "kind": "bottle"},
        {"id": "effaclar_exfoliant_400", "label": "La Roche-Posay Effaclar Gel Exfoliant 400 ml", "price_tnd": 66.0, "tier": "premium", "kind": "bottle"},
    ],
    "dark_spots": [
        {"id": "mela_b3_200", "label": "La Roche-Posay Mela B3 Soin Anti-Taches 200 ml", "price_tnd": 45.0, "tier": "economique", "kind": "bottle"},
        {"id": "pigmentclar_serum_30", "label": "La Roche-Posay Pigmentclar Sérum 30 ml", "price_tnd": 135.0, "tier": "premium", "kind": "dropper"},
    ],
    "pores_dilates": [
        {"id": "cetaphil_sa_236", "label": "Cetaphil Gel Nettoyant Exfoliant Doux SA 236 ml", "price_tnd": 38.0, "tier": "economique", "kind": "bottle"},
        {"id": "sebium_pore_refiner", "label": "Bioderma Sébium Pore Refiner 30 ml", "price_tnd": 60.0, "tier": "premium", "kind": "dropper"},
    ],
    "wrinkles": [
        {"id": "liftactiv_retinol_30", "label": "Vichy Liftactiv Retinol Specialist Sérum 30 ml", "price_tnd": 39.0, "tier": "economique", "kind": "dropper"},
        {"id": "liftactiv_supreme_20", "label": "Vichy Liftactiv Supreme Sérum 20 ml", "price_tnd": 165.0, "tier": "premium", "kind": "dropper"},
    ],
    "eye_bag": [
        {"id": "avene_yeux_apaisant_10", "label": "Avène Crème Apaisante Contour des Yeux 10 ml", "price_tnd": 33.0, "tier": "economique", "kind": "jar"},
        {"id": "avene_microlift_yeux_15", "label": "Avène Hyaluron Activ Micro-Lift Yeux & Lèvres 15 ml", "price_tnd": 98.0, "tier": "premium", "kind": "jar"},
    ],
    "rougeurs_sensibilite": [
        {"id": "avene_eau_thermale_150", "label": "Avène Eau Thermale Spray 150 ml", "price_tnd": 24.0, "tier": "economique", "kind": "bottle"},
        {"id": "bioderma_sensibio_ar_40", "label": "Bioderma Sensibio AR Crème 40 ml", "price_tnd": 50.0, "tier": "premium", "kind": "tube"},
    ],
    "dark_circle": [
        {"id": "avene_yeux_apaisant_10", "label": "Avène Crème Apaisante Contour des Yeux 10 ml", "price_tnd": 33.0, "tier": "economique", "kind": "jar"},
        {"id": "pigmentclar_yeux_15", "label": "La Roche-Posay Pigmentclar Yeux 15 ml", "price_tnd": 115.0, "tier": "premium", "kind": "jar"},
    ],
}

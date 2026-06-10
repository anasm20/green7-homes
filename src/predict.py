"""
Green7 Homes - Vorhersage-Logik
===============================
Kapselt das Laden des Modells und die Vorhersage inkl.
Preisspanne, wichtigsten Faktoren und aehnlichen Haeusern.
Wird von app.py verwendet, kann aber auch eigenstaendig genutzt werden.
"""

import os
import numpy as np
import pandas as pd
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "..", "models", "house_price_model.pkl")


def load_artefact(path: str = MODEL_PATH):
    return joblib.load(path)


def predict_price(artefact, house: dict) -> float:
    """Gibt den geschaetzten Preis fuer ein Haus (dict) zurueck."""
    X = pd.DataFrame([house])
    return float(artefact["pipeline"].predict(X)[0])


def price_range(artefact, price: float):
    """Spanne auf Basis des mittleren relativen Modellfehlers."""
    err = artefact["metrics"]["rel_err"]
    low = price * (1 - err)
    high = price * (1 + err)
    return low, high


def top_factors(artefact, house: dict, n: int = 3):
    """
    Vereinfachte Erklaerung: vergleicht die Vorhersage mit der eines
    'Durchschnittshauses', indem jeweils ein Feature variiert wird
    (permutationsartig). Liefert die einflussreichsten Felder.
    """
    base_pred = predict_price(artefact, house)
    sample = artefact["sample"]
    impacts = {}

    field_labels = {
        "area": "Wohnfläche",
        "rooms": "Zimmer",
        "year_built": "Baujahr",
        "lot_size": "Grundstücksgröße",
        "garage": "Garage",
        "dist_center": "Entfernung zum Zentrum",
        "location": "Lage",
        "condition": "Zustand",
    }

    for field in field_labels:
        # ersetze das Feld durch den Median/Modus aus den Trainingsdaten
        alt = dict(house)
        if sample[field].dtype.kind in "biufc":
            alt[field] = sample[field].median()
        else:
            alt[field] = sample[field].mode().iloc[0]
        alt_pred = predict_price(artefact, alt)
        diff = base_pred - alt_pred  # positiver Wert = treibt Preis nach oben
        impacts[field] = diff

    ranked = sorted(impacts.items(), key=lambda kv: abs(kv[1]), reverse=True)[:n]
    result = []
    for field, diff in ranked:
        direction = "erhoeht" if diff > 0 else "senkt"
        result.append((field_labels[field], direction, abs(diff)))
    return result


def similar_houses(artefact, house: dict, k: int = 25):
    """
    Findet aehnliche Haeuser in den Trainingsdaten (gleiche Lage,
    aehnliche Wohnflaeche) und gibt deren Preisspanne zurueck.
    """
    sample = artefact["sample"]
    same_loc = sample[sample["location"] == house["location"]]
    pool = same_loc if len(same_loc) >= 5 else sample
    pool = pool.copy()
    pool["area_diff"] = (pool["area"] - house["area"]).abs()
    nearest = pool.nsmallest(k, "area_diff")
    return {
        "count": int(len(nearest)),
        "min": float(nearest["price"].min()),
        "max": float(nearest["price"].max()),
        "median": float(nearest["price"].median()),
    }

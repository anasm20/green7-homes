"""
Green7 Homes - Datengenerator
==============================
Erzeugt einen realistischen (synthetischen) Datensatz mit Immobilien.
In einem echten Projekt würdest du hier deine echten Daten laden
(z. B. von Kaggle, einem Maklerportal oder einer offenen Quelle).

Aufruf:
    python src/generate_data.py
"""

import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

# Stadtteile / Lagen mit relativem Lagefaktor (höher = teurer)
LOCATIONS = {
    "Wien Innere Stadt": 2.10,
    "Wien Wieden":        1.65,
    "Wien Floridsdorf":   1.10,
    "Graz Zentrum":       1.30,
    "Graz Umland":        0.95,
    "Linz Zentrum":       1.20,
    "Salzburg Stadt":     1.55,
    "Innsbruck":          1.45,
    "Klagenfurt":         0.90,
    "Land / Dorf":        0.70,
}

CONDITIONS = {
    "Neuwertig":     1.15,
    "Gut":           1.00,
    "Renovierungsbeduerftig": 0.80,
    "Sanierungsfall": 0.62,
}


def generate(n: int = 3000) -> pd.DataFrame:
    locations = RNG.choice(list(LOCATIONS.keys()), size=n)
    conditions = RNG.choice(list(CONDITIONS.keys()), size=n, p=[0.25, 0.45, 0.20, 0.10])

    area = np.clip(RNG.normal(110, 45, n), 30, 400).round(0)          # m² Wohnfläche
    rooms = np.clip((area / 28 + RNG.normal(0, 0.8, n)).round(0), 1, 12)  # Zimmer
    year = RNG.integers(1920, 2025, n)                                # Baujahr
    lot_size = np.clip(area * RNG.uniform(1.2, 6.0, n), 0, 2500).round(0)  # Grundstück m²
    garage = RNG.choice([0, 1], size=n, p=[0.45, 0.55])               # Garage ja/nein
    dist_center = np.clip(RNG.exponential(6, n), 0.2, 40).round(1)    # km zum Zentrum

    # Preis-Logik (Basis je m² + Aufschläge), dann Lage/Zustand als Multiplikatoren
    base_per_m2 = 2600
    loc_factor = np.array([LOCATIONS[l] for l in locations])
    cond_factor = np.array([CONDITIONS[c] for c in conditions])

    age = 2025 - year
    age_penalty = np.clip(1 - age * 0.0035, 0.55, 1.0)   # ältere Häuser günstiger
    dist_penalty = np.clip(1 - dist_center * 0.012, 0.6, 1.0)
    garage_bonus = 1 + garage * 0.04
    room_bonus = 1 + (rooms - area / 28) * 0.01          # leichte Korrektur

    price = (
        area * base_per_m2
        * loc_factor
        * cond_factor
        * age_penalty
        * dist_penalty
        * garage_bonus
        * room_bonus
        + lot_size * 180 * loc_factor
    )
    # etwas Marktrauschen
    price *= RNG.normal(1.0, 0.08, n)
    price = np.clip(price, 35000, None).round(-3)        # auf 1000er runden

    return pd.DataFrame({
        "area": area.astype(int),
        "rooms": rooms.astype(int),
        "year_built": year.astype(int),
        "location": locations,
        "lot_size": lot_size.astype(int),
        "condition": conditions,
        "garage": garage.astype(int),
        "dist_center": dist_center,
        "price": price.astype(int),
    })


if __name__ == "__main__":
    df = generate()
    out = os.path.join(os.path.dirname(__file__), "..", "data", "houses.csv")
    out = os.path.abspath(out)
    df.to_csv(out, index=False)
    print(f"{len(df)} Zeilen geschrieben -> {out}")
    print(df.head())
    print("\nPreis-Statistik:")
    print(df["price"].describe().round(0))

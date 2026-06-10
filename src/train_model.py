"""
Green7 Homes - Training
=======================
Laedt die Daten, trainiert das Modell, evaluiert es und speichert
alles in ein einziges Artefakt (models/house_price_model.pkl).

Aufruf:
    python src/train_model.py
"""

import os
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

from preprocessing import build_preprocessor, FEATURES, TARGET

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "houses.csv")
MODEL_OUT = os.path.join(HERE, "..", "models", "house_price_model.pkl")


def main():
    df = pd.read_csv(DATA)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline([
        ("prep", build_preprocessor()),
        ("model", RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
        )),
    ])

    pipeline.fit(X_train, y_train)

    pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)
    # mittlerer relativer Fehler -> dient spaeter als Preisspanne in der App
    rel_err = float(np.mean(np.abs(pred - y_test) / y_test))

    metrics = {
        "mae": round(float(mae)),
        "r2": round(float(r2), 4),
        "rel_err": round(rel_err, 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    # Feature-Namen nach dem One-Hot-Encoding (fuer Erklaerungen in der App)
    prep = pipeline.named_steps["prep"]
    feature_names = list(prep.get_feature_names_out())

    artefact = {
        "pipeline": pipeline,
        "metrics": metrics,
        "feature_names": feature_names,
        # ein paar Trainingsdaten fuer "aehnliche Haeuser" in der App
        "sample": df.sample(min(800, len(df)), random_state=1).reset_index(drop=True),
    }
    joblib.dump(artefact, MODEL_OUT)

    print("Training abgeschlossen.")
    print(json.dumps(metrics, indent=2))
    print(f"Modell gespeichert: {os.path.abspath(MODEL_OUT)}")


if __name__ == "__main__":
    main()

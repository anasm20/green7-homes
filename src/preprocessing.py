"""
Green7 Homes - Preprocessing
=============================
Definiert die Feature-Aufbereitung (Numerik + One-Hot fuer Kategorien).
Wird sowohl beim Training als auch bei der Vorhersage verwendet,
damit Trainings- und App-Daten identisch behandelt werden.
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

NUMERIC_FEATURES = ["area", "rooms", "year_built", "lot_size", "garage", "dist_center"]
CATEGORICAL_FEATURES = ["location", "condition"]
TARGET = "price"
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])

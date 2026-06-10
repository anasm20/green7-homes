# 🏡 Green7 Homes – Immobilienpreis-Schätzer

**Green7 Homes** ist eine End-to-End Machine-Learning-Web-App, die faire Hauspreise
auf Basis von Immobilienmerkmalen schätzt. Das Projekt umfasst Datenaufbereitung,
Modelltraining, Evaluierung, Modell-Serialisierung und eine interaktive
Streamlit-Oberfläche mit **Käufer-** und **Verkäufer-Modus**.

> This project is an end-to-end machine learning web app that predicts house prices
> based on property features. It includes data preprocessing, model training,
> evaluation, model serialization, and an interactive Streamlit interface.

---

## ✨ Features

- **Eingabeformular** für Hausdaten (Fläche, Zimmer, Baujahr, Lage, Grundstück, Zustand, Garage, Entfernung zum Zentrum)
- **Preisvorhersage** mit einem `RandomForestRegressor`
- **Preisspanne** auf Basis des mittleren Modellfehlers
- **Erklärung der Vorhersage** – welche Faktoren den Preis erhöhen oder senken
- **Vergleich mit ähnlichen Häusern** aus den Daten
- **Visualisierungen** (Preis vs. Fläche, Median-Preis nach Lage)
- **Zwei Modi:**
  - 🔍 **Käufer** – „Ist dieses Haus überteuert?“ (Inseratspreis vs. Modellwert)
  - 💰 **Verkäufer** – „Welchen Preis sollte ich verlangen?“ (empfohlene Spanne)

---

## 🚀 Schnellstart

```bash
# 1. Abhängigkeiten installieren
pip install -r requirements.txt

# 2. Beispieldaten erzeugen (optional – data/houses.csv liegt bereits bei)
python src/generate_data.py

# 3. Modell trainieren (models/house_price_model.pkl liegt bereits bei)
python src/train_model.py

# 4. App starten
streamlit run app.py
```

Danach öffnet sich die App im Browser unter `http://localhost:8501`.

---

## 📁 Projektstruktur

```text
green7-homes/
├── data/
│   └── houses.csv               # Datensatz (synthetisch generiert)
├── notebooks/
│   └── exploration.ipynb        # explorative Datenanalyse
├── src/
│   ├── generate_data.py         # erzeugt den Beispieldatensatz
│   ├── preprocessing.py         # Feature-Pipeline (Numerik + One-Hot)
│   ├── train_model.py           # trainiert & speichert das Modell
│   └── predict.py               # Vorhersage, Erklärung, ähnliche Häuser
├── models/
│   └── house_price_model.pkl    # trainiertes Modell + Metriken
├── app.py                       # Streamlit-App
├── requirements.txt
└── README.md
```

---

## 🧠 Modell

| Metrik | Wert (Beispiellauf) |
|--------|---------------------|
| Modell | RandomForestRegressor (300 Bäume) |
| R²     | ≈ 0.92 |
| MAE    | ≈ 43.000 € |
| Ø rel. Fehler | ≈ 12 % |

Das Modell ist eine `scikit-learn`-Pipeline aus Preprocessing
(`StandardScaler` + `OneHotEncoder`) und dem Regressor, gespeichert per `joblib`.

---

## 🔧 Mit echten Daten verwenden

1. Ersetze `data/houses.csv` durch deinen eigenen Datensatz
   (gleiche Spalten: `area, rooms, year_built, location, lot_size, condition, garage, dist_center, price`).
2. Passe bei Bedarf `src/preprocessing.py` an (Feature-Namen).
3. Trainiere neu: `python src/train_model.py`.

---

## 🛣️ Mögliche Erweiterungen

- Bessere Modelle testen (`GradientBoostingRegressor`, `XGBoost`, `LightGBM`)
- SHAP-Werte für genauere Erklärungen
- Cross-Validation & Hyperparameter-Tuning
- Kartenansicht der Lagen
- Deployment auf Streamlit Community Cloud / Hugging Face Spaces

---

## ⚠️ Hinweis

Die mitgelieferten Daten sind **synthetisch** und dienen nur zur Demonstration.
Green7 Homes ist ein Lern-/Portfolio-Projekt und stellt **keine** echte
Kauf- oder Anlageberatung dar.

---

*Made with 🌱 — Green7 Homes*

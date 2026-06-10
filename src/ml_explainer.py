"""
Green7 Homes - ML-Erklaerseite
==============================
Rendert eine Lern-/Erklaerseite innerhalb der Streamlit-App.
Erklaert jeden ML-Baustein des Projekts mit dem echten Code
und sagt, was man daran lernen kann.
"""

import streamlit as st

GREEN = "#1f8a4c"
GREEN_DARK = "#0f5c30"


def _chip_row():
    steps = ["📥 Daten", "🧹 Preprocessing", "✂️ Train/Test",
             "🌳 Modell", "📏 Evaluierung", "💾 Speichern",
             "🔮 Vorhersage", "💡 Erklärung"]
    chips = [
        f'<span style="display:inline-block;background:#e7f5ec;color:{GREEN_DARK};'
        f'border:1px solid #cfe8d8;border-radius:999px;padding:.25rem .7rem;'
        f'margin:.15rem;font-size:.85rem;font-weight:600;white-space:nowrap;">{s}</span>'
        for s in steps
    ]
    arrow = f'<span style="color:{GREEN};font-weight:700;margin:0 .1rem;">→</span>'
    html = arrow.join(chips)
    st.markdown(f'<div style="line-height:2.4;">{html}</div>', unsafe_allow_html=True)


def render_explainer(artefact):
    m = artefact["metrics"]

    st.markdown("## 📚 Was steckt hier an Machine Learning drin?")
    st.write(
        "Diese App ist ein **End-to-End Machine-Learning-Projekt**: von Rohdaten "
        "bis zur fertigen Web-App. Unten ist jeder Baustein mit dem **echten Code** "
        "aus diesem Projekt erklärt – und was du daran lernst."
    )

    st.markdown("#### Der ML-Workflow in diesem Projekt")
    _chip_row()
    st.write("")

    # ---------------------------------------------------------------- #
    with st.expander("1 · Problemtyp: Supervised Learning & Regression", expanded=True):
        st.markdown(
            "Wir haben **Beispiele mit bekannter Antwort**: Häuser, bei denen der Preis "
            "bekannt ist. Das Modell lernt aus diesen Beispielen den Zusammenhang "
            "zwischen Merkmalen und Preis. Das nennt man **Supervised Learning** "
            "(überwachtes Lernen)."
        )
        st.markdown(
            "- **Features (X):** Wohnfläche, Zimmer, Lage … (die Eingaben)\n"
            "- **Target / Label (y):** der Preis (das, was vorhergesagt wird)\n"
            "- Weil der Preis eine **Zahl** ist (kein Ja/Nein), ist das eine "
            "**Regression** – nicht eine *Klassifikation*."
        )
        st.info("**Lernziel:** Den Unterschied Regression ↔ Klassifikation erkennen "
                "und wissen, was Features und Target sind.")

    # ---------------------------------------------------------------- #
    with st.expander("2 · Daten & Features"):
        st.markdown(
            "ML braucht **gute Daten**. Jede Zeile = ein Haus, jede Spalte = ein Merkmal. "
            "In `data/houses.csv` sehen die Daten so aus:"
        )
        st.code(
            "area, rooms, year_built, location, lot_size, condition, garage, dist_center, price\n"
            "120,  4,     2005,       Wien Wieden, 300,    Gut,       1,      5.0,         412000",
            language="text",
        )
        st.markdown(
            "Es gibt zwei Arten von Features, die unterschiedlich behandelt werden müssen:"
        )
        st.code(
            'NUMERIC_FEATURES = ["area", "rooms", "year_built",\n'
            '                    "lot_size", "garage", "dist_center"]\n'
            'CATEGORICAL_FEATURES = ["location", "condition"]\n'
            'TARGET = "price"',
            language="python",
        )
        st.info("**Lernziel:** Numerische vs. kategoriale Features unterscheiden – "
                "ein zentraler Schritt vor jedem Training.")

    # ---------------------------------------------------------------- #
    with st.expander("3 · Preprocessing – Daten für das Modell aufbereiten"):
        st.markdown(
            "Rohdaten kann ein Modell nicht direkt verarbeiten. Drei typische Schritte:"
        )
        st.markdown(
            "- **Imputation** – fehlende Werte auffüllen (`SimpleImputer`)\n"
            "- **Skalierung** – Zahlen auf eine vergleichbare Größenordnung bringen "
            "(`StandardScaler`)\n"
            "- **One-Hot-Encoding** – Text-Kategorien wie *Wien Wieden* in 0/1-Spalten "
            "umwandeln (`OneHotEncoder`)"
        )
        st.code(
            'from sklearn.compose import ColumnTransformer\n'
            'from sklearn.preprocessing import OneHotEncoder, StandardScaler\n'
            'from sklearn.impute import SimpleImputer\n'
            'from sklearn.pipeline import Pipeline\n\n'
            'numeric = Pipeline([\n'
            '    ("imputer", SimpleImputer(strategy="median")),\n'
            '    ("scaler", StandardScaler()),\n'
            '])\n'
            'categorical = Pipeline([\n'
            '    ("imputer", SimpleImputer(strategy="most_frequent")),\n'
            '    ("onehot", OneHotEncoder(handle_unknown="ignore")),\n'
            '])\n'
            'preprocessor = ColumnTransformer([\n'
            '    ("num", numeric, NUMERIC_FEATURES),\n'
            '    ("cat", categorical, CATEGORICAL_FEATURES),\n'
            '])',
            language="python",
        )
        st.markdown(
            "**Warum `handle_unknown=\"ignore\"`?** Falls die App eine Lage bekommt, "
            "die im Training nie vorkam, stürzt das Modell nicht ab."
        )
        st.info("**Lernziel:** Verstehen, warum Daten aufbereitet werden müssen und "
                "wie `ColumnTransformer` Zahlen und Kategorien getrennt behandelt.")

    # ---------------------------------------------------------------- #
    with st.expander("4 · Train/Test-Split – ehrlich messen statt schummeln"):
        st.markdown(
            "Man darf ein Modell **nicht** mit denselben Daten testen, mit denen es "
            "gelernt hat – sonst lernt es die Antworten auswendig (**Overfitting**). "
            "Deshalb teilen wir die Daten: 80 % zum Lernen, 20 % zum Prüfen."
        )
        st.code(
            'from sklearn.model_selection import train_test_split\n\n'
            'X_train, X_test, y_train, y_test = train_test_split(\n'
            '    X, y, test_size=0.2, random_state=42)',
            language="python",
        )
        st.markdown(
            "`random_state=42` sorgt dafür, dass die Aufteilung **reproduzierbar** ist – "
            "du bekommst jedes Mal dieselben Ergebnisse."
        )
        st.info("**Lernziel:** Overfitting verstehen und warum man ein separates "
                "Test-Set braucht.")

    # ---------------------------------------------------------------- #
    with st.expander("5 · Das Modell: Random Forest"):
        st.markdown(
            "Ein **Random Forest** ist ein *Ensemble* aus vielen Entscheidungsbäumen. "
            "Jeder Baum schätzt einen Preis, der Durchschnitt aller Bäume ergibt die "
            "Vorhersage. Das ist robust, braucht wenig Tuning und liefert oft sehr "
            "gute Ergebnisse."
        )
        st.code(
            'from sklearn.ensemble import RandomForestRegressor\n\n'
            'model = RandomForestRegressor(\n'
            '    n_estimators=300,     # Anzahl Bäume\n'
            '    min_samples_leaf=2,   # gegen Overfitting\n'
            '    n_jobs=-1,            # alle CPU-Kerne nutzen\n'
            '    random_state=42,\n'
            ')',
            language="python",
        )
        st.markdown(
            "**Alternativen zum Ausprobieren:** `LinearRegression` (einfacher Einstieg), "
            "`GradientBoostingRegressor`, `XGBoost`, `LightGBM` (oft noch genauer)."
        )
        st.info("**Lernziel:** Was ein Ensemble-Modell ist und was **Hyperparameter** "
                "wie `n_estimators` bewirken.")

    # ---------------------------------------------------------------- #
    with st.expander("6 · Pipeline – Preprocessing + Modell zusammenbinden"):
        st.markdown(
            "Eine **Pipeline** verbindet Aufbereitung und Modell zu **einem** Objekt. "
            "Vorteil: Trainings- und App-Daten werden garantiert **identisch** "
            "behandelt – ein häufiger Anfängerfehler ist hier weg."
        )
        st.code(
            'from sklearn.pipeline import Pipeline\n\n'
            'pipeline = Pipeline([\n'
            '    ("prep", preprocessor),\n'
            '    ("model", model),\n'
            '])\n'
            'pipeline.fit(X_train, y_train)   # ein Aufruf macht alles',
            language="python",
        )
        st.info("**Lernziel:** Warum man Preprocessing und Modell **nie** getrennt "
                "anwendet, sondern in einer Pipeline bündelt.")

    # ---------------------------------------------------------------- #
    with st.expander("7 · Evaluierung – wie gut ist das Modell?"):
        st.markdown("Wir messen die Güte auf dem **Test-Set** mit zwei Kennzahlen:")
        st.markdown(
            "- **R² (Bestimmtheitsmaß):** wie viel der Preis-Schwankung das Modell "
            "erklärt. 1.0 = perfekt, 0 = nutzlos.\n"
            "- **MAE (mittlerer absoluter Fehler):** im Schnitt wie viele € daneben."
        )
        st.code(
            'from sklearn.metrics import r2_score, mean_absolute_error\n\n'
            'pred = pipeline.predict(X_test)\n'
            'r2  = r2_score(y_test, pred)\n'
            'mae = mean_absolute_error(y_test, pred)',
            language="python",
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("R² (dieses Modell)", f"{m['r2']:.2f}")
        c2.metric("MAE", f"{m['mae']:,.0f} €".replace(",", "."))
        c3.metric("Ø rel. Fehler", f"{m['rel_err']*100:.1f} %")
        st.info("**Lernziel:** Modellgüte interpretieren – eine Zahl allein sagt nichts, "
                "der Kontext (R² + MAE) zählt.")

    # ---------------------------------------------------------------- #
    with st.expander("8 · Modell speichern (Serialisierung)"):
        st.markdown(
            "Das trainierte Modell wird mit **joblib** in eine Datei geschrieben, "
            "damit die App es laden kann, **ohne jedes Mal neu zu trainieren**."
        )
        st.code(
            'import joblib\n\n'
            '# speichern (nach dem Training)\n'
            'joblib.dump(artefact, "models/house_price_model.pkl")\n\n'
            '# laden (in der App)\n'
            'artefact = joblib.load("models/house_price_model.pkl")',
            language="python",
        )
        st.info("**Lernziel:** Der Unterschied zwischen **Training** (einmalig, teuer) "
                "und **Inferenz** (oft, schnell) – die Basis jedes ML-Deployments.")

    # ---------------------------------------------------------------- #
    with st.expander("9 · Vorhersage in der App"):
        st.markdown(
            "Die Eingaben aus dem Formular werden in einen DataFrame gepackt und an die "
            "Pipeline gegeben. Weil das Preprocessing **in** der Pipeline steckt, "
            "müssen wir die Eingaben nicht mehr selbst aufbereiten."
        )
        st.code(
            'import pandas as pd\n\n'
            'house = {"area": 120, "rooms": 4, "year_built": 2005,\n'
            '         "location": "Wien Wieden", "lot_size": 300,\n'
            '         "condition": "Gut", "garage": 1, "dist_center": 5.0}\n\n'
            'price = pipeline.predict(pd.DataFrame([house]))[0]',
            language="python",
        )
        st.info("**Lernziel:** Wie ein gespeichertes Modell live für neue Eingaben "
                "genutzt wird.")

    # ---------------------------------------------------------------- #
    with st.expander("10 · Erklärbarkeit (Explainable AI)"):
        st.markdown(
            "Ein Preis allein reicht nicht – gute ML-Apps **erklären** ihre Vorhersage. "
            "Hier wird pro Merkmal geschaut, wie stark sich der Preis ändert, wenn man "
            "es durch einen Durchschnittswert ersetzt (eine einfache Form der "
            "**Permutation Importance**)."
        )
        st.code(
            '# Idee: Feature austauschen und schauen, wie stark sich der Preis ändert\n'
            'base = pipeline.predict(df_haus)\n'
            'alt  = pipeline.predict(df_haus_mit_durchschnittswert)\n'
            'einfluss = base - alt   # groß = wichtiges Merkmal',
            language="python",
        )
        st.markdown(
            "**Profi-Werkzeuge dafür:** `model.feature_importances_`, "
            "`sklearn.inspection.permutation_importance`, und vor allem **SHAP** "
            "für präzise, faire Erklärungen pro Vorhersage."
        )
        st.info("**Lernziel:** Warum Erklärbarkeit wichtig ist (Vertrauen, Fairness, "
                "Debugging) und welche Werkzeuge es gibt.")

    st.divider()

    # ---- Was du lernst ----
    st.markdown("### 🎓 Was du mit diesem Projekt lernst")
    skills = [
        "Supervised Learning & Regression verstehen",
        "Numerische und kategoriale Features aufbereiten (Scaling, One-Hot, Imputation)",
        "Train/Test-Split nutzen und Overfitting vermeiden",
        "Ensemble-Modelle einsetzen (Random Forest) und Hyperparameter kennen",
        "Modellgüte messen und interpretieren (R², MAE)",
        "scikit-learn-Pipelines bauen (sauber & reproduzierbar)",
        "Modelle serialisieren und in einer App deployen (joblib + Streamlit)",
        "Vorhersagen erklärbar machen (Feature Importance, Permutation, SHAP)",
        "Ein ML-Projekt als echtes Produkt fürs Portfolio verpacken",
    ]
    for s in skills:
        st.markdown(f"✅ {s}")

    st.divider()

    # ---- Nächste Schritte ----
    st.markdown("### 🛣️ Nächste Lernschritte")
    st.markdown(
        "- Tausche das Modell gegen `GradientBoostingRegressor` oder **XGBoost** und "
        "vergleiche R²/MAE\n"
        "- Füge **Cross-Validation** (`cross_val_score`) hinzu für stabilere Messungen\n"
        "- Probiere **Hyperparameter-Tuning** mit `GridSearchCV`\n"
        "- Baue **SHAP**-Erklärungen ein\n"
        "- Trainiere mit **echten Daten** (z. B. von Kaggle) statt synthetischen"
    )

    st.divider()

    # ---- Glossar ----
    st.markdown("### 📖 Mini-Glossar")
    glossar = {
        "Feature": "Ein Eingabe-Merkmal (z. B. Wohnfläche).",
        "Target / Label": "Der Wert, der vorhergesagt wird (hier: Preis).",
        "Regression": "Vorhersage einer Zahl (vs. Klassifikation = Kategorie).",
        "Overfitting": "Modell lernt Trainingsdaten auswendig, versagt bei neuen Daten.",
        "One-Hot-Encoding": "Kategorien in 0/1-Spalten umwandeln.",
        "Standardisierung": "Zahlen auf vergleichbare Größenordnung bringen.",
        "Ensemble": "Viele Modelle kombinieren (z. B. Bäume im Random Forest).",
        "Hyperparameter": "Einstellungen, die man vor dem Training festlegt.",
        "R²": "Anteil der erklärten Schwankung (1 = perfekt).",
        "MAE": "Durchschnittlicher absoluter Fehler in der Zieleinheit (€).",
        "Inferenz": "Das Anwenden eines fertigen Modells auf neue Daten.",
    }
    for term, desc in glossar.items():
        st.markdown(f"**{term}** — {desc}")

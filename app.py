"""
Green7 Homes - Immobilienpreis-Schaetzer
========================================
Streamlit-App mit Kaeufer-/Verkaeufer-Modus und einer ML-Erklaerseite.

Starten:
    streamlit run app.py
"""

import os
import sys

import pandas as pd
import streamlit as st
import plotly.express as px

# src/ in den Pfad legen, damit die Module importierbar sind
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import (  # noqa: E402
    load_artefact, predict_price, price_range, top_factors, similar_houses
)
from ml_explainer import render_explainer  # noqa: E402

# --------------------------------------------------------------------------- #
# Konfiguration & Styling
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Green7 Homes – Preis-Schätzer",
    page_icon="🏡",
    layout="wide",
)

GREEN = "#1f8a4c"
GREEN_DARK = "#0f5c30"

st.markdown(f"""
<style>
    .g7-header {{
        background: linear-gradient(135deg, {GREEN_DARK}, {GREEN});
        padding: 1.4rem 1.8rem; border-radius: 14px; color: #ffffff;
        margin-bottom: 1.2rem;
    }}
    .g7-header h1 {{ margin: 0; font-size: 1.9rem; color:#ffffff; }}
    .g7-header p  {{ margin: .25rem 0 0; opacity: .92; color:#ffffff; }}
    .g7-price {{ font-size: 2.4rem; font-weight: 700; color: {GREEN_DARK};
                 line-height: 1.1; margin:.2rem 0; }}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="g7-header">
    <h1>🏡 Green7 Homes</h1>
    <p>Intelligente Immobilienbewertung – schätzt faire Hauspreise auf Basis echter Merkmale.</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Modell laden (gecacht)
# --------------------------------------------------------------------------- #
@st.cache_resource
def get_artefact():
    return load_artefact()


try:
    artefact = get_artefact()
except FileNotFoundError:
    st.error("Modell nicht gefunden. Bitte zuerst `python src/train_model.py` ausführen.")
    st.stop()

sample = artefact["sample"]
locations = sorted(sample["location"].unique())
conditions = ["Neuwertig", "Gut", "Renovierungsbeduerftig", "Sanierungsfall"]
cond_labels = {
    "Neuwertig": "Neuwertig",
    "Gut": "Gut",
    "Renovierungsbeduerftig": "Renovierungsbedürftig",
    "Sanierungsfall": "Sanierungsfall",
}


def euro(x: float) -> str:
    return f"{x:,.0f} €".replace(",", ".")


# --------------------------------------------------------------------------- #
# Seiten-Navigation
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.subheader("📂 Seite")
    page = st.radio(
        "Seite",
        ["🏷️ Preis-Schätzer", "📚 ML erklärt"],
        label_visibility="collapsed",
    )
    st.divider()


# =========================================================================== #
# SEITE: ML ERKLÄRT
# =========================================================================== #
if page == "📚 ML erklärt":
    render_explainer(artefact)

# =========================================================================== #
# SEITE: PREIS-SCHÄTZER
# =========================================================================== #
else:
    with st.sidebar:
        st.subheader("⚙️ Modus")
        mode = st.radio(
            "Was möchtest du tun?",
            ["🔍 Käufer – Ist das Haus fair bepreist?",
             "💰 Verkäufer – Welchen Preis verlangen?"],
            label_visibility="collapsed",
        )

        st.divider()
        st.subheader("🏠 Hausdaten")
        area = st.number_input("Wohnfläche (m²)", 20, 500, 120, step=5)
        rooms = st.number_input("Anzahl Zimmer", 1, 20, 4)
        year = st.number_input("Baujahr", 1800, 2026, 2005)
        location = st.selectbox(
            "Lage / Stadtteil", locations,
            index=locations.index("Wien Wieden") if "Wien Wieden" in locations else 0)
        lot_size = st.number_input("Grundstücksgröße (m²)", 0, 5000, 300, step=10)
        condition = st.selectbox("Zustand", conditions,
                                 format_func=lambda c: cond_labels[c])
        garage = st.selectbox("Garage vorhanden?", ["Ja", "Nein"])
        dist_center = st.slider("Entfernung zum Zentrum (km)", 0.0, 40.0, 5.0, step=0.5)

        listing_price = None
        if "Käufer" in mode:
            listing_price = st.number_input(
                "Inseratspreis (€)", 0, 5_000_000, 390_000, step=5_000)

        run = st.button("Preis schätzen", use_container_width=True)

    house = {
        "area": area,
        "rooms": rooms,
        "year_built": year,
        "location": location,
        "lot_size": lot_size,
        "condition": condition,
        "garage": 1 if garage == "Ja" else 0,
        "dist_center": dist_center,
    }

    if run:
        price = predict_price(artefact, house)
        low, high = price_range(artefact, price)
        factors = top_factors(artefact, house, n=3)
        sim = similar_houses(artefact, house)

        col1, col2 = st.columns([3, 2])

        with col1:
            with st.container(border=True):
                if "Verkäufer" in mode:
                    st.markdown("#### 💰 Empfohlener Verkaufspreis")
                    st.markdown(f'<div class="g7-price">{euro(price)}</div>',
                                unsafe_allow_html=True)
                    st.write(f"**Empfohlene Preisspanne:** {euro(low)} – {euro(high)}")
                    st.caption("Tipp: Starte am oberen Rand der Spanne und lass "
                               "Verhandlungsspielraum.")
                else:
                    diff = listing_price - price
                    rel = diff / price if price else 0
                    if rel > 0.10:
                        verdict, color = "möglicherweise überteuert", "#c0392b"
                    elif rel < -0.10:
                        verdict, color = "möglicherweise ein Schnäppchen", GREEN_DARK
                    else:
                        verdict, color = "fair bepreist", "#b8860b"

                    st.markdown("#### 🔍 Bewertung des Inserats")
                    c1, c2 = st.columns(2)
                    c1.metric("Modellwert", euro(price))
                    c2.metric("Inseratspreis", euro(listing_price), euro(diff))
                    st.markdown(
                        f'<p style="font-size:1.2rem;font-weight:700;color:{color}">'
                        f'→ {verdict}</p>', unsafe_allow_html=True)
                    st.write(f"**Fairer Bereich laut Modell:** {euro(low)} – {euro(high)}")

            with st.container(border=True):
                st.markdown("#### 📊 Wichtigste Einflussfaktoren")
                for label, direction, impact in factors:
                    arrow = "🔺" if direction == "erhoeht" else "🔻"
                    verb = "erhöht" if direction == "erhoeht" else "senkt"
                    st.write(f"{arrow} **{label}** {verb} den Preis "
                             f"(≈ {euro(impact)} Effekt)")

        with col2:
            with st.container(border=True):
                st.markdown("#### 🏘️ Ähnliche Häuser")
                st.write(
                    f"In den Daten gab es **{sim['count']}** ähnliche Häuser "
                    f"(Lage *{location}*, vergleichbare Fläche).")
                st.write(f"Preisspanne: **{euro(sim['min'])} – {euro(sim['max'])}**")
                st.write(f"Median: **{euro(sim['median'])}**")

        st.divider()

        st.markdown("### 📈 Markt-Einblicke")
        v1, v2 = st.columns(2)

        with v1:
            fig = px.scatter(
                sample, x="area", y="price", opacity=0.4,
                labels={"area": "Wohnfläche (m²)", "price": "Preis (€)"},
                title="Preis vs. Wohnfläche",
                color_discrete_sequence=[GREEN])
            fig.add_scatter(x=[area], y=[price], mode="markers",
                            marker=dict(size=16, color="#c0392b", symbol="star"),
                            name="Dein Haus")
            st.plotly_chart(fig, use_container_width=True)

        with v2:
            avg = sample.groupby("location")["price"].median().sort_values()
            fig2 = px.bar(
                avg, orientation="h",
                labels={"value": "Median-Preis (€)", "location": "Lage"},
                title="Median-Preis nach Lage",
                color_discrete_sequence=[GREEN])
            fig2.update_layout(showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

    else:
        st.info("👈 Gib links die Hausdaten ein und klicke auf **Preis schätzen**.")
        m = artefact["metrics"]
        st.markdown("### Über das Modell")
        c1, c2, c3 = st.columns(3)
        c1.metric("Genauigkeit (R²)", f"{m['r2']:.2f}")
        c2.metric("Ø Fehler (MAE)", euro(m["mae"]))
        c3.metric("Trainingsdaten", f"{m['n_train']:,}".replace(",", "."))
        st.caption(
            "Modell: RandomForestRegressor · trainiert auf synthetischen Beispieldaten. "
            "Für den echten Einsatz eigene Daten in data/houses.csv laden und neu trainieren.")

st.markdown(
    "<hr><p style='text-align:center;color:#8aa595'>© Green7 Homes · "
    "Demo-Projekt · keine echte Anlage- oder Kaufberatung</p>",
    unsafe_allow_html=True)

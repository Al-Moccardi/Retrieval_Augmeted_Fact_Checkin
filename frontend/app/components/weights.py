from __future__ import annotations

import streamlit as st

DEFAULT = {
    "groundedness": 0.30,
    "retrieval_quality": 0.15,
    "coherence": 0.35,
    "contradiction": 0.20,
    "voice_friction": 0.10,
}


def weight_editor(key: str = "weights"):
    """Editor dei pesi della metrica composita."""

    if key not in st.session_state:
        st.session_state[key] = DEFAULT.copy()
    w = st.session_state[key]

    st.subheader("Pesi compositi")
    cols = st.columns(5)
    w["groundedness"] = cols[0].number_input("Aderenza alle evidenze", 0.0, 1.0, float(w["groundedness"]), 0.05)
    w["retrieval_quality"] = cols[1].number_input("Qualità recupero", 0.0, 1.0, float(w["retrieval_quality"]), 0.05)
    w["coherence"] = cols[2].number_input("Coerenza", 0.0, 1.0, float(w["coherence"]), 0.05)
    w["contradiction"] = cols[3].number_input("Contraddizione", 0.0, 1.0, float(w["contradiction"]), 0.05)
    w["voice_friction"] = cols[4].number_input("Friction voce", 0.0, 1.0, float(w["voice_friction"]), 0.05)

    st.session_state[key] = w
    return w

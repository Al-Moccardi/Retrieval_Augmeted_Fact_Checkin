from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from frontend.app.api import health, list_cases
from frontend.app.components.ui import header


load_dotenv()

st.set_page_config(page_title="NETWICE", page_icon="🧭", layout="wide")

header("NETWICE", "Dashboard")

# NOTE:
# L'utente ha richiesto di NON duplicare la creazione/salvataggio pratica qui.
# Tutto il flusso (creazione pratica, upload, ingest, fact checking, top follow-up, PDF)
# vive esclusivamente nella pagina "Fact Checking".

h = health() or {}
if h.get("ok", True) is False:
    st.error(h.get("error") or "Backend non raggiungibile")
else:
    st.caption(f"Backend: {h.get('ts')} · LLM: {h.get('llm_provider')}")

st.subheader("Avvio rapido")

col1, col2, col3 = st.columns(3)
with col1:
    st.page_link("pages/2_Fact_Checking.py", label="Vai a Fact Checking", icon="✅")
with col2:
    st.page_link("pages/1_Portfolio.py", label="Apri Portafoglio", icon="📁")
with col3:
    st.page_link("pages/5_Admin.py", label="Admin", icon="🛠️")

st.divider()
st.subheader("Ultime pratiche")

try:
    cases = list_cases() or []
except Exception:
    cases = []

if not cases:
    st.info("Nessuna pratica trovata. Vai su 'Fact Checking' per creare una nuova pratica e caricare i documenti.")
else:
    # Mostra un riepilogo leggero (solo lettura)
    preview = []
    for c in cases[:15]:
        preview.append(
            {
                "Nr pratica": c.get("case_id"),
                "Cliente": c.get("customer_name") or "",
                "Stato": c.get("status") or "",
                "Aggiornata": c.get("updated_at") or "",
            }
        )
    st.table(preview)

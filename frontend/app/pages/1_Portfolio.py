from __future__ import annotations
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[3]))
import streamlit as st
from dotenv import load_dotenv

from frontend.app.api import list_cases
from frontend.app.components.ui import header

load_dotenv()

header("Portafoglio", "Elenco pratiche disponibili")

cases = list_cases()
if not cases:
    st.info("Nessuna pratica disponibile.")
else:
    for c in cases:
        cid = c.get("case_id") or c.get("id") or ""
        cname = c.get("customer_name") or c.get("name") or ""
        created = c.get("created_at") or c.get("created") or ""
        st.markdown(f"• **{cid}** — {cname}  \n{created}")

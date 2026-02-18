from __future__ import annotations
import sys
from pathlib import Path
# Ensure package imports work when Streamlit changes CWD
sys.path.append(str(Path(__file__).resolve().parents[3]))
import streamlit as st
import json
from dotenv import load_dotenv
from frontend.app.api import (
    get_questions,
    upload_questions,
    list_report_reviews,
    export_case_zip,
    list_cases,
    get_report_review,
    upload_brand_logos,
    get_brand_logo_bytes,
)
from frontend.app.components.ui import header

load_dotenv()
header("Amministrazione", "Gestisci il questionario e visualizza i feedback.")

st.subheader("Branding report")
st.caption("Carica due loghi (sinistra/destra) che verranno posizionati in cima alla prima pagina del PDF.")

# Preview current logos (best-effort)
cl, cr = st.columns(2)
with cl:
    cur = get_brand_logo_bytes("left")
    if cur.get("ok"):
        st.image(cur.get("bytes"), caption="Logo sinistro (attuale)", use_container_width=True)
    else:
        st.info("Logo sinistro non impostato.")
with cr:
    cur = get_brand_logo_bytes("right")
    if cur.get("ok"):
        st.image(cur.get("bytes"), caption="Logo destro (attuale)", use_container_width=True)
    else:
        st.info("Logo destro non impostato.")

ul, ur = st.columns(2)
with ul:
    f_left = st.file_uploader("Carica logo sinistro", type=["png", "jpg", "jpeg", "webp"], key="logo_left")
with ur:
    f_right = st.file_uploader("Carica logo destro", type=["png", "jpg", "jpeg", "webp"], key="logo_right")

if st.button("Salva loghi", use_container_width=True, disabled=(f_left is None and f_right is None)):
    left_t = (f_left.name, f_left.getvalue()) if f_left is not None else None
    right_t = (f_right.name, f_right.getvalue()) if f_right is not None else None
    res = upload_brand_logos(left_t, right_t)
    if res.get("ok"):
        st.success("Loghi salvati.")
        st.rerun()
    else:
        st.error(res.get("error") or "Errore durante il salvataggio dei loghi.")

st.divider()

st.subheader("Questionario")
qs = get_questions()
st.dataframe(qs, use_container_width=True, hide_index=True, height=280)

st.subheader("Carica questionario JSON")
f = st.file_uploader("File JSON", type=["json"])
if st.button("Carica / sostituisci", use_container_width=True, disabled=(f is None)):
    payload = json.loads(f.getvalue().decode("utf-8"))
    res = upload_questions(payload)
    st.success(f"Aggiornate {res.get('count')} domande.")

st.divider()
st.subheader("Valutazioni report (ultime 200)")
try:
    rr = list_report_reviews(limit=200)
except Exception:
    rr = []

if rr:
    # --- Fancy analytics: ratings distribution + trend
    import pandas as pd
    import altair as alt

    df = pd.DataFrame(rr)
    if "updated_at" in df.columns:
        df["updated_at"] = pd.to_datetime(df["updated_at"], errors="coerce")
    if "rating_1_10" in df.columns:
        df["rating_1_10"] = pd.to_numeric(df["rating_1_10"], errors="coerce")

    k1, k2, k3 = st.columns(3)
    with k1:
        st.metric("Valutazioni", int(df["rating_1_10"].notna().sum()))
    with k2:
        avg = float(df["rating_1_10"].dropna().mean()) if df["rating_1_10"].notna().any() else 0.0
        st.metric("Rating medio", f"{avg:.1f}/10" if avg else "—")
    with k3:
        last = df.sort_values("updated_at", ascending=False).head(1)
        last_val = last["rating_1_10"].iloc[0] if (not last.empty and pd.notna(last["rating_1_10"].iloc[0])) else None
        st.metric("Ultimo rating", f"{float(last_val):.0f}/10" if last_val is not None else "—")

    c1, c2 = st.columns([1.1, 1.9])
    with c1:
        # Distribution
        dist = df.dropna(subset=["rating_1_10"]).copy()
        dist["rating"] = dist["rating_1_10"].round(0).astype(int)
        bars = (
            alt.Chart(dist)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("rating:O", title="Rating (1–10)", sort=list(range(1, 11))),
                y=alt.Y("count():Q", title="Conteggio"),
                tooltip=[alt.Tooltip("rating:O", title="Rating"), alt.Tooltip("count():Q", title="Valutazioni")],
            )
            .properties(height=260)
        )
        st.altair_chart(bars, use_container_width=True)

    with c2:
        # Trend over time (daily average)
        tdf = df.dropna(subset=["updated_at", "rating_1_10"]).copy()
        if not tdf.empty:
            tdf["day"] = tdf["updated_at"].dt.date
            tdf = tdf.groupby("day", as_index=False)["rating_1_10"].mean()
            line = (
                alt.Chart(tdf)
                .mark_line(point=True)
                .encode(
                    x=alt.X("day:T", title="Data"),
                    y=alt.Y("rating_1_10:Q", title="Rating medio", scale=alt.Scale(domain=[1, 10])),
                    tooltip=[alt.Tooltip("day:T", title="Data"), alt.Tooltip("rating_1_10:Q", title="Media", format=".1f")],
                )
                .properties(height=260)
            )
            st.altair_chart(line, use_container_width=True)
        else:
            st.info("Non ci sono ancora dati sufficienti per mostrare l'andamento nel tempo.")

    with st.expander("Dettaglio valutazioni (tabella)", expanded=False):
        view = []
        for r in rr:
            view.append({
                "case_id": r.get("case_id"),
                "cliente": r.get("customer_name") or "",
                "report_kind": r.get("report_kind"),
                "rating_1_10": r.get("rating_1_10"),
                "giudizio": r.get("judgement"),
                "updated_at": r.get("updated_at"),
                "feedback": (r.get("feedback") or "")[:180],
            })
        st.dataframe(view, use_container_width=True, hide_index=True, height=320)
else:
    st.info("Nessuna valutazione report salvata.")


st.subheader("Pratiche salvate")
try:
    cases = list_cases()
except Exception:
    cases = []

options = [c.get("case_id") for c in (cases or []) if c.get("case_id")]
sel = st.selectbox("Seleziona pratica", options=options, index=None, placeholder="Scegli una pratica...")

if sel:
    # Show review details (if any)
    rep = get_report_review(sel, report_kind="fact_checking")
    rv = (rep or {}).get("review")
    with st.expander("Valutazione report (Fact Checking)", expanded=True):
        if rv:
            st.write(f"**Rating:** {rv.get('rating_1_10')}/10")
            if rv.get("judgement"):
                st.write(f"**Giudizio:** {rv.get('judgement')}")
            if rv.get("feedback"):
                st.write(rv.get("feedback"))
        else:
            st.write("Nessuna valutazione report presente per questa pratica.")

    c1, c2 = st.columns([1.2, 2.8])
    with c1:
        if st.button("Prepara download ZIP", use_container_width=True):
            exp = export_case_zip(sel)
            if exp.get("ok"):
                st.session_state._admin_export_zip = exp
                st.success("ZIP pronto per il download.")
            else:
                st.error(exp.get("error") or "Errore export.")

    with c2:
        exp = st.session_state.get("_admin_export_zip")
        if exp and exp.get("ok") and exp.get("filename") and exp.get("bytes") and (sel in exp.get("filename", "") or True):
            st.download_button(
                label="Scarica pratica (ZIP)",
                data=exp.get("bytes"),
                file_name=exp.get("filename"),
                mime="application/zip",
                use_container_width=True,
            )

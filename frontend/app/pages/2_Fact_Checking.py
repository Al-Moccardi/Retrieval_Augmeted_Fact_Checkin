import datetime as dt
import streamlit as st
import re

from frontend.app.api import (
    create_case,
    upload_case_files,
    ingest_case,
    factcheck_case,
    get_case_report_pdf,
    list_followups,
    list_cases,
    get_case,
    list_case_documents,
    get_report_review,
    save_report_review,
    save_case,
)

st.set_page_config(page_title="Fact Checking", layout="wide")


def _clean_answer_for_ui(s: str) -> str:
    """Keep the UI professional: remove embedded citations dumps from model answers."""
    s = (s or "").strip()
    if not s:
        return s

    # If the model accidentally returns a JSON blob (common in toolchains),
    # extract and display only the "answer" field.
    if s.startswith("{") and '"answer"' in s:
        try:
            import json as _json
            # Best-effort: parse first JSON object only
            m = re.search(r"\{[\s\S]*\}", s)
            if m:
                obj = _json.loads(m.group(0))
                if isinstance(obj, dict) and (obj.get("answer") is not None):
                    ans = str(obj.get("answer") or "").strip()
                    conf = obj.get("confidence")
                    if conf is not None:
                        try:
                            if float(conf) <= 0.05 and not ans:
                                return "Informazione non disponibile nei documenti caricati."
                        except Exception:
                            pass
                    return ans
        except Exception:
            pass

    # Remove trailing "Nota:" blocks
    s = re.sub(r"\bNota\s*:\s*[\s\S]*$", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"^\s*(?:Risposta\s*\(RAG\)\s*:|Risposta\s*:)\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^\s*\*\*\s*Risposta\s*\*\*\s*", "", s, flags=re.IGNORECASE)
    m = re.search(r"\*\*\s*(?:Citations?|Citazioni)\s*\*\*", s, flags=re.IGNORECASE)
    if m and ("source_id" in s[m.start():] or "location" in s[m.start():]):
        s = s[: m.start()].strip()
    s = re.sub(r"\[\s*\{[\s\S]*?source_id[\s\S]*?\}\s*\]\s*$", "", s, flags=re.IGNORECASE).strip()
    return s


def _reload_documents_and_review(cid: str):
    """Load uploaded docs + previously saved REPORT review into session_state.

    Streamlit executes the page top-down. This helper must be defined before it is
    called from the "Apri pratica salvata" expander, otherwise you'll get:
      NameError: name '_reload_documents_and_review' is not defined
    """
    # Ensure keys exist
    if "fc_documents" not in st.session_state:
        st.session_state.fc_documents = []
    if "fc_report_review" not in st.session_state:
        st.session_state.fc_report_review = {"rating_1_10": None, "judgement": "", "feedback": ""}

    try:
        docs = list_case_documents(cid)
    except Exception:
        docs = []
    st.session_state.fc_documents = docs or []

    try:
        rep = get_report_review(cid, report_kind="fact_checking")
        rv = (rep or {}).get("review") or {}
    except Exception:
        rv = {}
    st.session_state.fc_report_review = {
        "rating_1_10": rv.get("rating_1_10"),
        "judgement": rv.get("judgement") or "",
        "feedback": rv.get("feedback") or "",
    }

st.title("Fact Checking")

# --- Load existing case
with st.expander("Apri pratica salvata", expanded=False):
    try:
        cases = list_cases()
    except Exception:
        cases = []
    # Build options as "case_id — customer_name"
    options = [
        {
            "label": f"{c.get('case_id')} — {c.get('customer_name') or ''}",
            "case_id": c.get("case_id"),
        }
        for c in (cases or [])
        if c.get("case_id")
    ]
    sel = st.selectbox(
        "Seleziona una pratica",
        options=options,
        format_func=lambda x: x.get("label") if isinstance(x, dict) else str(x),
        index=None,
        placeholder="Scegli una pratica...",
    )
    load_clicked = st.button("Carica pratica", use_container_width=True)
    if load_clicked:
        if not sel or not sel.get("case_id"):
            st.warning("Seleziona una pratica.")
        else:
            cid = sel.get("case_id")
            info = get_case(cid)
            if not info.get("ok"):
                st.error(info.get("error") or "Errore durante il caricamento della pratica")
            else:
                meta = info.get("metadata") or {}
                st.session_state.fc_case_id = cid
                st.session_state.fc_customer_name = meta.get("customer_name") or (info.get("case") or {}).get("customer_name") or ""
                st.session_state.fc_bank_name = meta.get("bank_name") or ""
                st.session_state.fc_officer_name = meta.get("officer_name") or ""
                # Reset results/PDF to allow a new check
                st.session_state.fc_results = None
                st.session_state.fc_pdf_bytes = None
                st.session_state.fc_pdf_filename = None
                st.session_state.fc_pdf_error = None
                _reload_documents_and_review(cid)
                st.success(f"Pratica {cid} caricata.")
                st.rerun()

# --- Session state
if "fc_case_id" not in st.session_state:
    st.session_state.fc_case_id = ""
if "fc_customer_name" not in st.session_state:
    st.session_state.fc_customer_name = ""
if "fc_bank_name" not in st.session_state:
    st.session_state.fc_bank_name = ""
if "fc_results" not in st.session_state:
    st.session_state.fc_results = None
if "fc_pdf" not in st.session_state:
    st.session_state.fc_pdf = None
if "fc_documents" not in st.session_state:
    st.session_state.fc_documents = []
if "fc_report_review" not in st.session_state:
    st.session_state.fc_report_review = {"rating_1_10": None, "judgement": "", "feedback": ""}
# --- Header / practice data (clean)
st.subheader("Dati pratica")

c1, c2, c3, c4 = st.columns([1.2, 2.2, 1.2, 2.0])
with c1:
    case_id = st.text_input("Nr pratica", value=st.session_state.fc_case_id or "", placeholder="Es. NETWICE-2026-001")
with c2:
    customer_name = st.text_input("Nome (azienda/cliente)", value=st.session_state.fc_customer_name or "", placeholder="Ragione sociale / Cliente")
with c3:
    practice_date = st.date_input("Data", value=dt.date.today(), format="DD/MM/YYYY")
with c4:
    officer_name = st.text_input("Nome funzionario", value=st.session_state.get("fc_officer_name", ""), placeholder="Nome e cognome")

st.subheader("Istituto")
bank_name = st.text_input("Nome istituto bancario", value=st.session_state.get("fc_bank_name", ""), placeholder="Es. Banca XYZ S.p.A.")

st.subheader("Documenti")
uploaded = st.file_uploader(
    "Carica i file (PDF, Word, Excel, PPT, TXT, MD, JSON)",
    accept_multiple_files=True,
)

b1, b2, b3 = st.columns([1.2, 1.4, 1.6])

# --- Upload button
with b1:
    upload_clicked = st.button("Carica file", type="primary", use_container_width=True)

if upload_clicked:
    if not (case_id or "").strip():
        st.error("Inserisci il Nr pratica.")
        st.stop()
    if not (customer_name or "").strip():
        st.error("Inserisci il Nome (azienda/cliente).")
        st.stop()
    if not uploaded:
        st.error("Carica almeno un documento.")
        st.stop()

    # Create / update case + persist metadata
    practice_date_iso = practice_date.isoformat()
    rep = create_case(
        case_id=case_id.strip(),
        customer_name=customer_name.strip(),
        practice_date=practice_date_iso,
        officer_name=(officer_name or "").strip(),
        bank_name=(bank_name or "").strip(),
    )
    if not rep.get("ok"):
        st.error(rep.get("error") or "Errore durante la creazione della pratica")
        st.stop()

    # IMPORTANT: preserve exactly what the operator entered as practice number.
    # If the operator provided an explicit Nr pratica, do not override it with
    # any backend-generated id.
    real_case_id = case_id.strip() if (case_id or "").strip() else (rep.get("case_id") or "").strip()
    st.session_state.fc_case_id = real_case_id
    st.session_state.fc_customer_name = customer_name.strip()
    st.session_state.fc_officer_name = (officer_name or "").strip()

    # Upload
    blobs = [(f.name, f.getvalue()) for f in uploaded]
    up = upload_case_files(real_case_id, blobs)
    if not up.get("ok"):
        # Mostra sempre un errore utile: FastAPI puo' rispondere con {detail: ...} (es. 422).
        err = up.get("error") or up.get("detail") or up.get("raw") or "Errore durante l'upload"
        st.error(err)
        with st.expander("Dettaglio errore upload"):
            st.json(up)
        st.stop()

    st.success(f"Caricati {up.get('count', 0)} file sulla pratica {real_case_id}.")
    _reload_documents_and_review(real_case_id)
# --- Run fact checking button
with b2:
    run_clicked = st.button("Avvia Fact Checking", use_container_width=True)

if run_clicked:
    if not (st.session_state.fc_case_id or "").strip():
        st.error("Prima crea una pratica e carica i file.")
        st.stop()

    cid = st.session_state.fc_case_id

    with st.spinner("Indicizzazione documenti (ingest)..."):
        ing = ingest_case(cid)
    if not ing.get("ok"):
        st.error(ing.get("error") or "Errore ingest")
        st.stop()

    # Factcheck = RAG
    with st.spinner("Esecuzione fact checking (RAG)..."):
        fc = factcheck_case(cid)
    if not fc.get("ok"):
        st.error(fc.get("error") or "Errore fact checking")
        st.stop()

    st.session_state.fc_results = fc
    st.session_state.fc_pdf = None  # legacy
    st.session_state.fc_pdf_bytes = None
    st.session_state.fc_pdf_filename = None
    st.session_state.fc_pdf_error = None
    st.success("Fact checking completato.")

    # Genera il PDF SOLO qui (su click), per evitare rigenerazioni durante i rerun
    with st.spinner("Generazione report PDF..."):
        pdf = get_case_report_pdf(cid, bank_name=(bank_name or "").strip() or None)
    if isinstance(pdf, dict) and pdf.get("ok") and pdf.get("bytes"):
        st.session_state.fc_pdf_bytes = pdf.get("bytes")
        st.session_state.fc_pdf_filename = pdf.get("filename") or f"Fact_Checking_Report_{cid}.pdf"
        st.session_state.fc_pdf_error = None
    else:
        st.session_state.fc_pdf_bytes = None
        st.session_state.fc_pdf_filename = None
        st.session_state.fc_pdf_error = (pdf.get("error") if isinstance(pdf, dict) else None) or "Errore durante la generazione del report PDF."

# --- PDF (download only)
with b3:
    cid = (st.session_state.fc_case_id or "").strip()

    if "fc_pdf_bytes" not in st.session_state:
        st.session_state.fc_pdf_bytes = None
    if "fc_pdf_filename" not in st.session_state:
        st.session_state.fc_pdf_filename = None
    if "fc_pdf_error" not in st.session_state:
        st.session_state.fc_pdf_error = None

    has_pdf = isinstance(st.session_state.fc_pdf_bytes, (bytes, bytearray)) and len(st.session_state.fc_pdf_bytes or b"") > 0

    if st.session_state.fc_pdf_error:
        st.error(st.session_state.fc_pdf_error)

    st.download_button(
        "Scarica PDF",
        data=(st.session_state.fc_pdf_bytes if has_pdf else b""),
        file_name=(st.session_state.fc_pdf_filename or f"Fact_Checking_Report_{cid or 'case'}.pdf"),
        mime="application/pdf",
        disabled=not has_pdf,
        use_container_width=True,
        key=f"download_pdf_{cid or 'no_case'}",
    )

# --- Report review (overall) - ONLY on generated report
st.markdown("---")
st.subheader("Valutazione del report (opzionale)")

cid_current = (st.session_state.fc_case_id or "").strip()
has_pdf = isinstance(st.session_state.get("fc_pdf_bytes"), (bytes, bytearray)) and len(st.session_state.get("fc_pdf_bytes") or b"") > 0

if not cid_current:
    st.info("Crea o carica una pratica per poter valutare il report.")
elif not has_pdf:
    st.info("Genera prima il report PDF: la valutazione si applica al report generato (non ai singoli documenti).")
else:
    st.caption(
        "Assegna un rating e un feedback complessivo al report generato. "
        "La valutazione viene salvata nella pratica e resta disponibile nei controlli successivi."
    )

    rv = st.session_state.get("fc_report_review") or {"rating_1_10": None, "judgement": "", "feedback": ""}
    try:
        rating_default = int(rv.get("rating_1_10")) if rv.get("rating_1_10") is not None else 7
    except Exception:
        rating_default = 7

    cL, cR = st.columns([1, 2])
    with cL:
        rating_1_10 = st.slider(
            "Rating report (1=scarso, 10=ottimo)",
            min_value=1,
            max_value=10,
            value=rating_default,
            key=f"report_rating_{cid_current}",
        )

        judgement_opts = ["", "Adeguata", "Adeguata con riserve", "Non adeguata"]
        judgement_default = rv.get("judgement") or ""
        if judgement_default not in judgement_opts:
            judgement_default = ""
        judgement = st.selectbox(
            "Giudizio complessivo",
            options=judgement_opts,
            index=judgement_opts.index(judgement_default),
            key=f"report_judgement_{cid_current}",
            help="Opzionale: utile per formalizzare l'esito di istruttoria.",
        )

    with cR:
        feedback = st.text_area(
            "Feedback (linguaggio naturale)",
            value=str(rv.get("feedback") or ""),
            height=160,
            key=f"report_feedback_{cid_current}",
            placeholder=(
                "Esempio: Report complessivamente coerente, ma alcune risposte restano descrittive e non dimostrative. "
                "Necessarie integrazioni su fonti di ricavo / clienti principali e riconciliazioni numeriche prima della delibera."
            ),
        )

    s1, s2 = st.columns([1.2, 1.2])
    with s1:
        save_report_clicked = st.button("Salva valutazione report", use_container_width=True)
    with s2:
        save_case_clicked = st.button("Salva pratica", use_container_width=True)

    if save_report_clicked:
        rep = save_report_review(
            case_id=cid_current,
            rating_1_10=rating_1_10,
            judgement=(judgement or "").strip(),
            feedback=(feedback or "").strip(),
            report_kind="fact_checking",
        )
        if not rep.get("ok"):
            st.error(rep.get("error") or "Errore durante il salvataggio della valutazione del report.")
        else:
            st.success("Valutazione report salvata.")
            _reload_documents_and_review(cid_current)

    if save_case_clicked:
        sc = save_case(cid_current, status="Salvata")
        if not sc.get("ok"):
            st.error(sc.get("error") or "Errore durante il salvataggio della pratica.")
        else:
            st.success("Pratica salvata.")

# --- Results (clean)

fc = st.session_state.fc_results
if fc and isinstance(fc, dict) and fc.get("ok"):
    st.markdown("---")
    st.subheader("Risultati")

    # -----------------------------------------------------------------
    # Richieste (Point of Alert) incluse nel Fact Checking
    # -----------------------------------------------------------------
    reqs = fc.get("requests") or []
    if not reqs:
        # Fallback: alcune versioni backend restituiscono il dettaglio nella lista risultati
        tmp = []
        for r in (fc.get("results") or []):
            rc = r.get("request")
            if isinstance(rc, dict):
                tmp.append(rc)
        reqs = tmp

    st.markdown("#### Richieste (Point of Alert)")
    if not reqs:
        st.info("Nessuna richiesta (Point of Alert) disponibile. Aggiorna il backend per includere i metadati Radar.")
    else:
        cid_ctx = (st.session_state.get("fc_case_id") or case_id or "").strip()
        cats = sorted({(r.get("category") or "").strip() for r in reqs if (r.get("category") or "").strip()})
        col_r1, col_r2, col_r3 = st.columns([1.2, 1.2, 1.6])
        with col_r1:
            sel_cat = st.selectbox(
                "Filtro classe/categoria",
                options=["Tutte"] + (cats or []),
                index=0,
                key=f"req_cat_{cid_ctx or 'no_case'}",
            )
        with col_r2:
            max_show = st.slider(
                "Elementi mostrati",
                min_value=10,
                max_value=min(200, max(10, len(reqs))),
                value=min(30, max(10, len(reqs))),
                step=5,
                key=f"req_lim_{cid_ctx or 'no_case'}",
            )
        with col_r3:
            st.caption(f"Totale richieste: {len(reqs)}")

        show = [r for r in reqs if (sel_cat == "Tutte" or (r.get("category") or "").strip() == sel_cat)]

        with st.expander("Apri elenco richieste (Point of Alert)"):
            for it in show[:max_show]:
                rid = it.get("request_id") or ""
                title = it.get("title") or ""
                crit = it.get("criticality")
                st.markdown(f"**{rid}** — {title}")
                if crit is not None:
                    try:
                        st.caption(f"Criticità: {float(crit):.2f}")
                    except Exception:
                        pass
                obj = (it.get("objective") or "").strip()
                met = (it.get("method") or "").strip()
                if obj:
                    st.write(f"**Obiettivo:** {obj}")
                if met:
                    st.write(f"**Metodo:** {met}")
                srcs = it.get("sources") or []
                if srcs:
                    st.write("**Siti / fonti suggerite:**")
                    for s in srcs[:6]:
                        dom = (s.get("domain") or "").strip()
                        url = (s.get("url") or "").strip()
                        if url:
                            st.markdown(f"- [{dom or url}]({url})")
                        elif dom:
                            st.write(f"- {dom}")
                st.markdown("---")


    st.markdown("#### Top 10 follow-up (criticità)")
    cid_fu = (st.session_state.get("fc_case_id") or case_id or "").strip()

    col_fu1, col_fu2 = st.columns([1, 1])
    with col_fu1:
        show_all_fu = st.checkbox(
            "Mostra più di 10 (max 200)",
            value=False,
            key=f"fu_showall_{cid_fu or 'no_case'}",
        )
    with col_fu2:
        fu_limit = 200 if show_all_fu else 10
        st.caption(f"Visualizzati: {fu_limit}")

    followups = []
    try:
        followups = list_followups(cid_fu, limit=fu_limit, include_all=show_all_fu)
    except Exception:
        followups = []

    if not followups:
        st.info("Nessun follow-up disponibile. Esegui il Fact Checking per generare i Top 10 follow-up.")
    else:
        with st.expander("Apri elenco follow-up"):
            for fu in followups:
                pr = fu.get("priority")
                qtxt = fu.get("question_text") or ""
                rat = fu.get("rationale") or ""
                rel = fu.get("related_question_ids") or []

                pr_lbl = f"Priorità {pr}" if pr else "Priorità"
                st.markdown(f"**{pr_lbl}** — {qtxt}")
                if rat:
                    st.markdown(rat.replace("\n", "  \n"))
                if rel:
                    st.caption("Collegato a: " + ", ".join([str(x) for x in rel[:20]]))
                st.markdown("---")

    with st.expander("Dettaglio (risposte RAG + citazioni)"):
        for r in (fc.get("results") or []):
            qid = r.get("question_id")
            qtxt = r.get("question_text")
            rag = r.get("rag") or {}
            met = r.get("metrics") or {}
            st.markdown(f"**{qid}** — {qtxt}")
            req = r.get("request") or {}
            if isinstance(req, dict):
                obj = (req.get("objective") or "").strip()
                met = (req.get("method") or "").strip()
                if obj:
                    st.caption(f"Obiettivo: {obj}")
                if met:
                    st.caption(f"Metodo: {met}")
                srcs = req.get("sources") or []
                if srcs:
                    # Mostra massimo 3 fonti nel dettaglio, per non appesantire.
                    doms = ", ".join([str(s.get("domain") or s.get("url") or "").strip() for s in srcs[:3] if (s.get('domain') or s.get('url'))])
                    if doms:
                        st.caption("Fonti: " + doms)
            ans = _clean_answer_for_ui(rag.get("answer") or "") or "(non disponibile)"
            st.markdown("**Sintesi basata sui documenti:**")
            # Preserve line breaks in Streamlit markdown
            st.markdown(ans.replace("\n", "  \n"))
            cits = rag.get("citations") or []
            if cits:
                # NOTE: Streamlit does not allow nested expanders.
                # We keep the main "Dettaglio" expander and render citations inline.
                st.markdown("**Citazioni / evidenze:**")
                for c in cits[:6]:
                    sid = c.get("source_name") or c.get("source_id", "unknown")
                    loc = c.get("location", "")
                    quote = (c.get("quote") or "").strip()
                    if quote:
                        st.write(f"- {sid} · {loc} — \"{quote}\"")
                    else:
                        st.write(f"- {sid} · {loc}")
            st.markdown("---")

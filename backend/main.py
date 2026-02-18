from __future__ import annotations
import asyncio
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, UploadFile, File, Body, Request, HTTPException, Depends
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import json
import uuid
import re
import pandas as pd

from backend.core.config.settings import Settings
from backend.core.audit.db import connect, init_db, now_iso
from backend.core.db.seed import seed_case_if_empty, seed_questions_if_empty, upsert_questions
from backend.core.retrieval.vectorstore import VectorStore
from backend.core.retrieval.ingest import ingest_case
from backend.core.enrich.web_enrich import WebEnrichConfig
from backend.core.llm.client import get_llm, LLMError
from backend.core.interview.stt import transcribe_audio, compute_voice_metrics
from backend.core.interview.service import run_rag_answer, save_human_answer, compute_question_metrics, compute_case_score
from backend.core.interview.qualitative_agents import (
    build_question_bundle,
    run_question_assessments_agent,
    run_case_summary_agent,
    persist_question_assessments,
    persist_case_summary,
)
from backend.core.interview.doc_eval import (
    build_doc_eval_prompt,
    citation_quality,
    source_diversity,
    aggregate_doc_score,
)
from backend.core.interview.metrics import retrieval_quality_from_distances, groundedness_lexical
from backend.core.report.pdf_report import build_case_pdf_report
from backend.core.integrity import build_case_document_integrity_report
from backend.core.branding import BrandingPaths
from backend.core.factcheck.orchestrator import run_factcheck_multi_agent
from backend.core.auth import AuthSettings, require_role
from backend.core.observability import get_logger, observe_request, snapshot_metrics
from backend.core.api.schemas import (
    CreateCaseRequest,
    FactcheckStartRequest,
    ReportReviewRequest,
    SaveCaseRequest,
)

app = FastAPI(title="Interview×RAG Backend API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(LLMError)
def _llm_error_handler(request, exc: LLMError):
    # Ritorna SEMPRE JSON per evitare crash lato Streamlit
    return JSONResponse(status_code=200, content={"ok": False, "error": str(exc)})

settings = Settings()
LOG = get_logger("netwice")
auth_settings = AuthSettings(admin_api_key=settings.admin_api_key, analyst_api_key=settings.analyst_api_key)
con = connect(settings.audit_db_path)
init_db(con)
seed_questions_if_empty(con)

# Per questa versione, non creiamo casi demo automaticamente.
# Se ti servono casi demo, abilita SEED_DEMO_CASES=true in .env
seed_demo = str(getattr(settings, "seed_demo_cases", "")).lower() in ("1", "true", "yes")
if seed_demo:
    seed_case_if_empty(con)

class _LazyVectorStore:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._inner = None

    def _ensure(self):
        if self._inner is None:
            self._inner = VectorStore(self._settings.chroma_persist_dir, embedding_model=self._settings.embedding_model)
        return self._inner

    def __getattr__(self, item):
        return getattr(self._ensure(), item)


vs = _LazyVectorStore(settings)

# Ollama può impiegare tempo a scaricare i modelli. Se il backend parte prima del
# completamento del pull, get_llm() può inizializzare un MockLLMClient. Per evitare
# di dover riavviare i container, usiamo un LLM runtime che si auto-ripristina.
_llm_cached_by_model: dict[str, object] = {}


def _get_runtime_llm(model: str | None = None):
    """Ritorna un client LLM. Se `model` è fornito usa quel modello (cache per modello)."""
    global _llm_cached_by_model
    key = (model or settings.ollama_model or "default")
    llm = _llm_cached_by_model.get(key)
    if llm is None or llm.__class__.__name__ == "MockLLMClient":
        llm = get_llm(settings, model=key if model else None)
        _llm_cached_by_model[key] = llm
    return llm

DATA_ROOT = Path("data/raw")
DATA_ROOT.mkdir(parents=True, exist_ok=True)

# Branding assets (logos, etc.) live in /data/branding (outside /data/raw)
BRANDING = BrandingPaths(DATA_ROOT.parent)


def _uploaded_dir(case_id: str) -> Path:
    return (DATA_ROOT / case_id / "uploaded")


def _list_uploaded_files(case_id: str) -> list[dict]:
    up = _uploaded_dir(case_id)
    if not up.exists():
        return []
    out: list[dict] = []
    for p in sorted([x for x in up.iterdir() if x.is_file()], key=lambda x: x.name.lower()):
        try:
            st = p.stat()
            out.append({"name": p.name, "size": int(st.st_size)})
        except Exception:
            out.append({"name": p.name, "size": None})
    return out


def _gen_case_id(prefix: str = "NETWICE") -> str:
    """Genera un numero pratica nel formato NETWICE-YYYY-###."""
    from datetime import datetime

    year = datetime.utcnow().year
    # Trova max progressivo per l'anno corrente
    rows = con.execute(
        "SELECT case_id FROM cases WHERE case_id LIKE ?",
        (f"{prefix}-{year}-%",),
    ).fetchall()
    mx = 0
    for (cid,) in rows:
        try:
            seq = int(str(cid).split("-")[-1])
            mx = max(mx, seq)
        except Exception:
            continue
    return f"{prefix}-{year}-{mx+1:03d}"


def _bounded_int(value, default: int, minimum: int, maximum: int) -> int:
    """Parse int con clamp per evitare payload/pathological values."""
    try:
        v = int(value)
    except Exception:
        v = int(default)
    return max(int(minimum), min(int(maximum), v))


def _is_ambiguous(m: dict, min_score_1_10: int = 6) -> bool:
    """Regola semplice per selezionare domande ambigue."""
    try:
        score10 = int(m.get("doc_score_1_10") or 0)
    except Exception:
        score10 = 0
    faith = float(m.get("doc_faithfulness", m.get("rag_groundedness", 0.0)) or 0.0)
    comp = float(m.get("doc_completeness", 0.0) or 0.0)
    contr = float(m.get("contradiction_score", 0.0) or 0.0)
    rq = float(m.get("rag_retrieval_quality", 0.0) or 0.0)
    # Ambiguo se score basso, o completezza bassa, o contraddizione alta, o retrieval pessimo
    return (score10 and score10 < min_score_1_10) or (comp < 0.45) or (contr > 0.35) or (rq < 0.15) or (faith < 0.45)


def _generate_followups_llm(*, question_text: str, answer_text: str, required_fields: list, metrics: dict) -> list[dict]:
    """Genera 1-3 follow-up in italiano con motivazione."""
    prompt = {
        "role": "system",
        "content": "Sei un funzionario bancario. Devi proporre domande di follow-up per ridurre ambiguita' e rischi informativi. Rispondi SOLO con JSON valido.",
    }
    user = {
        "role": "user",
        "content": json.dumps(
            {
                "question": question_text,
                "answer": answer_text,
                "required_fields": required_fields,
                "metrics": {
                    "faithfulness": metrics.get("doc_faithfulness"),
                    "completeness": metrics.get("doc_completeness"),
                    "contradiction": metrics.get("contradiction_score"),
                    "retrieval_quality": metrics.get("rag_retrieval_quality"),
                    "score_1_10": metrics.get("doc_score_1_10"),
                },
                "task": "Proponi 1-3 follow-up. Ogni follow-up deve avere: question (string), rationale (string), priority (1-5).",
                "output_schema": {"followups": [{"question": "...", "rationale": "...", "priority": 3}]},
            },
            ensure_ascii=False,
        ),
    }

    try:
        out = _get_runtime_llm().generate_json({"messages": [prompt, user]}) or {}
        fus = out.get("followups") or []
        clean = []
        for fu in fus:
            if not isinstance(fu, dict):
                continue
            q = (fu.get("question") or "").strip()
            r = (fu.get("rationale") or "").strip()
            if not q:
                continue
            try:
                p = int(fu.get("priority") or 3)
            except Exception:
                p = 3
            p = max(1, min(5, p))
            clean.append({"question": q, "rationale": r or "Chiarire un aspetto ambiguo emerso dal fact checking.", "priority": p})
        return clean[:3]
    except Exception:
        return []


def _score_followup_candidate(*, criticality: float, conformity: str | None, risk_level: str | None, interview_priority: str | None, metrics: dict | None) -> float:
    """Calcola uno score interno (0..10) per ordinare le criticita'.

    NOTE: e' un euristico per prioritizzare i follow-up, NON una metrica da esporre come 'verita' scientifica.
    """
    crit = float(criticality or 1.0)
    m = metrics or {}

    # Qualitative mappings
    conf_map = {
        "conforme": 0.10,
        "parzialmente conforme": 0.45,
        "non conforme": 0.85,
        "non valutabile": 0.55,
    }
    risk_map = {"basso": 0.15, "medio": 0.45, "alto": 0.75, "critico": 0.95}
    pr_map = {"ordinaria": 0.25, "alta": 0.65, "urgente": 0.95}

    conf_v = conf_map.get((conformity or "").strip().lower(), 0.55)
    risk_v = risk_map.get((risk_level or "").strip().lower(), 0.45)
    pr_v = pr_map.get((interview_priority or "").strip().lower(), 0.65)

    # Metric penalties (best-effort)
    def f(x, d=0.0):
        try:
            return float(x)
        except Exception:
            return float(d)

    doc01 = f(m.get("doc_score_01"), None)
    if doc01 is None:
        s10 = f(m.get("doc_score_1_10"), 0.0)
        doc01 = max(0.0, min(1.0, s10 / 10.0)) if s10 else 0.0
    contr = max(0.0, min(1.0, f(m.get("contradiction_score"), 0.0)))
    comp = max(0.0, min(1.0, f(m.get("doc_completeness"), f(m.get("rag_groundedness"), 0.0))))
    faith = max(0.0, min(1.0, f(m.get("doc_faithfulness"), f(m.get("rag_groundedness"), 0.0))))
    rq = max(0.0, min(1.0, f(m.get("rag_retrieval_quality"), 0.0)))

    # Più basso = peggio
    support_gap = (1.0 - doc01)
    completeness_gap = (1.0 - comp)
    faith_gap = (1.0 - faith)
    rq_gap = (1.0 - rq)

    # Weighted blend (0..~3) then scaled
    sev = (
        0.90 * risk_v
        + 0.60 * pr_v
        + 0.70 * conf_v
        + 0.90 * support_gap
        + 0.80 * completeness_gap
        + 0.65 * faith_gap
        + 0.80 * contr
        + 0.35 * rq_gap
    )

    # Criticality amplifies
    score = crit * (1.25 + sev)

    # Normalize into 0..10
    score = max(0.0, min(10.0, score))
    return float(score)


def _priority_from_score(score: float) -> int:
    """Mappa score->priorita' (1..5), dove 1 e' massima."""
    try:
        s = float(score)
    except Exception:
        s = 0.0
    if s >= 8.0:
        return 1
    if s >= 6.2:
        return 2
    if s >= 4.6:
        return 3
    if s >= 3.2:
        return 4
    return 5


def _load_followup_candidates(case_id: str, top_k: int = 60) -> list[dict]:
    """Seleziona le criticita' principali (per domanda).

    Restituisce una lista ordinata per score decrescente.
    """
    case_id = _normalize_practice_id(case_id)
    df = pd.read_sql_query(
        """
        SELECT
          q.question_id,
          q.category,
          q.criticality,
          q.question_text,
          m.doc_score_01,
          m.doc_score_1_10,
          m.doc_faithfulness,
          m.doc_completeness,
          m.contradiction_score,
          m.rag_retrieval_quality,
          a.conformity,
          a.risk_level,
          a.interview_priority,
          a.assessment_json
        FROM questions q
        LEFT JOIN qa_metrics m
          ON m.case_id = ? AND m.question_id = q.question_id
        LEFT JOIN qa_assessments a
          ON a.case_id = ? AND a.question_id = q.question_id
        ORDER BY q.question_id
        """,
        con,
        params=(case_id, case_id),
    )

    cands: list[dict] = []
    for r in df.to_dict(orient="records"):
        metrics = {
            "doc_score_01": r.get("doc_score_01"),
            "doc_score_1_10": r.get("doc_score_1_10"),
            "doc_faithfulness": r.get("doc_faithfulness"),
            "doc_completeness": r.get("doc_completeness"),
            "contradiction_score": r.get("contradiction_score"),
            "rag_retrieval_quality": r.get("rag_retrieval_quality"),
        }
        score = _score_followup_candidate(
            criticality=float(r.get("criticality") or 1.0),
            conformity=r.get("conformity"),
            risk_level=r.get("risk_level"),
            interview_priority=r.get("interview_priority"),
            metrics=metrics,
        )
        try:
            aj = json.loads(r.get("assessment_json") or "{}")
            if not isinstance(aj, dict):
                aj = {}
        except Exception:
            aj = {}
        cands.append(
            {
                "question_id": r.get("question_id"),
                "category": r.get("category") or "",
                "criticality": float(r.get("criticality") or 1.0),
                "question_text": r.get("question_text") or "",
                "conformity": r.get("conformity") or "",
                "risk_level": r.get("risk_level") or "",
                "interview_priority": r.get("interview_priority") or "",
                "metrics": metrics,
                "assessment": aj,
                "score": float(score),
                "priority": _priority_from_score(score),
            }
        )

    cands.sort(key=lambda x: (-(x.get("score") or 0.0), x.get("priority") or 3, str(x.get("question_id") or "")))
    return cands[: max(10, int(top_k or 60))]


def _fallback_top10_followups(candidates: list[dict], n: int = 10) -> list[dict]:
    """Fallback deterministico: usa i top candidati e li trasforma in 10 follow-up comprensibili."""
    out: list[dict] = []
    used: set[str] = set()
    for c in (candidates or [])[: max(15, n * 2)]:
        qid = str(c.get("question_id") or "").strip()
        if not qid or qid in used:
            continue
        used.add(qid)
        cat = (c.get("category") or "").strip()
        qt = (c.get("question_text") or "").strip()
        # prova a prendere una domanda colloquio dall'assessment
        iq = ((c.get("assessment") or {}).get("interview_questions") or [])
        fu_q = (iq[0] if isinstance(iq, list) and iq else "").strip() or f"Chiarire e documentare: {qt}"
        dr = ((c.get("assessment") or {}).get("document_requests") or [])
        docs = [d for d in (dr if isinstance(dr, list) else []) if isinstance(d, str) and d.strip()][:5]
        rationale = ("Criticita' rilevata nel fact checking; richiede chiarimenti e riscontri documentali prima della delibera.")
        if cat:
            rationale = f"Area: {cat}. " + rationale
        if docs:
            rationale += "\nEvidenze richieste: " + "; ".join(docs)
        out.append(
            {
                "title": cat or "Follow-up",
                "question": fu_q,
                "rationale": rationale,
                "requested_docs": docs,
                "priority": int(c.get("priority") or 3),
                "related_question_ids": [qid],
                "score": float(c.get("score") or 0.0),
            }
        )
        if len(out) >= n:
            break
    return out


def _generate_top10_followups_llm(*, case_meta: dict, candidates: list[dict], n: int = 10) -> list[dict]:
    """Genera esattamente 10 follow-up consolidati (macro) basati sulle criticita'."""
    # Riduci payload per evitare prompt enormi (400-500 domande)
    top = (candidates or [])[:60]
    digest = []
    for c in top:
        a = c.get("assessment") or {}
        digest.append(
            {
                "question_id": c.get("question_id"),
                "category": c.get("category"),
                "criticality": c.get("criticality"),
                "question_text": c.get("question_text"),
                "conformity": c.get("conformity"),
                "risk_level": c.get("risk_level"),
                "interview_priority": c.get("interview_priority"),
                "critical_observations": (a.get("critical_observations") or [])[:3] if isinstance(a.get("critical_observations"), list) else [],
                "document_requests": (a.get("document_requests") or [])[:4] if isinstance(a.get("document_requests"), list) else [],
                "interview_questions": (a.get("interview_questions") or [])[:3] if isinstance(a.get("interview_questions"), list) else [],
                "priority_hint": int(c.get("priority") or 3),
            }
        )

    schema = {
        "followups": [
            {
                "title": "Titolo area (max 8 parole)",
                "question": "Domanda principale da porre in colloquio (una frase)",
                "rationale": "Perche' e' critico e cosa riduce come rischio",
                "requested_docs": ["Documento/Evidenza richiesta"],
                "priority": 1,
                "related_question_ids": ["Q01"],
            }
        ]
    }

    try:
        payload = {
            "case": {
                "case_id": case_meta.get("case_id"),
                "customer_name": case_meta.get("customer_name"),
                "practice_date": case_meta.get("practice_date"),
                "officer_name": case_meta.get("officer_name"),
                "bank_name": case_meta.get("bank_name"),
            },
            "top_critical_items": digest,
        }

        prompt = (
            "Sei un funzionario bancario senior (istruttoria credito/AML).\n"
            "Devi produrre SOLO 10 follow-up consolidati che coprano le aree piu' critiche emerse dal fact checking.\n"
            "Scrivi in italiano formale, orientato a decisione e azione operativa.\n\n"
            "Regole OBBLIGATORIE:\n"
            f"1) Genera ESATTAMENTE {int(n)} follow-up consolidati.\n"
            "2) Ogni follow-up deve accorpare piu' criticita' correlate (non 1:1 con le domande).\n"
            "3) Evita duplicazioni.\n"
            "4) Non citare metriche numeriche o etichette tecniche (doc_score, retrieval_quality, ecc.).\n"
            "5) La priorita' e' un intero 1-5 (1=massima).\n"
            "6) Output SOLO JSON valido, aderente allo schema.\n\n"
            "Schema di output (JSON):\n"
            f"{json.dumps(schema, ensure_ascii=False)}\n\n"
            "Dati di input (JSON):\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        )

        out = _get_runtime_llm(settings.ollama_model_small).generate_json(prompt) or {}
        fus = out.get("followups") if isinstance(out, dict) else None
        if not isinstance(fus, list):
            return []
        clean: list[dict] = []
        for fu in fus:
            if not isinstance(fu, dict):
                continue
            title = (fu.get("title") or "").strip()
            q = (fu.get("question") or "").strip()
            rat = (fu.get("rationale") or "").strip()
            docs = fu.get("requested_docs")
            if not isinstance(docs, list):
                docs = []
            docs = [str(x).strip() for x in docs if str(x).strip()][:6]
            rel = fu.get("related_question_ids")
            if not isinstance(rel, list):
                rel = []
            rel = [str(x).strip() for x in rel if str(x).strip()][:40]
            try:
                pr = int(fu.get("priority") or 3)
            except Exception:
                pr = 3
            pr = max(1, min(5, pr))
            if not q:
                continue
            if title:
                q_text = f"{title}: {q}"
            else:
                q_text = q
            # Rationale: includi evidenze richieste in modo utile all'operatore
            if docs:
                rat2 = (rat + "\nEvidenze richieste: " + "; ".join(docs)).strip()
            else:
                rat2 = rat or "Chiarimento richiesto per ridurre rischi informativi emersi dal fact checking."

            clean.append(
                {
                    "title": title or "Follow-up",
                    "question": q_text,
                    "rationale": rat2,
                    "requested_docs": docs,
                    "priority": pr,
                    "related_question_ids": rel,
                }
            )

        # Dedup per domanda
        seen = set()
        dedup: list[dict] = []
        for it in clean:
            k = (it.get("question") or "").strip().lower()
            if not k or k in seen:
                continue
            seen.add(k)
            dedup.append(it)
            if len(dedup) >= n:
                break
        return dedup
    except Exception:
        return []


def _build_and_store_top10_followups(*, case_id: str, case_meta: dict, prefer_deterministic: bool = False) -> list[dict]:
    """Rigenera e salva SOLO i Top 10 follow-up (consolidati) per la pratica."""
    candidates = _load_followup_candidates(case_id, top_k=80)
    if prefer_deterministic:
        fus = _fallback_top10_followups(candidates, n=10)
    else:
        fus = _generate_top10_followups_llm(case_meta=case_meta, candidates=candidates, n=10)
        if not fus:
            fus = _fallback_top10_followups(candidates, n=10)

    # Ripulisci follow-up precedenti: il cliente vuole solo i Top 10.
    con.execute("DELETE FROM followups WHERE case_id=?", (case_id,))
    con.commit()

    created: list[dict] = []
    ts = now_iso()
    for fu in (fus or [])[:10]:
        fid = f"FU_{uuid.uuid4().hex[:10]}"
        rel = fu.get("related_question_ids") or []
        if not isinstance(rel, list):
            rel = []
        rel = [str(x).strip() for x in rel if str(x).strip()][:60]
        # Score: usa il massimo score tra gli item correlati (best-effort)
        rel_score = 0.0
        if rel and candidates:
            cm = {str(c.get("question_id")): float(c.get("score") or 0.0) for c in candidates}
            rel_score = max([cm.get(x, 0.0) for x in rel] or [0.0])
        pr = fu.get("priority")
        try:
            pr_i = int(pr or 3)
        except Exception:
            pr_i = 3
        pr_i = max(1, min(5, pr_i))

        con.execute(
            """
            INSERT OR REPLACE INTO followups(
              followup_id, case_id, base_question_id, question_text, rationale,
              followup_type, priority, score, related_question_ids_json,
              status, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                fid,
                case_id,
                (rel[0] if rel else "MULTI"),
                (fu.get("question") or "").strip(),
                (fu.get("rationale") or "").strip(),
                "top10",
                pr_i,
                float(rel_score),
                json.dumps(rel, ensure_ascii=False),
                "open",
                ts,
            ),
        )
        created.append(
            {
                "followup_id": fid,
                "case_id": case_id,
                "base_question_id": (rel[0] if rel else "MULTI"),
                "question_text": (fu.get("question") or "").strip(),
                "rationale": (fu.get("rationale") or "").strip(),
                "followup_type": "top10",
                "priority": pr_i,
                "score": float(rel_score),
                "related_question_ids": rel,
                "status": "open",
                "created_at": ts,
            }
        )
    con.commit()
    return created


def _compute_freeform_metrics(
    *,
    case_id: str,
    question_id: str,
    question_text: str,
    answer_text: str,
    voice: dict,
    stt: dict,
) -> dict:
    """Valuta un answer_text (tipicamente umano) rispetto ai contesti recuperati."""
    qr = vs.query(text=question_text, where={"case_id": case_id}, k=30)
    docs = (qr.get("documents") or [[]])[0]
    metas = (qr.get("metadatas") or [[]])[0]
    dists = (qr.get("distances") or [[]])[0]
    contexts = []
    distances = []
    for d, m, dist in zip(docs, metas, dists):
        contexts.append({"source_id": m.get("source_id", "unknown"), "location": m.get("location"), "text": d})
        if dist is not None:
            distances.append(float(dist))

    rq = float(retrieval_quality_from_distances(distances))
    g_lex = float(groundedness_lexical(answer_text, [c.get("text", "") for c in contexts]))

    doc_eval = {}
    try:
        doc_eval = _get_runtime_llm().generate_json(
            build_doc_eval_prompt(
                question_text=question_text,
                required_fields=[],
                answer_text=answer_text,
                contexts=contexts,
            )
        ) or {}
    except Exception:
        doc_eval = {}

    faith = float(doc_eval.get("faithfulness", g_lex) or g_lex)
    compl = float(doc_eval.get("completeness", 0.0 if not answer_text else 0.6) or 0.0)
    coh = float(doc_eval.get("coherence", 0.6) or 0.6)
    contr = float(doc_eval.get("contradiction", 0.0) or 0.0)

    cq = float(citation_quality([], contexts))
    sd = float(source_diversity(contexts))
    doc_score01, doc_score10 = aggregate_doc_score(
        faithfulness=faith,
        completeness=compl,
        coherence=coh,
        retrieval_quality=rq,
        citation_quality_score=cq,
        source_diversity_score=sd,
        contradiction=contr,
    )

    metric_id = f"MET_{uuid.uuid4().hex[:10]}"
    ts = now_iso()
    con.execute(
        "INSERT INTO qa_metrics("
        "metric_id, case_id, question_id, "
        "rag_groundedness, rag_retrieval_quality, coherence_similarity, contradiction_score, "
        "doc_faithfulness, doc_completeness, doc_coherence, doc_citation_quality, doc_source_diversity, doc_score_01, doc_score_1_10, doc_eval_json, "
        "voice_time_to_first_speech, voice_pause_count, voice_longest_pause, voice_total_pause, voice_filler_rate, voice_speech_rate_wpm, "
        "stt_latency_sec, audio_duration_sec, composite_score, created_at"
        ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            metric_id,
            case_id,
            question_id,
            float(faith),
            float(rq),
            float(coh),
            float(contr),
            float(faith),
            float(compl),
            float(coh),
            float(cq),
            float(sd),
            float(doc_score01),
            int(doc_score10),
            json.dumps(doc_eval, ensure_ascii=False),
            voice.get("time_to_first_speech_sec"),
            voice.get("pause_count"),
            voice.get("longest_pause_sec"),
            voice.get("total_pause_sec"),
            voice.get("filler_rate_per_100w"),
            voice.get("speech_rate_wpm"),
            stt.get("transcription_latency_sec"),
            stt.get("audio_duration_sec"),
            float(doc_score01),
            ts,
        ),
    )
    con.commit()
    return {
        "metric_id": metric_id,
        "doc_score_01": float(doc_score01),
        "doc_score_1_10": int(doc_score10),
        "doc_faithfulness": float(faith),
        "doc_completeness": float(compl),
        "doc_coherence": float(coh),
        "doc_source_diversity": float(sd),
        "rag_retrieval_quality": float(rq),
        "contradiction_score": float(contr),
        "doc_eval": doc_eval,
        "created_at": ts,
    }

@app.middleware("http")
async def _request_logging_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
    t0 = asyncio.get_event_loop().time()
    status = 500
    try:
        resp = await call_next(request)
        status = int(getattr(resp, "status_code", 200))
    except Exception as e:
        dt_ms = (asyncio.get_event_loop().time() - t0) * 1000.0
        observe_request(dt_ms, 500)
        LOG.error("request_failed", extra={"extra": {"request_id": req_id, "path": request.url.path, "method": request.method, "latency_ms": round(dt_ms,2), "error": type(e).__name__}})
        raise

    dt_ms = (asyncio.get_event_loop().time() - t0) * 1000.0
    observe_request(dt_ms, status)
    resp.headers["X-Request-ID"] = req_id
    LOG.info("request", extra={"extra": {"request_id": req_id, "path": request.url.path, "method": request.method, "status": status, "latency_ms": round(dt_ms,2)}})
    return resp


@app.get("/health")
def health():
    return {"ok": True, "ts": now_iso(), "llm_provider": settings.llm_provider}


@app.get("/metrics")
def metrics_summary():
    queue_depth = con.execute("SELECT COUNT(*) FROM factcheck_jobs WHERE status IN ('QUEUED','RUNNING')").fetchone()[0]
    return {"ok": True, **snapshot_metrics(), "factcheck_queue_depth": int(queue_depth or 0)}


# -----------------------------------------------------------------------------
# Branding (loghi report)
# -----------------------------------------------------------------------------


@app.post("/branding/logos")
async def upload_brand_logos(
    logo_left: UploadFile | None = File(default=None),
    logo_right: UploadFile | None = File(default=None),
    _auth=Depends(require_role(auth_settings, {"admin"})),
):
    """Carica/sostituisce i 2 loghi usati in testa al PDF.

    I file vengono salvati in `data/branding/` (persistente).
    """
    saved = {}
    if logo_left is not None:
        content = await logo_left.read()
        p = BRANDING.save_logo("left", logo_left.filename or "logo_left.png", content)
        saved["left"] = p.name
    if logo_right is not None:
        content = await logo_right.read()
        p = BRANDING.save_logo("right", logo_right.filename or "logo_right.png", content)
        saved["right"] = p.name
    return {"ok": True, "saved": saved}


@app.get("/branding/logo/{side}")
def get_brand_logo(side: str):
    p = BRANDING.find_logo(side)
    if not p or not p.exists():
        raise HTTPException(status_code=404, detail="Logo not found")
    return FileResponse(str(p))

@app.get("/cases")
def list_cases():
    df = pd.read_sql_query("SELECT * FROM cases ORDER BY updated_at DESC", con)
    return {"cases": df.to_dict(orient="records")}


# -----------------------------------------------------------------------------
# Creazione pratica (endpoint STATICO)
#
# IMPORTANTISSIMO:
# Questo endpoint deve essere definito PRIMA delle route dinamiche /cases/{case_id}
# altrimenti alcuni client (o reverse proxy) possono far matchare "create" come
# case_id, generando pratiche con id "create" (bug segnalato).
# -----------------------------------------------------------------------------


@app.post("/cases/create")
def create_case(payload: CreateCaseRequest):
    """Crea (o aggiorna) una nuova pratica/caso nel DB audit e la directory raw."""
    case_id = _normalize_practice_id(payload.case_id or "")
    if not case_id:
        case_id = _next_practice_id()

    try:
        case_id = _validate_practice_id(case_id)
    except Exception as e:
        return {"ok": False, "case_id": _normalize_practice_id(case_id), "error": str(e)}

    customer_name = (payload.customer_name or case_id).strip()[:180]
    practice_date = (payload.practice_date or "").strip()[:32]
    officer_name = (payload.officer_name or "").strip()[:120]
    bank_name = (payload.bank_name or "").strip()[:160]

    ts = now_iso()
    raw_dir = DATA_ROOT / case_id
    raw_dir.mkdir(parents=True, exist_ok=True)

    prev = con.execute("SELECT created_at FROM cases WHERE case_id=?", (case_id,)).fetchone()
    created_at = (prev[0] if prev and prev[0] else ts)

    con.execute(
        "INSERT OR REPLACE INTO cases(case_id, customer_name, status, created_at, updated_at) VALUES (?,?,?,?,?)",
        (case_id, customer_name, "Creato", created_at, ts),
    )
    con.commit()

    meta = _write_case_metadata(
        case_id=case_id,
        customer_name=customer_name,
        practice_date=practice_date or None,
        officer_name=officer_name or None,
        bank_name=bank_name or None,
    )

    return {"ok": True, "case_id": case_id, "customer_name": customer_name, "metadata": meta, "created_at": created_at, "updated_at": ts}


# -----------------------------------------------------------------------------
# Compatibilita' API (frontend legacy)
#
# Alcune versioni del frontend (es. docscore) chiamano:
#   - POST /cases/{case_id} (upload multipart) oppure (create/update JSON)
#   - GET  /cases/{case_id}
#
# Nel backend "pulito" abbiamo introdotto:
#   - POST /cases/create
#   - POST /cases/{case_id}/upload
#
# Per evitare 404 "Not Found" in UI e rendere la demo piu' robusta,
# esponiamo alias compatibili.
# -----------------------------------------------------------------------------


@app.get("/cases/{case_id}")
def get_case(case_id: str):
    try:
        cid = _validate_practice_id(case_id)
    except Exception as e:
        return {"ok": False, "case_id": _normalize_practice_id(case_id), "error": str(e)}
    # If the case folder exists but the DB row is missing (rerun/network hiccup),
    # recover gracefully.
    if (DATA_ROOT / cid).exists():
        _ensure_case_exists(cid)
    try:
        df = pd.read_sql_query("SELECT * FROM cases WHERE case_id=?", con, params=(cid,))
        if df.empty:
            return {"ok": False, "case_id": cid, "error": "Case not found"}
        rec = df.to_dict(orient="records")[0]
    except Exception as e:
        return {"ok": False, "case_id": cid, "error": f"DB error: {type(e).__name__}: {str(e)[:200]}"}

    meta_path = (DATA_ROOT / cid / "case_metadata.json")
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8", errors="ignore") or "{}")
        except Exception:
            meta = {}
    return {"ok": True, "case": rec, "metadata": meta}


@app.post("/cases/{case_id}")
async def create_or_upload_compat(case_id: str, request: Request):
    """Compat endpoint: POST /cases/{case_id}

    - Se il client invia multipart/form-data con files -> alias di /cases/{case_id}/upload
    - Altrimenti, se invia JSON -> alias di /cases/create (forzando case_id da path)
    """
    try:
        cid = _validate_practice_id(case_id)
    except Exception as e:
        return {"ok": False, "case_id": _normalize_practice_id(case_id), "error": str(e)}
    ctype = (request.headers.get("content-type") or "").lower()

    if "multipart/form-data" in ctype:
        try:
            form = await request.form()
            files = []
            try:
                files = form.getlist("files")  # type: ignore[attr-defined]
            except Exception:
                pass
            if not files:
                try:
                    files = form.getlist("file")  # type: ignore[attr-defined]
                except Exception:
                    pass
            upfiles = [f for f in files if isinstance(f, UploadFile)]
            if not upfiles:
                one = form.get("files") or form.get("file")
                if isinstance(one, UploadFile):
                    upfiles = [one]
            if not upfiles:
                return {"ok": False, "case_id": cid, "error": "No files provided"}

            # riusa l'endpoint ufficiale
            return await upload_case_files(cid, upfiles)
        except Exception as e:
            return {"ok": False, "case_id": cid, "error": f"Upload compat failed: {type(e).__name__}: {str(e)[:200]}"}

    # JSON -> create/update
    payload = {}
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            payload = {}
    except Exception:
        payload = {}
    payload["case_id"] = cid
    if not (payload.customer_name or payload.get("company") or payload.get("nome")):
        payload["customer_name"] = payload.get("customer") or payload.get("name") or cid
    return create_case(payload)


def _normalize_practice_id(s: str) -> str:
    # Normalizziamo SOLO whitespace ai bordi.
    # Requisito: l'ID inserito dall'utente deve restare identico tra frontend/backend/PDF.
    return (s or "").strip()


# Valori tipici di placeholder UI che NON devono finire nei path/DB.
_PLACEHOLDER_CASE_IDS = {
    "pratica",
    "case",
    "caso",
    "id",
    "case_id",
    "practice",
    # parole "riservate" che non devono mai diventare un case_id
    # (in particolare per evitare che /cases/create venga interpretato come /cases/{case_id})
    "create",
    "upload",
    "documents",
    "documenti",
    "report",
    "export",
    "questions",
    "question",
    "metrics",
    "score",
    "scores",
    "branding",
    "health",
    "feedback",
}

# Consentiamo caratteri sicuri per URL/path e leggibili lato operatore.
# Esempio atteso: NETWICE-2026-001
_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,79}$")


def _validate_practice_id(case_id: str) -> str:
    cid = _normalize_practice_id(case_id)
    if not cid:
        raise ValueError("Numero pratica mancante (case_id vuoto).")
    if cid.lower() in _PLACEHOLDER_CASE_IDS:
        raise ValueError(
            "Numero pratica non valido: sembra un placeholder UI (es. 'Pratica'). "
            "Inserisci un ID reale, ad esempio 'NETWICE-2026-001'."
        )
    if len(cid) > 80:
        raise ValueError("Numero pratica troppo lungo (max 80 caratteri).")
    if not _CASE_ID_RE.match(cid):
        raise ValueError(
            "Formato numero pratica non valido. Usa solo lettere/numeri e i simboli: - _ . : (niente spazi o '/')."
        )
    return cid


def _next_practice_id() -> str:
    """Genera un id pratica nel formato NETWICE-YYYY-XXX (best effort)."""
    import datetime as dt

    year = dt.datetime.utcnow().year
    pref = f"NETWICE-{year}-"
    try:
        rows = con.execute(
            "SELECT case_id FROM cases WHERE case_id LIKE ? ORDER BY case_id DESC LIMIT 50",
            (pref + "%",),
        ).fetchall()
        mx = 0
        for (cid,) in rows:
            try:
                tail = str(cid).split("-")[-1]
                mx = max(mx, int(tail))
            except Exception:
                continue
        return f"{pref}{mx+1:03d}"
    except Exception:
        return f"{pref}001"


def _ensure_case_exists(case_id: str, customer_name: str | None = None) -> None:
    """Guarantee that a case exists in DB and on disk.

    In Streamlit, reruns and intermittent network errors can cause flows where
    /cases/{case_id}/upload or /cases/{case_id}/factcheck are hit before the
    corresponding /cases/create call has persisted the row.

    This function is intentionally *best-effort* and never raises.
    """
    try:
        cid = _normalize_practice_id(case_id)
        if not cid:
            return
        ts = now_iso()

        # Ensure folders exist
        raw_dir = DATA_ROOT / cid
        raw_dir.mkdir(parents=True, exist_ok=True)
        (raw_dir / "uploaded").mkdir(parents=True, exist_ok=True)

        row = con.execute("SELECT case_id, created_at FROM cases WHERE case_id=?", (cid,)).fetchone()
        if row:
            try:
                con.execute("UPDATE cases SET updated_at=? WHERE case_id=?", (ts, cid))
                con.commit()
            except Exception:
                pass
            return

        cn = ((customer_name or cid)[:180]).strip() or cid
        try:
            con.execute(
                "INSERT INTO cases(case_id, customer_name, status, created_at, updated_at) VALUES (?,?,?,?,?)",
                (cid, cn, "Creato", ts, ts),
            )
            con.commit()
        except Exception:
            # Another request may have inserted concurrently
            try:
                con.execute(
                    "INSERT OR REPLACE INTO cases(case_id, customer_name, status, created_at, updated_at) VALUES (?,?,?,?,?)",
                    (cid, cn, "Creato", ts, ts),
                )
                con.commit()
            except Exception:
                pass

        # Ensure metadata file exists (best-effort)
        try:
            _write_case_metadata(case_id=cid, customer_name=cn, practice_date=None, officer_name=None)
        except Exception:
            pass
    except Exception:
        return




def _write_case_metadata(case_id: str, customer_name: str, practice_date: str | None, officer_name: str | None, bank_name: str | None = None) -> dict:
    """Persist optional case metadata into data/raw/<case_id>/case_metadata.json.

    We avoid DB schema migrations and keep metadata close to the documents.
    """
    raw_dir = DATA_ROOT / case_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_path = raw_dir / "case_metadata.json"

    meta: dict = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8", errors="ignore") or "{}")
        except Exception:
            meta = {}

    ts = now_iso()
    created_at = (meta.get("created_at") or ts)
    meta.update(
        {
            "case_id": case_id,
            "customer_name": customer_name,
            "practice_date": (practice_date or meta.get("practice_date") or ""),
            "officer_name": (officer_name or meta.get("officer_name") or ""),
            "bank_name": (bank_name or meta.get("bank_name") or ""),
            "created_at": created_at,
            "updated_at": ts,
        }
    )

    try:
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass

    return meta


@app.post("/cases/{case_id}/upload")
async def upload_case_files(case_id: str, files: list[UploadFile] = File(...)):
    """Carica uno o più file e li salva nella cartella data/raw/<case_id>/uploaded.

    Implementazione *streaming*: scrive su disco a chunk per evitare di caricare in RAM l'intero
    file (utile per PDF grandi) e ridurre il rischio di timeout.
    """
    try:
        case_id = _validate_practice_id(case_id)
    except Exception as e:
        return JSONResponse(status_code=200, content={"ok": False, "case_id": _normalize_practice_id(case_id), "error": str(e)})
    _ensure_case_exists(case_id)
    raw_dir = DATA_ROOT / case_id
    up_dir = raw_dir / "uploaded"
    up_dir.mkdir(parents=True, exist_ok=True)

    saved: list[dict] = []
    try:
        for f in files:
            if not f.filename:
                continue
            # Evita collisioni
            safe_name = f.filename.replace("..", ".").replace("/", "_").replace("\\", "_")
            out_name = f"{uuid.uuid4().hex[:8]}__{safe_name}"
            path = up_dir / out_name

            # Stream to disk in chunks (1MB)
            with path.open("wb") as out_fp:
                while True:
                    chunk = await f.read(1024 * 1024)
                    if not chunk:
                        break
                    out_fp.write(chunk)

            try:
                await f.close()
            except Exception:
                pass

            size = path.stat().st_size if path.exists() else 0
            saved.append({"name": out_name, "original": f.filename, "bytes": size})

    except Exception as e:
        return JSONResponse(
            status_code=200,
            content={
                "ok": False,
                "case_id": case_id,
                "error": f"Upload fallito: {type(e).__name__}: {str(e)[:200]}",
            },
        )

    if not saved:
        return JSONResponse(
            status_code=200,
            content={
                "ok": False,
                "case_id": case_id,
                "error": "Nessun file ricevuto (form-data vuoto o file senza nome).",
            },
        )

    ts = now_iso()
    con.execute("UPDATE cases SET status=?, updated_at=? WHERE case_id=?", ("Documenti caricati", ts, case_id))
    con.commit()

    # Best-effort: aggiorna il report di integrità documentale (metadati/struttura, non contenuti)
    integrity = None
    try:
        integrity_path = raw_dir / "document_integrity.json"
        integrity = build_case_document_integrity_report(uploaded_dir=up_dir, out_path=integrity_path)
    except Exception:
        integrity = None

    return {
        "ok": True,
        "case_id": case_id,
        "saved": saved,
        "count": len(saved),
        "updated_at": ts,
        "document_integrity": integrity,
    }


@app.get("/cases/{case_id}/documents")
def list_case_documents(case_id: str):
    """Lista i documenti caricati nella pratica."""
    case_id = _normalize_practice_id(case_id)
    return {"ok": True, "case_id": case_id, "documents": _list_uploaded_files(case_id)}


def _doc_review_id(case_id: str, doc_name: str) -> str:
    import hashlib

    key = f"{case_id}::{doc_name}".encode("utf-8", errors="ignore")
    return "DR_" + hashlib.sha1(key).hexdigest()[:20]


@app.get("/cases/{case_id}/documents/reviews")
def get_document_reviews(case_id: str):
    """Ritorna rating+feedback salvati per i documenti della pratica."""
    case_id = _normalize_practice_id(case_id)
    df = pd.read_sql_query(
        "SELECT review_id, case_id, doc_name, rating_1_5, feedback, created_at, updated_at FROM document_reviews WHERE case_id=? ORDER BY doc_name",
        con,
        params=(case_id,),
    )
    return {"ok": True, "case_id": case_id, "reviews": df.to_dict(orient="records")}


@app.post("/cases/{case_id}/documents/reviews")
def upsert_document_reviews(case_id: str, payload: dict = Body(...)):
    """Salva (upsert) rating+feedback per i documenti della pratica.

    Payload:
      {"reviews": [{"doc_name": "...", "rating_1_5": 4, "feedback": "..."}, ...]}
    """
    case_id = _normalize_practice_id(case_id)
    reviews = payload.get("reviews") or []
    if not isinstance(reviews, list):
        reviews = []

    ts = now_iso()
    saved = 0
    for r in reviews:
        if not isinstance(r, dict):
            continue
        doc_name = (r.get("doc_name") or r.get("name") or "").strip()
        if not doc_name:
            continue
        # Normalize rating to 1..5 (or NULL)
        rating = r.get("rating_1_5")
        try:
            rating_i = int(rating) if rating is not None else None
        except Exception:
            rating_i = None
        if rating_i is not None:
            rating_i = max(1, min(5, rating_i))

        feedback = (r.get("feedback") or "").strip()[:4000]

        rid = _doc_review_id(case_id, doc_name)
        prev = con.execute(
            "SELECT created_at FROM document_reviews WHERE review_id=?",
            (rid,),
        ).fetchone()
        created_at = (prev[0] if prev and prev[0] else ts)
        con.execute(
            "INSERT OR REPLACE INTO document_reviews(review_id, case_id, doc_name, rating_1_5, feedback, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
            (rid, case_id, doc_name, rating_i, feedback, created_at, ts),
        )
        saved += 1

    # Aggiorna stato pratica (best effort)
    try:
        con.execute("UPDATE cases SET status=?, updated_at=? WHERE case_id=?", ("Annotazioni documenti aggiornate", ts, case_id))
        con.commit()
    except Exception:
        con.commit()

    return {"ok": True, "case_id": case_id, "saved": saved, "updated_at": ts}




# -----------------------------
# Report review (overall)
# -----------------------------

def _report_review_id(case_id: str, report_kind: str) -> str:
    import hashlib

    key = f"{case_id}::{report_kind}".encode("utf-8", errors="ignore")
    return "RR_" + hashlib.sha1(key).hexdigest()[:20]


@app.get("/cases/{case_id}/report/review")
def get_report_review(case_id: str, report_kind: str = "fact_checking"):
    """Ritorna la valutazione umana del report complessivo (se presente)."""
    case_id = _normalize_practice_id(case_id)
    df = pd.read_sql_query(
        "SELECT review_id, case_id, report_kind, rating_1_10, judgement, feedback, created_at, updated_at FROM report_reviews WHERE case_id=? AND report_kind=? LIMIT 1",
        con,
        params=(case_id, (report_kind or "fact_checking").strip()[:40]),
    )
    recs = df.to_dict(orient="records")
    return {"ok": True, "case_id": case_id, "report_kind": report_kind, "review": (recs[0] if recs else None)}


@app.post("/cases/{case_id}/report/review")
def upsert_report_review(case_id: str, payload: ReportReviewRequest, _auth=Depends(require_role(auth_settings, {"admin", "analyst"}))):
    """Salva (upsert) la valutazione del report complessivo.

    Payload:
      {
        "report_kind": "fact_checking",
        "rating_1_10": 7,
        "judgement": "Adeguata con riserve",
        "feedback": "..."
      }
    """
    case_id = _normalize_practice_id(case_id)
    report_kind = (payload.report_kind or "fact_checking").strip()[:40]

    rating = payload.rating_1_10
    try:
        rating_i = int(rating) if rating is not None else None
    except Exception:
        rating_i = None
    if rating_i is not None:
        rating_i = max(1, min(10, rating_i))

    judgement = (payload.judgement or "").strip()[:120]
    feedback = (payload.feedback or "").strip()[:8000]

    ts = now_iso()
    rid = _report_review_id(case_id, report_kind)
    prev = con.execute("SELECT created_at FROM report_reviews WHERE review_id=?", (rid,)).fetchone()
    created_at = (prev[0] if prev and prev[0] else ts)

    con.execute(
        "INSERT OR REPLACE INTO report_reviews(review_id, case_id, report_kind, rating_1_10, judgement, feedback, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
        (rid, case_id, report_kind, rating_i, judgement, feedback, created_at, ts),
    )

    # Aggiorna stato pratica (best effort)
    try:
        con.execute("UPDATE cases SET status=?, updated_at=? WHERE case_id=?", ("Valutazione report aggiornata", ts, case_id))
        con.commit()
    except Exception:
        con.commit()

    return {"ok": True, "case_id": case_id, "report_kind": report_kind, "saved": True, "updated_at": ts}


@app.get("/report/reviews")
def list_report_reviews(limit: int = 200, report_kind: str | None = None, _auth=Depends(require_role(auth_settings, {"admin"}))):
    """Elenca le valutazioni umane dei report (per Admin UI).

    Ritorna gli ultimi record (per updated_at desc). Se `report_kind` e' fornito,
    filtra (es. fact_checking).
    """
    lim = max(1, min(int(limit or 200), 500))
    if report_kind:
        rk = report_kind.strip()[:40]
        df = pd.read_sql_query(
            """
            SELECT rr.review_id, rr.case_id, c.customer_name, c.status,
                   rr.report_kind, rr.rating_1_10, rr.judgement, rr.feedback,
                   rr.created_at, rr.updated_at
            FROM report_reviews rr
            LEFT JOIN cases c ON c.case_id = rr.case_id
            WHERE rr.report_kind = ?
            ORDER BY rr.updated_at DESC
            LIMIT ?
            """,
            con,
            params=(rk, lim),
        )
    else:
        df = pd.read_sql_query(
            """
            SELECT rr.review_id, rr.case_id, c.customer_name, c.status,
                   rr.report_kind, rr.rating_1_10, rr.judgement, rr.feedback,
                   rr.created_at, rr.updated_at
            FROM report_reviews rr
            LEFT JOIN cases c ON c.case_id = rr.case_id
            ORDER BY rr.updated_at DESC
            LIMIT ?
            """,
            con,
            params=(lim,),
        )
    return {"ok": True, "reviews": df.to_dict(orient="records")}


@app.get("/cases/{case_id}/export")
def export_case(case_id: str, _auth=Depends(require_role(auth_settings, {"admin", "analyst"}))):
    """Esporta una pratica in formato ZIP (file + metadati DB).

    Include:
      - cartella /data/<case_id>/... (documenti e artefatti)
      - dump DB in <case_id>/_db_export.json
    """
    from fastapi.responses import StreamingResponse
    import io
    import zipfile

    cid = _normalize_practice_id(case_id)
    _ensure_case_exists(cid)
    base_dir = (DATA_ROOT / cid)
    # If there are no files yet, we still return a valid ZIP with DB export.

    # DB export (best-effort)
    def _q(sql: str, params: tuple = ( )):
        try:
            df = pd.read_sql_query(sql, con, params=params)
            return df.to_dict(orient="records")
        except Exception:
            return []

    db_blob = {
        "case": (_q("SELECT * FROM cases WHERE case_id=?", (cid,)) or [None])[0],
        "report_reviews": _q("SELECT * FROM report_reviews WHERE case_id=? ORDER BY updated_at DESC", (cid,)),
        "document_reviews": _q("SELECT * FROM document_reviews WHERE case_id=? ORDER BY updated_at DESC", (cid,)),
        "qa_runs": _q("SELECT * FROM qa_runs WHERE case_id=? ORDER BY created_at ASC", (cid,)),
        "qa_metrics": _q("SELECT * FROM qa_metrics WHERE case_id=? ORDER BY created_at ASC", (cid,)),
        "qa_assessments": _q("SELECT * FROM qa_assessments WHERE case_id=? ORDER BY created_at ASC", (cid,)),
        "followups": _q("SELECT * FROM followups WHERE case_id=? ORDER BY created_at ASC", (cid,)),
        "case_scores": _q("SELECT * FROM case_scores WHERE case_id=? ORDER BY created_at DESC", (cid,)),
    }

    mem = io.BytesIO()
    with zipfile.ZipFile(mem, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Add filesystem artifacts
        for p in base_dir.rglob('*'):
            if p.is_file():
                arc = str(p.relative_to(DATA_ROOT))  # <case_id>/...
                zf.write(p, arcname=arc)

        # Add DB dump
        try:
            import json as _json
            zf.writestr(f"{cid}/_db_export.json", _json.dumps(db_blob, ensure_ascii=False, indent=2))
        except Exception:
            pass

    mem.seek(0)
    filename = f"{cid}.zip"
    headers = {"Content-Disposition": f"attachment; filename=\"{filename}\""}
    return StreamingResponse(mem, media_type="application/zip", headers=headers)


@app.get("/cases/{case_id}/export/json")
def export_case_json(case_id: str, request: Request, _auth=Depends(require_role(auth_settings, {"admin", "analyst"}))):
    """Esporta una pratica come JSON (metadati DB + lista files + impronte).

    Pensato per QR code nel PDF. Include anche un link al download ZIP.
    """
    cid = _normalize_practice_id(case_id)
    _ensure_case_exists(cid)
    base_dir = (DATA_ROOT / cid)

    # helper DB
    def _q(sql: str, params: tuple = ( )):
        try:
            df = pd.read_sql_query(sql, con, params=params)
            return df.to_dict(orient="records")
        except Exception:
            return []

    db_blob = {
        "case": (_q("SELECT * FROM cases WHERE case_id=?", (cid,)) or [None])[0],
        "report_reviews": _q("SELECT * FROM report_reviews WHERE case_id=? ORDER BY updated_at DESC", (cid,)),
        "document_reviews": _q("SELECT * FROM document_reviews WHERE case_id=? ORDER BY updated_at DESC", (cid,)),
        "qa_runs": _q("SELECT * FROM qa_runs WHERE case_id=? ORDER BY created_at ASC", (cid,)),
        "qa_metrics": _q("SELECT * FROM qa_metrics WHERE case_id=? ORDER BY created_at ASC", (cid,)),
        "qa_assessments": _q("SELECT * FROM qa_assessments WHERE case_id=? ORDER BY created_at ASC", (cid,)),
        "followups": _q("SELECT * FROM followups WHERE case_id=? ORDER BY created_at ASC", (cid,)),
        "case_scores": _q("SELECT * FROM case_scores WHERE case_id=? ORDER BY created_at DESC", (cid,)),
    }

    # Files list (no contenuto)
    files = []
    try:
        for p in sorted([x for x in base_dir.rglob('*') if x.is_file()], key=lambda x: str(x).lower()):
            st = p.stat()
            files.append({
                "path": str(p.relative_to(DATA_ROOT)),
                "size": int(st.st_size),
                "mtime": int(st.st_mtime),
            })
    except Exception:
        files = []

    # Integrity report (se presente)
    integrity = None
    try:
        ip = (DATA_ROOT / cid / "document_integrity.json")
        if ip.exists():
            integrity = json.loads(ip.read_text(encoding="utf-8", errors="ignore") or "{}")
            if not isinstance(integrity, dict):
                integrity = None
    except Exception:
        integrity = None

    # Public base url for QR
    public_base = (getattr(settings, "public_base_url", "http://localhost:8000") or "http://localhost:8000").rstrip("/")
    zip_url = f"{public_base}/cases/{cid}/export"
    return {
        "ok": True,
        "case_id": cid,
        "download_zip_url": zip_url,
        "export": db_blob,
        "files": files,
        "document_integrity": integrity,
    }

@app.post("/cases/{case_id}/save")
def save_case(case_id: str, payload: SaveCaseRequest = Body(default=SaveCaseRequest())):
    """Marca la pratica come salvata. Utile per riprendere e rieseguire controlli."""
    try:
        case_id = _validate_practice_id(case_id)
    except Exception as e:
        return {"ok": False, "case_id": _normalize_practice_id(case_id), "error": str(e)}
    _ensure_case_exists(case_id)
    status = (payload.status or "Salvata").strip()[:80]
    ts = now_iso()
    con.execute("UPDATE cases SET status=?, updated_at=? WHERE case_id=?", (status, ts, case_id))
    con.commit()
    return {"ok": True, "case_id": case_id, "status": status, "updated_at": ts}

@app.post("/cases/{case_id}/ingest")
def ingest(case_id: str, enrich_web: bool | None = None):
    try:
        case_id = _validate_practice_id(case_id)
    except Exception as e:
        return JSONResponse(status_code=200, content={"ok": False, "case_id": _normalize_practice_id(case_id), "error": str(e)})
    _ensure_case_exists(case_id)
    raw_dir = DATA_ROOT / case_id
    enable_web = settings.web_enrich_enable if enrich_web is None else bool(enrich_web)
    web_cfg = WebEnrichConfig(
        enable=enable_web,
        max_pages=settings.web_enrich_max_pages,
        timeout_sec=settings.web_enrich_timeout_sec,
        respect_robots=settings.web_enrich_respect_robots,
        user_agent=settings.web_enrich_user_agent,
        allow_domains=[d for d in (settings.web_enrich_allow_domains or "").split(",") if d.strip()] or None,
        block_domains=[d for d in (settings.web_enrich_block_domains or "").split(",") if d.strip()] or None,
        serpapi_api_key=settings.serpapi_api_key,
        serpapi_engine=settings.serpapi_engine,
        serpapi_gl=settings.serpapi_gl,
        serpapi_hl=settings.serpapi_hl,
    )
    try:
        rep = ingest_case(
            case_id=case_id,
            raw_dir=raw_dir,
            vs=vs,
            web_cfg=web_cfg,
            bm25_dir=settings.bm25_dir,
            chunk_cfg={
                "child_max_chars": settings.chunk_child_max_chars,
                "child_overlap": settings.chunk_child_overlap,
                "child_min_chars": settings.chunk_child_min_chars,
                "parent_max_chars": settings.chunk_parent_max_chars,
                "parent_overlap": settings.chunk_parent_overlap,
            },
            max_workers=getattr(settings, "ingest_max_workers", 4),
            upsert_batch_size=getattr(settings, "ingest_upsert_batch_size", 1200),
        )
        return {"ok": True, "report": rep}
    except Exception as e:
        # Ritorna SEMPRE JSON (evita crash Streamlit su .json())
        return JSONResponse(status_code=200, content={"ok": False, "error": str(e)[:400]})


async def _factcheck_impl(case_id: str, payload: dict = Body(default={} )):
    """Esegue RAG+metriche su tutte le domande e genera SOLO i Top 10 follow-up (consolidati).

    Con set di 400-500 domande, i follow-up domanda-per-domanda creano rumore.
    Il sistema sintetizza 10 azioni/quesiti prioritari per guidare l'operatore.
    """
    try:
        case_id = _validate_practice_id(case_id)
    except Exception as e:
        return JSONResponse(status_code=200, content={"ok": False, "case_id": _normalize_practice_id(case_id), "error": str(e)})
    _ensure_case_exists(case_id)
    if hasattr(payload, "model_dump"):
        payload_d = payload.model_dump()
    elif isinstance(payload, dict):
        payload_d = payload
    else:
        payload_d = {}
    payload_fast = payload_d.get("fast_mode")
    if payload_fast is None:
        fast_mode = bool(getattr(settings, "factcheck_fast_mode", True))
    else:
        fast_mode = str(payload_fast).lower() in ("1", "true", "yes", "y") if not isinstance(payload_fast, bool) else bool(payload_fast)

    summary_model = settings.ollama_model_small if fast_mode else settings.ollama_model_large

    # ---------------------------------------------------------------------
    # Multi-agent per categoria (P/C/E/O/T) + aggregazione risultati
    # ---------------------------------------------------------------------
    results, requests_catalog, category_summaries = await run_factcheck_multi_agent(
        settings=settings,
        case_id=case_id,
        vs=vs,
        llm_rag=_get_runtime_llm(settings.ollama_model),
        llm_metrics=_get_runtime_llm(settings.ollama_model_small),
        llm_summary=_get_runtime_llm(summary_model),
        weights=payload_d.get("weights"),
    )

    created_followups: list[dict] = []

    ts = now_iso()
    con.execute("UPDATE cases SET status=?, updated_at=? WHERE case_id=?", ("Fact Checking completato", ts, case_id))
    con.commit()

    # Compute and persist overall case score (used by PDF cover)
    case_score = None
    try:
        case_score = compute_case_score(case_id=case_id, con=con)
    except Exception as e:
        case_score = {"ok": False, "error": str(e)[:200]}


    # -----------------------------------------------------------------------------
    # Qualitative multi-agent synthesis (Question Critic + Case Synthesizer)
    # - keeps numeric metrics in DB
    # - generates professional qualitative assessments for the PDF
    # -----------------------------------------------------------------------------
    qualitative = {"ok": False, "error": "not_run"}

    # case metadata (best effort) - also used to generate Top10 followups
    case_meta: dict = {"case_id": case_id}

    try:
        # Load metadata (best effort)
        meta_path = DATA_ROOT / case_id / "case_metadata.json"
        if meta_path.exists():
            try:
                case_meta.update(json.loads(meta_path.read_text(encoding="utf-8", errors="ignore") or "{}"))
            except Exception:
                pass

        # Fallback: customer name from DB
        if not (case_meta.get("customer_name") or "").strip():
            r = con.execute("SELECT customer_name FROM cases WHERE case_id=?", (case_id,)).fetchone()
            if r and r[0]:
                case_meta["customer_name"] = r[0]

        # Build bundles enriched with question metadata
        # Noise-free questionnaire: we intentionally ignore auxiliary columns
        # like required_fields/expected_docs/sources/radar_meta.
        qmeta_df = pd.read_sql_query(
            "SELECT question_id, question_text, category, criticality FROM questions",
            con,
        )
        qmeta = {r["question_id"]: r for r in qmeta_df.to_dict(orient="records")}

        bundles = []
        for r in results:
            qid = r.get("question_id")
            qm = qmeta.get(qid, {}) if qid else {}
            bundles.append(
                build_question_bundle(
                    question_id=qid,
                    question_text=(qm.get("question_text") or r.get("question_text") or ""),
                    category=(qm.get("category") or ""),
                    criticality=float(qm.get("criticality") or 1.0),
                    required_fields=[],
                    rag=r.get("rag") or {},
                    metrics=r.get("metrics") or {},
                )
            )

        # Agent A: question-by-question qualitative assessments (batched + concorrenti)
        qual_batch_size = _bounded_int(
            payload_d.get("qual_batch_size", getattr(settings, "qualitative_batch_size", 20)),
            default=getattr(settings, "qualitative_batch_size", 20),
            minimum=2,
            maximum=80,
        )
        qual_max_concurrency = _bounded_int(
            payload_d.get("qual_max_concurrency", getattr(settings, "qualitative_max_concurrency", 4)),
            default=getattr(settings, "qualitative_max_concurrency", 4),
            minimum=1,
            maximum=16,
        )
        if fast_mode:
            qual_batch_size = max(qual_batch_size, 24)
            qual_max_concurrency = max(qual_max_concurrency, 6)
        qa_by_qid = run_question_assessments_agent(
            llm=_get_runtime_llm(settings.ollama_model_small),
            case_meta=case_meta,
            bundles=bundles,
            batch_size=qual_batch_size,
            max_concurrency=qual_max_concurrency,
        )
        saved_qas = persist_question_assessments(con=con, case_id=case_id, assessments_by_qid=qa_by_qid)

        # Agent B: overall case synthesis (qualitative)
        marker_pos = 0.5
        case_band = ""
        if isinstance(case_score, dict) and case_score.get("ok"):
            try:
                marker_pos = float(case_score.get("case_score") or 0.5)
            except Exception:
                marker_pos = 0.5
            case_band = str(case_score.get("case_band") or "")

        cs = run_case_summary_agent(
            llm=_get_runtime_llm(settings.ollama_model_large),
            case_meta=case_meta,
            case_band=case_band,
            marker_pos=marker_pos,
            question_assessments=list(qa_by_qid.values()),
        )
        # Persist with internal fields needed by the PDF (not displayed as numbers)
        cs_to_store = dict(cs or {})
        cs_to_store["marker_pos"] = float(marker_pos)
        cs_to_store["internal_case_band"] = case_band
        saved_cs = persist_case_summary(con=con, case_id=case_id, summary=cs_to_store)

        qualitative = {"ok": True, "case_summary": saved_cs, "n_question_assessments": len(saved_qas)}
    except Exception as e:
        qualitative = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}

    # -------------------------------------------------------------------------
    # Top 10 follow-ups (consolidati) basati sulle criticita'
    # -------------------------------------------------------------------------
    created_followups = []
    try:
        created_followups = _build_and_store_top10_followups(case_id=case_id, case_meta=case_meta, prefer_deterministic=fast_mode)
    except Exception:
        created_followups = []

    return {
        "ok": True,
        "case_id": case_id,
        "case_score": case_score,
        "questions": len(results),
        "followups": len(created_followups),
        "results": results,
        "followups_list": created_followups,
        "requests": requests_catalog,
        "category_summaries": category_summaries,
        "agents": {
            "mode": "category_multi_agent",
            "max_concurrency": int(getattr(settings, "factcheck_max_concurrency", 4) or 4),
            "summaries_enabled": bool(getattr(settings, "factcheck_category_summary", True)),
            "fast_mode": bool(fast_mode),
            "summary_model": summary_model,
        },
        "qualitative": qualitative,
        "updated_at": ts,
    }



# -----------------------------------------------------------------------------
# Async factcheck jobs (persisted in SQLite + TTL cleanup)
# -----------------------------------------------------------------------------
_FACTCHECK_EXECUTOR = ThreadPoolExecutor(max_workers=max(1, int(getattr(settings, "factcheck_max_concurrency", 4) or 4)))


def _job_cleanup_expired() -> None:
    try:
        ttl = max(300, int(getattr(settings, "factcheck_job_ttl_sec", 86400) or 86400))
        con.execute(
            "DELETE FROM factcheck_jobs WHERE status IN ('DONE','ERROR') AND updated_at < datetime('now', ?)",
            (f"-{ttl} seconds",),
        )
        con.commit()
    except Exception:
        pass


def _job_new(case_id: str) -> str:
    _job_cleanup_expired()
    job_id = uuid.uuid4().hex
    ts = now_iso()
    con.execute(
        "INSERT OR REPLACE INTO factcheck_jobs(job_id, case_id, status, progress, error, result_json, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
        (job_id, case_id, "QUEUED", 0, None, None, ts, ts),
    )
    con.commit()
    return job_id


def _job_set(job_id: str, **fields):
    row = con.execute("SELECT job_id, case_id, status, progress, error, result_json, created_at FROM factcheck_jobs WHERE job_id=?", (job_id,)).fetchone()
    if not row:
        return
    data = {
        "job_id": row[0],
        "case_id": row[1],
        "status": row[2],
        "progress": row[3],
        "error": row[4],
        "result_json": row[5],
        "created_at": row[6],
    }
    data.update(fields or {})
    if "result" in data:
        try:
            data["result_json"] = json.dumps(data.pop("result"), ensure_ascii=False)
        except Exception:
            data["result_json"] = None
    ts = now_iso()
    con.execute(
        "UPDATE factcheck_jobs SET status=?, progress=?, error=?, result_json=?, updated_at=? WHERE job_id=?",
        (data.get("status"), int(data.get("progress") or 0), data.get("error"), data.get("result_json"), ts, job_id),
    )
    con.commit()


def _job_get(job_id: str) -> dict | None:
    row = con.execute(
        "SELECT job_id, case_id, status, progress, error, result_json, created_at, updated_at FROM factcheck_jobs WHERE job_id=?",
        (job_id,),
    ).fetchone()
    if not row:
        return None
    out = {
        "job_id": row[0],
        "case_id": row[1],
        "status": row[2],
        "progress": int(row[3] or 0),
        "error": row[4],
        "result_json": row[5],
        "created_at": row[6],
        "updated_at": row[7],
    }
    return out

@app.post("/cases/{case_id}/factcheck/start")
async def factcheck_start(case_id: str, payload: FactcheckStartRequest = Body(default=FactcheckStartRequest())):
    """Start factcheck as async job; returns immediately with job_id."""
    try:
        case_id = _validate_practice_id(case_id)
    except Exception as e:
        return JSONResponse(status_code=200, content={"ok": False, "case_id": _normalize_practice_id(case_id), "error": str(e)})

    _ensure_case_exists(case_id)
    job_id = _job_new(case_id)
    _job_set(job_id, status="RUNNING", progress=1)
    
    def _runner_sync():
        try:
            # Run heavy pipeline in a dedicated thread to avoid blocking the event loop
            import asyncio as _asyncio
            res = _asyncio.run(_factcheck_impl(case_id=case_id, payload=payload.model_dump()))
            _job_set(job_id, status="DONE", progress=100, result=res)
        except Exception as e:
            _job_set(job_id, status="ERROR", progress=100, error=f"{type(e).__name__}: {str(e)[:400]}")
    
    loop = asyncio.get_running_loop()
    loop.run_in_executor(_FACTCHECK_EXECUTOR, _runner_sync)
    
    return {"ok": True, "case_id": case_id, "job_id": job_id, "status": "RUNNING"}

@app.get("/factcheck/jobs/{job_id}")
def factcheck_job_status(job_id: str):
    j = _job_get(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="job not found")
    return {"ok": True, "job_id": job_id, "case_id": j.get("case_id"), "status": j.get("status"), "progress": j.get("progress", 0), "error": j.get("error")}

@app.get("/factcheck/jobs/{job_id}/result")
def factcheck_job_result(job_id: str):
    j = _job_get(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="job not found")
    if j.get("status") != "DONE":
        raise HTTPException(status_code=409, detail=f"job not done: {j.get('status')}")
    try:
        return json.loads(j.get("result_json") or "{}") or {"ok": False, "error": "empty_result"}
    except Exception:
        return {"ok": False, "error": "invalid_result_json"}


@app.post("/cases/{case_id}/factcheck")
async def factcheck(case_id: str, payload: dict = Body(default={})):
    """Synchronous endpoint (legacy). Prefer /factcheck/start to avoid timeouts."""
    return await _factcheck_impl(case_id=case_id, payload=payload)

@app.get("/cases/{case_id}/followups")
def list_followups(case_id: str, limit: int = 10, include_all: bool = False):
    """Ritorna i follow-up della pratica.

    Per default: SOLO i Top 10 (consolidati) ordinati per criticita'.
    Per ottenere tutti: /followups?include_all=true
    """
    try:
        case_id = _validate_practice_id(case_id)
    except Exception as e:
        return {"ok": False, "case_id": _normalize_practice_id(case_id), "followups": [], "error": str(e)}
    try:
        lim = int(limit or 10)
    except Exception:
        lim = 10
    lim = max(1, min(200, lim))
    if include_all:
        lim = 200

    df = pd.read_sql_query(
        """
        SELECT
          followup_id,
          case_id,
          base_question_id,
          question_text,
          rationale,
          followup_type,
          priority,
          score,
          related_question_ids_json,
          status,
          created_at
        FROM followups
        WHERE case_id=?
        ORDER BY
          COALESCE(score,0) DESC,
          COALESCE(priority,3) ASC,
          created_at DESC
        LIMIT ?
        """,
        con,
        params=(case_id, lim),
    )
    rows = df.to_dict(orient="records")
    for r in rows:
        try:
            r["related_question_ids"] = json.loads(r.get("related_question_ids_json") or "[]")
        except Exception:
            r["related_question_ids"] = []
        r.pop("related_question_ids_json", None)
    return {"ok": True, "case_id": case_id, "followups": rows}


@app.post("/cases/{case_id}/followups/{followup_id}/human_audio")
async def followup_human_audio(case_id: str, followup_id: str, file: UploadFile = File(...), lang: str = "it"):
    try:
        case_id = _validate_practice_id(case_id)
    except Exception as e:
        return JSONResponse(status_code=200, content={"ok": False, "case_id": _normalize_practice_id(case_id), "error": str(e)})
    followup_id = (followup_id or "").strip()
    row = con.execute(
        "SELECT question_text FROM followups WHERE case_id=? AND followup_id=?",
        (case_id, followup_id),
    ).fetchone()
    if not row:
        return JSONResponse(status_code=200, content={"ok": False, "error": "Follow-up non trovato"})

    question_text = row[0]

    raw_dir = DATA_ROOT / case_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    fname = f"followup_{followup_id}_{uuid.uuid4().hex[:6]}_{file.filename}"
    path = raw_dir / fname
    path.write_bytes(await file.read())

    stt = transcribe_audio(path, model_size="base", lang=lang)
    transcript = stt.get("text", "")
    voice = compute_voice_metrics(transcript, stt.get("segments", []), lang=lang)

    human = save_human_answer(case_id=case_id, question_id=followup_id, answer_text=transcript, voice=voice, stt_meta=stt, con=con)
    met = _compute_freeform_metrics(
        case_id=case_id,
        question_id=followup_id,
        question_text=question_text,
        answer_text=transcript,
        voice=voice or {},
        stt=stt or {},
    )
    return {"ok": True, "followup_id": followup_id, "human": human, "stt": stt, "voice": voice, "metrics": met}


@app.post("/cases/{case_id}/followups/{followup_id}/human_text")
def followup_human_text(case_id: str, followup_id: str, payload: dict = Body(...)):
    try:
        case_id = _validate_practice_id(case_id)
    except Exception as e:
        return JSONResponse(status_code=200, content={"ok": False, "case_id": _normalize_practice_id(case_id), "error": str(e)})
    followup_id = (followup_id or "").strip()
    row = con.execute(
        "SELECT question_text FROM followups WHERE case_id=? AND followup_id=?",
        (case_id, followup_id),
    ).fetchone()
    if not row:
        return JSONResponse(status_code=200, content={"ok": False, "error": "Follow-up non trovato"})

    question_text = row[0]
    answer_text = payload.get("answer_text", "")
    voice = payload.get("voice", {}) or {}
    stt = payload.get("stt", {}) or {"engine": "manual"}

    human = save_human_answer(case_id=case_id, question_id=followup_id, answer_text=answer_text, voice=voice, stt_meta=stt, con=con)
    met = _compute_freeform_metrics(
        case_id=case_id,
        question_id=followup_id,
        question_text=question_text,
        answer_text=answer_text,
        voice=voice,
        stt=stt,
    )
    return {"ok": True, "followup_id": followup_id, "human": human, "metrics": met}

@app.get("/questions")
def get_questions():
    # Noise-free questionnaire API: return only the fields that are actually
    # used by the pipeline (question_text is the sole retrieval query).
    df = pd.read_sql_query(
        "SELECT question_id, category, criticality, question_text FROM questions ORDER BY question_id",
        con,
    )
    return {"questions": df.to_dict(orient="records")}

@app.post("/questions/upload")
def upload_questions(payload: dict = Body(...), _auth=Depends(require_role(auth_settings, {"admin"}))):
    questions = payload.get("questions", [])
    return upsert_questions(con, questions)

@app.post("/cases/{case_id}/questions/{question_id}/rag")
def rag_answer(case_id: str, question_id: str, payload: dict = Body(...)):
    question_text = payload.get("question_text","")
    out = run_rag_answer(case_id=case_id, question_id=question_id, question_text=question_text, vs=vs, llm=_get_runtime_llm(), con=con)
    return {"ok": True, "rag": out}

@app.post("/cases/{case_id}/questions/{question_id}/human_text")
def human_text(case_id: str, question_id: str, payload: dict = Body(...)):
    answer_text = payload.get("answer_text","")
    voice = payload.get("voice", {}) or {}
    stt = payload.get("stt", {}) or {"engine":"manual"}
    out = save_human_answer(case_id=case_id, question_id=question_id, answer_text=answer_text, voice=voice, stt_meta=stt, con=con)
    return {"ok": True, "human": out}

@app.post("/cases/{case_id}/questions/{question_id}/human_audio")
async def human_audio(case_id: str, question_id: str, file: UploadFile = File(...), lang: str = "it"):
    raw_dir = DATA_ROOT / case_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    fname = f"answer_{question_id}_{uuid.uuid4().hex[:6]}_{file.filename}"
    path = raw_dir / fname
    path.write_bytes(await file.read())

    # Forziamo la lingua di trascrizione (di default italiano) per maggiore stabilità.
    stt = transcribe_audio(path, model_size="base", lang=lang)
    transcript = stt.get("text","")
    voice = compute_voice_metrics(transcript, stt.get("segments", []), lang=lang)
    out = save_human_answer(case_id=case_id, question_id=question_id, answer_text=transcript, voice=voice, stt_meta=stt, con=con)
    return {"ok": True, "human": out, "stt": stt, "voice": voice}

@app.get("/cases/{case_id}/questions/{question_id}/runs")
def get_runs(case_id: str, question_id: str):
    df = pd.read_sql_query("SELECT * FROM qa_runs WHERE case_id=? AND question_id=? ORDER BY created_at DESC", con, params=(case_id, question_id))
    rows = df.to_dict(orient="records")
    for r in rows:
        r["evidence"] = json.loads(r.get("evidence_json") or "{}")
        r.pop("evidence_json", None)
    return {"runs": rows}

@app.get("/cases/{case_id}/debug/assessments")
def debug_case_assessments(case_id: str):
    """Ritorna le valutazioni qualitative (qa_assessments) più recenti per ogni domanda.

    Utile per testing: capire cosa hanno prodotto gli agenti qualitativi, senza generare il PDF.
    """
    df = pd.read_sql_query(
        "SELECT * FROM qa_assessments WHERE case_id=? ORDER BY created_at DESC",
        con, params=(case_id,)
    )
    rows = df.to_dict(orient="records")
    out = []
    seen = set()
    for r in rows:
        qid = r.get('question_id')
        if qid in seen:
            continue
        seen.add(qid)
        r['assessment'] = json.loads(r.get('assessment_json') or '{}')
        r.pop('assessment_json', None)
        out.append(r)
    return {"assessments": out}


@app.get("/cases/{case_id}/debug/questions/{question_id}/assessment")
def debug_question_assessment(case_id: str, question_id: str):
    df = pd.read_sql_query(
        "SELECT * FROM qa_assessments WHERE case_id=? AND question_id=? ORDER BY created_at DESC LIMIT 1",
        con, params=(case_id, question_id)
    )
    if len(df)==0:
        return {"ok": True, "assessment": None}
    r = df.to_dict(orient="records")[0]
    r['assessment'] = json.loads(r.get('assessment_json') or '{}')
    r.pop('assessment_json', None)
    return {"ok": True, "assessment": r}


@app.get("/cases/{case_id}/debug/summary")
def debug_case_summary(case_id: str):
    df = pd.read_sql_query(
        "SELECT * FROM case_summaries WHERE case_id=? ORDER BY created_at DESC LIMIT 1",
        con, params=(case_id,)
    )
    if len(df)==0:
        return {"ok": True, "summary": None}
    r = df.to_dict(orient="records")[0]
    r['summary'] = json.loads(r.get('summary_json') or '{}')
    r.pop('summary_json', None)
    return {"ok": True, "summary": r}


@app.get("/cases/{case_id}/debug/report/artifacts")
def debug_report_artifacts(case_id: str):
    art = (DATA_ROOT / case_id / 'report_artifacts' / 'latest.json')
    if not art.exists():
        return {"ok": True, "artifacts": None}
    try:
        data = json.loads(art.read_text(encoding='utf-8', errors='ignore') or '{}')
    except Exception:
        data = {}
    return {"ok": True, "artifacts": data}


@app.get("/cases/{case_id}/debug/report/sections/{kind}")
def debug_report_sections(case_id: str, kind: str):
    """kind: raw | rewritten | final"""
    kind = (kind or '').strip().lower()
    if kind not in ('raw','rewritten','final'):
        raise HTTPException(status_code=400, detail='kind must be raw|rewritten|final')
    art = (DATA_ROOT / case_id / 'report_artifacts' / 'latest.json')
    if not art.exists():
        return {"ok": True, "sections": {}}
    try:
        data = json.loads(art.read_text(encoding='utf-8', errors='ignore') or '{}')
    except Exception:
        data = {}
    secs = data.get(kind) or {}
    if not isinstance(secs, dict):
        secs = {}
    return {"ok": True, "sections": secs}


@app.post("/cases/{case_id}/questions/{question_id}/metrics")
def metrics(case_id: str, question_id: str, payload: dict = Body(default={})):
    out = compute_question_metrics(case_id=case_id, question_id=question_id, llm=_get_runtime_llm(), con=con, weights=payload.get("weights"))
    return {"ok": True, "metrics": out}

@app.get("/cases/{case_id}/metrics")
def get_case_metrics(case_id: str):
    df = pd.read_sql_query("SELECT * FROM qa_metrics WHERE case_id=? ORDER BY created_at DESC", con, params=(case_id,))
    return {"metrics": df.to_dict(orient="records")}

@app.post("/cases/{case_id}/score")
def score_case(case_id: str):
    return compute_case_score(case_id=case_id, con=con)

@app.get("/cases/{case_id}/scores")
def get_scores(case_id: str):
    df = pd.read_sql_query("SELECT * FROM case_scores WHERE case_id=? ORDER BY created_at DESC", con, params=(case_id,))
    rows = df.to_dict(orient="records")
    for r in rows:
        r["drivers"] = json.loads(r.get("drivers_json") or "{}")
        r.pop("drivers_json", None)
    return {"scores": rows}


@app.get("/cases/{case_id}/report/pdf")
def case_report_pdf(case_id: str, bank_name: str | None = None, _auth=Depends(require_role(auth_settings, {"admin", "analyst"}))):
    """Genera un report PDF (retrieval-grounded) per il caso.

    Nota: in caso di errore ritorna JSON {ok:false,...} (status 200) per non far crashare Streamlit.
    """
    try:
        case_id = _validate_practice_id(case_id)
        _ensure_case_exists(case_id)
        path = build_case_pdf_report(case_id=case_id, con=con, data_root=DATA_ROOT, bank_name=bank_name, llm=_get_runtime_llm(settings.ollama_model_large))
        return FileResponse(path, media_type="application/pdf", filename=path.name)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        # Log completo in console per debug (Docker logs)
        print("\n[PDF_REPORT_ERROR] case_id=", case_id, " bank_name=", bank_name)
        print(tb)
        return JSONResponse(status_code=200, content={"ok": False, "error": str(e)[:400], "trace": tb[-2000:]})

@app.post("/feedback")
def feedback(payload: dict = Body(...)):
    fb_id = f"FB_{uuid.uuid4().hex[:10]}"
    ts = now_iso()
    con.execute(
        "INSERT INTO feedback(feedback_id, case_id, question_id, target, vote, comment, created_at) VALUES (?,?,?,?,?,?,?)",
        (fb_id, payload.get("case_id"), payload.get("question_id"), payload.get("target","composite"), int(payload.get("vote",0)), payload.get("comment",""), ts)
    )
    con.commit()
    return {"ok": True, "feedback_id": fb_id, "created_at": ts}

@app.get("/feedback")
def list_feedback(case_id: str | None = None):
    if case_id:
        df = pd.read_sql_query("SELECT * FROM feedback WHERE case_id=? ORDER BY created_at DESC", con, params=(case_id,))
    else:
        df = pd.read_sql_query("SELECT * FROM feedback ORDER BY created_at DESC", con)
    return {"feedback": df.to_dict(orient="records")}

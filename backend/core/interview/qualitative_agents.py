from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from backend.core.audit.db import now_iso


def _clip01(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except Exception:
        v = float(default)
    return max(0.0, min(1.0, v))


def _clean(s: str) -> str:
    s = (s or "").replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _clip_text(s: str, max_chars: int) -> str:
    s = _clean(s)
    if len(s) <= max_chars:
        return s
    return s[: max(0, max_chars - 1)].rstrip() + "…"


def _chunks(items: List[Any], n: int) -> List[List[Any]]:
    if n <= 0:
        return [items]
    return [items[i : i + n] for i in range(0, len(items), n)]


_NUM_RE = re.compile(r"(?<![\w/])\d{1,3}(?:[\d.,]{0,12}\d)?%?(?![\w/])")


def numeric_grounding(answer: str, evidence_text: str) -> float:
    """Heuristic [0,1]: how many numeric tokens in answer appear in evidence.

    Purpose: support internal decisioning (never displayed).
    """

    ans = (answer or "").strip()
    ev = (evidence_text or "").strip()
    if not ans or not ev:
        return 0.0

    nums = [m.group(0) for m in _NUM_RE.finditer(ans)]
    if not nums:
        return 1.0  # no numeric claims -> no numeric risk

    ev_norm = ev.replace(" ", "")
    hits = 0
    for n in nums[:40]:
        if n.replace(" ", "") in ev_norm:
            hits += 1
    return max(0.0, min(1.0, hits / max(1, len(nums[:40]))))


def _strip_metric_leakage(text: str) -> str:
    """Remove accidental mentions of internal metrics from LLM outputs."""
    t = text or ""
    # Remove common metric words if used as labels; keep business numbers.
    t = re.sub(r"\b(doc[_\s-]?score|punteggio|score|retrieval[_\s-]?quality|faithfulness|completeness|coherence|contradiction)\b\s*[:=]?\s*[0-9.,]+\b", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t).strip()
    return t


@dataclass
class QuestionBundle:
    question_id: str
    question_text: str
    category: str
    criticality: float
    required_fields: List[str]
    rag_answer: str
    citations: List[Dict[str, Any]]
    contexts: List[Dict[str, Any]]
    metrics: Dict[str, Any]


def build_question_bundle(*, question_id: str, question_text: str, category: str, criticality: float, required_fields: List[str], rag: Dict[str, Any], metrics: Dict[str, Any]) -> QuestionBundle:
    return QuestionBundle(
        question_id=str(question_id),
        question_text=_clean(question_text),
        category=_clean(category),
        criticality=float(criticality or 1.0),
        required_fields=[_clean(x) for x in (required_fields or []) if _clean(str(x))],
        rag_answer=_clean((rag or {}).get("answer", "")),
        citations=[c for c in ((rag or {}).get("citations") or []) if isinstance(c, dict)],
        contexts=[c for c in ((rag or {}).get("contexts") or []) if isinstance(c, dict)],
        metrics=metrics or {},
    )


def _signals_for_bundle(b: QuestionBundle) -> Dict[str, Any]:
    met = b.metrics or {}

    # Extract numeric signals (internal).
    doc_score01 = _clip01(met.get("doc_score_01"), 0.0)
    doc_score10 = met.get("doc_score_1_10")
    rq = _clip01(met.get("rag_retrieval_quality"), 0.0)
    contr = _clip01(met.get("contradiction_score"), 0.0)
    cq = _clip01(met.get("doc_citation_quality"), 0.0)
    sd = _clip01(met.get("doc_source_diversity"), 0.0)

    # Noise-free policy: do NOT propagate or display "missing_fields" derived
    # from questionnaire metadata. Document gaps must be inferred only from
    # missing/weak evidence (citations, retrieval quality), not from template
    # fields.
    missing_fields: List[str] = []

    # Evidence text for numeric grounding.
    ev_text = "\n".join([_clean(c.get("text", "")) for c in (b.contexts or []) if isinstance(c, dict)])
    num_ground = float(numeric_grounding(b.rag_answer, ev_text))

    # Simple categorical bands to help the LLM (avoid raw numbers in output).
    def band01(x: float) -> str:
        if x >= 0.75:
            return "alto"
        if x >= 0.45:
            return "medio"
        if x > 0.0:
            return "basso"
        return "assente"

    signals = {
        "doc_score_01": float(doc_score01),
        "doc_score_1_10": int(doc_score10) if isinstance(doc_score10, int) or (isinstance(doc_score10, float) and float(doc_score10).is_integer()) else None,
        "retrieval_quality": float(rq),
        "citation_quality": float(cq),
        "source_diversity": float(sd),
        "contradiction": float(contr),
        "numeric_grounding": float(num_ground),
        "missing_fields": missing_fields,
        "bands": {
            "support": band01(doc_score01),
            "retrieval": band01(rq),
            "citations": band01(cq),
            "contradiction": "alto" if contr >= 0.55 else ("medio" if contr >= 0.30 else "basso"),
            "numeric_grounding": band01(num_ground),
        },
    }

    # Keep everything internal; output JSON should not show these numbers.
    return signals


def _evidence_digest(b: QuestionBundle, max_passages: int = 5, max_chars: int = 420) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for c in (b.contexts or [])[:max_passages]:
        if not isinstance(c, dict):
            continue
        out.append(
            {
                "source": _clean(str(c.get("source_id") or "")),
                "location": _clean(str(c.get("location") or "")),
                "excerpt": _clip_text(str(c.get("text") or ""), max_chars),
                "url": _clean(str(c.get("url") or "")),
            }
        )
    return out


def build_question_assessment_prompt(case_meta: Dict[str, Any], bundles: List[QuestionBundle]) -> str:
    """Prompt for the 'Question Critic' agent.

    Output: JSON with key `question_assessments`.
    """

    schema = {
        "question_assessments": [
            {
                "question_id": "Q1",
                "conformity": "Conforme | Parzialmente conforme | Non conforme | Non valutabile",
                "risk_level": "Basso | Medio | Alto | Critico",
                "interview_priority": "Ordinaria | Alta | Urgente",
                "critical_observations": ["..."],
                "interview_questions": ["..."],
                "document_requests": ["..."],
                "doc_quality_comment": "...",
                "evidence_sources": [{"source": "file.ext", "location": "..."}],
                "notes": ""
            }
        ]
    }

    items = []
    for b in bundles:
        sig = _signals_for_bundle(b)
        items.append(
            {
                "question_id": b.question_id,
                "category": b.category,
                "criticality": b.criticality,
                "question_text": b.question_text,
                "required_fields": b.required_fields,
                "rag_answer": _clip_text(b.rag_answer, 900),
                "evidence": _evidence_digest(b, max_passages=5, max_chars=420),
                "internal_signals": sig,
            }
        )

    payload = {
        "case": {
            "case_id": _clean(str(case_meta.get("case_id") or "")),
            "customer_name": _clean(str(case_meta.get("customer_name") or "")),
            "practice_date": _clean(str(case_meta.get("practice_date") or "")),
            "officer_name": _clean(str(case_meta.get("officer_name") or "")),
        },
        "questions": items,
    }

    return (
        "Sei un Ispettore AML e Auditor ISO (stile molto formale, prudente e basato su evidenze).\n"
        "Devi produrre una valutazione qualitativa per ciascuna domanda sulla base di:\n"
        "- risposta RAG (documenti caricati)\n"
        "- estratti di evidenza (con nome file e posizione)\n"
        "- segnali interni quantitativi (NON DEVONO emergere nel testo finale)\n\n"
        "Regole operative (OBBLIGATORIE):\n"
        "1) Non inventare: se manca evidenza, dichiaralo e chiedi integrazioni.\n"
        "2) Non riportare MAI punteggi, valori numerici di metriche, label tecniche (es. doc_score, retrieval_quality, ecc.).\n"
        "3) Scrivi in italiano formale, stile audit: Conformità/Non Conformità, Evidenze, Rilievi, Azioni richieste.\n"
        "4) Le domande più critiche devono produrre rilievi più severi e priorità colloquio più alta.\n"
        "5) Output SOLO JSON, aderente allo schema.\n\n"
        "Schema di output (JSON):\n"
        f"{json.dumps(schema, ensure_ascii=False)}\n\n"
        "Dati di input (JSON):\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


def _normalize_assessment_item(x: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    out["question_id"] = _clean(str(x.get("question_id") or ""))

    def pick(v: Any, allowed: List[str], fallback: str) -> str:
        s = _clean(str(v or ""))
        for a in allowed:
            if s.lower() == a.lower():
                return a
        # soft match
        for a in allowed:
            if a.lower() in s.lower():
                return a
        return fallback

    out["conformity"] = pick(x.get("conformity"), ["Conforme", "Parzialmente conforme", "Non conforme", "Non valutabile"], "Non valutabile")
    out["risk_level"] = pick(x.get("risk_level"), ["Basso", "Medio", "Alto", "Critico"], "Medio")
    out["interview_priority"] = pick(x.get("interview_priority"), ["Ordinaria", "Alta", "Urgente"], "Alta" if out["risk_level"] in ("Alto", "Critico") else "Ordinaria")

    def list_clean(v: Any, max_n: int) -> List[str]:
        if not isinstance(v, list):
            return []
        outl: List[str] = []
        for it in v:
            s = _strip_metric_leakage(_clean(str(it)))
            if s:
                outl.append(_clip_text(s, 240))
            if len(outl) >= max_n:
                break
        return outl

    out["critical_observations"] = list_clean(x.get("critical_observations"), 8)
    out["interview_questions"] = list_clean(x.get("interview_questions"), 8)
    out["document_requests"] = list_clean(x.get("document_requests"), 8)

    dqc = _strip_metric_leakage(_clean(str(x.get("doc_quality_comment") or x.get("retrieval_comment") or x.get("doc_comment") or "")))
    out["doc_quality_comment"] = _clip_text(dqc, 420) if dqc else ""

    evs: List[Dict[str, Any]] = []
    if isinstance(x.get("evidence_sources"), list):
        for e in x.get("evidence_sources")[:10]:
            if not isinstance(e, dict):
                continue
            src = _clean(str(e.get("source") or ""))
            loc = _clean(str(e.get("location") or ""))
            if src or loc:
                evs.append({"source": src, "location": loc})
    out["evidence_sources"] = evs

    out["notes"] = _clip_text(_strip_metric_leakage(_clean(str(x.get("notes") or ""))), 360)

    return out


def run_question_assessments_agent(
    *,
    llm,
    case_meta: Dict[str, Any],
    bundles: List[QuestionBundle],
    batch_size: int = 10,
    max_concurrency: int = 1,
) -> Dict[str, Dict[str, Any]]:
    """Runs the Question Critic agent in batches and returns a mapping by question_id."""

    out_map: Dict[str, Dict[str, Any]] = {}
    batches = _chunks(bundles, max(1, int(batch_size or 10)))

    def _process_batch(batch: List[QuestionBundle]) -> Dict[str, Dict[str, Any]]:
        local: Dict[str, Dict[str, Any]] = {}
        prompt = build_question_assessment_prompt(case_meta, batch)
        raw = llm.generate_json(prompt) or {}

        arr = None
        if isinstance(raw, dict):
            if isinstance(raw.get("question_assessments"), list):
                arr = raw.get("question_assessments")
            elif isinstance(raw.get("assessments"), list):
                arr = raw.get("assessments")
        if arr is None and isinstance(raw, list):
            arr = raw

        if not isinstance(arr, list):
            arr = []

        for it in arr:
            if not isinstance(it, dict):
                continue
            norm = _normalize_assessment_item(it)
            qid = norm.get("question_id")
            if qid:
                local[qid] = norm

        for b in batch:
            if b.question_id not in local:
                local[b.question_id] = {
                    "question_id": b.question_id,
                    "conformity": "Non valutabile",
                    "risk_level": "Medio",
                    "interview_priority": "Alta",
                    "critical_observations": ["Valutazione automatica incompleta; richiede revisione manuale."],
                    "interview_questions": [],
                    "document_requests": [],
                    "evidence_sources": [],
                    "notes": "",
                }
        return local

    workers = max(1, int(max_concurrency or 1))
    if workers <= 1 or len(batches) <= 1:
        for b in batches:
            out_map.update(_process_batch(b))
        return out_map

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_process_batch, b): b for b in batches}
        for fut in as_completed(futs):
            batch = futs[fut]
            try:
                out_map.update(fut.result())
            except Exception:
                for it in batch:
                    out_map[it.question_id] = {
                        "question_id": it.question_id,
                        "conformity": "Non valutabile",
                        "risk_level": "Medio",
                        "interview_priority": "Alta",
                        "critical_observations": ["Valutazione automatica non disponibile; richiede revisione manuale."],
                        "interview_questions": [],
                        "document_requests": [],
                        "evidence_sources": [],
                        "notes": "",
                    }

    return out_map


def build_case_summary_prompt(case_meta: Dict[str, Any], *, case_band: str, marker_pos: float, question_assessments: List[Dict[str, Any]]) -> str:
    schema = {
        "case_summary": {
            "overall_opinion": "Adeguato | Adeguato con riserve | Critico",
            "executive_summary": "...",
            "key_strengths": ["..."],
            "key_weaknesses": ["..."],
            "interview_focus": ["..."],
            "priority_points": ["..."],
            "recommended_next_steps": ["..."],
            "documentary_gaps": ["..."],
            "fraud_red_flags": ["..."],
            "controls_to_verify": ["..."],
        }
    }

    # Provide a compact input to stay within context.
    compact = []
    for qa in question_assessments[:60]:
        compact.append(
            {
                "question_id": qa.get("question_id"),
                "conformity": qa.get("conformity"),
                "risk_level": qa.get("risk_level"),
                "interview_priority": qa.get("interview_priority"),
                "critical_observations": (qa.get("critical_observations") or [])[:3],
                "interview_questions": (qa.get("interview_questions") or [])[:3],
            }
        )

    payload = {
        "case": {
            "case_id": _clean(str(case_meta.get("case_id") or "")),
            "customer_name": _clean(str(case_meta.get("customer_name") or "")),
            "practice_date": _clean(str(case_meta.get("practice_date") or "")),
            "officer_name": _clean(str(case_meta.get("officer_name") or "")),
            "internal_band": _clean(str(case_band or "")),
            "internal_marker_pos": float(_clip01(marker_pos)),
        },
        "question_assessments": compact,
    }

    return (
        "Sei un Ispettore AML e Auditor ISO. Devi redigere una SINTESI ISPETTIVA complessiva del caso, molto approfondita e operativa, "
        "basata sulle valutazioni domanda-per-domanda.\n\n"
        "Regole (OBBLIGATORIE):\n"
        "1) Stile formale bancario/AML + struttura audit ISO (Conformità/Non Conformità, evidenze, rilievi, azioni).\n"
        "2) Non riportare MAI punteggi o metriche numeriche interne (incluse bande o marker): usale solo per guidare la severità.\n"
        "3) L'output deve essere utile alla pianificazione del colloquio (domande e perplessità).\n"
        "4) Output SOLO JSON aderente allo schema.\n\n"
        "Schema di output (JSON):\n"
        f"{json.dumps(schema, ensure_ascii=False)}\n\n"
        "Dati di input (JSON):\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


def _normalize_case_summary(x: Dict[str, Any]) -> Dict[str, Any]:
    cs = x.get("case_summary") if isinstance(x, dict) else None
    if not isinstance(cs, dict):
        cs = {}

    def pick(v: Any, allowed: List[str], fallback: str) -> str:
        s = _clean(str(v or ""))
        for a in allowed:
            if s.lower() == a.lower():
                return a
        for a in allowed:
            if a.lower() in s.lower():
                return a
        return fallback

    out: Dict[str, Any] = {}
    out["overall_opinion"] = pick(cs.get("overall_opinion"), ["Adeguato", "Adeguato con riserve", "Critico"], "Adeguato con riserve")
    out["executive_summary"] = _clip_text(_strip_metric_leakage(_clean(str(cs.get("executive_summary") or ""))), 1800)

    def list_clean(v: Any, max_n: int) -> List[str]:
        if not isinstance(v, list):
            return []
        outl: List[str] = []
        for it in v:
            s = _clip_text(_strip_metric_leakage(_clean(str(it))), 260)
            if s:
                outl.append(s)
            if len(outl) >= max_n:
                break
        return outl

    out["key_strengths"] = list_clean(cs.get("key_strengths"), 8)
    out["key_weaknesses"] = list_clean(cs.get("key_weaknesses"), 10)
    out["interview_focus"] = list_clean(cs.get("interview_focus"), 12)
    out["priority_points"] = list_clean(cs.get("priority_points"), 12)
    out["recommended_next_steps"] = list_clean(cs.get("recommended_next_steps"), 10)

    return out


def run_case_summary_agent(*, llm, case_meta: Dict[str, Any], case_band: str, marker_pos: float, question_assessments: List[Dict[str, Any]]) -> Dict[str, Any]:
    prompt = build_case_summary_prompt(case_meta, case_band=case_band, marker_pos=marker_pos, question_assessments=question_assessments)
    raw = llm.generate_json(prompt) or {}
    if not isinstance(raw, dict):
        return {
            "overall_opinion": "Adeguato con riserve",
            "executive_summary": "Sintesi automatica non disponibile; richiede revisione manuale.",
            "key_strengths": [],
            "key_weaknesses": [],
            "interview_focus": [],
            "priority_points": [],
            "recommended_next_steps": [],
        }
    return _normalize_case_summary(raw)


def persist_question_assessments(*, con, case_id: str, assessments_by_qid: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    saved: List[Dict[str, Any]] = []
    ts = now_iso()
    for qid, a in assessments_by_qid.items():
        aid = f"AS_{uuid.uuid4().hex[:10]}"
        con.execute(
            "INSERT OR REPLACE INTO qa_assessments(assessment_id, case_id, question_id, conformity, risk_level, interview_priority, assessment_json, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (
                aid,
                case_id,
                qid,
                a.get("conformity"),
                a.get("risk_level"),
                a.get("interview_priority"),
                json.dumps(a, ensure_ascii=False),
                ts,
            ),
        )
        saved.append({"assessment_id": aid, "question_id": qid, **a, "created_at": ts})
    con.commit()
    return saved


def persist_case_summary(*, con, case_id: str, summary: Dict[str, Any]) -> Dict[str, Any]:
    sid = f"SUM_{uuid.uuid4().hex[:10]}"
    ts = now_iso()
    con.execute(
        "INSERT OR REPLACE INTO case_summaries(summary_id, case_id, overall_opinion, summary_json, created_at) VALUES (?,?,?,?,?)",
        (sid, case_id, summary.get("overall_opinion"), json.dumps(summary, ensure_ascii=False), ts),
    )
    con.commit()
    return {"summary_id": sid, "case_id": case_id, **summary, "created_at": ts}

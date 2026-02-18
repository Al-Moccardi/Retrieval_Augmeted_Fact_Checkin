from __future__ import annotations

import asyncio
import json
import threading
import uuid
from collections import defaultdict
from typing import Any, Dict, List, Tuple

from backend.core.audit.db import connect
from backend.core.config.settings import Settings
from backend.core.factcheck.agents import CategoryAgent, build_request_card, get_profile
from backend.core.factcheck.models import QuestionRow, parse_question_row
from backend.core.interview.metrics import groundedness_lexical, retrieval_quality_from_distances
from backend.core.interview.service import compute_question_metrics_from_payload
from backend.core.audit.db import now_iso


def _truncate(s: str, n: int) -> str:
    s = (s or "").replace("\u00a0", " ").strip()
    if len(s) <= n:
        return s
    return s[:n] + "…"


def _extractive_fallback_answer(contexts: List[Dict[str, Any]], max_chars: int = 420) -> str:
    """Fallback estrattivo quando l'LLM non produce una risposta utile."""
    for c in (contexts or []):
        txt = (c.get("text") or "").strip()
        if not txt:
            continue
        txt = txt.replace("\n", " ").strip()
        if len(txt) > max_chars:
            txt = txt[:max_chars].rstrip() + "…"
        return f"Dalle evidenze disponibili: {txt}"
    return "Non risultano evidenze sufficienti nei documenti disponibili per rispondere in modo affidabile. Richiedere documentazione integrativa mirata."


def _contexts_from_query_many(qr: Dict[str, Any], idx: int) -> Tuple[List[Dict[str, Any]], List[float]]:
    docs_all = qr.get("documents") or []
    metas_all = qr.get("metadatas") or []
    dists_all = qr.get("distances") or []
    docs = docs_all[idx] if idx < len(docs_all) else []
    metas = metas_all[idx] if idx < len(metas_all) else []
    dists = dists_all[idx] if idx < len(dists_all) else []
    contexts: List[Dict[str, Any]] = []
    distances: List[float] = []
    for d, m, dist in zip(docs, metas, dists):
        if not d:
            continue
        meta = m or {}
        contexts.append(
            {
                "source_id": meta.get("source_id", "unknown"),
                "location": meta.get("location"),
                "text": d,
            }
        )
        try:
            distances.append(float(dist))
        except Exception:
            pass
    return contexts, distances


def _sanitize_citations(citations: Any, contexts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    allowed = {(c.get("source_id"), c.get("location")) for c in (contexts or [])}
    out: List[Dict[str, Any]] = []
    if isinstance(citations, dict):
        citations = citations.get("citations") or citations.get("items") or []
    if not isinstance(citations, list):
        citations = []
    for cit in citations:
        if not isinstance(cit, dict):
            continue
        sid = cit.get("source_id")
        loc = cit.get("location")
        if (sid, loc) in allowed:
            c2 = {"source_id": sid, "location": loc}
            if cit.get("quote"):
                c2["quote"] = _truncate(str(cit.get("quote") or ""), 240)
            out.append(c2)
        if len(out) >= 4:
            break
    if not out and contexts:
        c0 = contexts[0]
        out.append({"source_id": c0.get("source_id"), "location": c0.get("location")})
    return out


def _build_batch_prompt(*, agent: CategoryAgent, case_id: str, items: List[Dict[str, Any]]) -> str:
    schema = {
        "items": [
            {
                "question_id": "string",
                "answer": "string",
                "citations": [{"source_id": "string", "location": "string", "quote": "string"}],
                "confidence": 0.0,
                "doc_eval": {
                    "faithfulness": 0.0,
                    "completeness": 0.0,
                    "coherence": 0.0,
                    "contradiction": 0.0,
                    "missing_fields": ["..."]
                },
                "followups": ["..."]
            }
        ]
    }
    payload = {
        "case_id": case_id,
        "agent": {
            "code": agent.profile.code,
            "name": agent.profile.name,
            "focus": agent.profile.focus,
            "style": agent.profile.style,
            "checklist": agent.profile.checklist,
        },
        "items": items,
    }
    return (
        "Sei un funzionario bancario che svolge fact-checking basato SOLO sulle evidenze fornite.\n"
        "Regole: \n"
        "- Rispondi in italiano, tono professionale e prudente.\n"
        "- NON inventare: se manca evidenza, dichiaralo e proponi follow-up mirati.\n"
        "- Le citazioni DEVONO riferirsi a source_id/location presenti nelle evidenze dell'item.\n"
        "- doc_eval: valori 0..1. contradiction 0..1 (1=molto contraddittorio).\n"
        "- Output SOLO JSON conforme allo schema.\n\n"
        f"Schema: {json.dumps(schema, ensure_ascii=False)}\n\n"
        f"Input: {json.dumps(payload, ensure_ascii=False)}"
    )


class _ThreadSafeVectorStore:
    """Wrapper thread-safe per Chroma.

    Chroma tende a funzionare bene anche in multi-thread, ma per evitare edge-case
    (race su collezioni/persistenza) serializziamo query/get.
    """

    def __init__(self, inner, lock: threading.Lock, *, read_lock: bool = False):
        self._inner = inner
        self._lock = lock
        self._read_lock = bool(read_lock)

    def upsert(self, *a, **k):
        with self._lock:
            return self._inner.upsert(*a, **k)

    def query(self, *a, **k):
        if self._read_lock:
            with self._lock:
                return self._inner.query(*a, **k)
        return self._inner.query(*a, **k)

    def query_many(self, *a, **k):
        if self._read_lock:
            with self._lock:
                return self._inner.query_many(*a, **k)
        return self._inner.query_many(*a, **k)

    def get(self, *a, **k):
        if self._read_lock:
            with self._lock:
                return self._inner.get(*a, **k)
        return self._inner.get(*a, **k)


def _db_connect(settings: Settings):
    """Connessione dedicata (thread-safe) per task concorrenti."""
    con = connect(settings.audit_db_path)
    try:
        con.execute("PRAGMA busy_timeout=8000;")
        con.execute("PRAGMA synchronous=NORMAL;")
    except Exception:
        pass
    return con


def _load_questions(con) -> List[QuestionRow]:
    cur = con.execute(
        "SELECT question_id, category, criticality, question_text, required_fields_json, sources_json, radar_meta_json "
        "FROM questions ORDER BY question_id"
    )
    cols = [c[0] for c in cur.description]
    rows: List[QuestionRow] = []
    for r in cur.fetchall():
        rec = dict(zip(cols, r))
        q = parse_question_row(rec)
        if q.question_id:
            rows.append(q)
    return rows


def _support_band(score_1_10: Any) -> str:
    try:
        s = int(score_1_10)
    except Exception:
        return "non valutabile"
    if s >= 8:
        return "alto"
    if s >= 6:
        return "medio"
    return "basso"


def _risk_hotspot(metrics: Dict[str, Any]) -> List[str]:
    """Euristiche non numeriche per riassunti categoria (mai esposte come metriche)."""
    out: List[str] = []
    band = _support_band(metrics.get("doc_score_1_10"))
    if band == "basso":
        out.append("supporto documentale debole")
    try:
        contr = float(metrics.get("contradiction_score") or 0.0)
        if contr >= 0.35:
            out.append("possibili contraddizioni")
    except Exception:
        pass
    de = metrics.get("doc_eval")
    if isinstance(de, dict) and isinstance(de.get("missing_fields"), list) and de.get("missing_fields"):
        out.append("campi richiesti mancanti")
    return out


def _category_summary_prompt(*, profile, case_id: str, items: List[Dict[str, Any]]) -> str:
    schema = {
        "category": profile["name"],
        "summary": "string (max 900 chars)",
        "top_actions": ["..."],
        "hotspots": ["..."],
    }
    payload = {
        "case_id": case_id,
        "category": profile,
        "items": items,
    }
    return (
        "Sei un responsabile di due diligence bancaria. Devi produrre un riassunto operativo per una singola categoria.\n"
        "Regole:\n"
        "- Basati SOLO sugli input forniti (non usare conoscenza esterna).\n"
        "- Stile: professionale, prudente, orientato ad azioni.\n"
        "- NON riportare punteggi o metriche numeriche. Usa solo descrizioni qualitative (es. 'supporto debole').\n"
        "- Output SOLO JSON conforme allo schema.\n\n"
        f"Schema: {json.dumps(schema, ensure_ascii=False)}\n\n"
        f"Input: {json.dumps(payload, ensure_ascii=False)}"
    )


def _summarize_category_sync(*, llm, case_id: str, agent: CategoryAgent, results: List[Dict[str, Any]]) -> Dict[str, Any]:
    # costruiamo digest piccolo e non numerico
    digest: List[Dict[str, Any]] = []
    for r in results[:60]:
        m = r.get("metrics") or {}
        req = r.get("request") or {}
        digest.append(
            {
                "question_id": r.get("question_id"),
                "title": req.get("title") or "",
                "objective": req.get("objective") or "",
                "criticality": float(r.get("criticality") or 1.0),
                "support_band": _support_band(m.get("doc_score_1_10")),
                "signals": _risk_hotspot(m),
                "missing": (m.get("doc_eval") or {}).get("missing_fields") if isinstance(m.get("doc_eval"), dict) else [],
            }
        )

    # ordina per criticità e supporto
    digest.sort(key=lambda x: (-float(x.get("criticality") or 1.0), x.get("support_band") != "basso"))
    digest = digest[:30]

    prompt = _category_summary_prompt(
        profile={"code": agent.profile.code, "name": agent.profile.name, "focus": agent.profile.focus, "checklist": agent.profile.checklist},
        case_id=case_id,
        items=digest,
    )
    out = llm.generate_json(prompt) or {}
    # normalizzazione molto difensiva
    return {
        "code": agent.profile.code,
        "name": agent.profile.name,
        "focus": agent.profile.focus,
        "summary": str(out.get("summary") or "").strip()[:1200],
        "top_actions": [str(x).strip() for x in (out.get("top_actions") or []) if str(x).strip()][:8],
        "hotspots": [str(x).strip() for x in (out.get("hotspots") or []) if str(x).strip()][:8],
    }


def _process_one_sync(
    *,
    settings: Settings,
    case_id: str,
    q: QuestionRow,
    agent: CategoryAgent,
    vs,
    llm_rag,
    llm_metrics,
    weights: Dict[str, Any] | None,
) -> Dict[str, Any]:
    """Pipeline sincrona per una singola domanda (fallback).

    Nota: nella versione batch, preferiamo _process_batch_sync. Manteniamo questa
    funzione per robustezza (batch_size=1 o errori di parsing).
    """

    out = _process_batch_sync(
        settings=settings,
        case_id=case_id,
        qs=[q],
        agent=agent,
        vs=vs,
        llm_rag=llm_rag,
        weights=weights,
        depth=0,
    )
    return out[0]


def _process_batch_sync(
    *,
    settings: Settings,
    case_id: str,
    qs: List[QuestionRow],
    agent: CategoryAgent,
    vs,
    llm_rag,
    weights: Dict[str, Any] | None,
    depth: int = 0,
) -> List[Dict[str, Any]]:
    """Elabora un batch di domande con UNA chiamata LLM.

    - Nessuno skip: ogni domanda produce comunque un risultato.
    - Fallback robusto: se il JSON non è valido, split del batch e retry.
    """

    batch_size = len(qs)
    if batch_size <= 0:
        return []

    # Difensivo: evita recursion infinita
    if depth > 6:
        batch_size = 1
        qs = qs[:1]

    con = _db_connect(settings)
    try:
        # Retrieval in batch
        k = max(1, int(getattr(settings, "factcheck_passages_per_question", 6) or 6))
        max_chars = max(200, int(getattr(settings, "factcheck_passage_max_chars", 900) or 900))
        where = {"case_id": case_id}
        texts = [(q.question_text or "").strip() for q in qs]
        qr = vs.query_many(texts=texts, where=where, k=k)

        items_for_prompt: List[Dict[str, Any]] = []
        contexts_by_qid: Dict[str, List[Dict[str, Any]]] = {}
        distances_by_qid: Dict[str, List[float]] = {}
        for idx, q in enumerate(qs):
            ctx, dists = _contexts_from_query_many(qr, idx)
            # truncate + add passage_id
            ctx_trunc = []
            for i, c in enumerate(ctx[:k], 1):
                ctx_trunc.append(
                    {
                        "passage_id": i,
                        "source_id": c.get("source_id"),
                        "location": c.get("location"),
                        "text": _truncate((c.get("text") or "").strip(), max_chars),
                    }
                )
            contexts_by_qid[q.question_id] = ctx_trunc
            distances_by_qid[q.question_id] = dists[:k] if dists else []

            radar = q.radar_meta or {}
            items_for_prompt.append(
                {
                    "question_id": q.question_id,
                    "category": q.category,
                    "criticality": float(q.criticality or 1.0),
                    "question_text": agent.decorate_question(q),
                    "required_fields": q.required_fields,
                    "objective": (radar.get("perche") or radar.get("obiettivo") or ""),
                    "method": (radar.get("come") or ""),
                    "sources": q.sources or [],
                    "evidenze": ctx_trunc,
                }
            )

        prompt = _build_batch_prompt(agent=agent, case_id=case_id, items=items_for_prompt)
        budget = int(getattr(settings, "factcheck_batch_max_chars", 26000) or 26000)

        # Se il prompt supera il budget, spezza il batch prima di chiamare il modello.
        if len(prompt) > budget and len(qs) > 1:
            mid = max(1, len(qs) // 2)
            left = _process_batch_sync(
                settings=settings,
                case_id=case_id,
                qs=qs[:mid],
                agent=agent,
                vs=vs,
                llm_rag=llm_rag,
                weights=weights,
                depth=depth + 1,
            )
            right = _process_batch_sync(
                settings=settings,
                case_id=case_id,
                qs=qs[mid:],
                agent=agent,
                vs=vs,
                llm_rag=llm_rag,
                weights=weights,
                depth=depth + 1,
            )
            return left + right

        # Chiamata LLM unica per il batch
        out = llm_rag.generate_json(prompt)
        if not isinstance(out, dict) or "items" not in out:
            raise ValueError("Output batch non valido (manca 'items')")

        items_out = out.get("items")
        if not isinstance(items_out, list):
            raise ValueError("Output batch non valido (items non list)")

        by_qid: Dict[str, Dict[str, Any]] = {}
        for it in items_out:
            if not isinstance(it, dict):
                continue
            qid = str(it.get("question_id") or "").strip()
            if not qid:
                continue
            by_qid[qid] = it

        results: List[Dict[str, Any]] = []
        # Persist per ogni domanda
        for q in qs:
            qid = q.question_id
            ctx = contexts_by_qid.get(qid, [])
            dists = distances_by_qid.get(qid, [])
            it = by_qid.get(qid, {})
            answer = str(it.get("answer") or "").strip()
            if not answer:
                answer = _extractive_fallback_answer(ctx)

            citations = _sanitize_citations(it.get("citations"), ctx)
            try:
                confidence = float(it.get("confidence", 0.35))
            except Exception:
                confidence = 0.35
            doc_eval = it.get("doc_eval") if isinstance(it.get("doc_eval"), dict) else {}

            run_id = f"RUN_{uuid.uuid4().hex[:10]}"
            ts = now_iso()
            evidence = {
                "trace": {"pipeline": "factcheck_batch", "agent": agent.profile.code, "batch": batch_size},
                "contexts": ctx,
                "citations": citations,
                "distances": dists,
                "doc_eval": doc_eval,
            }
            con.execute(
                "INSERT INTO qa_runs(run_id, case_id, question_id, source, answer_text, evidence_json, created_at) VALUES (?,?,?,?,?,?,?)",
                (run_id, case_id, qid, "rag", answer, json.dumps(evidence, ensure_ascii=False), ts),
            )

            # metriche senza LLM
            try:
                met_out = compute_question_metrics_from_payload(
                    case_id=case_id,
                    question_id=qid,
                    answer_text=answer,
                    contexts=ctx,
                    citations=citations,
                    distances=dists,
                    doc_eval=doc_eval,
                    con=con,
                )
            except Exception as e:
                met_out = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}

            rag_out = {
                "run_id": run_id,
                "answer": answer,
                "citations": citations,
                "contexts": ctx,
                "rag_groundedness": groundedness_lexical(answer, [c.get("text", "") for c in ctx]),
                "rag_retrieval_quality": retrieval_quality_from_distances(dists),
                "rag_confidence": float(max(0.0, min(1.0, confidence))),
                "created_at": ts,
            }

            req = build_request_card(q=q)
            results.append(
                {
                    "question_id": qid,
                    "category": q.category,
                    "criticality": float(q.criticality or 1.0),
                    "agent": agent.profile.code,
                    "request": req,
                    "question_text": q.question_text,
                    "sources": q.sources,
                    "radar_meta": q.radar_meta,
                    "rag": rag_out,
                    "metrics": met_out,
                    "followups": it.get("followups") if isinstance(it.get("followups"), list) else [],
                }
            )

        con.commit()
        return results

    except Exception:
        # Retry: split batch
        try:
            con.close()
        except Exception:
            pass
        if len(qs) > 1:
            mid = max(1, len(qs) // 2)
            return _process_batch_sync(
                settings=settings,
                case_id=case_id,
                qs=qs[:mid],
                agent=agent,
                vs=vs,
                llm_rag=llm_rag,
                weights=weights,
                depth=depth + 1,
            ) + _process_batch_sync(
                settings=settings,
                case_id=case_id,
                qs=qs[mid:],
                agent=agent,
                vs=vs,
                llm_rag=llm_rag,
                weights=weights,
                depth=depth + 1,
            )

        # Ultimo fallback (batch size 1): produce output deterministico.
        q = qs[0]
        con2 = _db_connect(settings)
        try:
            qr = vs.query(text=(q.question_text or ""), where={"case_id": case_id}, k=6)
            ctx, dists = _contexts_from_query_many(qr, 0)
            ctx_trunc = []
            for i, c in enumerate(ctx[:6], 1):
                ctx_trunc.append({"passage_id": i, "source_id": c.get("source_id"), "location": c.get("location"), "text": _truncate((c.get("text") or "").strip(), 900)})
            answer = _extractive_fallback_answer(ctx_trunc)
            citations = _sanitize_citations([], ctx_trunc)
            doc_eval = {"faithfulness": 0.3, "completeness": 0.2, "coherence": 0.5, "contradiction": 0.0, "missing_fields": q.required_fields or []}
            run_id = f"RUN_{uuid.uuid4().hex[:10]}"
            ts = now_iso()
            evidence = {"trace": {"pipeline": "factcheck_batch_fallback", "agent": agent.profile.code}, "contexts": ctx_trunc, "citations": citations, "distances": dists, "doc_eval": doc_eval}
            con2.execute(
                "INSERT INTO qa_runs(run_id, case_id, question_id, source, answer_text, evidence_json, created_at) VALUES (?,?,?,?,?,?,?)",
                (run_id, case_id, q.question_id, "rag", answer, json.dumps(evidence, ensure_ascii=False), ts),
            )
            try:
                met_out = compute_question_metrics_from_payload(
                    case_id=case_id,
                    question_id=q.question_id,
                    answer_text=answer,
                    contexts=ctx_trunc,
                    citations=citations,
                    distances=dists,
                    doc_eval=doc_eval,
                    con=con2,
                )
            except Exception as e:
                met_out = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            con2.commit()
            rag_out = {
                "run_id": run_id,
                "answer": answer,
                "citations": citations,
                "contexts": ctx_trunc,
                "rag_groundedness": groundedness_lexical(answer, [c.get("text", "") for c in ctx_trunc]),
                "rag_retrieval_quality": retrieval_quality_from_distances(dists),
                "rag_confidence": 0.25,
                "created_at": ts,
            }
            req = build_request_card(q=q)
            return [
                {
                    "question_id": q.question_id,
                    "category": q.category,
                    "criticality": float(q.criticality or 1.0),
                    "agent": agent.profile.code,
                    "request": req,
                    "question_text": q.question_text,
                    "sources": q.sources,
                    "radar_meta": q.radar_meta,
                    "rag": rag_out,
                    "metrics": met_out,
                    "followups": [],
                }
            ]
        finally:
            try:
                con2.close()
            except Exception:
                pass
    finally:
        try:
            con.close()
        except Exception:
            pass


async def run_factcheck_multi_agent(
    *,
    settings: Settings,
    case_id: str,
    vs,
    llm_rag,
    llm_metrics,
    llm_summary,
    weights: Dict[str, Any] | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Esegue il fact-checking con agenti per categoria.

    Returns:
      results: lista completa (come prima)
      requests_catalog: lista card Point of Alert
      category_summaries: lista di riassunti per categoria
    """

    # Load questions (singola connessione)
    con0 = _db_connect(settings)
    try:
        questions = _load_questions(con0)
    finally:
        try:
            con0.close()
        except Exception:
            pass

    # Raggruppa per categoria
    buckets: Dict[str, List[QuestionRow]] = defaultdict(list)
    for q in questions:
        prof = get_profile(q.category)
        buckets[prof.code].append(q)

    # Wrapper thread-safe per il vector store
    vs_safe = _ThreadSafeVectorStore(
        vs,
        lock=threading.Lock(),
        read_lock=bool(getattr(settings, "factcheck_vectorstore_read_lock", False)),
    )

    sem = asyncio.Semaphore(max(1, int(getattr(settings, "factcheck_max_concurrency", 4) or 4)))

    batch_size = max(1, int(getattr(settings, "factcheck_batch_size", 6) or 6))

    async def _run_batch(qs_batch: List[QuestionRow], agent: CategoryAgent) -> List[Dict[str, Any]]:
        async with sem:
            try:
                return await asyncio.to_thread(
                    _process_batch_sync,
                    settings=settings,
                    case_id=case_id,
                    qs=qs_batch,
                    agent=agent,
                    vs=vs_safe,
                    llm_rag=llm_rag,
                    weights=weights,
                    depth=0,
                )
            except Exception as e:
                # Ultimo fallback: processa per item, senza interrompere l'intera categoria.
                out: List[Dict[str, Any]] = []
                for q in qs_batch:
                    try:
                        out.extend(
                            await asyncio.to_thread(
                                _process_batch_sync,
                                settings=settings,
                                case_id=case_id,
                                qs=[q],
                                agent=agent,
                                vs=vs_safe,
                                llm_rag=llm_rag,
                                weights=weights,
                                depth=0,
                            )
                        )
                    except Exception as e2:
                        req = build_request_card(q=q)
                        out.append(
                            {
                                "question_id": q.question_id,
                                "category": q.category,
                                "criticality": float(q.criticality or 1.0),
                                "agent": agent.profile.code,
                                "request": req,
                                "question_text": q.question_text,
                                "sources": q.sources,
                                "radar_meta": q.radar_meta,
                                "rag": {"run_id": None, "answer": "Errore in fact checking.", "citations": [], "contexts": [], "rag_confidence": 0.2, "error": str(e2)[:250]},
                                "metrics": {"ok": False, "error": str(e2)[:250]},
                            }
                        )
                return out

    results: List[Dict[str, Any]] = []
    requests_catalog: List[Dict[str, Any]] = []
    category_summaries: List[Dict[str, Any]] = []

    # Task per categorie (ogni categoria ha un agente dedicato)
    category_tasks: List[Tuple[str, asyncio.Task]] = []
    for code, qs in buckets.items():
        agent = CategoryAgent(profile=get_profile(code))

        async def _runner(_agent: CategoryAgent, _qs: List[QuestionRow]):
            # per stabilità: mantieni ordering per question_id
            _qs_sorted = sorted(_qs, key=lambda x: x.question_id)
            batches: List[List[QuestionRow]] = []
            for i in range(0, len(_qs_sorted), batch_size):
                batches.append(_qs_sorted[i : i + batch_size])
            _tasks = [asyncio.create_task(_run_batch(b, _agent)) for b in batches]
            out_batches = await asyncio.gather(*_tasks)
            out: List[Dict[str, Any]] = []
            for ob in out_batches:
                out.extend(ob)
            return _agent, out

        category_tasks.append((code, asyncio.create_task(_runner(agent, qs))))

    # raccolta
    cat_out = await asyncio.gather(*[t for _, t in category_tasks])
    for agent, out in cat_out:
        # results
        results.extend(out)
        # requests
        for r in out:
            if isinstance(r, dict) and isinstance(r.get("request"), dict):
                requests_catalog.append(r["request"])

        # summary categoria (1 chiamata LLM per categoria)
        if str(getattr(settings, "factcheck_category_summary", "true")).lower() in ("1", "true", "yes", "y"):
            try:
                s = await asyncio.to_thread(_summarize_category_sync, llm=llm_summary, case_id=case_id, agent=agent, results=out)
                category_summaries.append(s)
            except Exception as e:
                category_summaries.append(
                    {
                        "code": agent.profile.code,
                        "name": agent.profile.name,
                        "focus": agent.profile.focus,
                        "summary": "",
                        "top_actions": [],
                        "hotspots": [f"Errore sintesi: {type(e).__name__}"],
                    }
                )

    # Sort output (stabile)
    results.sort(key=lambda x: str(x.get("question_id") or ""))
    requests_catalog.sort(key=lambda x: str(x.get("request_id") or ""))
    category_summaries.sort(key=lambda x: str(x.get("code") or ""))

    return results, requests_catalog, category_summaries

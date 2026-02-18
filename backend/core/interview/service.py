from __future__ import annotations
from typing import Dict, Any, List
import json, uuid
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.core.audit.db import now_iso
from backend.core.llm.prompts import rag_answer_prompt
from backend.core.config.settings import Settings
from backend.core.interview.rag_v2 import run_rag_answer_v2
from backend.core.interview.metrics import groundedness_lexical, retrieval_quality_from_distances
from backend.core.interview.doc_eval import (
    citation_quality,
    source_diversity,
    build_doc_eval_prompt,
    aggregate_doc_score,
)
from backend.core.risk.scoring import CompositeWeights, voice_friction_index, composite_score, band

def _dist_to_sim(d: float | None) -> float:
    """Converte una distanza Chroma in similarità [0,1] in modo robusto.

    - con cosine (raccomandato) le distanze tipiche sono ~[0, 2]
    - con L2 possono essere molto grandi (vecchi indici): applichiamo un exp per evitare zeri
    """
    if d is None:
        return 0.0
    try:
        d = float(d)
    except Exception:
        return 0.0

    if 0.0 <= d <= 2.5:
        return max(0.0, min(1.0, 1.0 - (d / 2.0)))
    return float(np.exp(-d / 5.0))


def _tfidf_sims(query: str, docs: list[str]) -> list[float]:
    if not (query or "").strip() or not docs:
        return [0.0 for _ in docs]
    try:
        vec = TfidfVectorizer()
        X = vec.fit_transform([query] + docs)
        sims = cosine_similarity(X[0:1], X[1:])[0]
        return [float(s) for s in sims]
    except Exception:
        return [0.0 for _ in docs]


def _rerank_contexts(question_text: str, contexts: list[dict], raw_texts: list[str], distances: list[float], top_k: int = 10) -> tuple[list[dict], list[str], list[float]]:
    """Reranking 2° stadio: combina similarità embedding + similarità TF-IDF."""
    if not contexts:
        return contexts, raw_texts, distances

    tfidf = _tfidf_sims(question_text, raw_texts)
    scored = []
    # distances può essere più corta/None
    for i, c in enumerate(contexts):
        txt = raw_texts[i] if i < len(raw_texts) else ""
        dist = None
        if distances and i < len(distances):
            dist = distances[i]
        sim_e = _dist_to_sim(dist)
        sim_t = tfidf[i] if i < len(tfidf) else 0.0
        score = 0.65 * sim_e + 0.35 * sim_t
        scored.append((score, c, txt, dist))

    scored.sort(key=lambda x: x[0], reverse=True)

    seen = set()
    out_c, out_t, out_d = [], [], []
    for score, c, txt, dist in scored:
        key = (c.get("source_id"), c.get("location"), hash((txt or "")[:400]))
        if key in seen:
            continue
        seen.add(key)
        out_c.append(c)
        out_t.append(txt)
        if dist is not None:
            out_d.append(float(dist))
        if len(out_c) >= top_k:
            break
    return out_c, out_t, out_d


def _truncate_contexts(contexts: list[dict], max_text_chars: int = 1200) -> list[dict]:
    out = []
    for idx, c in enumerate(contexts, 1):
        t = (c.get("text") or "").strip()
        if len(t) > max_text_chars:
            t = t[:max_text_chars] + "…"
        out.append({**c, "passage_id": idx, "text": t})
    return out


def _sanitize_citations(citations: list, contexts: list[dict]) -> list[dict]:
    allowed = {(c.get("source_id"), c.get("location")) for c in contexts}
    clean = []
    for cit in (citations or []):
        if not isinstance(cit, dict):
            continue
        sid = cit.get("source_id")
        loc = cit.get("location")
        if (sid, loc) in allowed:
            c2 = {"source_id": sid, "location": loc}
            if cit.get("quote"):
                c2["quote"] = cit.get("quote")
            clean.append(c2)

    if not clean and contexts:
        c0 = contexts[0]
        clean.append({"source_id": c0.get("source_id"), "location": c0.get("location")})
        if len(contexts) > 1:
            c1 = contexts[1]
            clean.append({"source_id": c1.get("source_id"), "location": c1.get("location")})
    return clean


def _contexts_from_query(qr: Dict[str, Any]) -> tuple[list[dict], list[str], list[float]]:
    docs = (qr.get("documents") or [[]])[0]
    metas = (qr.get("metadatas") or [[]])[0]
    dists = (qr.get("distances") or [[]])[0]
    contexts, raw_texts, distances = [], [], []
    for d, m, dist in zip(docs, metas, dists):
        contexts.append({"source_id": m.get("source_id","unknown"), "location": m.get("location"), "text": d})
        raw_texts.append(d)
        if dist is not None:
            distances.append(float(dist))
    return contexts, raw_texts, distances

def run_rag_answer(case_id: str, question_id: str, question_text: str, vs, llm, con) -> Dict[str, Any]:
    # Seleziona pipeline RAG
    settings = Settings()
    if (settings.rag_pipeline or "v2").lower().strip() == "v2":
        return run_rag_answer_v2(case_id=case_id, question_id=question_id, question_text=question_text, vs=vs, llm=llm, con=con)

    # --- v1 (legacy) ---
    qr = vs.query(text=question_text, where={"case_id": case_id}, k=30)
    contexts, raw_texts, distances = _contexts_from_query(qr)

    contexts, raw_texts, distances = _rerank_contexts(question_text, contexts, raw_texts, distances, top_k=10)
    contexts_for_llm = _truncate_contexts(contexts, max_text_chars=1200)
    out = llm.generate_json(rag_answer_prompt(question_text, contexts_for_llm))
    answer = (out.get("answer","") or "").strip()
    citations = _sanitize_citations(out.get("citations", []), contexts)
    confidence = float(out.get("confidence", 0.3))

    if not answer:
        answer = "Non ho evidenze sufficienti nei documenti disponibili per rispondere in modo affidabile."
        confidence = 0.2

    run_id = f"RUN_{uuid.uuid4().hex[:10]}"
    ts = now_iso()
    con.execute(
        "INSERT INTO qa_runs(run_id, case_id, question_id, source, answer_text, evidence_json, created_at) VALUES (?,?,?,?,?,?,?)",
        (run_id, case_id, question_id, "rag", answer, json.dumps({"contexts": contexts, "citations": citations, "distances": distances}, ensure_ascii=False), ts)
    )
    con.commit()

    return {
        "run_id": run_id,
        "answer": answer,
        "citations": citations,
        "contexts": contexts,
        "rag_groundedness": groundedness_lexical(answer, raw_texts),
        "rag_retrieval_quality": retrieval_quality_from_distances(distances),
        "rag_confidence": confidence,
        "created_at": ts
    }

def save_human_answer(case_id: str, question_id: str, answer_text: str, voice: Dict[str, Any], stt_meta: Dict[str, Any], con) -> Dict[str, Any]:
    run_id = f"RUN_{uuid.uuid4().hex[:10]}"
    ts = now_iso()
    con.execute(
        "INSERT INTO qa_runs(run_id, case_id, question_id, source, answer_text, evidence_json, created_at) VALUES (?,?,?,?,?,?,?)",
        (run_id, case_id, question_id, "human", answer_text, json.dumps({"voice": voice, "stt": stt_meta}, ensure_ascii=False), ts)
    )
    con.commit()
    return {"run_id": run_id, "answer": answer_text, "voice": voice, "stt": stt_meta, "created_at": ts}

def compute_question_metrics(case_id: str, question_id: str, llm, con, weights: Dict[str, Any] | None = None) -> Dict[str, Any]:
    # Ultima run RAG (serve per valutare la documentazione)
    rag = con.execute(
        "SELECT answer_text, evidence_json FROM qa_runs WHERE case_id=? AND question_id=? AND source='rag' ORDER BY created_at DESC LIMIT 1",
        (case_id, question_id),
    ).fetchone()
    if not rag:
        return {"ok": False, "error": "Nessuna esecuzione RAG trovata per questa domanda."}

    rag_answer = rag[0] or ""
    rag_ev = json.loads(rag[1]) if rag[1] else {}

    # Metadati domanda
    # Noise-free questionnaire: ignore required_fields and any other auxiliary
    # metadata. Metrics must depend only on question_text + retrieved evidence.
    qrow = con.execute(
        "SELECT question_text FROM questions WHERE question_id=?",
        (question_id,),
    ).fetchone()
    qtext = (qrow[0] if qrow else "") or ""
    required_fields = []

    distances = rag_ev.get("distances", []) or []
    contexts = rag_ev.get("contexts", []) or []
    citations = rag_ev.get("citations", []) or []

    # --- Metriche retrieval + fallback lessicale
    rq = float(retrieval_quality_from_distances(distances))
    g_lex = float(groundedness_lexical(rag_answer, [c.get("text", "") for c in contexts]))

    # --- Valutazione robusta (LLM) della risposta rispetto alle evidenze
    doc_eval: Dict[str, Any] = {}
    try:
        doc_eval = llm.generate_json(
            build_doc_eval_prompt(
                question_text=qtext,
                required_fields=required_fields,
                answer_text=rag_answer,
                contexts=contexts,
            )
        ) or {}
    except Exception:
        doc_eval = {}

    faith = float(doc_eval.get("faithfulness", g_lex) or g_lex)
    compl = float(doc_eval.get("completeness", 0.0 if not rag_answer else 0.5) or 0.0)
    coh = float(doc_eval.get("coherence", 0.5) or 0.5)
    contr = float(doc_eval.get("contradiction", 0.0) or 0.0)

    cq = float(citation_quality(citations, contexts))
    sd = float(source_diversity(contexts))

    # Score documentale [0,1] + [1,10]
    doc_score01, doc_score10 = aggregate_doc_score(
        faithfulness=faith,
        completeness=compl,
        coherence=coh,
        retrieval_quality=rq,
        citation_quality_score=cq,
        source_diversity_score=sd,
        contradiction=contr,
    )

    # Voce/STT (opzionale) - mantenuto per continuità UI
    human = con.execute(
        "SELECT evidence_json FROM qa_runs WHERE case_id=? AND question_id=? AND source='human' ORDER BY created_at DESC LIMIT 1",
        (case_id, question_id),
    ).fetchone()
    human_ev = json.loads(human[0]) if human and human[0] else {}
    voice = human_ev.get("voice", {}) or {}
    stt = human_ev.get("stt", {}) or {}
    vf = float(voice_friction_index(voice))

    metric_id = f"MET_{uuid.uuid4().hex[:10]}"
    ts = now_iso()

    # Manteniamo i vecchi campi per compatibilità, ma ora riflettono la valutazione documentale.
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
        "rag_groundedness": float(faith),
        "rag_retrieval_quality": float(rq),
        "coherence_similarity": float(coh),
        "contradiction_score": float(contr),
        "doc_faithfulness": float(faith),
        "doc_completeness": float(compl),
        "doc_coherence": float(coh),
        "doc_citation_quality": float(cq),
        "doc_source_diversity": float(sd),
        "doc_score_01": float(doc_score01),
        "doc_score_1_10": int(doc_score10),
        "doc_eval": doc_eval,
        "voice": voice,
        "stt": stt,
        "voice_friction": vf,
        "composite_score": float(doc_score01),
        "created_at": ts,
    }


def compute_question_metrics_from_payload(
    *,
    case_id: str,
    question_id: str,
    answer_text: str,
    contexts: List[Dict[str, Any]],
    citations: List[Dict[str, Any]],
    distances: List[float] | None,
    doc_eval: Dict[str, Any] | None,
    con,
) -> Dict[str, Any]:
    """Versione 'fast' senza chiamate LLM.

    Usata nel fact-checking batch: il modello produce già la valutazione doc_eval.
    Persistiamo metriche compatibili con la dashboard/PDF.
    """

    rag_answer = (answer_text or "").strip()
    contexts = contexts or []
    citations = citations or []
    distances = distances or []
    doc_eval = doc_eval or {}

    # retrieval quality + groundedness lessicale
    rq = float(retrieval_quality_from_distances(distances))
    g_lex = float(groundedness_lexical(rag_answer, [c.get("text", "") for c in contexts]))

    # doc_eval fallback robusto
    def _f(k: str, default: float) -> float:
        try:
            v = doc_eval.get(k, default)
            return float(v)
        except Exception:
            return float(default)

    faith = _f("faithfulness", g_lex)
    compl = _f("completeness", 0.0 if not rag_answer else 0.5)
    coh = _f("coherence", 0.5)
    contr = _f("contradiction", 0.0)

    cq = float(citation_quality(citations, contexts))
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

    # Voce/STT (opzionale) - compatibilità
    human = con.execute(
        "SELECT evidence_json FROM qa_runs WHERE case_id=? AND question_id=? AND source='human' ORDER BY created_at DESC LIMIT 1",
        (case_id, question_id),
    ).fetchone()
    human_ev = json.loads(human[0]) if human and human[0] else {}
    voice = human_ev.get("voice", {}) or {}
    stt = human_ev.get("stt", {}) or {}
    vf = float(voice_friction_index(voice))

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
        "rag_groundedness": float(faith),
        "rag_retrieval_quality": float(rq),
        "coherence_similarity": float(coh),
        "contradiction_score": float(contr),
        "doc_faithfulness": float(faith),
        "doc_completeness": float(compl),
        "doc_coherence": float(coh),
        "doc_citation_quality": float(cq),
        "doc_source_diversity": float(sd),
        "doc_score_01": float(doc_score01),
        "doc_score_1_10": int(doc_score10),
        "doc_eval": doc_eval,
        "voice": voice,
        "stt": stt,
        "voice_friction": vf,
        "composite_score": float(doc_score01),
        "created_at": ts,
    }

def compute_case_score(case_id: str, con) -> Dict[str, Any]:
    import pandas as pd
    # NOTA: escludiamo esplicitamente le domande di follow-up (non presenti nella tabella questions)
    df = pd.read_sql_query(
        """SELECT qm.* FROM qa_metrics qm
        JOIN (
          SELECT case_id, question_id, MAX(created_at) as mx
          FROM qa_metrics WHERE case_id=? GROUP BY question_id
        ) t
          ON qm.case_id=t.case_id AND qm.question_id=t.question_id AND qm.created_at=t.mx
        JOIN questions q
          ON q.question_id = qm.question_id
        """,
        con,
        params=(case_id,),
    )
    qdf = pd.read_sql_query("SELECT question_id, criticality, category FROM questions", con)
    if df.empty:
        return {"ok": False, "error": "Non ci sono ancora metriche per domanda."}
    merged = df.merge(qdf, on="question_id", how="left")
    merged["criticality"] = merged["criticality"].fillna(1.0)
    score = float((merged["composite_score"] * merged["criticality"]).sum() / merged["criticality"].sum())
    if "doc_score_1_10" in merged.columns and merged["doc_score_1_10"].notna().any():
        avg10 = float(merged["doc_score_1_10"].astype(float).mean())
    else:
        avg10 = float((merged["composite_score"].astype(float) * 9.0 + 1.0).mean())

    drivers = {
        "n_questions_scored": int(merged.shape[0]),
        "avg_doc_score_01": float(merged["composite_score"].astype(float).mean()),
        "avg_doc_score_1_10": avg10,
        "avg_faithfulness": float(merged["rag_groundedness"].astype(float).mean()),
        "avg_retrieval_quality": float(merged["rag_retrieval_quality"].astype(float).mean()),
        "avg_coherence": float(merged["coherence_similarity"].astype(float).mean()),
        "avg_contradiction": float(merged["contradiction_score"].astype(float).mean()),
    }
    score_id = f"CAS_{uuid.uuid4().hex[:10]}"
    ts = now_iso()
    con.execute(
        "INSERT INTO case_scores(score_id, case_id, case_score, case_band, drivers_json, created_at) VALUES (?,?,?,?,?,?)",
        (score_id, case_id, score, band(score), json.dumps(drivers, ensure_ascii=False), ts)
    )
    con.execute(
        "UPDATE cases SET status=?, updated_at=? WHERE case_id=?",
        (f"Valutato ({band(score)})", ts, case_id),
    )
    con.commit()
    return {"ok": True, "case_id": case_id, "case_score": score, "case_band": band(score), "drivers": drivers, "score_id": score_id, "created_at": ts}

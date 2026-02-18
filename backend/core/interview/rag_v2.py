from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.core.audit.db import now_iso
from backend.core.config.settings import Settings
from backend.core.llm.prompts import nli_judge_prompt
from backend.core.retrieval.lexical_index import LexicalIndex
from backend.core.interview.metrics import groundedness_lexical, retrieval_quality_from_distances


def _postprocess_answer_text(s: str) -> str:
    """Normalize the model answer to a clean, report-ready string.

    In some runs (especially with smaller / differently tuned Ollama models),
    the model may embed headings like "Risposta (RAG):" / "**Risposta**" and
    append a raw citations JSON payload inside the `answer` field.

    We already store structured citations separately in `evidence_json`, so we
    remove these artifacts here to keep both the UI and the PDF professional.
    """
    import re

    s = (s or "").replace("\u00a0", " ").strip()
    if not s:
        return ""

    # Drop leading labels/headings
    s = re.sub(r"^\s*(?:Risposta\s*\(RAG\)\s*:|Risposta\s*:)\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^\s*\*\*\s*Risposta\s*\*\*\s*", "", s, flags=re.IGNORECASE)

    # Cut anything that looks like a citations appendix inside the answer
    cut_markers = [
        r"\*\*\s*Citations?\s*\*\*",
        r"\*\*\s*Citazioni\s*\*\*",
        r"\n\s*(?:Citations?|Citazioni)\s*:\s*\[",
    ]
    for pat in cut_markers:
        m = re.search(pat, s, flags=re.IGNORECASE)
        if m:
            tail = s[m.start() :]
            # be conservative: only cut if it resembles the structured list
            if ("source_id" in tail) or ("location" in tail):
                s = s[: m.start()].strip()
                break

    # If a JSON-ish citations array remains at the very end, drop it.
    s = re.sub(r"\[\s*\{[\s\S]*?source_id[\s\S]*?\}\s*\]\s*$", "", s, flags=re.IGNORECASE).strip()

    # Normalize whitespace but preserve line breaks for readability
    s = re.sub(r"[\t\r]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ ]{2,}", " ", s)
    return s.strip()


def _dist_to_sim(d: float | None) -> float:
    """Converte distanza Chroma in similarita' [0,1] in modo robusto."""
    if d is None:
        return 0.0
    try:
        d = float(d)
    except Exception:
        return 0.0
    # con cosine: circa [0,2]
    if 0.0 <= d <= 2.5:
        return max(0.0, min(1.0, 1.0 - (d / 2.0)))
    # fallback (vecchi indici L2)
    return float(np.exp(-d / 5.0))


def _tfidf_sims(query: str, docs: List[str]) -> List[float]:
    if not (query or "").strip() or not docs:
        return [0.0 for _ in docs]
    try:
        vec = TfidfVectorizer()
        X = vec.fit_transform([query] + docs)
        sims = cosine_similarity(X[0:1], X[1:])[0]
        return [float(s) for s in sims]
    except Exception:
        return [0.0 for _ in docs]


@dataclass
class Candidate:
    chunk_id: str
    text: str
    meta: Dict[str, Any]
    sim_embed: float = 0.0
    sim_lex: float = 0.0
    sim_tfidf: float = 0.0
    score: float = 0.0


def _dedup_key(meta: Dict[str, Any], text: str) -> Tuple[str, str, int]:
    return (
        str(meta.get("source_id") or ""),
        str(meta.get("location") or ""),
        hash((text or "")[:400]),
    )


def rag_agent_plan_prompt(question_text: str, n_queries: int) -> str:
    # Noise-free RAG: query rewriting must depend ONLY on the question_text.
    # We deliberately avoid injecting customer name or any questionnaire metadata
    # to prevent spurious terms from contaminating retrieval.
    return f"""
Sei un analista di credito che deve recuperare evidenze documentali.

Obiettivo: generare query di ricerca per recuperare i passaggi piu' utili.

Domanda: {question_text}

Istruzioni:
- Rispondi SOLO con JSON valido.
- Fornisci una lista di {n_queries} query, brevi e concrete.
- Includi numeri, denominazioni, anni, sigle e parole-chiave.

JSON:
{{"queries": ["..."], "notes": "..."}}
""".strip()


def rag_answer_prompt_v2(question_text: str, contexts: List[Dict[str, Any]]) -> str:
    ctx_lines = []
    for c in contexts:
        pid = c.get("passage_id")
        sid = c.get("source_id")
        loc = c.get("location")
        txt = (c.get("text") or "").strip()
        ctx_lines.append(f"[{pid}] source_id={sid} location={loc}\n{txt}")
    ctx = "\n\n".join(ctx_lines)
    return f"""
Sei un funzionario bancario che redige una risposta basata SOLO sulle evidenze fornite.

Domanda:
{question_text}

Evidenze (passaggi numerati):
{ctx}

Regole:
- Rispondi in italiano.
- Usa SOLO informazioni presenti nelle evidenze.
- Se manca un dato, dichiaralo esplicitamente.
- Inserisci 1-4 citazioni, ognuna riferita a uno dei passaggi: usa source_id e location esatti.
- Se utile, includi una breve lista puntata.

Rispondi SOLO con JSON valido:
{{
  "answer": "...",
  "citations": [{{"source_id": "...", "location": "...", "quote": "..."}}],
  "confidence": 0.0
}}
""".strip()


def verify_answer_prompt(answer: str, contexts: List[Dict[str, Any]]) -> str:
    ctx = "\n\n".join([f"- ({c.get('source_id')}|{c.get('location')}) {c.get('text','')[:1200]}" for c in contexts])
    return f"""
Valuta se la risposta seguente e' supportata dalle evidenze.

Risposta:
{answer}

Evidenze:
{ctx}

Istruzioni:
- Rispondi SOLO con JSON.
- Se alcune frasi non sono supportate, elencale in unsupported.
- Se necessario, riscrivi la risposta in modo strettamente supportato.

JSON:
{{"ok": true, "unsupported": ["..."], "revised_answer": "..."}}
""".strip()


def _sanitize_citations(citations: list, contexts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    allowed = {(c.get("source_id"), c.get("location")) for c in contexts}
    clean: List[Dict[str, Any]] = []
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
    # fallback
    if not clean and contexts:
        c0 = contexts[0]
        clean.append({"source_id": c0.get("source_id"), "location": c0.get("location")})
    return clean[:4]


def _truncate_contexts(contexts: List[Dict[str, Any]], max_text_chars: int) -> List[Dict[str, Any]]:
    out = []
    for i, c in enumerate(contexts, 1):
        t = (c.get("text") or "").strip()
        if len(t) > max_text_chars:
            t = t[:max_text_chars] + "…"
        out.append({**c, "passage_id": i, "text": t})
    return out


def _contexts_from_chroma(qr: Dict[str, Any]) -> List[Tuple[str, str, Dict[str, Any], float]]:
    """Return list of (id, text, meta, distance)."""
    docs = (qr.get("documents") or [[]])[0]
    metas = (qr.get("metadatas") or [[]])[0]
    dists = (qr.get("distances") or [[]])[0]
    ids = (qr.get("ids") or [[]])[0] if qr.get("ids") else [None] * len(docs)
    out = []
    for i, (d, m, dist) in enumerate(zip(docs, metas, dists)):
        cid = ids[i] if i < len(ids) else None
        out.append((cid or "", d, m or {}, float(dist) if dist is not None else 9.9))
    return out


def run_rag_answer_v2(case_id: str, question_id: str, question_text: str, vs, llm, con) -> Dict[str, Any]:
    settings = Settings()

    trace: Dict[str, Any] = {"pipeline": "v2", "queries": [], "notes": ""}

    # ---- agent step 1: query rewriting (multi-query) ----
    queries = [question_text]
    try:
        plan = llm.generate_json(rag_agent_plan_prompt(question_text, settings.rag_multiquery_n))
        qs = plan.get("queries") if isinstance(plan, dict) else None
        if isinstance(qs, list):
            queries = [str(q).strip() for q in qs if str(q).strip()]
        trace["notes"] = (plan.get("notes") or "") if isinstance(plan, dict) else ""
    except Exception:
        queries = [question_text]
    queries = list(dict.fromkeys(queries))[: max(1, settings.rag_multiquery_n)]
    trace["queries"] = queries

    # ---- retrieval: embedding ----
    # Prefer "child" chunks if available; otherwise fall back to all case chunks.
    where_base = {"case_id": case_id}
    embed_hits: Dict[str, Candidate] = {}

    for q in queries:
        try:
            qr = vs.query(text=q, where=where_base, k=max(10, settings.rag_topk_embed))
            rows = _contexts_from_chroma(qr)
            for cid, txt, meta, dist in rows:
                if not txt:
                    continue
                if meta.get("chunk_level") == "parent":
                    continue
                sim = _dist_to_sim(dist)
                if cid and cid in embed_hits:
                    embed_hits[cid].sim_embed = max(embed_hits[cid].sim_embed, sim)
                elif cid:
                    embed_hits[cid] = Candidate(chunk_id=cid, text=txt, meta=meta, sim_embed=sim)
        except Exception:
            continue

    # ---- retrieval: lexical index (TF-IDF) ----
    lex_hits: Dict[str, Candidate] = {}
    idx_path = LexicalIndex.path_for_case(settings.bm25_dir, case_id)
    lex = LexicalIndex(idx_path)
    if lex.load():
        for q in queries:
            for hit in lex.search(q, k=max(10, settings.rag_topk_lex)):
                cid = hit.chunk_id
                if cid in lex_hits:
                    lex_hits[cid].sim_lex = max(lex_hits[cid].sim_lex, float(hit.score))
                else:
                    lex_hits[cid] = Candidate(chunk_id=cid, text=hit.text, meta=hit.meta, sim_lex=float(hit.score))

    # ---- merge candidates ----
    merged: Dict[str, Candidate] = {}
    for cid, c in embed_hits.items():
        merged[cid] = c
    for cid, c in lex_hits.items():
        if cid in merged:
            merged[cid].sim_lex = max(merged[cid].sim_lex, c.sim_lex)
        else:
            merged[cid] = c

    candidates = list(merged.values())
    if not candidates:
        # nothing retrieved
        run_id = f"RUN_{uuid.uuid4().hex[:10]}"
        ts = now_iso()
        answer = "Non ho evidenze sufficienti nei documenti disponibili per rispondere in modo affidabile."
        con.execute(
            "INSERT INTO qa_runs(run_id, case_id, question_id, source, answer_text, evidence_json, created_at) VALUES (?,?,?,?,?,?,?)",
            (run_id, case_id, question_id, "rag", answer, json.dumps({"trace": trace, "contexts": []}, ensure_ascii=False), ts),
        )
        con.commit()
        return {
            "run_id": run_id,
            "answer": answer,
            "citations": [],
            "contexts": [],
            "rag_groundedness": 0.0,
            "rag_retrieval_quality": 0.0,
            "rag_confidence": 0.2,
            "created_at": ts,
        }

    # ---- second-stage scoring (TF-IDF + hybrid weights) ----
    texts = [c.text for c in candidates]
    tfidf_sims = _tfidf_sims(question_text, texts)
    for i, c in enumerate(candidates):
        c.sim_tfidf = tfidf_sims[i] if i < len(tfidf_sims) else 0.0
        # pesi: embed 0.5, lexical 0.25, tfidf 0.25
        c.score = 0.50 * c.sim_embed + 0.25 * c.sim_lex + 0.25 * c.sim_tfidf

    # dedup by (source, location, snippet)
    candidates.sort(key=lambda x: x.score, reverse=True)
    seen = set()
    uniq: List[Candidate] = []
    for c in candidates:
        k = _dedup_key(c.meta, c.text)
        if k in seen:
            continue
        seen.add(k)
        uniq.append(c)
        if len(uniq) >= max(10, settings.rag_rerank_keep * 3):
            break

    # ---- optional LLM rerank (expensive, off by default) ----
    if settings.rag_rerank_enable and len(uniq) > settings.rag_rerank_keep:
        try:
            passages = []
            for i, c in enumerate(uniq[:25], 1):
                passages.append({"id": i, "source_id": c.meta.get("source_id"), "location": c.meta.get("location"), "text": c.text[:900]})
            rerank_prompt = (
                "Sei un motore di reranking per RAG.\n"
                "Domanda: " + question_text + "\n\n"
                "Passaggi:\n" + "\n\n".join([f"[{p['id']}] {p['source_id']}|{p['location']}\n{p['text']}" for p in passages])
                + "\n\nRispondi SOLO con JSON: {\"ranking\":[1,2,...]} ordinato per rilevanza."
            )
            rr = llm.generate_json(rerank_prompt)
            ranking = rr.get("ranking") if isinstance(rr, dict) else None
            if isinstance(ranking, list):
                order = [int(x) for x in ranking if str(x).isdigit()]
                by_id = {i + 1: c for i, c in enumerate(uniq[:25])}
                new_list = [by_id[i] for i in order if i in by_id]
                # append remaining
                for c in uniq:
                    if c not in new_list:
                        new_list.append(c)
                uniq = new_list
                trace["llm_rerank"] = True
        except Exception:
            trace["llm_rerank"] = False

    top = uniq[: max(3, settings.rag_rerank_keep)]

    # ---- contextual expansion via parent chunks ----
    contexts: List[Dict[str, Any]] = []
    # include top child chunks
    for c in top:
        contexts.append({"source_id": c.meta.get("source_id", "unknown"), "location": c.meta.get("location"), "text": c.text})

    # add parents (unique)
    if settings.rag_parent_expansion:
        parent_ids = []
        for c in top:
            pid = c.meta.get("parent_id")
            if pid:
                parent_ids.append(str(pid))
        parent_ids = list(dict.fromkeys(parent_ids))[:8]
        if parent_ids:
            try:
                got = vs.get(parent_ids)
                p_docs = got.get("documents", []) or []
                p_metas = got.get("metadatas", []) or []
                for d, m in zip(p_docs, p_metas):
                    if not d:
                        continue
                    contexts.append({"source_id": m.get("source_id", "unknown"), "location": m.get("location"), "text": d})
                trace["parent_added"] = len(parent_ids)
            except Exception:
                trace["parent_added"] = 0

    # enforce context char budget
    max_chars = max(3000, settings.rag_max_context_chars)
    packed: List[Dict[str, Any]] = []
    cur = 0
    for c in contexts:
        t = (c.get("text") or "").strip()
        if not t:
            continue
        if cur + len(t) > max_chars and packed:
            break
        packed.append(c)
        cur += len(t)

    contexts_for_llm = _truncate_contexts(packed, max_text_chars=1400)

    def _as_text(val: Any) -> str:
        """Normalize model output fields to plain text.

        Different Ollama models / wrappers can return nested structures
        (e.g., {"text": "..."}) instead of raw strings.
        """
        if val is None:
            return ""
        if isinstance(val, str):
            return val
        if isinstance(val, (int, float, bool)):
            return str(val)
        if isinstance(val, list):
            parts = [_as_text(x).strip() for x in val]
            parts = [p for p in parts if p]
            return "\n".join(parts)
        if isinstance(val, dict):
            # common keys
            for k in ("text", "response", "content", "message", "output", "value"):
                if k in val:
                    return _as_text(val.get(k))
            # last resort: stringify dict (keeps debugging info but avoids crashes)
            try:
                return json.dumps(val, ensure_ascii=False)
            except Exception:
                return str(val)
        return str(val)

    # ---- generate answer ----
    out = llm.generate_json(rag_answer_prompt_v2(question_text, contexts_for_llm))
    if isinstance(out, dict):
        answer = _as_text(out.get("answer")).strip()
        raw_citations = out.get("citations", [])
        # be defensive: some models may return citations as a dict
        if isinstance(raw_citations, dict):
            raw_citations = raw_citations.get("citations") or raw_citations.get("items") or []
        if not isinstance(raw_citations, list):
            raw_citations = []
        citations = _sanitize_citations(raw_citations, contexts_for_llm)
        try:
            confidence = float(out.get("confidence", 0.35))
        except Exception:
            confidence = 0.35
    else:
        answer = ""
        citations = []
        confidence = 0.35

    if not answer:
        answer = "Non ho evidenze sufficienti nei documenti disponibili per rispondere in modo affidabile."
        confidence = 0.2

    # ---- optional self-verification (tighten) ----
    if settings.rag_verify_enable:
        try:
            v = llm.generate_json(verify_answer_prompt(answer, contexts_for_llm))
            if isinstance(v, dict):
                revised = _as_text(v.get("revised_answer")).strip()
                if revised:
                    answer = revised
                trace["unsupported"] = v.get("unsupported", [])
        except Exception:
            pass

    # Final cleanup for UI/PDF.
    answer = _postprocess_answer_text(answer)

    # ---- persist run ----
    run_id = f"RUN_{uuid.uuid4().hex[:10]}"
    ts = now_iso()
    # retrieval quality: approximate from best embed distances only
    distances = []
    for c in top:
        # reverse of sim not available; store pseudo-distance
        distances.append(float(max(0.0, 2.0 * (1.0 - c.sim_embed))))

    con.execute(
        "INSERT INTO qa_runs(run_id, case_id, question_id, source, answer_text, evidence_json, created_at) VALUES (?,?,?,?,?,?,?)",
        (
            run_id,
            case_id,
            question_id,
            "rag",
            answer,
            json.dumps(
                {
                    "trace": trace,
                    "queries": queries,
                    "contexts": contexts_for_llm,
                    "citations": citations,
                    "top_scores": [
                        {
                            "chunk_id": c.chunk_id,
                            "score": c.score,
                            "sim_embed": c.sim_embed,
                            "sim_lex": c.sim_lex,
                            "sim_tfidf": c.sim_tfidf,
                            "source_id": c.meta.get("source_id"),
                            "location": c.meta.get("location"),
                        }
                        for c in top
                    ],
                    "distances": distances,
                },
                ensure_ascii=False,
            ),
            ts,
        ),
    )
    con.commit()

    return {
        "run_id": run_id,
        "answer": answer,
        "citations": citations,
        "contexts": contexts_for_llm,
        "rag_groundedness": groundedness_lexical(answer, [c.get("text", "") for c in contexts_for_llm]),
        "rag_retrieval_quality": retrieval_quality_from_distances(distances),
        "rag_confidence": confidence,
        "created_at": ts,
        # extra debug
        "trace": trace,
    }

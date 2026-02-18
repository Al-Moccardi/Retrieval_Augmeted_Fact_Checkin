from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple


def _clip01(x: float) -> float:
    try:
        x = float(x)
    except Exception:
        return 0.0
    return max(0.0, min(1.0, x))


def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def citation_quality(citations: List[dict] | None, contexts: List[dict] | None) -> float:
    """Stima [0,1] della qualità delle citazioni.

    - 0 se nessuna citazione
    - aumenta con citazioni valide/uniche
    - piccolo bonus se esiste un quote che compare nel contesto
    """
    citations = citations or []
    contexts = contexts or []
    if not citations:
        return 0.0

    allowed = {(c.get("source_id"), c.get("location")) for c in contexts}
    valid = [c for c in citations if (c.get("source_id"), c.get("location")) in allowed]
    if not valid:
        return 0.0

    uniq = {(c.get("source_id"), c.get("location")) for c in valid}
    denom = max(1, min(3, len(contexts)))
    base = len(uniq) / float(denom)

    # bonus quote
    texts = "\n".join((c.get("text") or "") for c in contexts)
    texts_n = _norm(texts)
    bonus = 0.0
    for c in valid:
        q = _norm(c.get("quote") or "")
        if q and len(q) >= 20 and q in texts_n:
            bonus += 0.05
    return _clip01(base + min(0.2, bonus))


def source_diversity(contexts: List[dict] | None) -> float:
    contexts = contexts or []
    if not contexts:
        return 0.0
    uniq = {c.get("source_id") for c in contexts if c.get("source_id")}
    denom = max(1, min(4, len(contexts)))
    return _clip01(len(uniq) / float(denom))


def build_doc_eval_prompt(
    question_text: str,
    required_fields: List[str],
    answer_text: str,
    contexts: List[dict],
    max_ctx_chars: int = 1200,
    max_passages: int = 8,
) -> str:
    """Prompt per valutazione LLM (output SOLO JSON)."""

    # riduci evidenze
    passages = []
    for i, c in enumerate(contexts[:max_passages], 1):
        t = (c.get("text") or "").strip()
        if len(t) > max_ctx_chars:
            t = t[:max_ctx_chars] + "…"
        passages.append(
            {
                "passage_id": i,
                "source_id": c.get("source_id"),
                "location": c.get("location"),
                "text": t,
            }
        )

    payload = {
        "question": (question_text or "").strip(),
        "required_fields": required_fields or [],
        "answer": (answer_text or "").strip(),
        "evidence_passages": passages,
    }

    # NB: chiediamo di NON restituire ragionamento, solo JSON.
    return (
        "Sei un valutatore severo di un sistema RAG per una verifica bancaria. "
        "Devi stimare quanto la RISPOSTA sia supportata dalle EVIDENZE e quanto la documentazione sia sufficiente.\n\n"
        "Regole:\n"
        "- NON inventare: se un dato non c'è nelle evidenze, la risposta deve dirlo.\n"
        "- Penalizza numeri/dati specifici non supportati dalle evidenze.\n"
        "- Se la risposta dichiara correttamente che un dato manca, non penalizzare 'completeness' per quel punto, "
        "  ma segnala il campo come mancante.\n"
        "- Non restituire testo extra: OUTPUT SOLO JSON.\n\n"
        "Restituisci un JSON con questa forma ESATTA:\n"
        "{\n"
        "  \"faithfulness\": 0.0,        // [0,1] supporto alle evidenze (1=tutto supportato)\n"
        "  \"completeness\": 0.0,       // [0,1] copertura della domanda/campi richiesti\n"
        "  \"coherence\": 0.0,          // [0,1] chiarezza/struttura\n"
        "  \"contradiction\": 0.0,      // [0,1] contraddizioni vs evidenze o interne (1=molte)\n"
        "  \"missing_fields\": [],      // elenco campi richiesti mancanti\n"
        "  \"notes\": \"\"            // max 280 caratteri\n"
        "}\n\n"
        "Ecco i dati (JSON):\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


def aggregate_doc_score(
    *,
    faithfulness: float,
    completeness: float,
    coherence: float,
    retrieval_quality: float,
    citation_quality_score: float,
    source_diversity_score: float,
    contradiction: float,
) -> Tuple[float, int]:
    """Aggregazione deterministica -> score [0,1] e score [1,10]."""

    f = _clip01(faithfulness)
    c = _clip01(completeness)
    coh = _clip01(coherence)
    rq = _clip01(retrieval_quality)
    cq = _clip01(citation_quality_score)
    sd = _clip01(source_diversity_score)
    contr = _clip01(contradiction)

    # somma pesata (solo positivi) + piccola quota per diversità
    base = (
        0.33 * f
        + 0.27 * c
        + 0.15 * rq
        + 0.15 * coh
        + 0.08 * cq
        + 0.02 * sd
    )

    # penalità contraddizione (molto costosa)
    score01 = _clip01(base * (1.0 - 0.70 * contr))
    score10 = int(round(1 + 9 * score01))
    score10 = max(1, min(10, score10))
    return score01, score10

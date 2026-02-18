from __future__ import annotations

import json
from typing import List, Dict, Any


def rag_answer_prompt(question_text: str, contexts: List[Dict[str, Any]]) -> str:
    """Prompt per generare una risposta RAG in formato JSON (italiano), più robusto.

    Regole chiave:
    - usare SOLO i contesti forniti
    - NESSUNA invenzione: se manca evidenza, dirlo chiaramente
    - citazioni SOLO da source_id/location presenti nei contesti
    - output: SOLO JSON
    """

    schema = {
        "answer": "Risposta in italiano basata su evidenze.",
        "citations": [{"source_id": "file.ext", "location": "pagina/riga/slide", "quote": "estratto breve"}],
        "confidence": 0.0,
        "missing_evidence": ["cosa serve per rispondere meglio (se applicabile)"],
    }

    return f"""Sei un copilota di due diligence basato su evidenze.
Il tuo obiettivo è rispondere alla domanda in modo verificabile e prudente.

VINCOLI (OBBLIGATORI):
1) Usa SOLO i contesti forniti sotto. Non usare conoscenza esterna.
2) Ogni affermazione importante deve avere almeno una citazione.
3) Se non trovi evidenza sufficiente, rispondi: cosa manca e quali documenti servono.
4) Scrivi SEMPRE in italiano.
5) Restituisci SOLO JSON (niente testo extra).

Domanda:
{question_text}

Contesti (lista JSON, numerati):
{json.dumps(contexts, ensure_ascii=False, indent=2)}

Formato di output (solo JSON):
{json.dumps(schema, ensure_ascii=False)}
"""


def nli_judge_prompt(premise: str, hypothesis: str) -> str:
    """Prompt per giudizio NLI (contraddizioni) in output JSON.

    Nota: i valori del campo 'label' restano in inglese per stabilità applicativa.
    """

    schema = {"label": "entailed|contradicts|unknown", "score": 0.0, "rationale": "breve"}

    return f"""Sei un giudice NLI molto severo.
Decidi se la premessa supporta l'ipotesi.
Scrivi SEMPRE in italiano.

Premessa:
{premise}

Ipotesi:
{hypothesis}

Regole:
- label = 'entailed' se la premessa implica chiaramente l'ipotesi
- label = 'contradicts' se la premessa la contraddice
- altrimenti label = 'unknown'
- score in [0,1] indica quanto sei sicuro

Restituisci SOLO JSON:
{json.dumps(schema, ensure_ascii=False)}
"""

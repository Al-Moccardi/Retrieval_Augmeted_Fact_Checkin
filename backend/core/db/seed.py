from __future__ import annotations
import json
from pathlib import Path
from backend.core.audit.db import now_iso

QUESTIONNAIRE_CANDIDATES = [
    Path("data/questionnaire_all_classes_point_of_alert.json"),
    Path("data/questionnaire_default.json"),
]


def _pick_questionnaire_path() -> Path | None:
    for p in QUESTIONNAIRE_CANDIDATES:
        if p.exists() and p.is_file():
            return p
    return None

def seed_case_if_empty(con) -> None:
    if con.execute("SELECT COUNT(*) FROM cases").fetchone()[0] > 0:
        return
    ts = now_iso()
    con.execute(
        "INSERT INTO cases(case_id, customer_name, status, created_at, updated_at) VALUES (?,?,?,?,?)",
        ("CASE_001", "Netwice Demo Co.", "Intervista in attesa", ts, ts),
    )
    con.commit()

def upsert_questions(con, questions: list[dict]) -> dict:
    ts = now_iso()
    for q in questions:
        # Noise-free questionnaire: persist ONLY the core fields.
        # Any auxiliary metadata (required_fields, expected_docs, sources,
        # radar_meta, sheet/area, etc.) must NOT influence retrieval, scoring
        # or the PDF. Keeping these empty prevents template leakage.
        con.execute(
            "INSERT OR REPLACE INTO questions("
            "question_id, category, criticality, question_text, "
            "required_fields_json, expected_docs_json, sources_json, radar_meta_json"
            ") VALUES (?,?,?,?,?,?,?,?)",
            (
                q["question_id"],
                q.get("category","Company"),
                float(q.get("criticality", 1.0)),
                q["question_text"],
                json.dumps([], ensure_ascii=False),
                json.dumps([], ensure_ascii=False),
                json.dumps([], ensure_ascii=False),
                json.dumps({}, ensure_ascii=False),
            )
        )
    con.commit()
    return {"ok": True, "count": len(questions), "updated_at": ts}

def seed_questions_if_empty(con) -> None:
    # Bootstrap/upgrade: se esiste gia' un set domande molto piccolo (es. demo),
    # aggiorna automaticamente al questionario completo incluso nel pacchetto.
    # Questo evita che un DB persistente "vecchio" resti bloccato su 5 domande.
    n = int(con.execute("SELECT COUNT(*) FROM questions").fetchone()[0] or 0)
    # Aggiorna automaticamente fino al set completo incluso nel pacchetto.
    # Soglia alzata per consentire upgrade (es. 174 -> 236) su DB persistenti.
    if n >= 200:
        return
    qpath = _pick_questionnaire_path()
    if qpath is None:
        return
    questions = json.loads(qpath.read_text(encoding="utf-8"))
    upsert_questions(con, questions)

from __future__ import annotations
import sqlite3
from pathlib import Path
import datetime as dt

SCHEMA = '''
CREATE TABLE IF NOT EXISTS cases (
  case_id TEXT PRIMARY KEY,
  customer_name TEXT,
  status TEXT,
  created_at TEXT,
  updated_at TEXT
);

CREATE TABLE IF NOT EXISTS questions (
  question_id TEXT PRIMARY KEY,
  category TEXT,
  criticality REAL,
  question_text TEXT,
  required_fields_json TEXT,
  expected_docs_json TEXT,

  -- (opzionale) elenco siti/fonti utili per l'operatore (JSON)
  sources_json TEXT,

  -- (opzionale) metadati del Radar/Point of Alert (JSON)
  radar_meta_json TEXT
);

CREATE TABLE IF NOT EXISTS qa_runs (
  run_id TEXT PRIMARY KEY,
  case_id TEXT,
  question_id TEXT,
  source TEXT,
  answer_text TEXT,
  evidence_json TEXT,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS qa_metrics (
  metric_id TEXT PRIMARY KEY,
  case_id TEXT,
  question_id TEXT,
  rag_groundedness REAL,
  rag_retrieval_quality REAL,
  coherence_similarity REAL,
  contradiction_score REAL,

  -- Valutazione documentale per domanda (RAG-centric)
  doc_faithfulness REAL,
  doc_completeness REAL,
  doc_coherence REAL,
  doc_citation_quality REAL,
  doc_source_diversity REAL,
  doc_score_01 REAL,
  doc_score_1_10 INTEGER,
  doc_eval_json TEXT,

  voice_time_to_first_speech REAL,
  voice_pause_count INTEGER,
  voice_longest_pause REAL,
  voice_total_pause REAL,
  voice_filler_rate REAL,
  voice_speech_rate_wpm REAL,
  stt_latency_sec REAL,
  audio_duration_sec REAL,
  composite_score REAL,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS case_scores (
  score_id TEXT PRIMARY KEY,
  case_id TEXT,
  case_score REAL,
  case_band TEXT,
  drivers_json TEXT,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS feedback (
  feedback_id TEXT PRIMARY KEY,
  case_id TEXT,
  question_id TEXT,
  target TEXT,
  vote INTEGER,
  comment TEXT,
  created_at TEXT
);

-- Domande di interlocuzione generate nella fase di Fact Checking
CREATE TABLE IF NOT EXISTS followups (
  followup_id TEXT PRIMARY KEY,
  case_id TEXT,
  base_question_id TEXT,
  question_text TEXT,
  rationale TEXT,
  -- 'top10' (consolidato) | 'per_question'
  followup_type TEXT,
  -- 1=massima priorita', 5=minima
  priority INTEGER,
  -- score interno per ordinamento (mai mostrato come metrica "scientifica")
  score REAL,
  -- lista JSON di question_id correlati (per follow-up consolidati)
  related_question_ids_json TEXT,
  status TEXT,
  created_at TEXT
);


-- Valutazioni qualitative (report ispettivo).
-- Le metriche quantitative restano in qa_metrics ma NON devono emergere nel PDF.
CREATE TABLE IF NOT EXISTS qa_assessments (
  assessment_id TEXT PRIMARY KEY,
  case_id TEXT,
  question_id TEXT,
  conformity TEXT,
  risk_level TEXT,
  interview_priority TEXT,
  assessment_json TEXT,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS case_summaries (
  summary_id TEXT PRIMARY KEY,
  case_id TEXT,
  overall_opinion TEXT,
  summary_json TEXT,
  created_at TEXT
);

-- Valutazione umana dei documenti (rating + feedback libero).
-- Usata nella pagina Fact Checking per annotare i file caricati.
CREATE TABLE IF NOT EXISTS document_reviews (
  review_id TEXT PRIMARY KEY,
  case_id TEXT,
  doc_name TEXT,
  rating_1_5 INTEGER,
  feedback TEXT,
  created_at TEXT,
  updated_at TEXT
);


-- Valutazione umana del report complessivo (rating + giudizio + note).
-- Usata in Fact Checking per valutare il report generato (non i singoli documenti).
CREATE TABLE IF NOT EXISTS report_reviews (
  review_id TEXT PRIMARY KEY,
  case_id TEXT,
  report_kind TEXT,
  rating_1_10 INTEGER,
  judgement TEXT,
  feedback TEXT,
  created_at TEXT,
  updated_at TEXT
);

-- Persistenza job fact-checking (evita stato solo in-memory)
CREATE TABLE IF NOT EXISTS factcheck_jobs (
  job_id TEXT PRIMARY KEY,
  case_id TEXT,
  status TEXT,
  progress INTEGER,
  error TEXT,
  result_json TEXT,
  created_at TEXT,
  updated_at TEXT
);
'''


def connect(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path, check_same_thread=False)
    con.execute("PRAGMA journal_mode=WAL;")
    return con

def init_db(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA)
    _migrate(con)
    con.commit()


def _migrate(con: sqlite3.Connection) -> None:
    """Migrazioni leggere (ALTER TABLE) per DB esistenti."""

    def cols(table: str) -> set[str]:
        return {r[1] for r in con.execute(f"PRAGMA table_info({table})").fetchall()}

    def ensure(table: str, col_def: str):
        name = col_def.split()[0]
        if name not in cols(table):
            con.execute(f"ALTER TABLE {table} ADD COLUMN {col_def}")

    if "qa_metrics" in {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}:
        ensure("qa_metrics", "doc_faithfulness REAL")
        ensure("qa_metrics", "doc_completeness REAL")
        ensure("qa_metrics", "doc_coherence REAL")
        ensure("qa_metrics", "doc_citation_quality REAL")
        ensure("qa_metrics", "doc_source_diversity REAL")
        ensure("qa_metrics", "doc_score_01 REAL")
        ensure("qa_metrics", "doc_score_1_10 INTEGER")
        ensure("qa_metrics", "doc_eval_json TEXT")

    # Followups: versione consolidata (Top 10) e ordinamento per criticita'
    if "followups" in {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}:
        ensure("followups", "followup_type TEXT")
        ensure("followups", "priority INTEGER")
        ensure("followups", "score REAL")
        ensure("followups", "related_question_ids_json TEXT")

    # Questions: aggiunte non distruttive per arricchire il questionario (siti/fonti + metadati Radar)
    if "questions" in {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}:
        ensure("questions", "sources_json TEXT")
        ensure("questions", "radar_meta_json TEXT")

def now_iso() -> str:
    return dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"

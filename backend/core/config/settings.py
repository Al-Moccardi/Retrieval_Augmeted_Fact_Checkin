from __future__ import annotations
import os
from dataclasses import dataclass

@dataclass(frozen=True)
class Settings:
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "/app/vectorstore")
    audit_db_path: str = os.getenv("AUDIT_DB_PATH", "/app/audit/audit.sqlite")

    # Modello di embedding (multilingua, adatto anche all'italiano)
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )

    llm_provider: str = os.getenv("LLM_PROVIDER", "mock").lower()
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    # Default sicuro: nei setup Ollama tipicamente e' disponibile llama3:latest.
    # (Se vuoi un altro modello, imposta OLLAMA_MODEL nel .env)
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3:latest")

    # Modelli dedicati per analisi a 2 passaggi (SLM -> LLM grande)
    ollama_model_small: str = os.getenv("OLLAMA_MODEL_SMALL", os.getenv("OLLAMA_MODEL", "llama3:latest"))
    ollama_model_large: str = os.getenv("OLLAMA_MODEL_LARGE", os.getenv("OLLAMA_MODEL", "llama3:latest"))

    # Segreto (opzionale) per firma digitale del report
    report_signing_secret: str = os.getenv("REPORT_SIGNING_SECRET", "netwice")

    # Base URL pubblico usato per QR code nel PDF (es. https://api.netwice.local).
    # Se non impostato, default prudente per ambienti locali.
    public_base_url: str = os.getenv("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/")

    # Timeout per chiamate Ollama (secondi). Su CPU e modelli 8B puo' servire > 180s.
    ollama_timeout_sec: int = int(os.getenv("OLLAMA_TIMEOUT_SEC", "600"))

    
    # -----------------------------
    # Optional: provider dedicated to SECTION rewriting in PDF
    # -----------------------------
    # When enabled, the system will run one LLM call per narrative section (executive summary,
    # interview plan, integrity notes, operational next steps, etc.) and then a final synthesis call.
    pdf_rewrite_sections: bool = os.getenv("PDF_REWRITE_SECTIONS", "false").lower() in ("1","true","yes","y")
    section_report_provider: str = os.getenv("SECTION_REPORT_PROVIDER", "").lower().strip()  # ""|ollama|openai|mock
    section_report_model: str = os.getenv("SECTION_REPORT_MODEL", "").strip()

# -----------------------------
    # Optional: provider dedicated to FINAL PDF synthesis
    # -----------------------------
    # This does not change the fact-checking pipeline (RAG/metrics/assessments).
    # It only affects the final narrative sections in the PDF (conclusion + follow-ups).
    final_report_provider: str = os.getenv("FINAL_REPORT_PROVIDER", "").lower().strip()  # ""|ollama|openai|mock
    final_report_model: str = os.getenv("FINAL_REPORT_MODEL", "").strip()

    # OpenAI (used only if FINAL_REPORT_PROVIDER=openai or LLM_PROVIDER=openai)
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "").strip()  # optional
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    openai_timeout_sec: int = int(os.getenv("OPENAI_TIMEOUT_SEC", "90"))

    # Indice lessicale (TF-IDF "BM25-like") per retrieval ibrido.
    bm25_dir: str = os.getenv("BM25_DIR", "/app/vectorstore/bm25")

    # RAG avanzato (v2)
    rag_pipeline: str = os.getenv("RAG_PIPELINE", "v2").lower()  # v1|v2
    rag_multiquery_n: int = int(os.getenv("RAG_MULTIQUERY_N", "5"))
    rag_topk_embed: int = int(os.getenv("RAG_TOPK_EMBED", "30"))
    rag_topk_lex: int = int(os.getenv("RAG_TOPK_LEX", "30"))
    rag_rerank_enable: bool = os.getenv("RAG_RERANK_ENABLE", "false").lower() in ("1","true","yes","y")
    rag_rerank_keep: int = int(os.getenv("RAG_RERANK_KEEP", "10"))
    rag_max_context_chars: int = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "18000"))
    rag_parent_expansion: bool = os.getenv("RAG_PARENT_EXPANSION", "true").lower() in ("1","true","yes","y")
    rag_verify_enable: bool = os.getenv("RAG_VERIFY_ENABLE", "false").lower() in ("1","true","yes","y")
    rag_max_agent_steps: int = int(os.getenv("RAG_MAX_AGENT_STEPS", "2"))

    # Chunking v2 (parent/child)
    chunk_child_max_chars: int = int(os.getenv("CHUNK_CHILD_MAX_CHARS", "900"))
    chunk_child_overlap: int = int(os.getenv("CHUNK_CHILD_OVERLAP", "120"))
    chunk_child_min_chars: int = int(os.getenv("CHUNK_CHILD_MIN_CHARS", "60"))
    chunk_parent_max_chars: int = int(os.getenv("CHUNK_PARENT_MAX_CHARS", "2200"))
    chunk_parent_overlap: int = int(os.getenv("CHUNK_PARENT_OVERLAP", "200"))

    # Arricchimento web opzionale in fase di ingest (stile OSINT aziendale).
    # Quando abilitato, il backend:
    #  - legge gli identificativi da data/raw/<CASO>/case_metadata.json
    #  - esegue una ricerca web (SerpAPI) sull'azienda
    #  - scarica un numero limitato di pagine e ne estrae il testo leggibile
    #  - salva gli snapshot in data/raw/<CASO>/web/ e li indicizza nel vectorstore
    web_enrich_enable: bool = os.getenv("WEB_ENRICH_ENABLE", "false").lower() in ("1","true","yes","y")
    web_enrich_max_pages: int = int(os.getenv("WEB_ENRICH_MAX_PAGES", "6"))
    web_enrich_timeout_sec: int = int(os.getenv("WEB_ENRICH_TIMEOUT_SEC", "15"))
    web_enrich_respect_robots: bool = os.getenv("WEB_ENRICH_RESPECT_ROBOTS", "true").lower() in ("1","true","yes","y")
    web_enrich_user_agent: str = os.getenv("WEB_ENRICH_USER_AGENT", "NetwiceBot/0.1 (+contact: ops@example.com)")
    web_enrich_allow_domains: str = os.getenv("WEB_ENRICH_ALLOW_DOMAINS", "")  # allowlist opzionale, separata da virgole
    web_enrich_block_domains: str = os.getenv("WEB_ENRICH_BLOCK_DOMAINS", "")  # blocklist opzionale, separata da virgole

    # SerpAPI (ricerca web affidabile per enrichment)
    serpapi_api_key: str = os.getenv("SERPAPI_API_KEY", "")
    serpapi_engine: str = os.getenv("SERPAPI_ENGINE", "google")
    serpapi_gl: str = os.getenv("SERPAPI_GL", "it")
    serpapi_hl: str = os.getenv("SERPAPI_HL", "it")

    # -----------------------------
    # Fact checking: multi-agent + performance
    # -----------------------------
    # Limite massimo di concorrenza per l'elaborazione delle domande (thread).
    # Valori alti possono sovraccaricare Ollama e/o SQLite.
    factcheck_max_concurrency: int = int(os.getenv("FACTCHECK_MAX_CONCURRENCY", "6"))

    # Abilita una sintesi per categoria (1 chiamata LLM per categoria).
    factcheck_category_summary: bool = os.getenv("FACTCHECK_CATEGORY_SUMMARY", "false").lower() in ("1", "true", "yes", "y")

    # Batch: dimensione batch per chiamate LLM durante fact-checking.
    # Riduce drasticamente il numero di chiamate (e quindi i timeout) mantenendo TUTTE le richieste elaborate.
    factcheck_batch_size: int = int(os.getenv("FACTCHECK_BATCH_SIZE", "10"))

    # Quanti passaggi (evidenze) massimo per singola richiesta nel prompt di fact-checking.
    factcheck_passages_per_question: int = int(os.getenv("FACTCHECK_PASSAGES_PER_QUESTION", "3"))

    # Lunghezza massima (caratteri) per singolo passaggio incluso nei prompt.
    factcheck_passage_max_chars: int = int(os.getenv("FACTCHECK_PASSAGE_MAX_CHARS", "550"))

    # Budget massimo (caratteri) complessivo per prompt batch (difensivo).
    factcheck_batch_max_chars: int = int(os.getenv("FACTCHECK_BATCH_MAX_CHARS", "52000"))

    # Se True serializza anche le query di lettura sul vectorstore (piu' sicuro, meno veloce).
    factcheck_vectorstore_read_lock: bool = os.getenv("FACTCHECK_VECTORSTORE_READ_LOCK", "false").lower() in ("1", "true", "yes", "y")

    # Modalita' veloce: riduce chiamate LLM accessorie (es. top10 consolidati via fallback deterministico).
    factcheck_fast_mode: bool = os.getenv("FACTCHECK_FAST_MODE", "true").lower() in ("1", "true", "yes", "y")

    # Post-processing qualitativo (agent question critic)
    qualitative_batch_size: int = int(os.getenv("QUALITATIVE_BATCH_SIZE", "20"))
    qualitative_max_concurrency: int = int(os.getenv("QUALITATIVE_MAX_CONCURRENCY", "4"))

    # Ingest performance knobs
    ingest_max_workers: int = int(os.getenv("INGEST_MAX_WORKERS", "4"))
    ingest_upsert_batch_size: int = int(os.getenv("INGEST_UPSERT_BATCH_SIZE", "1200"))


    # AuthN/AuthZ (simple API-key RBAC)
    admin_api_key: str = os.getenv("ADMIN_API_KEY", "")
    analyst_api_key: str = os.getenv("ANALYST_API_KEY", "")

    # Fact-check job persistence cleanup (seconds)
    factcheck_job_ttl_sec: int = int(os.getenv("FACTCHECK_JOB_TTL_SEC", "86400"))

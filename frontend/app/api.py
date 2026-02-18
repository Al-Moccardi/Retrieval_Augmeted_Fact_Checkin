from __future__ import annotations

import os
import requests

BACKEND_URL = os.getenv("BACKEND_URL", "http://backend:8000").rstrip("/")

# Timeout dedicato al download/generazione PDF (può richiedere molti minuti)
PDF_TIMEOUT_SEC = int(os.getenv("FRONTEND_PDF_TIMEOUT_SEC", "600"))


def _url(path: str) -> str:
    return BACKEND_URL + path


def _safe_json(resp: requests.Response) -> dict:
    """Ritorna sempre un dict, anche se il backend risponde con testo/HTML.

    Serve a prevenire crash lato Streamlit (JSONDecodeError).
    """
    try:
        return resp.json()
    except Exception:
        return {"ok": False, "error": f"Risposta backend non JSON (status {resp.status_code})", "raw": (resp.text or "")[:500]}


def health():
    return _safe_json(requests.get(_url("/health"), timeout=30))


def list_cases():
    data = _safe_json(requests.get(_url("/cases"), timeout=30))
    return data.get("cases", [])


def get_case(case_id: str) -> dict:
    return _safe_json(requests.get(_url(f"/cases/{case_id}"), timeout=30))


def list_case_documents(case_id: str) -> list[dict]:
    data = _safe_json(requests.get(_url(f"/cases/{case_id}/documents"), timeout=30))
    return data.get("documents", [])


def get_document_reviews(case_id: str) -> list[dict]:
    data = _safe_json(requests.get(_url(f"/cases/{case_id}/documents/reviews"), timeout=30))
    return data.get("reviews", [])


def save_document_reviews(case_id: str, reviews: list[dict]) -> dict:
    return _safe_json(requests.post(_url(f"/cases/{case_id}/documents/reviews"), json={"reviews": reviews}, timeout=60))


def save_case(case_id: str, status: str = "Salvata") -> dict:
    return _safe_json(requests.post(_url(f"/cases/{case_id}/save"), json={"status": status}, timeout=30))




def get_report_review(case_id: str, report_kind: str = "fact_checking") -> dict:
    return _safe_json(requests.get(_url(f"/cases/{case_id}/report/review"), params={"report_kind": report_kind}, timeout=30))


def save_report_review(case_id: str, rating_1_10: int | None, judgement: str, feedback: str, report_kind: str = "fact_checking") -> dict:
    payload = {
        "report_kind": report_kind,
        "rating_1_10": rating_1_10,
        "judgement": judgement,
        "feedback": feedback,
    }
    return _safe_json(requests.post(_url(f"/cases/{case_id}/report/review"), json=payload, timeout=60))


def list_report_reviews(limit: int = 200, report_kind: str | None = None) -> list[dict]:
    params = {"limit": int(limit)}
    if report_kind:
        params["report_kind"] = report_kind
    data = _safe_json(requests.get(_url("/report/reviews"), params=params, timeout=30))
    return data.get("reviews", [])


def export_case_zip(case_id: str) -> dict:
    """Scarica la pratica salvata in formato ZIP.

    Ritorna {ok: True, bytes: ..., filename: ...} oppure {ok: False, error: ...}
    """
    resp = requests.get(_url(f"/cases/{case_id}/export"), timeout=180)
    ctype = (resp.headers.get("content-type") or "").lower()
    if "application/zip" in ctype:
        filename = f"{case_id}.zip"
        cd = resp.headers.get("content-disposition") or ""
        if "filename=" in cd:
            try:
                filename = cd.split("filename=")[-1].strip().strip('"')
            except Exception:
                pass
        return {"ok": True, "bytes": resp.content, "filename": filename}

    data = _safe_json(resp)
    return {"ok": False, "error": data.get("error") or f"Errore export (status {resp.status_code})."}


def download_case_pdf(case_id: str) -> dict:
    """Scarica il PDF report della pratica.

    Ritorna {ok: True, bytes: ..., filename: ...} oppure {ok: False, error: ...}
    """
    resp = requests.get(_url(f"/cases/{case_id}/report/pdf"), timeout=600)
    ctype = (resp.headers.get("content-type") or "").lower()
    if "application/pdf" in ctype and resp.content:
        filename = f"report_{case_id}.pdf"
        cd = resp.headers.get("content-disposition") or ""
        if "filename=" in cd:
            try:
                filename = cd.split("filename=")[-1].strip().strip('"')
            except Exception:
                pass
        return {"ok": True, "bytes": resp.content, "filename": filename}

    data = _safe_json(resp)
    return {"ok": False, "error": data.get("error") or f"Errore PDF (status {resp.status_code})."}


def upload_brand_logos(logo_left: tuple[str, bytes] | None, logo_right: tuple[str, bytes] | None) -> dict:
    """Carica/sostituisce i 2 loghi usati in testa al PDF.

    Args:
        logo_left: (filename, bytes) or None
        logo_right: (filename, bytes) or None
    """
    files = {}
    if logo_left is not None:
        files["logo_left"] = (logo_left[0], logo_left[1])
    if logo_right is not None:
        files["logo_right"] = (logo_right[0], logo_right[1])
    if not files:
        return {"ok": False, "error": "Nessun logo fornito."}
    resp = requests.post(_url("/branding/logos"), files=files, timeout=60)
    return _safe_json(resp)


def get_brand_logo_bytes(side: str) -> dict:
    """Scarica un logo (left/right) dal backend."""
    try:
        resp = requests.get(_url(f"/branding/logo/{side}"), timeout=30)
        if resp.status_code == 200 and resp.content:
            return {"ok": True, "bytes": resp.content, "content_type": resp.headers.get("content-type") or "image/png"}
        data = _safe_json(resp)
        return {"ok": False, "error": data.get("error") or data.get("detail") or "Logo non disponibile"}
    except Exception as e:
        return {"ok": False, "error": f"Errore rete: {type(e).__name__}"}


def ingest(case_id: str, enrich_web: bool | None = None):
    params = {}
    if enrich_web is not None:
        params["enrich_web"] = str(enrich_web).lower()
    return _safe_json(requests.post(_url(f"/cases/{case_id}/ingest"), params=params, timeout=600))


# Compatibilita': alcune pagine importano `ingest_case`.
# Manteniamo entrambi i nomi per evitare ImportError e mismatch tra versioni.
def ingest_case(case_id: str, enrich_web: bool | None = None):
    return ingest(case_id=case_id, enrich_web=enrich_web)


def create_case(case_id: str | None, customer_name: str, practice_date: str | None = None, officer_name: str | None = None, bank_name: str | None = None):
    payload = {
        "case_id": case_id or "",
        "customer_name": customer_name,
    }
    if practice_date:
        payload["practice_date"] = practice_date
    if officer_name:
        payload["officer_name"] = officer_name
    if bank_name:
        payload["bank_name"] = bank_name
    return _safe_json(requests.post(_url("/cases/create"), json=payload, timeout=30))


def upload_case_files(case_id: str, files: list[tuple[str, bytes]]):
    """files: lista di (filename, bytes)."""
    multipart = [("files", (name, blob)) for name, blob in files]
    return _safe_json(requests.post(_url(f"/cases/{case_id}/upload"), files=multipart, timeout=600))


def factcheck_case(case_id: str, payload: dict | None = None, poll_every_sec: float = 2.0, max_wait_sec: int = 6 * 60 * 60):
    """Avvia il fact checking come JOB asincrono e fa polling finché non termina.

    Evita il ReadTimeout di Streamlit/requests per analisi lunghe.
    """
    import time

    payload = payload or {}
    payload.setdefault("fast_mode", True)

    started = _safe_json(
        requests.post(_url(f"/cases/{case_id}/factcheck/start"), json=payload, timeout=60)
    )
    if not (started or {}).get("ok"):
        return started

    job_id = started.get("job_id")
    t0 = time.time()

    while True:
        if time.time() - t0 > max_wait_sec:
            return {"ok": False, "case_id": case_id, "job_id": job_id, "error": "Timeout job factcheck"}

        st = _safe_json(requests.get(_url(f"/factcheck/jobs/{job_id}"), timeout=10))
        if not (st or {}).get("ok"):
            return {"ok": False, "case_id": case_id, "job_id": job_id, "error": "Errore status job", "details": st}

        status = st.get("status")
        if status == "DONE":
            break
        if status == "ERROR":
            return {"ok": False, "case_id": case_id, "job_id": job_id, "error": st.get("error") or "Errore job"}

        time.sleep(poll_every_sec)

    res = _safe_json(requests.get(_url(f"/factcheck/jobs/{job_id}/result"), timeout=300))
    return res


def list_followups(case_id: str, limit: int = 10, include_all: bool = False):
    params = {"limit": int(limit or 10)}
    if include_all:
        params["include_all"] = "true"
    data = _safe_json(requests.get(_url(f"/cases/{case_id}/followups"), params=params, timeout=30))
    return data.get("followups", [])


def followup_human_audio(case_id: str, followup_id: str, file_bytes: bytes, filename: str, lang: str = "it"):
    files = {"file": (filename, file_bytes)}
    return _safe_json(
        requests.post(
            _url(f"/cases/{case_id}/followups/{followup_id}/human_audio"),
            files=files,
            params={"lang": lang},
            timeout=900,
        )
    )


def followup_human_text(case_id: str, followup_id: str, answer_text: str):
    payload = {"answer_text": answer_text, "stt": {"engine": "manual"}, "voice": {}}
    return _safe_json(requests.post(_url(f"/cases/{case_id}/followups/{followup_id}/human_text"), json=payload, timeout=120))


def get_questions():
    data = _safe_json(requests.get(_url("/questions"), timeout=30))
    return data.get("questions", [])


def upload_questions(questions: list[dict]):
    return _safe_json(requests.post(_url("/questions/upload"), json={"questions": questions}, timeout=60))


def rag_answer(case_id: str, question_id: str, question_text: str):
    resp = requests.post(
        _url(f"/cases/{case_id}/questions/{question_id}/rag"),
        json={"question_text": question_text},
        timeout=600,
    )
    data = _safe_json(resp)

    # Il backend dovrebbe restituire sempre {ok:..., rag: {...}}.
    if not data.get("ok", False):
        err = data.get("error") or "Errore durante la generazione RAG."
        return {"answer": err, "citations": [], "confidence": 0.0, "error": err}

    rag = data.get("rag") or {}
    # normalizza per garantire campi presenti
    if "answer" not in rag:
        rag["answer"] = "Risposta non disponibile."
    if "citations" not in rag:
        rag["citations"] = []
    if "rag_confidence" in rag and "confidence" not in rag:
        rag["confidence"] = rag.get("rag_confidence")
    return rag


def human_text(case_id: str, question_id: str, answer_text: str, voice=None, stt=None):
    payload = {"answer_text": answer_text, "voice": voice or {}, "stt": stt or {"engine": "manual"}}
    data = _safe_json(requests.post(_url(f"/cases/{case_id}/questions/{question_id}/human_text"), json=payload, timeout=60))
    return data.get("human", {"answer": "Risposta non disponibile."})


def human_audio(case_id: str, question_id: str, file_bytes: bytes, filename: str, lang: str = "it"):
    files = {"file": (filename, file_bytes)}
    return _safe_json(
        requests.post(
            _url(f"/cases/{case_id}/questions/{question_id}/human_audio"),
            files=files,
            params={"lang": lang},
            timeout=900,
        )
    )


def get_runs(case_id: str, question_id: str):
    data = _safe_json(requests.get(_url(f"/cases/{case_id}/questions/{question_id}/runs"), timeout=30))
    return data.get("runs", [])


def compute_question_metrics(case_id: str, question_id: str, weights: dict | None = None):
    data = _safe_json(
        requests.post(
            _url(f"/cases/{case_id}/questions/{question_id}/metrics"),
            json={"weights": weights} if weights else {},
            timeout=120,
        )
    )
    return data.get("metrics", {})


def get_case_metrics(case_id: str):
    data = _safe_json(requests.get(_url(f"/cases/{case_id}/metrics"), timeout=30))
    return data.get("metrics", [])


def score_case(case_id: str):
    return _safe_json(requests.post(_url(f"/cases/{case_id}/score"), timeout=120))


def get_scores(case_id: str):
    data = _safe_json(requests.get(_url(f"/cases/{case_id}/scores"), timeout=30))
    return data.get("scores", [])


def get_case_report_pdf(case_id: str, bank_name: str | None = None) -> dict:
    """Scarica il report PDF del caso.

    Ritorna:
      {ok: True, bytes: <pdf bytes>, filename: "...pdf"}
    oppure
      {ok: False, error: "..."}
    """
    params = {}
    if bank_name:
        params["bank_name"] = bank_name
    try:
        resp = requests.get(_url(f"/cases/{case_id}/report/pdf"), params=params, timeout=PDF_TIMEOUT_SEC)
    except requests.exceptions.ReadTimeout:
        return {
            "ok": False,
            "error": (
                f"Timeout durante la generazione del report PDF (>{PDF_TIMEOUT_SEC}s). "
                "Riprova o aumenta FRONTEND_PDF_TIMEOUT_SEC nell'ambiente frontend."
            ),
        }
    except requests.RequestException as e:
        return {"ok": False, "error": f"Errore rete durante download PDF: {type(e).__name__}"}

    ctype = (resp.headers.get("content-type") or "").lower()
    if "application/pdf" in ctype:
        filename = "report.pdf"
        cd = resp.headers.get("content-disposition") or ""
        # Best-effort parse: attachment; filename="..."
        if "filename=" in cd:
            try:
                filename = cd.split("filename=")[-1].strip().strip('"')
            except Exception:
                pass
        return {"ok": True, "bytes": resp.content, "filename": filename}

    data = _safe_json(resp)
    return {"ok": False, "error": data.get("error") or f"Errore durante la generazione del report (status {resp.status_code})."}


def submit_feedback(case_id: str, question_id: str, target: str, vote: int, comment: str = ""):
    return _safe_json(
        requests.post(
            _url("/feedback"),
            json={"case_id": case_id, "question_id": question_id, "target": target, "vote": vote, "comment": comment},
            timeout=30,
        )
    )


def list_feedback(case_id: str | None = None):
    params = {"case_id": case_id} if case_id else {}
    data = _safe_json(requests.get(_url("/feedback"), params=params, timeout=30))
    return data.get("feedback", [])

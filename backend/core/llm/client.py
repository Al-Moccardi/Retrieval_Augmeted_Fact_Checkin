from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import json
import requests

from backend.core.config.settings import Settings
from backend.core.observability import observe_llm_usage


class LLMError(RuntimeError):
    """Errore legato al provider LLM."""


class BaseLLMClient:
    def generate_text(self, prompt: str) -> str:
        raise NotImplementedError

    def generate_json(self, prompt: str) -> Dict[str, Any]:
        raise NotImplementedError


@dataclass
class OpenAIClient(BaseLLMClient):
    """OpenAI client (Chat Completions).

    Used only when explicitly enabled via env (LLM_PROVIDER=openai or FINAL_REPORT_PROVIDER=openai).
    """

    api_key: str
    model: str
    base_url: str = ""
    timeout_sec: int = 90

    def _client(self):
        try:
            from openai import OpenAI  # type: ignore
        except Exception as e:  # pragma: no cover
            raise LLMError(
                "Dipendenza 'openai' mancante. Aggiungi 'openai' in backend/requirements.txt. "
                f"Dettagli: {e}"
            )

        kwargs: Dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        return OpenAI(**kwargs)

    def _call(self, prompt: str) -> str:
        if not (self.api_key or "").strip():
            raise LLMError("OPENAI_API_KEY non impostata")

        client = self._client()
        try:
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "Sei un assistente. Rispondi solo al prompt."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                timeout=self.timeout_sec,
            )
            out = (resp.choices[0].message.content or "") if resp and resp.choices else ""
            observe_llm_usage(prompt, out)
            return out
        except Exception as e:
            raise LLMError(f"OpenAI error: {e}")

    def generate_text(self, prompt: str) -> str:
        try:
            return self._call(prompt)
        except Exception as e:
            return f"Errore LLM (OpenAI): {e}"

    def generate_json(self, prompt: str) -> Dict[str, Any]:
        try:
            txt = self._call(prompt)
        except Exception as e:
            return _fallback_json(prompt, f"Errore LLM (OpenAI): {e}")

        # Soft JSON extraction (consistent with Ollama path)
        start, end = txt.find("{"), txt.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = txt[start : end + 1]
            try:
                return json.loads(candidate)
            except Exception:
                pass

        return _fallback_json(prompt, txt.strip())


def _ollama_list_models(base_url: str, timeout: int = 10) -> List[str]:
    """Ritorna i nomi dei modelli presenti su Ollama (/api/tags)."""
    url = base_url.rstrip("/") + "/api/tags"
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    data = r.json() or {}

    names: List[str] = []
    for m in (data.get("models") or []):
        if isinstance(m, dict):
            n = m.get("name")
            if n:
                names.append(str(n))
    return names


def _pick_best_model(requested: str, available: List[str]) -> Optional[str]:
    """Sceglie un modello disponibile partendo dalla richiesta.

    Regole:
      - match esatto
      - match per base (prima di ':')
      - fallback al primo disponibile
    """
    if not available:
        return None

    req = (requested or "").strip()
    if not req:
        return available[0]

    if req in available:
        return req

    req_base = req.split(":")[0]
    for a in available:
        if a.split(":")[0] == req_base:
            return a

    return available[0]


@dataclass
class OllamaClient(BaseLLMClient):
    base_url: str
    model: str
    timeout_sec: int = 180

    def _call(self, prompt: str) -> str:
        url = self.base_url.rstrip("/") + "/api/generate"

        try:
            resp = requests.post(
                url,
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=self.timeout_sec,
            )
        except requests.RequestException as e:
            raise LLMError(f"Ollama non raggiungibile: {e}")

        # Se il modello non esiste, prova a selezionare un modello disponibile e ritenta una volta.
        if resp.status_code == 404 and "not found" in (resp.text or "").lower():
            try:
                available = _ollama_list_models(self.base_url, timeout=10)
                picked = _pick_best_model(self.model, available)
                if picked and picked != self.model:
                    self.model = picked
                    resp = requests.post(
                        url,
                        json={"model": self.model, "prompt": prompt, "stream": False},
                        timeout=self.timeout_sec,
                    )
            except Exception:
                # Se fallisce il refresh, lasciamo gestire sotto.
                pass

        if resp.status_code != 200:
            raise LLMError(f"Ollama error: {resp.status_code} {resp.text[:300]}")

        try:
            out = (resp.json() or {}).get("response", "")
            observe_llm_usage(prompt, out)
            return out
        except Exception as e:
            raise LLMError(f"Risposta Ollama non valida (JSON): {e}")

    def generate_text(self, prompt: str) -> str:
        try:
            return self._call(prompt)
        except Exception as e:
            return f"Errore LLM (Ollama): {e}"

    def generate_json(self, prompt: str) -> Dict[str, Any]:
        """Genera JSON. Se il modello non ritorna JSON valido, ritorna un fallback *sempre JSON*.

        Questo evita 500 lato API e crash lato frontend.
        """
        try:
            txt = self._call(prompt)
        except Exception as e:
            return _fallback_json(prompt, f"Errore LLM (Ollama): {e}")

        # Estrazione "morbida" del JSON: prende dalla prima "{" all'ultima "}".
        start, end = txt.find("{"), txt.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = txt[start : end + 1]
            try:
                return json.loads(candidate)
            except Exception:
                pass

        # Se non è JSON, ritorna fallback.
        return _fallback_json(prompt, txt.strip())


class MockLLMClient(BaseLLMClient):
    def __init__(self, reason: str | None = None):
        self.reason = reason or (
            "Modalità mock: imposta LLM_PROVIDER=ollama e configura un modello disponibile su Ollama."
        )

    def generate_text(self, prompt: str) -> str:
        return self.reason

    def generate_json(self, prompt: str) -> Dict[str, Any]:
        return _fallback_json(prompt, self.reason)


def _fallback_json(prompt: str, message: str) -> Dict[str, Any]:
    """Fallback deterministico per garantire sempre JSON."""
    msg = (message or "").strip()

    # NLI
    if '"label"' in prompt or "entailed|contradicts|unknown" in prompt:
        return {"label": "unknown", "score": 0.5, "rationale": (msg[:500] or "mock")}

    # RAG
    return {
        "answer": (msg[:2000] or "Risposta non disponibile."),
        "citations": [],
        "confidence": 0.2,
        "error": msg[:500],
    }


def get_llm(settings: Settings, model: str | None = None) -> BaseLLMClient:
    """Inizializza l'LLM.

    - Se LLM_PROVIDER=ollama ma il modello richiesto non è presente, sceglie un modello disponibile.
    - Se non ci sono modelli installati su Ollama, fa fallback a Mock (senza far crashare l'app).
    """
    provider = (settings.llm_provider or "mock").lower()

    if provider == "openai":
        m = (model or settings.openai_model)
        return OpenAIClient(
            api_key=settings.openai_api_key,
            model=m,
            base_url=settings.openai_base_url,
            timeout_sec=getattr(settings, "openai_timeout_sec", 90),
        )

    if provider != "ollama":
        return MockLLMClient()

    base_url = settings.ollama_base_url
    requested = (model or settings.ollama_model)

    try:
        available = _ollama_list_models(base_url, timeout=10)
        if not available:
            return MockLLMClient(
                "Nessun modello Ollama trovato. Esegui: docker compose exec ollama ollama pull <modello> "
                "(es. 'llama3') oppure imposta OLLAMA_MODEL a un modello presente."
            )

        picked = _pick_best_model(requested, available)
        if not picked:
            return MockLLMClient(
                "Impossibile selezionare un modello Ollama. Verifica /api/tags o esegui 'ollama list'."
            )

        return OllamaClient(
            base_url=base_url,
            model=picked,
            timeout_sec=getattr(settings, "ollama_timeout_sec", 180),
        )

    except Exception as e:
        return MockLLMClient(f"Ollama non disponibile: {e}")



def get_section_report_llm(settings: Settings) -> BaseLLMClient:
    """LLM used for per-section narrative rewriting in the PDF.

    Priority:
      1) SECTION_REPORT_PROVIDER if set
      2) fallback to standard get_llm() with a 'large' local model
    """
    prov = (getattr(settings, "section_report_provider", "") or "").strip().lower()
    if not prov:
        return get_llm(settings, model=getattr(settings, "ollama_model_large", None))

    if prov == "openai":
        m = (getattr(settings, "section_report_model", "") or settings.openai_model).strip()
        return OpenAIClient(
            api_key=settings.openai_api_key,
            model=m,
            base_url=settings.openai_base_url,
            timeout_sec=getattr(settings, "openai_timeout_sec", 90),
        )

    if prov == "ollama":
        m = (getattr(settings, "section_report_model", "") or getattr(settings, "ollama_model_large", None) or settings.ollama_model).strip()
        return OllamaClient(base_url=settings.ollama_base_url, model=m, timeout_sec=settings.ollama_timeout_sec)

    # default/mock
    return MockLLMClient()

def get_final_report_llm(settings: Settings) -> BaseLLMClient:
    """LLM used for the *final* PDF narrative (conclusion + follow-ups).

    Priority:
      1) FINAL_REPORT_PROVIDER if set
      2) fallback to standard get_llm()
    """
    prov = (settings.final_report_provider or "").strip().lower()
    if not prov:
        return get_llm(settings, model=getattr(settings, "ollama_model_large", None))

    if prov == "openai":
        m = (settings.final_report_model or settings.openai_model).strip()
        return OpenAIClient(
            api_key=settings.openai_api_key,
            model=m,
            base_url=settings.openai_base_url,
            timeout_sec=getattr(settings, "openai_timeout_sec", 90),
        )

    if prov == "ollama":
        m = (settings.final_report_model or settings.ollama_model_large).strip()
        return get_llm(settings, model=m)

    return MockLLMClient(
        "Modalità mock: imposta FINAL_REPORT_PROVIDER=ollama oppure openai (con OPENAI_API_KEY)."
    )

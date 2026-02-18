from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": int(time.time() * 1000),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "extra", None)
        if isinstance(extra, dict):
            payload.update(extra)
        return json.dumps(payload, ensure_ascii=False)


def get_logger(name: str = "netwice") -> logging.Logger:
    lg = logging.getLogger(name)
    if not lg.handlers:
        h = logging.StreamHandler()
        h.setFormatter(JsonFormatter())
        lg.addHandler(h)
        lg.setLevel(logging.INFO)
        lg.propagate = False
    return lg


@dataclass
class _Metrics:
    requests_total: int = 0
    requests_error: int = 0
    request_latency_ms_total: float = 0.0
    llm_calls_total: int = 0
    llm_prompt_tokens_total: int = 0
    llm_completion_tokens_total: int = 0


_LOCK = threading.Lock()
_MET = _Metrics()


def observe_request(latency_ms: float, status_code: int) -> None:
    with _LOCK:
        _MET.requests_total += 1
        _MET.request_latency_ms_total += float(max(0.0, latency_ms))
        if int(status_code) >= 500:
            _MET.requests_error += 1


def observe_llm_usage(prompt_text: str, completion_text: str) -> None:
    # Approx token estimate ~4 chars/token (best-effort, provider-agnostic)
    p = max(0, len(prompt_text or "") // 4)
    c = max(0, len(completion_text or "") // 4)
    with _LOCK:
        _MET.llm_calls_total += 1
        _MET.llm_prompt_tokens_total += p
        _MET.llm_completion_tokens_total += c


def snapshot_metrics() -> Dict[str, Any]:
    with _LOCK:
        total = max(1, _MET.requests_total)
        return {
            "requests_total": _MET.requests_total,
            "requests_error": _MET.requests_error,
            "request_latency_ms_avg": round(_MET.request_latency_ms_total / total, 2),
            "llm_calls_total": _MET.llm_calls_total,
            "llm_prompt_tokens_total": _MET.llm_prompt_tokens_total,
            "llm_completion_tokens_total": _MET.llm_completion_tokens_total,
        }

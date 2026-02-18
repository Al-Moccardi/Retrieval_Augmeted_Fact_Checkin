from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


def _safe_json_loads(txt: Any, default: Any):
    try:
        if txt is None:
            return default
        if isinstance(txt, (dict, list)):
            return txt
        s = str(txt)
        if not s.strip():
            return default
        return json.loads(s)
    except Exception:
        return default


@dataclass(frozen=True)
class QuestionRow:
    """Riga domanda caricata dal DB."""

    question_id: str
    category: str
    criticality: float
    question_text: str
    required_fields: List[str]
    sources: List[Dict[str, Any]]
    radar_meta: Dict[str, Any]


@dataclass(frozen=True)
class CategoryProfile:
    """Profilo operativo per un agente di categoria."""

    code: str
    name: str
    focus: str
    style: str
    checklist: List[str]


def parse_question_row(rec: Dict[str, Any]) -> QuestionRow:
    return QuestionRow(
        question_id=str(rec.get("question_id") or "").strip(),
        category=str(rec.get("category") or "").strip(),
        criticality=float(rec.get("criticality") or 1.0),
        question_text=str(rec.get("question_text") or "").strip(),
        required_fields=[str(x).strip() for x in (_safe_json_loads(rec.get("required_fields_json"), []) or []) if str(x).strip()],
        sources=[x for x in (_safe_json_loads(rec.get("sources_json"), []) or []) if isinstance(x, dict)],
        radar_meta=_safe_json_loads(rec.get("radar_meta_json"), {}) or {},
    )


def normalize_sources(sources: Optional[List[Dict[str, Any]]]) -> List[Dict[str, str]]:
    clean: List[Dict[str, str]] = []
    seen = set()
    for s in (sources or []):
        if not isinstance(s, dict):
            continue
        dom = str(s.get("domain") or "").strip().lower()
        url = str(s.get("url") or "").strip()
        key = (dom, url)
        if (dom or url) and key not in seen:
            seen.add(key)
            clean.append({"domain": dom, "url": url})
    return clean

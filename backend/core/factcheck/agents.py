from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from backend.core.factcheck.models import CategoryProfile, QuestionRow, normalize_sources


def _clean(s: Any) -> str:
    return str(s or "").replace("\u00a0", " ").strip()


def _short_list(xs: List[str], n: int = 6) -> str:
    xs = [x for x in (xs or []) if _clean(x)]
    if not xs:
        return ""
    xs = xs[:n]
    return " • ".join(xs)


# ---------------------------------------------------------------------------
# Profili: agenti specializzati per categoria
# ---------------------------------------------------------------------------


CATEGORY_PROFILES: Dict[str, CategoryProfile] = {
    # Persone
    "P": CategoryProfile(
        code="P",
        name="Persone",
        focus=(
            "Identificazione, titolarità effettiva, coerenza anagrafica/documentale, segnali AML/PEP/sanzioni "
            "(solo se presenti nei documenti)."
        ),
        style=(
            "Tono prudente e operativo; evidenzia discrepanze tra documenti (nome, CF, data/luogo, ruoli) "
            "e mancanze di prova." 
        ),
        checklist=[
            "Coerenza dati anagrafici (nome, data, luogo)",
            "Coerenza Codice Fiscale / ID", 
            "Ruolo e poteri (legale rappresentante / deleghe)",
            "Segnali di documenti alterati / incompleti", 
            "Prove di residenza / domicilio se richiesto",
        ],
    ),
    # Corporate
    "C": CategoryProfile(
        code="C",
        name="Corporate",
        focus=(
            "Assetto societario, governance, poteri di firma, UBO, visure/atti e coerenza tra registri e documenti." 
        ),
        style=(
            "Tono formale e ispettivo; segnala incongruenze tra visure, statuti, delibere e dichiarazioni." 
        ),
        checklist=[
            "Visura / registri: coerenza dati societari", 
            "Poteri di firma e deleghe", 
            "Struttura proprietaria e UBO", 
            "Coerenza sede legale/operativa", 
            "Documenti costitutivi e modifiche", 
        ],
    ),
    # Enterprise
    "E": CategoryProfile(
        code="E",
        name="Enterprise",
        focus=(
            "Solidità e coerenza operativa/finanziaria (solo da documenti): bilanci, fatturato dichiarato, clienti/fornitori, "
            "indicatori di continuità aziendale." 
        ),
        style=(
            "Tono analitico e prudente; evitare stime non supportate; preferire richieste integrative mirate." 
        ),
        checklist=[
            "Coerenza dati economico-finanziari dichiarati", 
            "Presenza bilanci/estratti contabili", 
            "Coerenza contratti principali", 
            "Segnali di stress (ritardi, contestazioni) se documentati", 
        ],
    ),
    # Operations
    "O": CategoryProfile(
        code="O",
        name="Operations",
        focus=(
            "Processi operativi, compliance, controlli interni e tracciabilità (solo da evidenze)."
        ),
        style=(
            "Tono operativo; evidenzia gap procedurali/documentali e rischi di esecuzione." 
        ),
        checklist=[
            "Procedure e policy disponibili", 
            "Tracciabilità operazioni e responsabilità", 
            "Controlli interni e segregazione ruoli", 
            "KYC/AML operativi (se documentati)", 
        ],
    ),
    # Trasversali (fallback)
    "T": CategoryProfile(
        code="T",
        name="Trasversali",
        focus=(
            "Verifiche incrociate e coerenza complessiva tra sezioni e documenti." 
        ),
        style=(
            "Tono sintetico; segnala mismatch tra dichiarazioni e documenti." 
        ),
        checklist=[
            "Coerenza cross-document", 
            "Duplicati / incongruenze", 
            "Completezza minima dei set documentali", 
        ],
    ),
}


def get_profile(category: str) -> CategoryProfile:
    c = (category or "").strip().upper()
    # Normalizza categorie più verbose (es. "People")
    if c.startswith("P"):
        return CATEGORY_PROFILES["P"]
    if c.startswith("C"):
        return CATEGORY_PROFILES["C"]
    if c.startswith("E"):
        return CATEGORY_PROFILES["E"]
    if c.startswith("O"):
        return CATEGORY_PROFILES["O"]
    return CATEGORY_PROFILES["T"]


@dataclass
class CategoryAgent:
    """Agente specializzato per una categoria Radar.

    L'agente NON inventa contenuti: aggiunge solo contesto operativo al prompt.
    """

    profile: CategoryProfile

    def decorate_question(self, q: QuestionRow) -> str:
        sources = normalize_sources(q.sources)
        src_domains = [s.get("domain") for s in sources if s.get("domain")]
        src_urls = [s.get("url") for s in sources if s.get("url")]

        radar = q.radar_meta or {}
        descr = _clean(radar.get("descrizione") or radar.get("Form preliminare e verifiche incrociate") or "")
        cosa = _clean(radar.get("cosa") or "")
        ob = _clean(radar.get("perche") or radar.get("obiettivo") or radar.get("Obiettivo") or "")
        come = _clean(radar.get("come") or "")

        header_bits: List[str] = []
        if descr:
            header_bits.append(descr)
        if cosa and cosa.lower() not in descr.lower():
            header_bits.append(cosa)

        header = " — ".join([b for b in header_bits if b])

        # Nota: questa decorazione serve SOLO a guidare lo stile e le richieste integrative.
        # Non introduce alcuna conoscenza esterna.
        appendix = {
            "categoria": f"{self.profile.name} ({self.profile.code})",
            "focus": self.profile.focus,
            "stile": self.profile.style,
            "checklist": self.profile.checklist,
            "obiettivo": ob,
            "metodo": come,
            "campi_richiesti": q.required_fields[:12],
            "fonti_utili_dominio": src_domains[:8],
            "fonti_utili_url": src_urls[:8],
        }

        base = (q.question_text or "").strip()
        if header and header not in base:
            base = f"{header}.\n\n{base}".strip()

        return (
            base
            + "\n\n"  # separatore
            + "[CONTESTO OPERATIVO - SOLO GUIDA DI STILE]\n"
            + json.dumps(appendix, ensure_ascii=False)
        )


def build_request_card(*, q: QuestionRow) -> Dict[str, Any]:
    """Costruisce la card 'Richiesta (Point of Alert)' per la UI."""

    radar_meta = q.radar_meta or {}
    descr = _clean(radar_meta.get("descrizione") or radar_meta.get("Form preliminare e verifiche incrociate") or "")
    cosa = _clean(radar_meta.get("cosa") or "")
    ob = _clean(radar_meta.get("perche") or radar_meta.get("obiettivo") or radar_meta.get("Obiettivo") or "")
    come = _clean(radar_meta.get("come") or "")
    sheet = _clean(radar_meta.get("sheet") or "")

    title = ""
    if descr and cosa:
        title = f"{descr} — {cosa}"
    elif descr:
        title = descr
    elif cosa:
        title = cosa
    else:
        title = (q.question_text or "").strip()

    return {
        "request_id": q.question_id,
        "category": q.category,
        "criticality": float(q.criticality or 1.0),
        "title": title,
        "objective": ob,
        "method": come,
        "sheet": sheet,
        "sources": normalize_sources(q.sources),
    }

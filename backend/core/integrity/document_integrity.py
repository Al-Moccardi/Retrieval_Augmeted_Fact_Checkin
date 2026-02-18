from __future__ import annotations

import hashlib
import json
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def _magic_mismatch(path: Path, ext: str) -> Optional[str]:
    """Best-effort check: file extension vs magic header."""
    try:
        with path.open("rb") as f:
            head = f.read(8)
    except Exception:
        return None
    ext = (ext or "").lower().lstrip(".")
    if ext == "pdf":
        if not head.startswith(b"%PDF-"):
            return "Estensione .pdf ma header non PDF (%PDF- mancante)"
    if ext in {"docx", "xlsx", "pptx"}:
        if not head.startswith(b"PK"):
            return f"Estensione .{ext} ma header non ZIP (PK mancante)"
    return None

def _scan_bytes_for_tokens(path: Path, tokens: List[bytes], max_bytes: int = 3_000_000) -> List[str]:
    """Scan first N bytes for suspicious markers (PDF)."""
    try:
        data = path.open("rb").read(max_bytes)
    except Exception:
        return []
    found = []
    low = data.lower()
    for tok in tokens:
        if tok.lower() in low:
            found.append(tok.decode("utf-8", errors="ignore"))
    return found


def _parse_pdf_date(s: str) -> Optional[str]:
    """Parse PDF date format like D:YYYYMMDDHHmmSS+01'00'.

    Returns ISO 8601 string (UTC offset preserved when possible) as string.
    Best-effort: if parsing fails, returns None.
    """
    if not s:
        return None
    s = str(s).strip()
    if s.startswith("D:"):
        s = s[2:]
    # Extract date/time core
    m = re.match(r"^(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?", s)
    if not m:
        return None
    yy = int(m.group(1))
    mm = int(m.group(2) or 1)
    dd = int(m.group(3) or 1)
    HH = int(m.group(4) or 0)
    MN = int(m.group(5) or 0)
    SS = int(m.group(6) or 0)

    # Timezone part (optional)
    tz_part = s[m.end() :]
    # Formats: Z, +HH'mm', -HH'mm', +HHmm, etc.
    tzinfo = None
    if tz_part:
        tz_part = tz_part.replace("\"", "").replace("'", "")
        tz_part = tz_part.strip()
        if tz_part.startswith("Z"):
            tzinfo = timezone.utc
        else:
            m2 = re.match(r"^([+-])(\d{2})(\d{2})?", tz_part)
            if m2:
                sign = 1 if m2.group(1) == "+" else -1
                th = int(m2.group(2) or 0)
                tm = int(m2.group(3) or 0)
                tzinfo = timezone(sign * (th * 3600 + tm * 60))

    try:
        dt = datetime(yy, mm, dd, HH, MN, SS, tzinfo=tzinfo)
        # Represent in ISO with offset if present
        return dt.isoformat()
    except Exception:
        return None


def _read_ooxml_core_properties(path: Path) -> Dict[str, Any]:
    """Read OOXML docProps (core/app) from docx/xlsx/pptx."""
    out: Dict[str, Any] = {}
    try:
        with zipfile.ZipFile(path, "r") as z:
            core = None
            app = None
            try:
                core = z.read("docProps/core.xml")
            except Exception:
                core = None
            try:
                app = z.read("docProps/app.xml")
            except Exception:
                app = None

        def _extract_tag(xml_bytes: Optional[bytes], tag: str) -> Optional[str]:
            if not xml_bytes:
                return None
            try:
                text = xml_bytes.decode("utf-8", errors="ignore")
            except Exception:
                return None
            m = re.search(rf"<[^>]*{re.escape(tag)}[^>]*>([\s\S]*?)</[^>]*{re.escape(tag)}>", text)
            if not m:
                return None
            v = re.sub(r"\s+", " ", (m.group(1) or "").strip())
            return v or None

        out["created"] = _extract_tag(core, "created")
        out["modified"] = _extract_tag(core, "modified")
        out["last_modified_by"] = _extract_tag(core, "lastModifiedBy")
        out["creator"] = _extract_tag(core, "creator")
        out["application"] = _extract_tag(app, "Application")
        out["app_version"] = _extract_tag(app, "AppVersion")
    except Exception:
        return out
    return {k: v for k, v in out.items() if v is not None}


def _pdf_incremental_updates_count(path: Path) -> int:
    """Best-effort heuristic: count occurrences of 'startxref'.

    A typical single-save PDF has 1. Multiple occurrences often indicate
    incremental updates (re-saves, signatures, edits).
    """
    try:
        data = path.read_bytes()
        return max(0, data.count(b"startxref"))
    except Exception:
        return 0


def _safe_dt_from_iso(s: str) -> Optional[datetime]:
    if not s:
        return None
    try:
        # datetime.fromisoformat supports offsets
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def _days_between(a: Optional[datetime], b: Optional[datetime]) -> Optional[float]:
    if not a or not b:
        return None
    try:
        return abs((b - a).total_seconds()) / 86400.0
    except Exception:
        return None


def _risk_band(score: float) -> str:
    # Heuristic bands: tuned for operational triage (not forensics)
    if score >= 4.0:
        return "Critico"
    if score >= 2.5:
        return "Alto"
    if score >= 1.5:
        return "Medio"
    return "Basso"


def _truncate_hash(h: str, n: int = 16) -> str:
    h = (h or "").strip()
    return h[:n].upper() if h else ""


def analyze_document_integrity(path: Path) -> Dict[str, Any]:
    """Compute integrity indicators for a single document."""
    res: Dict[str, Any] = {
        "file_name": path.name,
        "file_ext": path.suffix.lower().lstrip("."),
        "bytes": 0,
        "sha256": "",
        "sha256_short": "",
        "fs_mtime": "",
        "fs_ctime": "",
        "metadata": {},
        "signals": [],
        "risk": "Non valutabile",
        "risk_score": 0.0,
        "notes": "",
    }
    if not path.exists() or not path.is_file():
        res["notes"] = "File non trovato."
        return res

    try:
        st = path.stat()
        res["bytes"] = int(st.st_size)
        res["fs_mtime"] = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
        res["fs_ctime"] = datetime.fromtimestamp(st.st_ctime, tz=timezone.utc).isoformat()
    except Exception:
        pass

    try:
        sha = _sha256_file(path)
        res["sha256"] = sha
        res["sha256_short"] = _truncate_hash(sha)
    except Exception:
        res["notes"] = "Impossibile calcolare hash."

    score = 0.0
    signals: List[str] = []
    meta: Dict[str, Any] = {}

    ext = res["file_ext"]

    mm = _magic_mismatch(path, ext)
    if mm:
        signals.append(mm)
        score += 1.2
    try:
        if ext == "pdf":
            # PDF metadata
            try:
                from pypdf import PdfReader

                reader = PdfReader(str(path))
                info = reader.metadata or {}
                cdate = _parse_pdf_date(str(getattr(info, "creation_date", None) or info.get("/CreationDate", "")))
                mdate = _parse_pdf_date(str(getattr(info, "modification_date", None) or info.get("/ModDate", "")))
                producer = str(info.get("/Producer", "") or "").strip() or None
                creator = str(info.get("/Creator", "") or "").strip() or None
                if cdate:
                    meta["created"] = cdate
                if mdate:
                    meta["modified"] = mdate
                if producer:
                    meta["producer"] = producer
                if creator:
                    meta["creator"] = creator
            except Exception:
                # keep best-effort
                signals.append("Metadati PDF non leggibili")
                score += 0.6

            # Heuristic: incremental updates
            inc = _pdf_incremental_updates_count(path)
            if inc >= 2:
                meta["incremental_updates"] = inc
                signals.append("Presenza di salvataggi incrementali (tracce di modifiche/salvataggi successivi)")
                score += 1.1
            elif inc == 1:
                meta["incremental_updates"] = inc


            # Heuristic: suspicious PDF features often linked to tampering or active content
            sus = _scan_bytes_for_tokens(
                path,
                tokens=[
                    b"/Encrypt", b"/JavaScript", b"/JS", b"/OpenAction", b"/AA", b"/Launch",
                    b"/RichMedia", b"/EmbeddedFile", b"/Filespec", b"/ObjStm", b"/XFA", b"/AcroForm"
                ],
            )
            if sus:
                meta["suspicious_pdf_markers"] = sus[:12]
                # Not all are malicious, but require manual review
                signals.append("PDF contiene marker potenzialmente critici (es. cifratura/JS/azioni automatiche/allegati)")
                score += 1.3
        elif ext in {"docx", "xlsx", "pptx"}:
            meta.update(_read_ooxml_core_properties(path))
            # Check for macro/vba payload inside OOXML container
            try:
                with zipfile.ZipFile(path, "r") as z:
                    names = set(z.namelist())
                if any("vbaProject.bin" in n for n in names):
                    signals.append("Contenuto VBA/macros presente nel contenitore OOXML (richiede verifica)")
                    score += 1.6
                    meta["has_vba_project"] = True
            except Exception:
                pass

        else:
            # For other types, keep filesystem indicators only
            pass
    except Exception:
        signals.append("Analisi metadati non disponibile")
        score += 0.6

    # Basic metadata completeness (helps spotting stripped/forged metadata)
    if ext in {"pdf", "docx", "xlsx", "pptx"}:
        author = str(meta.get("author") or "")
        last_by = str(meta.get("last_modified_by") or "")
        if not author and ext in {"docx", "xlsx", "pptx"}:
            signals.append("Autore mancante nei metadati OOXML")
            score += 0.6
        if not last_by and ext in {"docx", "xlsx", "pptx"}:
            signals.append("LastModifiedBy mancante nei metadati OOXML")
            score += 0.3

    # Cross-check created vs modified
    created_dt = _safe_dt_from_iso(str(meta.get("created") or ""))
    modified_dt = _safe_dt_from_iso(str(meta.get("modified") or ""))
    if not created_dt and ext in {"pdf", "docx", "xlsx", "pptx"}:
        signals.append("Data di creazione non presente nei metadati")
        score += 0.7

    if created_dt and modified_dt:
        # Inconsistent order
        try:
            if modified_dt < created_dt:
                signals.append("Metadati incoerenti: Modifica precedente alla creazione")
                score += 1.4
        except Exception:
            pass
        delta_days = _days_between(created_dt, modified_dt)
        if delta_days is not None and delta_days >= 1.0:
            # Significant delay between creation and modification
            signals.append("Metadati indicano modifiche successive alla creazione")
            score += 1.0
            meta["created_to_modified_days"] = round(delta_days, 2)

    # Cross-check filesystem mtime vs metadata modified
    fs_m = _safe_dt_from_iso(str(res.get("fs_mtime") or ""))
    if fs_m and modified_dt:
        delta_fs = _days_between(modified_dt, fs_m)
        if delta_fs is not None and delta_fs >= 2.0:
            signals.append("Timestamp filesystem non allineato ai metadati (possibile copia/ri-salvataggio)")
            score += 0.6

    # Producer/creator hints
    prod = str(meta.get("producer") or "")
    if prod:
        if any(x in prod.lower() for x in ["acrobat", "pdf editor", "foxit", "nitro", "pdf-xchange"]):
            signals.append("Producer indica passaggio in software di editing PDF")
            score += 0.4

    app = str(meta.get("application") or "")
    if app:
        if any(x in app.lower() for x in ["microsoft", "libreoffice", "wps", "onlyoffice"]):
            # Not necessarily bad; keep informative
            signals.append("Documento generato/modificato tramite suite office")
            score += 0.1

    # Finalize
    res["metadata"] = meta
    res["signals"] = signals
    res["risk_score"] = round(float(score), 2)
    res["risk"] = _risk_band(float(score)) if signals else "Basso"
    return res


def build_case_document_integrity_report(uploaded_dir: Path, out_path: Path | None = None) -> Dict[str, Any]:
    """Build integrity report for all uploaded documents in a case."""
    docs: List[Dict[str, Any]] = []
    if uploaded_dir.exists():
        for p in sorted(uploaded_dir.glob("*") ):
            if p.is_file():
                docs.append(analyze_document_integrity(p))

    # Aggregate
    counts = {"Basso": 0, "Medio": 0, "Alto": 0, "Critico": 0, "Non valutabile": 0}
    flags: Dict[str, int] = {}
    high = []
    for d in docs:
        rk = str(d.get("risk") or "Non valutabile")
        if rk not in counts:
            counts[rk] = 0
        counts[rk] += 1
        if rk in ("Alto","Critico"):
            high.append(d.get("file_name") or "")
        for s in d.get("signals") or []:
            k = str(s)
            flags[k] = flags.get(k, 0) + 1

    overall = "Basso"
    if counts.get("Critico", 0) >= 1:
        overall = "Alto"
    elif counts.get("Alto", 0) >= 1:
        overall = "Medio" if counts.get("Alto", 0) == 1 and len(docs) <= 3 else "Alto"
    elif counts.get("Medio", 0) >= max(1, (len(docs) // 2)) and len(docs) > 0:
        overall = "Medio"

    report: Dict[str, Any] = {
        "generated_at": _now_iso(),
        "documents_count": len(docs),
        "overall_risk": overall,
        "risk_counts": counts,
        "top_signals": sorted(flags.items(), key=lambda kv: (-kv[1], kv[0]))[:10],
        "high_risk_documents": [x for x in high if x],
        "documents": docs,
        "method_notes": (
            "Analisi tecnica basata su metadati e segnali strutturali (non sui contenuti). "
            "I risultati indicano possibili tracce di modifiche, conversioni o ri-salvataggi; "
            "non costituiscono una certificazione legale di autenticità."
        ),
    }

    if out_path is not None:
        try:
            out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    return report

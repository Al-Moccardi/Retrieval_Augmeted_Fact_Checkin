from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict, Any


def extract_docx(path: Path) -> List[Tuple[str, Dict[str, Any]]]:
    from docx import Document

    doc = Document(str(path))
    out: List[Tuple[str, Dict[str, Any]]] = []
    for i, p in enumerate(doc.paragraphs, start=1):
        t = (p.text or "").strip()
        if t:
            out.append((t, {"location": f"docx:p{i}"}))
    return out


def extract_pptx(path: Path) -> List[Tuple[str, Dict[str, Any]]]:
    from pptx import Presentation

    prs = Presentation(str(path))
    out: List[Tuple[str, Dict[str, Any]]] = []
    for si, slide in enumerate(prs.slides, start=1):
        for sh in slide.shapes:
            if hasattr(sh, "text") and sh.text:
                t = sh.text.strip()
                if t:
                    out.append((t, {"location": f"pptx:slide{si}"}))
    return out


def extract_xlsx(path: Path) -> List[Tuple[str, Dict[str, Any]]]:
    import openpyxl

    wb = openpyxl.load_workbook(str(path), data_only=True)
    out: List[Tuple[str, Dict[str, Any]]] = []
    for ws in wb.worksheets:
        for r in ws.iter_rows(values_only=True):
            row = [str(x).strip() for x in r if x is not None and str(x).strip()]
            if row:
                out.append((" | ".join(row), {"location": f"xlsx:{ws.title}"}))
    return out


def extract_pdf(path: Path) -> List[Tuple[str, Dict[str, Any]]]:
    """Extract text from a PDF.

    Strategy: one block per page (cleaned). Chunking happens later.
    """
    try:
        from pypdf import PdfReader
    except Exception:
        # Fallback import
        try:
            from PyPDF2 import PdfReader  # type: ignore
        except Exception:
            return []

    out: List[Tuple[str, Dict[str, Any]]] = []
    try:
        reader = PdfReader(str(path))
        pages = getattr(reader, "pages", []) or []
        for pi, page in enumerate(pages, start=1):
            try:
                txt = page.extract_text() or ""
            except Exception:
                txt = ""
            txt = (txt or "").replace("\u00a0", " ")
            txt = "\n".join([ln.strip() for ln in txt.splitlines() if ln.strip()])
            if txt.strip():
                out.append((txt.strip(), {"location": f"pdf:p{pi}"}))
    except Exception:
        return []
    return out


def extract_text(path: Path) -> List[Tuple[str, Dict[str, Any]]]:
    suf = path.suffix.lower()
    if suf == ".docx":
        return extract_docx(path)
    if suf == ".pptx":
        return extract_pptx(path)
    if suf == ".xlsx":
        return extract_xlsx(path)
    if suf == ".pdf":
        return extract_pdf(path)
    if suf == ".json":
        try:
            import json

            obj = json.loads(path.read_text(encoding="utf-8", errors="ignore") or "{}")
            # Flatten JSON into readable key: value lines (shallow + small nested)
            lines: List[str] = []

            def add(prefix: str, v):
                if v is None:
                    return
                if isinstance(v, (str, int, float, bool)):
                    lines.append(f"{prefix}: {v}")
                elif isinstance(v, list):
                    for i, it in enumerate(v[:50]):
                        add(f"{prefix}[{i}]", it)
                elif isinstance(v, dict):
                    for k, it in list(v.items())[:200]:
                        add(f"{prefix}.{k}" if prefix else str(k), it)
                else:
                    lines.append(f"{prefix}: {str(v)}")

            if isinstance(obj, dict):
                for k, v in obj.items():
                    add(str(k), v)
            else:
                add("json", obj)

            return [(ln, {"location": "json"}) for ln in lines if ln.strip()]
        except Exception:
            return []

    try:
        txt = path.read_text(encoding="utf-8", errors="ignore")
        return [(t.strip(), {"location": "txt"}) for t in txt.splitlines() if t.strip()]
    except Exception:
        return []

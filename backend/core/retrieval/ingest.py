from __future__ import annotations
from pathlib import Path
from typing import Dict, Any
import json
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from backend.core.retrieval.extractors import extract_text
from backend.core.enrich.web_enrich import enrich_case_from_web, WebEnrichConfig
from backend.core.retrieval.chunking_v2 import make_parent_child_chunks
from backend.core.retrieval.lexical_index import LexicalIndex


def _manifest_path(raw_dir: Path) -> Path:
    return raw_dir / ".ingest_manifest.json"


def _load_manifest(raw_dir: Path) -> Dict[str, Any]:
    p = _manifest_path(raw_dir)
    if not p.exists():
        return {"files": {}}
    try:
        data = json.loads(p.read_text(encoding="utf-8", errors="ignore") or "{}")
        if isinstance(data, dict) and isinstance(data.get("files"), dict):
            return data
    except Exception:
        pass
    return {"files": {}}


def _save_manifest(raw_dir: Path, data: Dict[str, Any]) -> None:
    p = _manifest_path(raw_dir)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _file_sig(fp: Path) -> Dict[str, Any]:
    st = fp.stat()
    return {
        "size": int(st.st_size),
        "mtime_ns": int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1_000_000_000))),
    }


def _stable_doc_id(case_id: str, raw_dir: Path, fp: Path) -> str:
    """Doc id stabile per evitare crescita indice su re-ingest della stessa pratica."""
    try:
        rel = fp.relative_to(raw_dir).as_posix()
    except Exception:
        rel = str(fp)
    h = hashlib.sha1(f"{case_id}:{rel}".encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"DOC_{h}"

def ingest_case(
    case_id: str,
    raw_dir: Path,
    vs,
    web_cfg: WebEnrichConfig | None = None,
    *,
    bm25_dir: str | None = None,
    chunk_cfg: Dict[str, Any] | None = None,
    max_workers: int = 4,
    upsert_batch_size: int = 1200,
) -> Dict[str, Any]:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Case folder not found: {raw_dir}")

    # Optional: enrich the case folder with web-scraped documents BEFORE ingestion
    web_report: Dict[str, Any] | None = None
    if web_cfg is not None and web_cfg.enable:
        try:
            web_report = enrich_case_from_web(case_id=case_id, raw_dir=raw_dir, cfg=web_cfg)
        except Exception as e:
            web_report = {"enabled": True, "saved": 0, "fetched": 0, "error": str(e)[:250]}

    files = [
        p
        for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in [".docx", ".pptx", ".xlsx", ".pdf", ".txt", ".md", ".json"]
    ]

    total_child, total_parent, doc_count = 0, 0, 0
    skipped_empty, skipped_too_short = 0, 0
    skipped_unchanged = 0
    vector_changed = False

    manifest = _load_manifest(raw_dir)
    prev_files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    next_files: Dict[str, Any] = {}

    current_paths = {str(fp): fp for fp in files}

    # Se file rimossi dalla cartella, elimina i chunk associati.
    for old_path in [p for p in prev_files.keys() if p not in current_paths]:
        try:
            vs.delete_where({"case_id": case_id, "path": old_path})
            vector_changed = True
        except Exception:
            pass

    to_process: list[tuple[Path, Dict[str, Any]]] = []
    for fp in files:
        fp_key = str(fp)
        sig = _file_sig(fp)
        old = prev_files.get(fp_key) if isinstance(prev_files, dict) else None
        unchanged = isinstance(old, dict) and old.get("size") == sig.get("size") and old.get("mtime_ns") == sig.get("mtime_ns")

        if unchanged:
            skipped_unchanged += 1
            next_files[fp_key] = old
            continue

        # Documento cambiato: rimuovi vecchi chunk prima del re-index.
        try:
            vs.delete_where({"case_id": case_id, "path": fp_key})
            vector_changed = True
        except Exception:
            pass

        to_process.append((fp, sig))

    def _prepare_file(fp: Path, sig: Dict[str, Any]) -> Dict[str, Any]:
        fp_key = str(fp)
        extra_doc_meta: Dict[str, Any] = {}
        try:
            if fp.parent.name == "web" and fp.suffix.lower() == ".txt":
                head = fp.read_text(encoding="utf-8", errors="ignore")[:1000]
                for line in head.splitlines()[:5]:
                    if line.lower().startswith("url:"):
                        extra_doc_meta["url"] = line.split(":", 1)[1].strip()
                        break
        except Exception:
            pass

        blocks = extract_text(fp)
        if not blocks:
            return {"path": fp_key, "sig": sig, "status": "empty"}

        cfg = chunk_cfg or {}
        bundle = make_parent_child_chunks(
            blocks,
            child_max_chars=int(cfg.get("child_max_chars", 900)),
            child_overlap=int(cfg.get("child_overlap", 120)),
            child_min_chars=int(cfg.get("child_min_chars", 60)),
            parent_max_chars=int(cfg.get("parent_max_chars", 2200)),
            parent_overlap=int(cfg.get("parent_overlap", 200)),
        )

        if not bundle.child_texts:
            return {"path": fp_key, "sig": sig, "status": "too_short"}

        ids, docs, metas = [], [], []
        doc_id = _stable_doc_id(case_id, raw_dir, fp)

        for pi, (ptxt, pmeta) in enumerate(zip(bundle.parent_texts, bundle.parent_metas), start=1):
            pid = f"{case_id}_{doc_id}_P{pi:03d}"
            ids.append(pid)
            docs.append(ptxt)
            metas.append(
                {
                    "case_id": case_id,
                    "doc_id": doc_id,
                    "chunk_level": "parent",
                    "source_id": fp.name,
                    "location": ",".join((pmeta.get("locations") or [])[:8]) if pmeta.get("locations") else None,
                    "path": fp_key,
                    **extra_doc_meta,
                }
            )

        for ci, (ctxt, cmeta) in enumerate(zip(bundle.child_texts, bundle.child_metas), start=1):
            cid = f"{case_id}_{doc_id}_C{ci:03d}"
            p_local = int(cmeta.get("parent_local_idx", 0))
            pid = f"{case_id}_{doc_id}_P{(p_local + 1):03d}" if bundle.parent_texts else None
            ids.append(cid)
            docs.append(ctxt)
            metas.append(
                {
                    "case_id": case_id,
                    "doc_id": doc_id,
                    "chunk_level": "child",
                    "parent_id": pid,
                    "source_id": fp.name,
                    "location": ",".join((cmeta.get("locations") or [])[:8]) if cmeta.get("locations") else None,
                    "path": fp_key,
                    **extra_doc_meta,
                }
            )

        return {
            "path": fp_key,
            "sig": sig,
            "status": "indexed",
            "doc_id": doc_id,
            "ids": ids,
            "docs": docs,
            "metas": metas,
            "child_chunks": len(bundle.child_texts),
            "parent_chunks": len(bundle.parent_texts),
        }

    prepared: list[Dict[str, Any]] = []
    workers = max(1, int(max_workers or 1))
    if to_process and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_prepare_file, fp, sig) for fp, sig in to_process]
            for fut in as_completed(futs):
                try:
                    prepared.append(fut.result())
                except Exception:
                    pass
    else:
        for fp, sig in to_process:
            try:
                prepared.append(_prepare_file(fp, sig))
            except Exception:
                continue

    all_ids: list[str] = []
    all_docs: list[str] = []
    all_metas: list[Dict[str, Any]] = []
    for item in prepared:
        fp_key = item.get("path") or ""
        sig = item.get("sig") or {}
        st = item.get("status")
        if st == "empty":
            skipped_empty += 1
            next_files[fp_key] = {**sig, "status": "empty"}
            continue
        if st == "too_short":
            skipped_too_short += 1
            next_files[fp_key] = {**sig, "status": "too_short"}
            continue
        ids = item.get("ids") or []
        docs = item.get("docs") or []
        metas = item.get("metas") or []
        if ids and docs and metas:
            doc_count += 1
            total_child += int(item.get("child_chunks") or 0)
            total_parent += int(item.get("parent_chunks") or 0)
            next_files[fp_key] = {
                **sig,
                "status": "indexed",
                "doc_id": item.get("doc_id"),
                "child_chunks": int(item.get("child_chunks") or 0),
                "parent_chunks": int(item.get("parent_chunks") or 0),
            }
            all_ids.extend(ids)
            all_docs.extend(docs)
            all_metas.extend(metas)
        else:
            skipped_empty += 1
            next_files[fp_key] = {**sig, "status": "empty"}

    # Upsert vettoriale in batch per ridurre overhead sull'embedder/vector db.
    bs = max(1, int(upsert_batch_size or 1))
    for i in range(0, len(all_ids), bs):
        j = i + bs
        try:
            vs.upsert(ids=all_ids[i:j], documents=all_docs[i:j], metadatas=all_metas[i:j])
            vector_changed = True
        except Exception:
            pass

    rep: Dict[str, Any] = {
        "case_id": case_id,
        "documents": doc_count,
        "chunks": total_child,
        "child_chunks": total_child,
        "parent_chunks": total_parent,
        "skipped": {"empty": skipped_empty, "too_short": skipped_too_short, "unchanged": skipped_unchanged},
        "vector_changed": bool(vector_changed),
    }

    _save_manifest(raw_dir, {"version": 1, "files": next_files})

    # Build indice lessicale (TF-IDF) per retrieval ibrido.
    if bm25_dir:
        try:
            idx_path = LexicalIndex.path_for_case(bm25_dir, case_id)
            if not vector_changed and idx_path.exists():
                rep["lexical_index"] = {"ok": True, "cached": True, "path": str(idx_path)}
            else:
                # include TUTTI i chunk child correnti del caso (anche quelli non reinseriti in questo run)
                all_child = vs.get_where(where={"case_id": case_id, "chunk_level": "child"}, include=["documents", "metadatas", "ids"])
                lex_ids = [str(x) for x in (all_child.get("ids") or [])]
                lex_texts = [str(x or "") for x in (all_child.get("documents") or [])]
                lex_metas = [m if isinstance(m, dict) else {} for m in (all_child.get("metadatas") or [])]

                lex = LexicalIndex(idx_path)
                rep["lexical_index"] = lex.build_and_persist(lex_ids, lex_texts, lex_metas)
        except Exception as e:
            rep["lexical_index"] = {"ok": False, "error": str(e)[:200]}
    if web_report is not None:
        rep["web_enrich"] = web_report
    return rep

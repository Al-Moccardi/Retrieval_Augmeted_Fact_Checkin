from __future__ import annotations
from typing import List, Tuple, Dict, Any

def _split_paragraphs(text: str) -> list[str]:
    paras = [p.strip() for p in (text or "").split("\n\n") if p.strip()]
    if paras:
        return paras
    return [t.strip() for t in (text or "").split("\n") if t.strip()]

def chunk_text_blocks(
    blocks: List[Tuple[str, Dict[str, Any]]],
    max_chars: int = 900,
    overlap_chars: int = 120,
    min_chars: int = 200,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Chunking più robusto:
    - spezza testi lunghi per paragrafi
    - aggiunge overlap per mantenere continuità semantica
    - evita chunk troppo piccoli (rumore)
    """
    chunks: list[tuple[str, dict]] = []
    buf: list[str] = []
    locs: list[str] = []
    cur_len = 0

    def flush(with_overlap: bool = True):
        nonlocal buf, locs, cur_len
        if not buf:
            return
        out_txt = "\n".join(buf).strip()
        if len(out_txt) >= min_chars:
            chunks.append((out_txt, {"locations": locs[:] }))
        if with_overlap and overlap_chars > 0 and out_txt:
            tail = out_txt[-overlap_chars:]
            buf = [tail]
            cur_len = len(tail)
            locs = locs[-2:] if locs else []
        else:
            buf, locs, cur_len = [], [], 0

    for text, meta in blocks:
        loc = meta.get("location")
        for part in _split_paragraphs(text):
            if not part:
                continue
            if cur_len + len(part) + 1 > max_chars:
                flush(with_overlap=True)
            buf.append(part)
            cur_len += len(part) + 1
            if loc:
                locs.append(loc)

    flush(with_overlap=False)
    return chunks

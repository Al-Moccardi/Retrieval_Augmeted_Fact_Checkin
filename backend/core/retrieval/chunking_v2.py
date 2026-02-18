from __future__ import annotations

"""Chunking v2: parent/child (contestuale) con overlap.

Idea:
- i CHILD chunk sono piccoli e ottimi per retrieval (embedding + lessicale)
- i PARENT chunk contengono contesto piu' ampio, utili per ridurre allucinazioni

Questa implementazione usa l'estrazione in "blocks" (testo, meta) gia' esistente.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from backend.core.retrieval.chunking import chunk_text_blocks


@dataclass
class ChunkBundle:
    # child chunks
    child_texts: List[str]
    child_metas: List[Dict[str, Any]]
    # parents
    parent_texts: List[str]
    parent_metas: List[Dict[str, Any]]


def make_parent_child_chunks(
    blocks: List[Tuple[str, Dict[str, Any]]],
    *,
    child_max_chars: int = 900,
    child_overlap: int = 120,
    child_min_chars: int = 60,
    parent_max_chars: int = 2200,
    parent_overlap: int = 200,
) -> ChunkBundle:
    """Crea chunk child + parent, mantenendo un mapping parent_id nei metadati child.

    Strategia:
    1) crea CHILD chunk robusti (come v1)
    2) raggruppa CHILD contigui in PARENT chunk (finestra piu' ampia)
    3) assegna per ogni child un parent_chunk_local_idx
    """

    # Step 1) child chunks
    child_pairs = chunk_text_blocks(
        blocks,
        max_chars=child_max_chars,
        overlap_chars=child_overlap,
        min_chars=child_min_chars,
    )
    child_texts: List[str] = []
    child_metas: List[Dict[str, Any]] = []
    for txt, meta in child_pairs:
        child_texts.append(txt)
        child_metas.append({"locations": meta.get("locations", [])})

    # Step 2) parent chunks by grouping child texts
    parent_texts: List[str] = []
    parent_metas: List[Dict[str, Any]] = []

    if not child_texts:
        return ChunkBundle(child_texts=[], child_metas=[], parent_texts=[], parent_metas=[])

    cur: List[str] = []
    cur_locs: List[str] = []
    cur_len = 0
    parent_for_child: List[int] = []  # index of parent for each child

    def flush_parent(with_overlap: bool = True):
        nonlocal cur, cur_locs, cur_len
        if not cur:
            return
        ptxt = "\n".join(cur).strip()
        if ptxt:
            parent_texts.append(ptxt)
            parent_metas.append({"locations": list(dict.fromkeys(cur_locs))[:12]})
        if with_overlap and parent_overlap > 0 and ptxt:
            tail = ptxt[-parent_overlap:]
            cur = [tail]
            cur_len = len(tail)
            cur_locs = cur_locs[-3:] if cur_locs else []
        else:
            cur, cur_locs, cur_len = [], [], 0

    # We map each child to current parent index while building.
    p_idx = 0
    for i, (ctxt, cmeta) in enumerate(zip(child_texts, child_metas)):
        if cur_len + len(ctxt) + 1 > parent_max_chars and cur:
            flush_parent(with_overlap=True)
            p_idx = len(parent_texts)  # next parent index
        cur.append(ctxt)
        cur_len += len(ctxt) + 1
        cur_locs.extend(cmeta.get("locations", []) or [])
        parent_for_child.append(p_idx)

    flush_parent(with_overlap=False)

    # Step 3) add mapping
    for i in range(len(child_metas)):
        child_metas[i]["parent_local_idx"] = int(parent_for_child[i]) if i < len(parent_for_child) else 0

    return ChunkBundle(
        child_texts=child_texts,
        child_metas=child_metas,
        parent_texts=parent_texts,
        parent_metas=parent_metas,
    )

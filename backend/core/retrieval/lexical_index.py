from __future__ import annotations

"""Indice lessicale per retrieval ibrido (TF-IDF "BM25-like").

Obiettivo:
- dare recall su numeri, nomi, sigle, codici, date (che spesso gli embedding perdono)
- lavorare offline e in modo deterministico

Implementazione:
- TfidfVectorizer (unigrammi + bigrammi)
- similarita' cosine
- persist su disco via joblib
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class LexicalHit:
    chunk_id: str
    score: float
    text: str
    meta: Dict[str, Any]


class LexicalIndex:
    def __init__(self, index_path: Path):
        self.index_path = Path(index_path)
        self.vectorizer: TfidfVectorizer | None = None
        self.X = None
        self.ids: List[str] = []
        self.texts: List[str] = []
        self.metas: List[Dict[str, Any]] = []

    @staticmethod
    def path_for_case(root_dir: str, case_id: str) -> Path:
        root = Path(root_dir)
        root.mkdir(parents=True, exist_ok=True)
        return root / f"{case_id}.joblib"

    def build_and_persist(self, ids: List[str], texts: List[str], metas: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Filtra vuoti
        keep = [(i, t, m) for i, t, m in zip(ids, texts, metas) if (t or "").strip()]
        if not keep:
            return {"ok": False, "error": "no_texts"}

        self.ids = [k[0] for k in keep]
        self.texts = [k[1] for k in keep]
        self.metas = [k[2] for k in keep]

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            analyzer="word",
            ngram_range=(1, 2),
            max_features=50000,
        )
        self.X = self.vectorizer.fit_transform(self.texts)

        # Persist
        import joblib

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "ids": self.ids,
                "texts": self.texts,
                "metas": self.metas,
                "vectorizer": self.vectorizer,
                "X": self.X,
            },
            self.index_path,
        )
        return {"ok": True, "chunks": len(self.ids), "path": str(self.index_path)}

    def load(self) -> bool:
        if not self.index_path.exists():
            return False
        import joblib

        obj = joblib.load(self.index_path)
        self.ids = obj.get("ids", [])
        self.texts = obj.get("texts", [])
        self.metas = obj.get("metas", [])
        self.vectorizer = obj.get("vectorizer")
        self.X = obj.get("X")
        return bool(self.ids) and self.vectorizer is not None and self.X is not None

    def search(self, query: str, k: int = 10) -> List[LexicalHit]:
        if not (query or "").strip():
            return []
        if self.vectorizer is None or self.X is None:
            if not self.load():
                return []
        try:
            qv = self.vectorizer.transform([query])
            sims = cosine_similarity(qv, self.X)[0]
        except Exception:
            return []

        if sims.size == 0:
            return []
        # top-k
        idx = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        idx = idx[np.argsort(-sims[idx])]
        hits: List[LexicalHit] = []
        for i in idx:
            score = float(sims[i])
            if score <= 0:
                continue
            hits.append(
                LexicalHit(
                    chunk_id=self.ids[i],
                    score=score,
                    text=self.texts[i],
                    meta=self.metas[i] if i < len(self.metas) else {},
                )
            )
        return hits

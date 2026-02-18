from __future__ import annotations
from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def tfidf_similarity(a: str, b: str) -> float:
    a = (a or "").strip()
    b = (b or "").strip()
    if not a or not b:
        return 0.0
    vec = TfidfVectorizer()
    X = vec.fit_transform([a, b])
    sim = cosine_similarity(X[0:1], X[1:2])[0][0]
    return float(sim)

def retrieval_quality_from_distances(distances: list[float] | None) -> float:
    if not distances:
        return 0.0
    ds = np.array(distances, dtype=float)
    ds = np.clip(ds, 0.0, 10.0)
    score = float(np.mean(np.exp(-ds)))
    return max(0.0, min(1.0, score))

def groundedness_lexical(answer: str, contexts: List[str]) -> float:
    ans = (answer or "").lower()
    if not ans.strip() or not contexts:
        return 0.0
    toks = [t for t in ans.replace("\n"," ").split() if len(t) > 3]
    ctx = " ".join(contexts).lower()
    if not toks:
        return 0.0
    hit = sum(1 for t in toks if t in ctx)
    return float(hit / len(toks))

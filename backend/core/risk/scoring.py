from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class CompositeWeights:
    groundedness: float = 0.30
    retrieval_quality: float = 0.15
    coherence: float = 0.35
    contradiction: float = 0.20
    voice_friction: float = 0.10

def voice_friction_index(voice: Dict[str, Any]) -> float:
    t_first = voice.get("time_to_first_speech_sec")
    pauses = voice.get("pause_count", 0)
    longest = voice.get("longest_pause_sec", 0.0)
    filler_rate = voice.get("filler_rate_per_100w", 0.0)

    def clip01(x):
        return max(0.0, min(1.0, float(x)))

    a = clip01((t_first or 0.0) / 3.0)
    b = clip01(pauses / 6.0)
    c = clip01((longest or 0.0) / 3.0)
    d = clip01((filler_rate or 0.0) / 10.0)
    return float(0.35*a + 0.25*b + 0.20*c + 0.20*d)

def composite_score(m: Dict[str, Any], w: CompositeWeights) -> float:
    g = float(m.get("rag_groundedness", 0.0))
    rq = float(m.get("rag_retrieval_quality", 0.0))
    coh = float(m.get("coherence_similarity", 0.0))
    contr = float(m.get("contradiction_score", 0.0))
    vf = float(m.get("voice_friction", 0.0))
    score = w.groundedness*g + w.retrieval_quality*rq + w.coherence*coh - w.contradiction*contr - w.voice_friction*vf
    return max(0.0, min(1.0, score))

def band(score: float) -> str:
    # Bande in italiano, per coerenza con l'intera applicazione
    if score >= 0.67:
        return "Verde"
    if score >= 0.45:
        return "Giallo"
    return "Rosso"

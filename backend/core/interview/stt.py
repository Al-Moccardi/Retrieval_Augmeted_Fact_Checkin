from __future__ import annotations
from pathlib import Path
from typing import Dict, Any
import time
import soundfile as sf

def transcribe_audio(audio_path: Path, model_size: str = "base", lang: str = "it") -> Dict[str, Any]:
    start = time.time()
    audio_duration = None
    try:
        audio_duration = float(sf.info(str(audio_path)).duration)
    except Exception:
        audio_duration = None

    try:
        from faster_whisper import WhisperModel
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        # Forziamo la lingua quando possibile per stabilità (l'app è in italiano).
        segments, info = model.transcribe(str(audio_path), vad_filter=True, language=lang or None)
        segs = []
        texts = []
        for s in segments:
            segs.append({"start": float(s.start), "end": float(s.end), "text": (s.text or "").strip()})
            if s.text:
                texts.append(s.text.strip())
        text = " ".join(texts).strip()
        latency = time.time() - start
        return {
            "ok": True,
            "engine": f"faster-whisper:{model_size}",
            "text": text,
            "segments": segs,
            "audio_duration_sec": audio_duration,
            "transcription_latency_sec": float(latency),
            "real_time_factor": float(latency / audio_duration) if audio_duration else None,
        }
    except Exception as e:
        latency = time.time() - start
        return {
            "ok": False,
            "engine": "simulation",
            "text": "",
            "segments": [],
            "audio_duration_sec": audio_duration,
            "transcription_latency_sec": float(latency),
            "real_time_factor": float(latency / audio_duration) if audio_duration else None,
            "error": str(e)[:200],
        }

FILLERS = {
  "en": ["um","uh","erm","like","you know"],
  "it": ["ehm","eh","uh","cioè","diciamo","allora","tipo","boh"]
}

def compute_voice_metrics(transcript: str, segments: list[dict], lang: str = "it") -> Dict[str, Any]:
    t_first = segments[0]["start"] if segments else None
    pause_count = 0
    total_pause = 0.0
    longest_pause = 0.0
    for a, b in zip(segments, segments[1:]):
        gap = max(0.0, float(b["start"]) - float(a["end"]))
        if gap >= 0.6:
            pause_count += 1
            total_pause += gap
            longest_pause = max(longest_pause, gap)

    words = [w for w in transcript.replace("\n"," ").split() if w.strip()]
    n_words = len(words)
    fillers = FILLERS.get(lang, FILLERS["it"])
    low = transcript.lower()
    filler_hits = sum(low.count(f) for f in fillers)
    filler_rate = (filler_hits / max(1, n_words)) * 100.0

    speaking_time = 0.0
    for s in segments:
        speaking_time += max(0.0, float(s["end"]) - float(s["start"]))
    wpm = (n_words / max(1e-6, speaking_time/60.0)) if speaking_time > 0 else None

    return {
        "time_to_first_speech_sec": float(t_first) if t_first is not None else None,
        "pause_count": int(pause_count),
        "total_pause_sec": float(total_pause),
        "longest_pause_sec": float(longest_pause),
        "filler_rate_per_100w": float(filler_rate),
        "speech_rate_wpm": float(wpm) if wpm is not None else None,
        "n_words": int(n_words),
        "filler_hits": int(filler_hits),
    }

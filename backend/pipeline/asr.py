"""Speech-to-text using faster-whisper.

Exposes the model as a module-global loaded once at startup. Provides both a
simple full-file transcription and a timestamped transcription used for
diarization alignment.
"""

import logging
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from faster_whisper import WhisperModel

from config import ASR_MODEL, LANGUAGE

logger = logging.getLogger("voice_agent.asr")

_model: Optional[WhisperModel] = None


def detect_device() -> tuple[str, str]:
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception as exc:  # pragma: no cover - hardware dependent
        logger.warning("Could not check CUDA via ctranslate2: %s", exc)
    return "cpu", "int8"


def load_model() -> None:
    global _model
    if _model is not None:
        return
    device, compute_type = detect_device()
    logger.info("Loading faster-whisper model=%s device=%s compute_type=%s", ASR_MODEL, device, compute_type)
    _model = WhisperModel(ASR_MODEL, device=device, compute_type=compute_type)


def _require_model() -> WhisperModel:
    if _model is None:
        raise HTTPException(status_code=500, detail="ASR model not loaded")
    return _model


def transcribe_text(wav_path: Path, *, allow_empty: bool = False) -> str:
    """Return the plain transcript text for a wav file."""
    model = _require_model()
    try:
        segments, _ = model.transcribe(str(wav_path), language=LANGUAGE)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        if not text and not allow_empty:
            raise HTTPException(status_code=422, detail="No speech detected")
        return text
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Transcription failed: %s", exc)
        raise HTTPException(status_code=500, detail="ASR transcription failed") from exc


def transcribe_segments(wav_path: Path) -> list[dict]:
    """Return time-stamped segments: ``[{start, end, text}]`` for diarization
    alignment. Times are in seconds relative to the start of ``wav_path``.
    """
    model = _require_model()
    try:
        segments, _ = model.transcribe(str(wav_path), language=LANGUAGE)
        out: list[dict] = []
        for seg in segments:
            text = seg.text.strip()
            if text:
                out.append({"start": float(seg.start), "end": float(seg.end), "text": text})
        return out
    except Exception as exc:
        logger.exception("Timestamped transcription failed: %s", exc)
        raise HTTPException(status_code=500, detail="ASR transcription failed") from exc

"""Text-to-speech using Coqui TTS, with a fallback model."""

import base64
import logging
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from TTS.api import TTS

from config import LANGUAGE, TTS_FALLBACK_MODEL, TTS_MODEL

logger = logging.getLogger("voice_agent.tts")

_model: Optional[TTS] = None
_loaded_name: Optional[str] = None


def load_model() -> None:
    global _model, _loaded_name
    if _model is not None:
        return
    try:
        logger.info("Loading TTS model: %s", TTS_MODEL)
        _model = TTS(model_name=TTS_MODEL, progress_bar=False)
        _loaded_name = TTS_MODEL
    except Exception as exc:
        logger.exception("Primary TTS model failed (%s). Falling back to %s", exc, TTS_FALLBACK_MODEL)
        _model = TTS(model_name=TTS_FALLBACK_MODEL, progress_bar=False)
        _loaded_name = TTS_FALLBACK_MODEL
    logger.info("Loaded TTS model: %s", _loaded_name)


def synthesize_to_file(text: str, wav_path: Path) -> None:
    if _model is None:
        raise HTTPException(status_code=500, detail="TTS model not loaded")

    kwargs = {}
    if hasattr(_model, "languages") and _model.languages and LANGUAGE in _model.languages:
        kwargs["language"] = LANGUAGE
    if _loaded_name and "xtts" in _loaded_name.lower():
        if hasattr(_model, "speakers") and _model.speakers:
            kwargs["speaker"] = _model.speakers[0]

    try:
        _model.tts_to_file(text=text, file_path=str(wav_path), **kwargs)
    except Exception as exc:
        logger.exception("TTS synthesis failed: %s", exc)
        raise HTTPException(status_code=500, detail="TTS synthesis failed") from exc


def synthesize_b64(text: str, wav_path: Path) -> str:
    """Synthesize speech and return base64-encoded WAV bytes."""
    synthesize_to_file(text, wav_path)
    return base64.b64encode(wav_path.read_bytes()).decode("utf-8")

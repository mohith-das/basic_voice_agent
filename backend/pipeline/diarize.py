"""Speaker diarization with pyannote.audio and alignment to ASR segments.

The pyannote pipeline is heavy (PyTorch) and is loaded lazily on first use.
It needs a HuggingFace token (``HF_TOKEN``) and acceptance of the model's
user conditions on HuggingFace.
"""

import logging
from pathlib import Path
from typing import Optional

from config import DIARIZATION_MODEL, HF_TOKEN

logger = logging.getLogger("voice_agent.diarize")

_pipeline = None
_load_failed = False


def available() -> bool:
    """Whether diarization can run (token present and not previously failed)."""
    return bool(HF_TOKEN) and not _load_failed


def _load_pipeline():
    global _pipeline, _load_failed
    if _pipeline is not None:
        return _pipeline
    if not HF_TOKEN:
        _load_failed = True
        raise RuntimeError(
            "HF_TOKEN is not set; cannot run diarization. Set it in backend/.env "
            "and accept the pyannote model conditions on HuggingFace."
        )
    try:
        import torch
        from pyannote.audio import Pipeline

        logger.info("Loading pyannote diarization pipeline: %s", DIARIZATION_MODEL)
        # pyannote 4.x renamed the token kwarg (use_auth_token -> token); support both.
        try:
            pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, token=HF_TOKEN)
        except TypeError:
            pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, use_auth_token=HF_TOKEN)
        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
            logger.info("Diarization pipeline moved to CUDA")
        _pipeline = pipeline
        return _pipeline
    except Exception as exc:
        _load_failed = True
        logger.exception("Failed to load pyannote pipeline: %s", exc)
        raise


def diarize(wav_path: Path) -> list[dict]:
    """Return diarization turns: ``[{speaker, start, end}]`` sorted by start."""
    pipeline = _load_pipeline()
    diarization = pipeline(str(wav_path))
    # pyannote 4.x returns a DiarizeOutput wrapper; 3.x returns the Annotation
    # directly. The Annotation is what exposes itertracks().
    if hasattr(diarization, "speaker_diarization"):
        diarization = diarization.speaker_diarization
    turns = [
        {"speaker": speaker, "start": float(turn.start), "end": float(turn.end)}
        for turn, _, speaker in diarization.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda t: t["start"])
    return turns


def _best_speaker(seg_start: float, seg_end: float, turns: list[dict]) -> Optional[str]:
    """Pick the diarization speaker whose turns overlap the segment most."""
    best_speaker = None
    best_overlap = 0.0
    for t in turns:
        overlap = min(seg_end, t["end"]) - max(seg_start, t["start"])
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = t["speaker"]
    return best_speaker


def merge_with_asr(asr_segments: list[dict], turns: list[dict]) -> list[dict]:
    """Assign each ASR segment to its max-overlap diarization speaker."""
    merged: list[dict] = []
    for seg in asr_segments:
        speaker = _best_speaker(seg["start"], seg["end"], turns) or "SPEAKER_00"
        merged.append(
            {
                "speaker": speaker,
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
            }
        )
    return merged


def role_map(segments: list[dict], role_labels: list[str]) -> dict[str, str]:
    """Map raw speaker labels to friendly roles by order of first appearance.

    For clinical mode (``["Doctor", "Patient"]``) the first speaker becomes the
    Doctor, which is a sensible default the clinician can override via relabel.
    Speakers beyond the provided labels keep a readable fallback.
    """
    order: list[str] = []
    for seg in segments:
        sp = seg.get("speaker")
        if sp and sp not in order:
            order.append(sp)
    mapping: dict[str, str] = {}
    for i, sp in enumerate(order):
        if i < len(role_labels):
            mapping[sp] = role_labels[i]
        else:
            mapping[sp] = sp.replace("SPEAKER_", "Speaker ")
    return mapping


def apply_roles(segments: list[dict], mapping: dict[str, str]) -> list[dict]:
    out = []
    for seg in segments:
        seg = dict(seg)
        seg["role"] = mapping.get(seg.get("speaker"), seg.get("speaker"))
        out.append(seg)
    return out


def render_transcript(segments: list[dict]) -> str:
    """Render diarized segments into a labelled transcript for the LLM."""
    lines = []
    for seg in segments:
        label = seg.get("role") or seg.get("speaker") or "Speaker"
        lines.append(f"{label}: {seg['text']}")
    return "\n".join(lines)

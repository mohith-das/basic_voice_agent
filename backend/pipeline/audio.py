"""ffmpeg-backed audio helpers shared by the pipeline."""

import logging
import subprocess
from pathlib import Path

from fastapi import HTTPException

logger = logging.getLogger("voice_agent.audio")


def convert_to_wav(src_path: Path, dst_path: Path, *, start: float | None = None) -> None:
    """Convert any input audio to 16 kHz mono WAV.

    When ``start`` is given, only the audio from ``start`` seconds onward is
    decoded (used for windowed live transcription of a growing recording).
    """
    cmd = ["ffmpeg", "-y"]
    if start is not None and start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(src_path), "-ac", "1", "-ar", "16000", "-f", "wav", str(dst_path)]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except FileNotFoundError as exc:
        logger.exception("ffmpeg is not installed")
        raise HTTPException(status_code=500, detail="ffmpeg is missing on server") from exc
    except subprocess.CalledProcessError as exc:
        logger.error("ffmpeg conversion failed: %s", exc.stderr.decode(errors="ignore"))
        raise HTTPException(status_code=400, detail="Invalid or unsupported audio format") from exc


def probe_duration(src_path: Path) -> float:
    """Return the duration of an audio file in seconds (0.0 if unknown)."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(src_path),
    ]
    try:
        out = subprocess.run(cmd, check=True, capture_output=True)
        return float(out.stdout.decode().strip() or 0.0)
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
        return 0.0

"""Configuration and per-mode behaviour for the voice agent.

All tunables come from environment variables (loaded from ``backend/.env``).
The ``MODES`` table drives how each session behaves: whether to run speaker
diarization, whether the LLM speaks on its own, what to call the speakers, and
which prompts produce the end-of-session notes/summary.
"""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

# --- Core services -------------------------------------------------------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
ASR_MODEL = os.getenv("ASR_MODEL", "small")
LANGUAGE = os.getenv("LANGUAGE", "en")
TTS_MODEL = os.getenv("TTS_MODEL", "tts_models/multilingual/multi-dataset/xtts_v2")
TTS_FALLBACK_MODEL = os.getenv("TTS_FALLBACK_MODEL", "tts_models/en/ljspeech/tacotron2-DDC")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# --- Diarization ---------------------------------------------------------
# pyannote needs a HuggingFace token and acceptance of the model conditions.
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
# pyannote.audio 4.x ships the "community-1" pipeline (supersedes 3.1). On older
# pyannote 3.x, set this to "pyannote/speaker-diarization-3.1" instead.
DIARIZATION_MODEL = os.getenv("DIARIZATION_MODEL", "pyannote/speaker-diarization-community-1")

# --- Storage -------------------------------------------------------------
DATA_DIR = os.getenv("DATA_DIR", "./data")
RECORDINGS_DIR = os.path.join(DATA_DIR, "recordings")
DB_PATH = os.path.join(DATA_DIR, "voice_agent.db")

# --- Sessions ------------------------------------------------------------
WAKE_WORD = os.getenv("WAKE_WORD", "hey assistant").strip().lower()
DEFAULT_MODE = os.getenv("DEFAULT_MODE", "clinical")
# How many seconds of audio each MediaRecorder timeslice carries. Used only as
# a hint for logging / UX; the backend transcribes whatever it is handed.
LIVE_CHUNK_SECONDS = float(os.getenv("LIVE_CHUNK_SECONDS", "4"))


@dataclass(frozen=True)
class Mode:
    key: str
    label: str
    description: str
    diarize: bool
    # "silent"  -> never speaks unless manually asked / wake word
    # "always"  -> replies to every utterance (classic voice chatbot)
    llm_mode: str
    # Maps diarized speaker order (SPEAKER_00, SPEAKER_01, ...) to friendly
    # names. Empty list => keep raw SPEAKER_NN labels (e.g. meetings).
    role_labels: list[str] = field(default_factory=list)
    # Whether an end-of-session structured note is produced, and its kind.
    note_kind: str | None = None  # "soap" | "minutes" | None
    make_summary: bool = True


MODES: dict[str, Mode] = {
    "clinical": Mode(
        key="clinical",
        label="Clinical scribe",
        description="Doctor-patient visit. Diarized transcript, SOAP note, summary.",
        diarize=True,
        llm_mode="silent",
        role_labels=["Doctor", "Patient"],
        note_kind="soap",
        make_summary=True,
    ),
    "conversation": Mode(
        key="conversation",
        label="Conversational assistant",
        description="Always-reply voice chatbot (the original behaviour).",
        diarize=False,
        llm_mode="always",
        role_labels=[],
        note_kind=None,
        make_summary=False,
    ),
    "meeting": Mode(
        key="meeting",
        label="Meeting / multi-party",
        description="N speakers. Minutes + action items + summary.",
        diarize=True,
        llm_mode="silent",
        role_labels=[],  # keep SPEAKER_00.. labels
        note_kind="minutes",
        make_summary=True,
    ),
    "dictation": Mode(
        key="dictation",
        label="Dictation",
        description="Single speaker. Clean transcript, no diarization, LLM silent.",
        diarize=False,
        llm_mode="silent",
        role_labels=["Speaker"],
        note_kind=None,
        make_summary=True,
    ),
}


def get_mode(key: str | None) -> Mode:
    """Return the requested mode, falling back to the default."""
    if key and key in MODES:
        return MODES[key]
    return MODES.get(DEFAULT_MODE, MODES["clinical"])

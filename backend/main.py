import asyncio
import base64
import logging
import os
import shutil
import subprocess
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
from pydantic import BaseModel
from TTS.api import TTS

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("voice_agent")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
ASR_MODEL = os.getenv("ASR_MODEL", "small")
LANGUAGE = os.getenv("LANGUAGE", "en")
TTS_MODEL = os.getenv("TTS_MODEL", "tts_models/multilingual/multi-dataset/xtts_v2")
TTS_FALLBACK_MODEL = os.getenv("TTS_FALLBACK_MODEL", "tts_models/en/ljspeech/tacotron2-DDC")

whisper_model: Optional[WhisperModel] = None
tts_model: Optional[TTS] = None
tts_loaded_model_name: Optional[str] = None


class ChatResponse(BaseModel):
    transcript: str
    reply_text: str
    reply_audio_wav_b64: str


def detect_asr_device() -> tuple[str, str]:
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception as exc:
        logger.warning("Could not check CUDA via ctranslate2: %s", exc)

    return "cpu", "int8"


def load_tts_model() -> tuple[TTS, str]:
    try:
        logger.info("Loading TTS model: %s", TTS_MODEL)
        model = TTS(model_name=TTS_MODEL, progress_bar=False)
        return model, TTS_MODEL
    except Exception as exc:
        logger.exception("Primary TTS model failed (%s). Falling back to %s", exc, TTS_FALLBACK_MODEL)
        model = TTS(model_name=TTS_FALLBACK_MODEL, progress_bar=False)
        return model, TTS_FALLBACK_MODEL


def call_ollama(transcript: str) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": "keep replies concise"},
            {"role": "user", "content": transcript},
        ],
        "stream": False,
    }
    url = f"{OLLAMA_URL.rstrip('/')}/api/chat"
    try:
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        return data.get("message", {}).get("content", "").strip()
    except requests.RequestException as exc:
        logger.exception("Ollama request failed: %s", exc)
        raise HTTPException(status_code=502, detail="Failed to get response from Ollama") from exc


def convert_to_wav(src_path: Path, dst_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(dst_path),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except FileNotFoundError as exc:
        logger.exception("ffmpeg is not installed")
        raise HTTPException(status_code=500, detail="ffmpeg is missing on server") from exc
    except subprocess.CalledProcessError as exc:
        logger.error("ffmpeg conversion failed: %s", exc.stderr.decode(errors="ignore"))
        raise HTTPException(status_code=400, detail="Invalid or unsupported audio format") from exc


def transcribe_audio(wav_path: Path) -> str:
    if whisper_model is None:
        raise HTTPException(status_code=500, detail="ASR model not loaded")

    try:
        segments, _ = whisper_model.transcribe(str(wav_path), language=LANGUAGE)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        if not text:
            raise HTTPException(status_code=422, detail="No speech detected")
        return text
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Transcription failed: %s", exc)
        raise HTTPException(status_code=500, detail="ASR transcription failed") from exc


def synthesize_speech(text: str, wav_path: Path) -> None:
    if tts_model is None:
        raise HTTPException(status_code=500, detail="TTS model not loaded")

    kwargs = {}
    if hasattr(tts_model, "languages") and tts_model.languages and LANGUAGE in tts_model.languages:
        kwargs["language"] = LANGUAGE

    if tts_loaded_model_name and "xtts" in tts_loaded_model_name.lower():
        if hasattr(tts_model, "speakers") and tts_model.speakers:
            kwargs["speaker"] = tts_model.speakers[0]

    try:
        tts_model.tts_to_file(text=text, file_path=str(wav_path), **kwargs)
    except Exception as exc:
        logger.exception("TTS synthesis failed: %s", exc)
        raise HTTPException(status_code=500, detail="TTS synthesis failed") from exc


@asynccontextmanager
async def lifespan(_: FastAPI):
    global whisper_model, tts_model, tts_loaded_model_name

    device, compute_type = detect_asr_device()
    logger.info("Loading faster-whisper model=%s device=%s compute_type=%s", ASR_MODEL, device, compute_type)
    whisper_model = WhisperModel(ASR_MODEL, device=device, compute_type=compute_type)

    tts_model, tts_loaded_model_name = load_tts_model()
    logger.info("Loaded TTS model: %s", tts_loaded_model_name)

    yield


app = FastAPI(title="Jetson Voice Agent", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(audio: UploadFile = File(...)) -> ChatResponse:
    logger.info("Received /api/chat request: filename=%s content_type=%s", audio.filename, audio.content_type)

    with tempfile.TemporaryDirectory(prefix="voice-agent-") as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        input_path = tmp_dir_path / "input.webm"
        wav_path = tmp_dir_path / "input_16k_mono.wav"
        out_tts_path = tmp_dir_path / "reply.wav"

        try:
            with input_path.open("wb") as f:
                shutil.copyfileobj(audio.file, f)
        except Exception as exc:
            logger.exception("Failed saving upload: %s", exc)
            raise HTTPException(status_code=400, detail="Could not save uploaded audio") from exc
        finally:
            await audio.close()

        convert_to_wav(input_path, wav_path)

        transcript = await asyncio.to_thread(transcribe_audio, wav_path)
        logger.info("Transcript: %s", transcript)

        reply_text = await asyncio.to_thread(call_ollama, transcript)
        if not reply_text:
            logger.error("Ollama returned empty response")
            raise HTTPException(status_code=502, detail="LLM returned empty response")

        await asyncio.to_thread(synthesize_speech, reply_text, out_tts_path)
        audio_b64 = base64.b64encode(out_tts_path.read_bytes()).decode("utf-8")

        logger.info("Successfully generated response audio (%d bytes)", out_tts_path.stat().st_size)
        return ChatResponse(
            transcript=transcript,
            reply_text=reply_text,
            reply_audio_wav_b64=audio_b64,
        )

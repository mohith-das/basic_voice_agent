"""FastAPI app for the session-based clinical voice scribe.

Pipeline per session:
  start  -> create session, open recording file
  chunk  -> append audio, windowed live transcription, optional LLM reply
  stop   -> full diarization + ASR merge, notes + summary, persist
  ask    -> on-demand LLM reply (manual trigger)
  relabel-> remap speakers to roles and regenerate notes
"""

import asyncio
import logging
import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

import db
from config import (
    LOG_LEVEL,
    MODES,
    RECORDINGS_DIR,
    WAKE_WORD,
    get_mode,
)
from pipeline import asr, diarize, llm, tts
from pipeline.audio import convert_to_wav, probe_duration
from sessions import SessionState, manager

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("voice_agent")


# --- Request / response models ------------------------------------------

class CreateSessionRequest(BaseModel):
    mode: Optional[str] = None


class CreateSessionResponse(BaseModel):
    session_id: str
    mode: str
    diarize: bool
    llm_mode: str


class Reply(BaseModel):
    trigger: str
    query: str
    reply_text: str
    reply_audio_wav_b64: Optional[str] = None


class ChunkResponse(BaseModel):
    live_transcript: str
    new_text: str
    reply: Optional[Reply] = None


class AskRequest(BaseModel):
    text: Optional[str] = None


class RelabelRequest(BaseModel):
    speaker_map: dict[str, str]


@asynccontextmanager
async def lifespan(_: FastAPI):
    os.makedirs(RECORDINGS_DIR, exist_ok=True)
    db.init_db()
    asr.load_model()
    tts.load_model()
    if diarize.available():
        logger.info("Diarization is enabled (HF_TOKEN present); pipeline loads on first use.")
    else:
        logger.warning("Diarization disabled: HF_TOKEN not set. Sessions will be single-speaker.")
    yield


app = FastAPI(title="Clinical Voice Scribe", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "diarization": diarize.available()}


@app.get("/api/modes")
def get_modes() -> dict:
    return {
        "default": get_mode(None).key,
        "wake_word": WAKE_WORD,
        "modes": [
            {
                "key": m.key,
                "label": m.label,
                "description": m.description,
                "diarize": m.diarize,
                "llm_mode": m.llm_mode,
            }
            for m in MODES.values()
        ],
    }


# --- Session lifecycle ---------------------------------------------------

@app.post("/api/sessions", response_model=CreateSessionResponse)
def create_session(req: CreateSessionRequest) -> CreateSessionResponse:
    mode = get_mode(req.mode)
    session_id = uuid.uuid4().hex
    webm_path = Path(RECORDINGS_DIR) / f"{session_id}.webm"
    manager.create(session_id, mode, webm_path)
    db.create_session(session_id, mode.key, str(webm_path))
    logger.info("Created session %s mode=%s", session_id, mode.key)
    return CreateSessionResponse(
        session_id=session_id,
        mode=mode.key,
        diarize=mode.diarize,
        llm_mode=mode.llm_mode,
    )


def _transcribe_new_window(state: SessionState) -> str:
    """Transcribe the audio recorded since ``processed_until`` and advance it.

    Some browsers mux a live WebM stream with an unknown duration header, so we
    can't always trust ``probe_duration`` of the source. When it's known we use
    it to skip windows with too little new audio; either way we advance the
    offset by the *decoded window's* own duration, which is always reliable.
    """
    src_duration = probe_duration(state.webm_path)
    if src_duration and src_duration - state.processed_until < 1.0:
        return ""
    with tempfile.TemporaryDirectory(prefix="voice-agent-chunk-") as tmp:
        wav = Path(tmp) / "window.wav"
        convert_to_wav(state.webm_path, wav, start=state.processed_until)
        window_duration = probe_duration(wav)
        if window_duration < 1.0:
            return ""
        new_text = asr.transcribe_text(wav, allow_empty=True)
    state.processed_until += window_duration
    return new_text


def _maybe_reply(state: SessionState, new_text: str) -> Optional[Reply]:
    """Decide whether the LLM should speak for this chunk and, if so, do it."""
    trigger: Optional[str] = None
    query = ""
    if state.mode.llm_mode == "always" and new_text.strip():
        trigger, query = "auto", new_text.strip()
    else:
        wake_query = llm.detect_wake_word(new_text)
        if wake_query is not None:
            trigger, query = "wake_word", wake_query
    if trigger is None:
        return None

    reply_text = llm.respond(query, context=state.live_transcript)
    with tempfile.TemporaryDirectory(prefix="voice-agent-reply-") as tmp:
        wav = Path(tmp) / "reply.wav"
        audio_b64 = tts.synthesize_b64(reply_text, wav)
    db.add_interjection(state.session_id, trigger, query, reply_text)
    reply = Reply(trigger=trigger, query=query, reply_text=reply_text, reply_audio_wav_b64=audio_b64)
    state.pending_interjections.append(reply.model_dump())
    return reply


@app.post("/api/sessions/{session_id}/chunk", response_model=ChunkResponse)
async def add_chunk(session_id: str, audio: UploadFile = File(...)) -> ChunkResponse:
    state = manager.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session not found or already stopped")

    try:
        data = await audio.read()
    finally:
        await audio.close()
    if data:
        with state.webm_path.open("ab") as f:
            f.write(data)

    new_text = await asyncio.to_thread(_transcribe_new_window, state)
    if new_text:
        state.append_live(new_text)

    reply = None
    if new_text:
        reply = await asyncio.to_thread(_maybe_reply, state, new_text)

    return ChunkResponse(live_transcript=state.live_transcript, new_text=new_text, reply=reply)


@app.post("/api/sessions/{session_id}/ask", response_model=Reply)
async def ask(session_id: str, req: AskRequest) -> Reply:
    state = manager.get(session_id)
    context = state.live_transcript if state else ""
    if not state:
        # Allow asking against a finished session's stored transcript.
        stored = db.get_session(session_id)
        if stored is None:
            raise HTTPException(status_code=404, detail="Session not found")
        context = "\n".join(
            f"{s.get('role') or s.get('speaker') or 'Speaker'}: {s['text']}"
            for s in stored.get("segments", [])
        )

    query = (req.text or "").strip() or "Briefly summarize the conversation so far."
    reply_text = await asyncio.to_thread(llm.respond, query, context)
    with tempfile.TemporaryDirectory(prefix="voice-agent-ask-") as tmp:
        wav = Path(tmp) / "reply.wav"
        audio_b64 = await asyncio.to_thread(tts.synthesize_b64, reply_text, wav)
    await asyncio.to_thread(db.add_interjection, session_id, "manual", query, reply_text)
    return Reply(trigger="manual", query=query, reply_text=reply_text, reply_audio_wav_b64=audio_b64)


@app.get("/api/sessions/{session_id}/interjections")
def poll_interjections(session_id: str) -> dict:
    state = manager.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session not found or already stopped")
    pending = state.pending_interjections
    state.pending_interjections = []
    return {"interjections": pending}


def _process_session(state: SessionState) -> None:
    """Heavy end-of-session work: finalize audio, diarize, notes, persist."""
    mode = state.mode
    wav_path = state.webm_path.with_suffix(".wav")
    convert_to_wav(state.webm_path, wav_path)

    asr_segments = asr.transcribe_segments(wav_path)

    if mode.diarize and diarize.available() and asr_segments:
        try:
            turns = diarize.diarize(wav_path)
            merged = diarize.merge_with_asr(asr_segments, turns)
            mapping = diarize.role_map(merged, mode.role_labels)
            segments = diarize.apply_roles(merged, mapping)
        except Exception as exc:
            logger.exception("Diarization failed, falling back to single speaker: %s", exc)
            segments = _single_speaker(asr_segments, mode)
    else:
        segments = _single_speaker(asr_segments, mode)

    transcript_text = diarize.render_transcript(segments)
    summary = llm.generate_summary(transcript_text, mode.label) if mode.make_summary else None
    notes = _generate_notes(mode.note_kind, transcript_text)

    db.replace_segments(state.session_id, segments)
    db.finalize_session(
        state.session_id,
        status="done",
        recording_path=str(wav_path),
        summary=summary,
        notes=notes,
    )


def _single_speaker(asr_segments: list[dict], mode) -> list[dict]:
    role = mode.role_labels[0] if mode.role_labels else "Speaker"
    return [
        {"speaker": "SPEAKER_00", "role": role, "start": s["start"], "end": s["end"], "text": s["text"]}
        for s in asr_segments
    ]


def _generate_notes(note_kind: Optional[str], transcript_text: str) -> Optional[str]:
    if note_kind == "soap":
        return llm.generate_clinical_note(transcript_text)
    if note_kind == "minutes":
        return llm.generate_minutes(transcript_text)
    return None


@app.post("/api/sessions/{session_id}/stop")
async def stop_session(session_id: str) -> dict:
    state = manager.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session not found or already stopped")
    if not state.webm_path.exists() or state.webm_path.stat().st_size == 0:
        manager.remove(session_id)
        db.set_status(session_id, "error")
        raise HTTPException(status_code=422, detail="No audio was recorded")

    db.set_status(session_id, "processing")
    try:
        await asyncio.to_thread(_process_session, state)
    except HTTPException:
        db.set_status(session_id, "error")
        raise
    except Exception as exc:
        logger.exception("Session processing failed: %s", exc)
        db.set_status(session_id, "error")
        raise HTTPException(status_code=500, detail="Session processing failed") from exc
    finally:
        manager.remove(session_id)

    result = db.get_session(session_id)
    logger.info("Finished session %s", session_id)
    return result


@app.post("/api/sessions/{session_id}/relabel")
async def relabel(session_id: str, req: RelabelRequest) -> dict:
    session = db.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    mode = get_mode(session["mode"])

    segments = db.get_segments(session_id)
    relabelled = diarize.apply_roles(segments, req.speaker_map)
    transcript_text = diarize.render_transcript(relabelled)

    def _regen() -> tuple[Optional[str], Optional[str]]:
        summary = llm.generate_summary(transcript_text, mode.label) if mode.make_summary else session.get("summary")
        notes = _generate_notes(mode.note_kind, transcript_text)
        return summary, notes

    summary, notes = await asyncio.to_thread(_regen)
    db.replace_segments(session_id, relabelled)
    db.update_notes_summary(session_id, summary=summary, notes=notes)
    return db.get_session(session_id)


# --- Reads ---------------------------------------------------------------

@app.get("/api/sessions")
def list_sessions() -> dict:
    return {"sessions": db.list_sessions()}


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    session = db.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@app.get("/api/sessions/{session_id}/recording")
def get_recording(session_id: str):
    session = db.get_session(session_id)
    if session is None or not session.get("recording_path"):
        raise HTTPException(status_code=404, detail="Recording not found")
    path = Path(session["recording_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Recording file missing")
    media_type = "audio/wav" if path.suffix == ".wav" else "audio/webm"
    return FileResponse(str(path), media_type=media_type, filename=path.name)

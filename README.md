# Clinical Voice Scribe (Local)

Full-stack, fully local, session-based voice scribe. Primary use case is a
**doctor–patient clinical tool**: it records a visit, separates who said what
(speaker diarization), writes a SOAP clinical note + summary, and saves the
recording, diarized transcript, and notes. The assistant LLM is **optional** —
it stays silent and only speaks when asked (button) or addressed by the wake
word. Other modes (conversation, meeting, dictation) reuse the same pipeline.

- Frontend: React + Vite
- Backend: FastAPI (`faster-whisper` ASR + `pyannote.audio` diarization + Coqui TTS)
- LLM: Ollama (`llama3.2:3b` by default)
- Storage: local SQLite + audio files under `DATA_DIR`

## Modes

| Mode | Diarization | LLM | End-of-session output |
|------|-------------|-----|-----------------------|
| `clinical` (default) | yes (Doctor / Patient) | silent (button + wake word) | SOAP note + summary |
| `conversation` | no | always replies | — |
| `meeting` | yes (N speakers) | silent | minutes + action items + summary |
| `dictation` | no | silent | clean transcript + summary |

## How a session works

1. Pick a mode and click **Start Session**. Audio streams to the backend in
   ~4s chunks and a **live transcript** appears as you talk.
2. While recording, the assistant stays silent (in clinical/meeting/dictation).
   Tap **Ask Assistant** or say the wake word ("hey assistant …") to get a
   spoken reply.
3. Click **Stop & Process**. The backend runs full pyannote diarization, aligns
   speakers to the transcript, and generates the note + summary.
4. The result shows the diarized transcript, note, summary, and recording
   playback. You can **relabel speakers** (e.g. swap Doctor/Patient) and the
   notes regenerate. Everything is saved and reachable from **History**.

## Project Structure

```
voice_agent/
  backend/
    main.py            # FastAPI app + session endpoints
    config.py          # env config + MODES table
    db.py              # SQLite persistence
    sessions.py        # in-memory recording state
    pipeline/
      audio.py         # ffmpeg helpers
      asr.py           # faster-whisper
      diarize.py       # pyannote + ASR alignment
      tts.py           # Coqui TTS
      llm.py           # Ollama: replies, SOAP note, minutes, summary
    run.sh
    requirements.txt
    .env.example
  frontend/
    src/
    package.json
    .env.example
```

## Prerequisites

- macOS/Linux shell
- Python `3.10`, `3.11`, or `3.12`
- Node.js `18+` and npm
- Ollama installed and running
- `ffmpeg` (and `ffprobe`) installed and in `PATH`
- A HuggingFace token for diarization (see below)

macOS install helpers:

```bash
brew install ffmpeg
brew install ollama
```

## 1) Backend Setup

```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Notes:
- Any Python `3.10`–`3.12` works. TTS uses the maintained `coqui-tts` fork,
  which supports 3.12 (the archived `TTS` package only went up to 3.11).
- The backend converts uploaded audio via `ffmpeg`, so `ffmpeg` must be installed.
- `pyannote.audio` pulls in PyTorch. On a Jetson, install the NVIDIA-provided
  `torch`/`torchaudio` wheels for your JetPack version first, then
  `pip install -r requirements.txt`.

## 1b) Diarization (pyannote) Setup

Speaker separation (Doctor vs Patient) uses a gated pyannote pipeline. With
pyannote.audio 4.x (what installs on Python 3.12) the model is
`pyannote/speaker-diarization-community-1`; on older pyannote 3.x use
`pyannote/speaker-diarization-3.1`. The token only authorizes the one-time
download of the model weights — inference is fully local/offline afterward.

1. Create a token at <https://huggingface.co/settings/tokens> (read scope).
2. Accept the user conditions on the model page(s) while logged in:
   - 4.x: <https://huggingface.co/pyannote/speaker-diarization-community-1>
   - 3.x: <https://huggingface.co/pyannote/speaker-diarization-3.1> and
     <https://huggingface.co/pyannote/segmentation-3.0>
3. Put the token in `backend/.env`:

   ```env
   HF_TOKEN=hf_xxx
   ```

If `HF_TOKEN` is empty, the app still runs but treats every session as a single
speaker (no Doctor/Patient labels). The pipeline downloads on first `stop` and
is slow to load the first time.

## 2) Ollama Setup

Start Ollama (if not already running):

```bash
ollama serve
```

In another terminal, pull the default model once:

```bash
ollama pull llama3.2:3b
```

## 3) Frontend Setup

```bash
cd frontend
npm install
cp .env.example .env
```

If backend runs on the same machine, set:

```env
VITE_JETSON_API=http://127.0.0.1:8000
```

in `frontend/.env`.

## 4) Run the App

Use 3 terminals.

Terminal A (Ollama):

```bash
ollama serve
```

Terminal B (Backend):

```bash
cd backend
./run.sh
```

Alternative backend command:

```bash
cd backend
source .venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000
```

Terminal C (Frontend):

```bash
cd frontend
npm run dev
```

Open:
- Frontend: `http://127.0.0.1:5173`
- Backend health: `http://127.0.0.1:8000/health`

## 5) Quick Validation

1. Open frontend in browser.
2. Leave the mode on `Clinical scribe` and click `Start Session`.
3. Have two people speak a short exchange; confirm the live transcript updates.
4. Say "hey assistant, summarize so far" (or use **Ask Assistant**) and confirm
   a spoken reply plays.
5. Click `Stop & Process`. Confirm the diarized transcript (Doctor/Patient), a
   SOAP note, a summary, and recording playback all appear.
6. Confirm the session shows up under **History** and that
   `backend/data/recordings/<id>.wav` and `backend/data/voice_agent.db` exist.

## Common Issues

### `Backend error: ffmpeg is missing on server`

Install `ffmpeg`:

```bash
brew install ffmpeg
ffmpeg -version
```

Then restart backend.

### `ModuleNotFoundError: No module named 'app'`

Use:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Do not use `app.main:app` for this repo layout.

### Frontend talking to wrong backend

Check `frontend/.env`:

```env
VITE_JETSON_API=http://127.0.0.1:8000
```

Then restart frontend (`npm run dev`).

### Gibberish or repeated self-transcription

- Use headphones to avoid speaker feedback into mic.
- Wait for reply audio playback to complete before re-recording.
- Keep `LANGUAGE` in `backend/.env` aligned with spoken language.

## Environment Variables

Backend (`backend/.env`):
- `OLLAMA_URL` default `http://127.0.0.1:11434`
- `OLLAMA_MODEL` default `llama3.2:3b`
- `ASR_MODEL` default `small`
- `LANGUAGE` default `en`
- `TTS_MODEL`, `TTS_FALLBACK_MODEL`
- `LOG_LEVEL`
- `HF_TOKEN` HuggingFace token for pyannote diarization (empty = single speaker)
- `DIARIZATION_MODEL` default `pyannote/speaker-diarization-3.1`
- `DATA_DIR` where recordings + SQLite DB are stored, default `./data`
- `WAKE_WORD` phrase that triggers the assistant, default `hey assistant`
- `DEFAULT_MODE` default `clinical`
- `LIVE_CHUNK_SECONDS` chunk size hint, default `4`

Frontend (`frontend/.env`):
- `VITE_JETSON_API` backend base URL

## Data & Privacy (PHI)

Recordings, diarized transcripts, and clinical notes are sensitive. They are
stored **only on this machine** under `DATA_DIR` (`backend/data/` by default):

```
data/voice_agent.db          # sessions, segments, interjections
data/recordings/<id>.webm    # raw stream during recording
data/recordings/<id>.wav     # finalized 16 kHz mono recording
```

Nothing leaves the machine except text sent to your **local** Ollama instance.
The `data/` directory is gitignored — never commit it. Delete a session's files
to remove its data.

## Git Ignore Note

- Keep `backend/.env.example` and `frontend/.env.example` committed.
- Keep real secrets/local values in `backend/.env` and `frontend/.env` (ignored by `.gitignore`).
- `data/` (recordings + DB) is gitignored.

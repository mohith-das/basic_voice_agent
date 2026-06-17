# Pipeline Benchmarks

## ASR (faster-whisper, device=cpu, int8)
_LibriSpeech dummy, 145.2s of real speech. RTF = processing / audio (lower is faster); WER lower is better._

| Model | Load (s) | RTF | WER (%) |
|-------|----------|-----|---------|
| tiny | 0.16 | 0.031 | 10.59 |
| base | 0.23 | 0.057 | 9.41 |
| small | 0.37 | 0.158 | 7.65 |
| medium | 1.34 | 0.506 | 7.06 |

## TTS (Coqui)
_Model: `tts_models/en/ljspeech/tacotron2-DDC`, 3 sentences (161 chars). RTF = synthesis / output audio._

| Sentences | Output (s) | Synth (s) | RTF |
|-----------|-----------|-----------|-----|
| 3 | 12.1 | 1.36 | 0.113 |

## Diarization (pyannote.audio)
_Model: `pyannote/speaker-diarization-community-1`, two-speaker clip (12.5s). DER lower is better._

| Audio (s) | Proc (s) | RTF | DER (%) | Ref/Hyp speakers |
|-----------|----------|-----|---------|------------------|
| 12.5 | 2.09 | 0.166 | 3.59 | 2/2 |

## Methodology

- **RTF** (real-time factor) = processing time / audio duration; < 1.0 means faster than real time. Measured on the local CPU (no GPU).
- **ASR / WER**: real human speech from the LibriSpeech `clean` dummy set; WER computed with `jiwer` after lowercasing and stripping punctuation so casing/punctuation don't inflate the score.
- **TTS / RTF**: clinical-style sentences synthesized with the configured Coqui model; RTF = synthesis time / generated-audio duration.
- **Diarization / DER**: a two-speaker clip with known speaker boundaries; DER computed with `pyannote.metrics` against that ground truth.

## Reproduce

```bash
cd backend && pip install datasets jiwer   # benchmark-only deps
python benchmark.py                         # writes BENCHMARKS.md / .json
```

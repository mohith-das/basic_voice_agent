"""Benchmark the voice-agent pipeline: ASR (Whisper sizes), TTS, and diarization.

Measures real-time factor (RTF = processing_time / audio_duration) for latency
and quality metrics where ground truth is available:
  - ASR:        RTF + Word Error Rate (WER) on real LibriSpeech speech
  - TTS:        RTF (synthesis_time / output_audio_duration)
  - Diarization: RTF + Diarization Error Rate (DER) on a two-speaker clip

Usage:
    python benchmark.py                       # full run, writes BENCHMARKS.md
    python benchmark.py --asr-models tiny,base,small
    python benchmark.py --skip-diarization     # if no HF_TOKEN
    python benchmark.py --num-samples 10
"""

import argparse
import contextlib
import json
import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import jiwer

from config import LANGUAGE, TTS_MODEL
from pipeline import asr as asr_mod


def _normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace (for fair WER vs the
    uppercase, unpunctuated LibriSpeech references)."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def wav_duration(path: Path) -> float:
    with contextlib.closing(wave.open(str(path), "rb")) as w:
        return w.getnframes() / float(w.getframerate())


# --- ASR ----------------------------------------------------------------

def load_librispeech(n: int, workdir: Path) -> list[dict]:
    """Return n samples as [{wav_path, ref_text, duration}] (16 kHz mono)."""
    import soundfile as sf
    from datasets import load_dataset

    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    n = min(n, len(ds))
    samples = []
    for i in range(n):
        row = ds[i]
        audio = row["audio"]
        wav_path = workdir / f"ls_{i}.wav"
        sf.write(str(wav_path), audio["array"], audio["sampling_rate"])
        samples.append({"wav": wav_path, "ref": row["text"], "dur": wav_duration(wav_path)})
    return samples


def benchmark_asr(model_sizes: list[str], samples: list[dict]) -> list[dict]:
    from faster_whisper import WhisperModel

    device, compute_type = asr_mod.detect_device()
    total_audio = sum(s["dur"] for s in samples)
    results = []
    for size in model_sizes:
        t0 = time.perf_counter()
        model = WhisperModel(size, device=device, compute_type=compute_type)
        load_time = time.perf_counter() - t0

        refs, hyps, proc_time = [], [], 0.0
        for s in samples:
            t1 = time.perf_counter()
            segs, _ = model.transcribe(str(s["wav"]), language=LANGUAGE)
            text = " ".join(seg.text.strip() for seg in segs).strip()
            proc_time += time.perf_counter() - t1
            refs.append(s["ref"])
            hyps.append(text)

        wer = jiwer.wer([_normalize(r) for r in refs], [_normalize(h) for h in hyps])
        results.append(
            {
                "model": size,
                "device": device,
                "compute_type": compute_type,
                "load_s": round(load_time, 2),
                "audio_s": round(total_audio, 1),
                "proc_s": round(proc_time, 2),
                "rtf": round(proc_time / total_audio, 3),
                "wer_pct": round(wer * 100, 2),
            }
        )
        del model
    return results


# --- TTS ----------------------------------------------------------------

def benchmark_tts(sentences: list[str]) -> dict:
    from TTS.api import TTS

    model = TTS(model_name=TTS_MODEL, progress_bar=False)
    kwargs = {}
    if hasattr(model, "languages") and model.languages and LANGUAGE in model.languages:
        kwargs["language"] = LANGUAGE
    if "xtts" in TTS_MODEL.lower() and getattr(model, "speakers", None):
        kwargs["speaker"] = model.speakers[0]

    proc_time, out_dur, chars = 0.0, 0.0, 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, text in enumerate(sentences):
            out = Path(tmp) / f"tts_{i}.wav"
            t0 = time.perf_counter()
            model.tts_to_file(text=text, file_path=str(out), **kwargs)
            proc_time += time.perf_counter() - t0
            out_dur += wav_duration(out)
            chars += len(text)
    return {
        "model": TTS_MODEL,
        "sentences": len(sentences),
        "chars": chars,
        "proc_s": round(proc_time, 2),
        "audio_s": round(out_dur, 1),
        "rtf": round(proc_time / out_dur, 3) if out_dur else None,
    }


# --- Diarization --------------------------------------------------------

def build_two_speaker_clip(workdir: Path) -> tuple[Path, list[tuple[float, float, str]]]:
    """Generate a 2-speaker clip with macOS `say` and return (wav, reference
    [(start, end, speaker)]). Falls back to None if `say` is unavailable.
    """
    voices = [("Daniel", "A"), ("Samantha", "B"), ("Daniel", "A"), ("Samantha", "B")]
    lines = [
        "Good morning, what brings you in today?",
        "I have had a sore throat and a fever for three days, and I feel very tired.",
        "Have you taken any medication for it?",
        "Yes, I took some ibuprofen, but it did not help much.",
    ]
    aiffs = []
    for i, ((voice, _spk), line) in enumerate(zip(voices, lines)):
        a = workdir / f"say_{i}.aiff"
        subprocess.run(["say", "-v", voice, "-o", str(a), line], check=True)
        aiffs.append(a)

    clip = workdir / "two_speaker.wav"
    inputs = []
    for a in aiffs:
        inputs += ["-i", str(a)]
    n = len(aiffs)
    filt = "".join(f"[{i}:a]" for i in range(n)) + f"concat=n={n}:v=0:a=1[out]"
    subprocess.run(
        ["ffmpeg", "-y", *inputs, "-filter_complex", filt, "-map", "[out]",
         "-ac", "1", "-ar", "16000", str(clip)],
        check=True, capture_output=True,
    )

    ref, offset = [], 0.0
    for a, (_voice, spk) in zip(aiffs, voices):
        dur = _aiff_duration(a)
        ref.append((offset, offset + dur, spk))
        offset += dur
    return clip, ref


def _aiff_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        check=True, capture_output=True,
    )
    return float(out.stdout.decode().strip())


def benchmark_diarization(clip: Path, ref_turns: list[tuple[float, float, str]]) -> dict:
    from pyannote.core import Annotation, Segment
    from pyannote.metrics.diarization import DiarizationErrorRate

    from pipeline import diarize

    audio_dur = wav_duration(clip)
    t0 = time.perf_counter()
    hyp_turns = diarize.diarize(clip)
    proc_time = time.perf_counter() - t0

    reference = Annotation()
    for start, end, spk in ref_turns:
        reference[Segment(start, end)] = spk
    hypothesis = Annotation()
    for t in hyp_turns:
        hypothesis[Segment(t["start"], t["end"])] = t["speaker"]

    der = DiarizationErrorRate()(reference, hypothesis)
    return {
        "model": diarize.DIARIZATION_MODEL,
        "audio_s": round(audio_dur, 1),
        "proc_s": round(proc_time, 2),
        "rtf": round(proc_time / audio_dur, 3),
        "der_pct": round(der * 100, 2),
        "ref_speakers": len({s for *_, s in ref_turns}),
        "hyp_speakers": len({t["speaker"] for t in hyp_turns}),
    }


# --- Report -------------------------------------------------------------

def render_markdown(asr_rows, tts_row, diar_row) -> str:
    lines = ["# Pipeline Benchmarks", ""]
    if asr_rows:
        dev = asr_rows[0]["device"]
        lines += [
            f"## ASR (faster-whisper, device={dev}, {asr_rows[0]['compute_type']})",
            f"_LibriSpeech dummy, {asr_rows[0]['audio_s']}s of real speech. "
            "RTF = processing / audio (lower is faster); WER lower is better._",
            "",
            "| Model | Load (s) | RTF | WER (%) |",
            "|-------|----------|-----|---------|",
        ]
        for r in asr_rows:
            lines.append(f"| {r['model']} | {r['load_s']} | {r['rtf']} | {r['wer_pct']} |")
        lines.append("")
    if tts_row:
        lines += [
            "## TTS (Coqui)",
            f"_Model: `{tts_row['model']}`, {tts_row['sentences']} sentences "
            f"({tts_row['chars']} chars). RTF = synthesis / output audio._",
            "",
            "| Sentences | Output (s) | Synth (s) | RTF |",
            "|-----------|-----------|-----------|-----|",
            f"| {tts_row['sentences']} | {tts_row['audio_s']} | {tts_row['proc_s']} | {tts_row['rtf']} |",
            "",
        ]
    if diar_row:
        lines += [
            "## Diarization (pyannote.audio)",
            f"_Model: `{diar_row['model']}`, two-speaker clip "
            f"({diar_row['audio_s']}s). DER lower is better._",
            "",
            "| Audio (s) | Proc (s) | RTF | DER (%) | Ref/Hyp speakers |",
            "|-----------|----------|-----|---------|------------------|",
            f"| {diar_row['audio_s']} | {diar_row['proc_s']} | {diar_row['rtf']} | "
            f"{diar_row['der_pct']} | {diar_row['ref_speakers']}/{diar_row['hyp_speakers']} |",
            "",
        ]
    lines += [
        "## Methodology",
        "",
        "- **RTF** (real-time factor) = processing time / audio duration; < 1.0 means "
        "faster than real time. Measured on the local CPU (no GPU).",
        "- **ASR / WER**: real human speech from the LibriSpeech `clean` dummy set; "
        "WER computed with `jiwer` after lowercasing and stripping punctuation so "
        "casing/punctuation don't inflate the score.",
        "- **TTS / RTF**: clinical-style sentences synthesized with the configured "
        "Coqui model; RTF = synthesis time / generated-audio duration.",
        "- **Diarization / DER**: a two-speaker clip with known speaker boundaries; "
        "DER computed with `pyannote.metrics` against that ground truth.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "cd backend && pip install datasets jiwer   # benchmark-only deps",
        "python benchmark.py                         # writes BENCHMARKS.md / .json",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr-models", default="tiny,base,small,medium")
    ap.add_argument("--num-samples", type=int, default=15)
    ap.add_argument("--skip-asr", action="store_true")
    ap.add_argument("--skip-tts", action="store_true")
    ap.add_argument("--skip-diarization", action="store_true")
    ap.add_argument("--out", default="BENCHMARKS.md")
    args = ap.parse_args()

    asr_rows, tts_row, diar_row = [], None, None
    with tempfile.TemporaryDirectory(prefix="bench-") as tmp:
        workdir = Path(tmp)

        if not args.skip_asr:
            print("[ASR] loading LibriSpeech samples...")
            samples = load_librispeech(args.num_samples, workdir)
            sizes = [s.strip() for s in args.asr_models.split(",") if s.strip()]
            print(f"[ASR] benchmarking {sizes} on {len(samples)} samples...")
            asr_rows = benchmark_asr(sizes, samples)
            for r in asr_rows:
                print(f"  {r['model']:>7}  RTF={r['rtf']:<6}  WER={r['wer_pct']}%")

        if not args.skip_tts:
            print("[TTS] benchmarking synthesis...")
            tts_row = benchmark_tts(
                [
                    "The patient reports a sore throat and fever for three days.",
                    "Please continue to rest and stay hydrated.",
                    "I am scheduling a follow-up appointment for you in two days.",
                ]
            )
            print(f"  RTF={tts_row['rtf']}  ({tts_row['proc_s']}s synth / {tts_row['audio_s']}s audio)")

        if not args.skip_diarization:
            print("[DIAR] building two-speaker clip + running pyannote...")
            try:
                clip, ref = build_two_speaker_clip(workdir)
                diar_row = benchmark_diarization(clip, ref)
                print(f"  RTF={diar_row['rtf']}  DER={diar_row['der_pct']}%  "
                      f"speakers ref/hyp={diar_row['ref_speakers']}/{diar_row['hyp_speakers']}")
            except Exception as exc:  # diarization needs HF_TOKEN + accepted license
                print(f"  skipped: {exc}")

    md = render_markdown(asr_rows, tts_row, diar_row)
    Path(args.out).write_text(md)
    Path(Path(args.out).with_suffix(".json")).write_text(
        json.dumps({"asr": asr_rows, "tts": tts_row, "diarization": diar_row}, indent=2)
    )
    print(f"\nWrote {args.out} and {Path(args.out).with_suffix('.json')}")
    print("\n" + md)


if __name__ == "__main__":
    main()

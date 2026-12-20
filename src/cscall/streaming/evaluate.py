"""Run a recorded clip through the live streaming pipeline, for streaming-vs-offline WER.

The clip is fed in chunk_ms pieces with the same energy VAD, endpointing, step size,
LocalAgreement and buffer trimming the live server uses; the finals of every
utterance are joined. Decode time is real, so latency/RTF reflect the hardware.
"""
from __future__ import annotations

import wave
from typing import Callable

import numpy as np

from cscall.fusion import TimedWord
from cscall.streaming.audio import is_speech_pcm
from cscall.streaming.endpointing import EndpointConfig, EndpointDetector
from cscall.streaming.metrics import StreamingMetrics
from cscall.streaming.session import AudioChunk, StreamingSession

SAMPLE_RATE = 16000


def stream_pcm(
    pcm: bytes,
    transcribe_words: Callable[[bytes, str], list[TimedWord]],
    *,
    chunk_ms: int = 100,
    step_ms: int = 500,
    agreement: int = 2,
    energy_threshold: int = 200,
    trim_after_ms: int = 10_000,
    drop_words_after_audio: bool = False,
) -> tuple[str, list[StreamingMetrics]]:
    """16 kHz mono PCM16 in; (joined final text, per-utterance metrics) out."""
    session = StreamingSession(
        transcribe=None,
        transcribe_words=transcribe_words,
        trim_after_ms=trim_after_ms,
        drop_words_after_audio=drop_words_after_audio,
        step_ms=step_ms,
        agreement=agreement,
        endpoint_detector=EndpointDetector(EndpointConfig(frame_ms=chunk_ms)),
    )
    chunk_bytes = SAMPLE_RATE * 2 * chunk_ms // 1000
    finals: list[str] = []
    metrics: list[StreamingMetrics] = []

    def collect(events) -> None:
        for e in events:
            if e.type == "final" and e.text:
                finals.append(e.text)
            elif e.type == "metrics" and e.metrics is not None:
                metrics.append(e.metrics)

    t = 0
    for off in range(0, len(pcm) - len(pcm) % 2, chunk_bytes):
        data = pcm[off:off + chunk_bytes]
        dur = max(1, len(data) // 2 * 1000 // SAMPLE_RATE)
        t += dur
        collect(session.update(AudioChunk(
            timestamp_ms=t, duration_ms=dur, data=data,
            is_speech=is_speech_pcm(data, sample_width=2, threshold=energy_threshold),
        )))
    collect(session.flush(t))
    return " ".join(finals), metrics


def read_pcm16(path: str) -> bytes:
    with wave.open(path, "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path}: streaming eval needs 16 kHz mono PCM16 wav")
        return w.readframes(w.getnframes())


def streaming_transcriber(
    transcribe_words: Callable[[bytes, str], list[TimedWord]], **stream_opts
) -> Callable[[str], tuple[str, dict]]:
    """A run_eval transcriber: wav path -> (streamed text, {"streaming": per-clip metrics})."""

    def transcribe(path: str) -> tuple[str, dict]:
        text, metrics = stream_pcm(read_pcm16(path), transcribe_words, **stream_opts)
        return text, {"streaming": metrics_fields(metrics)}

    return transcribe


def latency_summary(rows: list[dict]) -> dict:
    """p50/p95 latencies and overall RTF over the rows of a streaming hyps file."""
    fields = [r["streaming"] for r in rows if "streaming" in r]

    def pct(key: str) -> dict | None:
        vals = [f[key] for f in fields if f.get(key) is not None]
        if not vals:
            return None
        return {"p50": float(np.percentile(vals, 50)), "p95": float(np.percentile(vals, 95))}

    audio = sum(f.get("audio_ms") or 0 for f in fields)
    decode = sum(f.get("decode_ms") or 0 for f in fields)
    return {
        "clips": len(fields),
        "first_partial_latency_ms": pct("first_partial_latency_ms"),
        "final_latency_ms": pct("final_latency_ms"),
        "rtf": decode / audio if audio else None,
    }


def metrics_fields(metrics: list[StreamingMetrics]) -> dict:
    """Per-clip summary stored next to the hypothesis."""
    audio = sum(m.audio_ms for m in metrics)
    decode = sum(m.decode_ms for m in metrics)
    firsts = [m.first_partial_latency_ms for m in metrics if m.first_partial_latency_ms is not None]
    finals = [m.final_latency_ms for m in metrics if m.final_latency_ms is not None]
    return {
        "utterances": len(metrics),
        "audio_ms": audio,
        "decode_ms": decode,
        "rtf": decode / audio if audio else None,
        "first_partial_latency_ms": max(firsts) if firsts else None,
        "final_latency_ms": max(finals) if finals else None,
    }

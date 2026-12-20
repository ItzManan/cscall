import numpy as np

from cscall.fusion import TimedWord
from cscall.streaming.evaluate import stream_pcm

SR = 16000


def _loud_chunk(i: int) -> bytes:
    """100 ms of clearly-speech PCM16 whose first sample encodes the chunk index."""
    x = np.full(SR // 10, 3000, dtype=np.int16)
    x[1::2] = -3000
    x[0] = i
    return x.tobytes()


def _words(audio: bytes, prompt: str):
    x = np.frombuffer(audio, dtype=np.int16)
    n = len(x) // (SR // 10)
    return [TimedWord(k * 0.1, (k + 1) * 0.1, f"w{int(x[k * SR // 10])}") for k in range(n)]


def test_stream_pcm_reproduces_the_offline_words_and_reports_latency():
    pcm = b"".join(_loud_chunk(i) for i in range(25))
    text, metrics = stream_pcm(pcm, _words, chunk_ms=100, step_ms=500)
    assert text == " ".join(f"w{i}" for i in range(25))
    assert metrics and metrics[0].audio_ms == 2500
    assert metrics[0].first_partial_latency_ms is not None


def test_stream_pcm_joins_utterances_split_by_a_pause():
    silence = np.zeros(SR // 10, dtype=np.int16).tobytes()
    pcm = b"".join(_loud_chunk(i) for i in range(5)) + silence * 8 + b"".join(_loud_chunk(i) for i in range(5, 9))
    text, metrics = stream_pcm(pcm, _words, chunk_ms=100, step_ms=200)
    assert len(metrics) == 2
    assert text.split()[:5] == ["w0", "w1", "w2", "w3", "w4"]
    assert text.split()[-4:] == ["w5", "w6", "w7", "w8"]


def _write_wav(path, pcm: bytes, rate: int = SR):
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)


def test_streaming_transcriber_reads_a_wav_and_returns_text_with_latency_fields(tmp_path):
    from cscall.streaming.evaluate import streaming_transcriber

    wav = tmp_path / "a.wav"
    _write_wav(wav, b"".join(_loud_chunk(i) for i in range(12)))
    transcribe = streaming_transcriber(_words, chunk_ms=100, step_ms=500)

    hyp, extra = transcribe(str(wav))

    assert hyp == " ".join(f"w{i}" for i in range(12))
    assert extra["streaming"]["utterances"] == 1
    assert extra["streaming"]["audio_ms"] == 1200
    assert extra["streaming"]["final_latency_ms"] is not None


def test_streaming_transcriber_rejects_audio_it_cannot_stream(tmp_path):
    import pytest

    from cscall.streaming.evaluate import streaming_transcriber

    wav = tmp_path / "a.wav"
    _write_wav(wav, b"\x00\x00" * 800, rate=8000)
    with pytest.raises(ValueError, match="16 kHz mono"):
        streaming_transcriber(_words)(str(wav))


def test_latency_summary_reports_percentiles_over_clips():
    from cscall.streaming.evaluate import latency_summary

    rows = [
        {"streaming": {"first_partial_latency_ms": v, "final_latency_ms": 10 * v,
                       "audio_ms": 1000, "decode_ms": 100 * k}}
        for k, v in enumerate(range(1, 101), start=1)
    ]
    rows.append({"hyp": "offline row without streaming fields"})

    s = latency_summary(rows)

    assert s["clips"] == 100
    assert s["first_partial_latency_ms"]["p50"] == 50.5
    assert s["final_latency_ms"]["p95"] == 950.5
    assert s["rtf"] == sum(100 * k for k in range(1, 101)) / (1000 * 100)

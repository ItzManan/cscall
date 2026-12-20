from cscall.streaming.endpointing import EndpointConfig, EndpointDetector
from cscall.streaming.session import AudioChunk, StreamingSession


def _collect_types(events):
    return [event.type for event in events]


def test_streaming_session_flush_before_speech_is_empty():
    session = StreamingSession(
        transcribe=lambda _audio: "ignored",
        step_ms=500,
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)
        ),
    )

    assert session.flush(123) == []


def test_streaming_session_flush_finalizes_active_short_utterance_once():
    calls = []

    def transcribe(audio: bytes) -> str:
        calls.append(audio)
        return "short"

    session = StreamingSession(
        transcribe=transcribe,
        step_ms=500,
        agreement=1,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)
        ),
    )

    session.update(
        AudioChunk(timestamp_ms=100, duration_ms=100, data=b"a", is_speech=True)
    )

    events = session.flush(250)

    assert calls == [b"a"]
    assert _collect_types(events) == ["stable", "final", "metrics"]
    assert [event.text for event in events if event.type in {"stable", "final"}] == [
        "short",
        "short",
    ]
    assert session.flush(300) == []


def test_streaming_session_emits_partial_stable_final_and_metrics_in_order():
    hypotheses = iter(["hello wor", "hello wor", "hello world"])

    def transcribe(_audio: bytes) -> str:
        return next(hypotheses)

    session = StreamingSession(
        transcribe=transcribe,
        step_ms=200,
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)
        ),
        decode_ms=17,
    )

    events = []
    chunks = [
        AudioChunk(timestamp_ms=100, duration_ms=100, data=b"a", is_speech=True),
        AudioChunk(timestamp_ms=200, duration_ms=100, data=b"b", is_speech=True),
        AudioChunk(timestamp_ms=300, duration_ms=100, data=b"c", is_speech=True),
        AudioChunk(timestamp_ms=400, duration_ms=100, data=b"d", is_speech=True),
        AudioChunk(timestamp_ms=500, duration_ms=100, data=b"e", is_speech=True),
        AudioChunk(timestamp_ms=600, duration_ms=100, data=b"f", is_speech=True),
        AudioChunk(timestamp_ms=700, duration_ms=100, data=b"", is_speech=False),
        AudioChunk(timestamp_ms=800, duration_ms=100, data=b"", is_speech=False),
    ]

    for chunk in chunks:
        events.extend(session.update(chunk))

    # word-level agreement: "hello" commits once two decodes agree; the cut-off last
    # word ("wor") is held back, so no half-word is ever committed
    assert _collect_types(events) == [
        "partial", "stable", "partial", "partial", "final", "metrics"
    ]
    assert [event.text for event in events[:5]] == [
        "hello wor",
        "hello",
        "wor",
        "world",
        "hello world",
    ]
    assert events[5].metrics.audio_ms > 0
    assert events[5].metrics.decode_ms > 0


def test_streaming_session_decodes_only_on_step_boundaries():
    calls = []

    def transcribe(audio: bytes) -> str:
        calls.append(audio)
        return "hello"

    session = StreamingSession(
        transcribe=transcribe,
        step_ms=300,
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=1000)
        ),
    )

    for index in range(4):
        session.update(
            AudioChunk(
                timestamp_ms=(index + 1) * 100,
                duration_ms=100,
                data=bytes([index]),
                is_speech=True,
            )
        )

    assert len(calls) == 1

    session.update(AudioChunk(timestamp_ms=500, duration_ms=100, data=b"4", is_speech=True))
    session.update(AudioChunk(timestamp_ms=600, duration_ms=100, data=b"5", is_speech=True))

    assert len(calls) == 2


def test_streaming_session_preserves_decode_cadence_remainder():
    calls = []

    def transcribe(audio: bytes) -> str:
        calls.append(audio)
        return "hello"

    session = StreamingSession(
        transcribe=transcribe,
        step_ms=100,
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=1000)
        ),
    )

    session.update(
        AudioChunk(timestamp_ms=250, duration_ms=250, data=b"abc", is_speech=True)
    )
    assert len(calls) == 1

    session.update(AudioChunk(timestamp_ms=300, duration_ms=50, data=b"d", is_speech=True))

    assert len(calls) == 2
    assert calls == [b"abc", b"abcd"]


def test_streaming_session_counts_unique_audio_for_growing_buffer_decodes():
    def transcribe(_audio: bytes) -> str:
        return "slow"

    session = StreamingSession(
        transcribe=transcribe,
        step_ms=100,
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)
        ),
        decode_ms=0,
    )

    events = []
    for chunk in [
        AudioChunk(timestamp_ms=100, duration_ms=100, data=b"a", is_speech=True),
        AudioChunk(timestamp_ms=200, duration_ms=100, data=b"b", is_speech=True),
        AudioChunk(timestamp_ms=300, duration_ms=100, data=b"c", is_speech=True),
        AudioChunk(timestamp_ms=400, duration_ms=100, data=b"", is_speech=False),
        AudioChunk(timestamp_ms=500, duration_ms=100, data=b"", is_speech=False),
    ]:
        events.extend(session.update(chunk))

    metrics = [event.metrics for event in events if event.type == "metrics"]
    assert metrics[-1].audio_ms == 300


def test_streaming_session_resets_metrics_between_utterances():
    hypotheses = iter(["alpha", "beta"])

    def transcribe(_audio: bytes) -> str:
        return next(hypotheses)

    session = StreamingSession(
        transcribe=transcribe,
        step_ms=100,
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)
        ),
        decode_ms=0,
    )

    events = []
    for chunk in [
        AudioChunk(timestamp_ms=100, duration_ms=100, data=b"a", is_speech=True),
        AudioChunk(timestamp_ms=200, duration_ms=100, data=b"", is_speech=False),
        AudioChunk(timestamp_ms=300, duration_ms=100, data=b"", is_speech=False),
        AudioChunk(timestamp_ms=400, duration_ms=100, data=b"b", is_speech=True),
        AudioChunk(timestamp_ms=500, duration_ms=100, data=b"", is_speech=False),
        AudioChunk(timestamp_ms=600, duration_ms=100, data=b"", is_speech=False),
    ]:
        events.extend(session.update(chunk))

    metrics = [event.metrics for event in events if event.type == "metrics"]
    assert [metric.audio_ms for metric in metrics] == [100, 100]


def test_streaming_session_slow_decode_uses_cumulative_rtf_for_backpressure():
    calls = []

    def transcribe(audio: bytes) -> str:
        calls.append(audio)
        return "slow"

    session = StreamingSession(
        transcribe=transcribe,
        step_ms=100,
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)
        ),
        decode_ms=150,
    )

    events = []
    chunks = [
        AudioChunk(timestamp_ms=100, duration_ms=100, data=b"a", is_speech=True),
        AudioChunk(timestamp_ms=200, duration_ms=100, data=b"b", is_speech=True),
        AudioChunk(timestamp_ms=300, duration_ms=100, data=b"c", is_speech=True),
        AudioChunk(timestamp_ms=400, duration_ms=100, data=b"d", is_speech=True),
        AudioChunk(timestamp_ms=500, duration_ms=100, data=b"e", is_speech=True),
        AudioChunk(timestamp_ms=600, duration_ms=100, data=b"f", is_speech=True),
        AudioChunk(timestamp_ms=750, duration_ms=150, data=b"g", is_speech=True),
        AudioChunk(timestamp_ms=850, duration_ms=100, data=b"", is_speech=False),
        AudioChunk(timestamp_ms=950, duration_ms=100, data=b"", is_speech=False),
    ]
    for chunk in chunks:
        events.extend(session.update(chunk))

    metrics = [event.metrics for event in events if event.type == "metrics"]
    assert calls == [b"a", b"abc", b"abcd", b"abcdef", b"abcdefg", b"abcdefg"]
    assert metrics[-1].audio_ms == 750
    assert any(event.type == "final" for event in events)


def test_streaming_session_resets_after_endpoint_and_handles_second_utterance():
    hypotheses = iter(["alpha", "beta"])

    def transcribe(_audio: bytes) -> str:
        return next(hypotheses)

    session = StreamingSession(
        transcribe=transcribe,
        step_ms=200,
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)
        ),
    )

    utterance_1 = [
        AudioChunk(timestamp_ms=100, duration_ms=100, data=b"a", is_speech=True),
        AudioChunk(timestamp_ms=200, duration_ms=100, data=b"b", is_speech=True),
        AudioChunk(timestamp_ms=300, duration_ms=100, data=b"", is_speech=False),
        AudioChunk(timestamp_ms=400, duration_ms=100, data=b"", is_speech=False),
    ]
    utterance_2 = [
        AudioChunk(timestamp_ms=500, duration_ms=100, data=b"c", is_speech=True),
        AudioChunk(timestamp_ms=600, duration_ms=100, data=b"d", is_speech=True),
        AudioChunk(timestamp_ms=700, duration_ms=100, data=b"", is_speech=False),
        AudioChunk(timestamp_ms=800, duration_ms=100, data=b"", is_speech=False),
    ]

    events = []
    for chunk in utterance_1 + utterance_2:
        events.extend(session.update(chunk))

    finals = [event.text for event in events if event.type == "final"]
    assert finals == ["alpha", "beta"]


def test_streaming_session_metrics_event_uses_configured_decode_ms():
    def transcribe(_audio: bytes) -> str:
        return "metric"

    session = StreamingSession(
        transcribe=transcribe,
        step_ms=200,
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)
        ),
        decode_ms=17,
    )

    events = []
    for chunk in [
        AudioChunk(timestamp_ms=100, duration_ms=100, data=b"a", is_speech=True),
        AudioChunk(timestamp_ms=200, duration_ms=100, data=b"b", is_speech=True),
        AudioChunk(timestamp_ms=300, duration_ms=100, data=b"", is_speech=False),
        AudioChunk(timestamp_ms=400, duration_ms=100, data=b"", is_speech=False),
    ]:
        events.extend(session.update(chunk))

    metrics_events = [event for event in events if event.type == "metrics"]
    assert len(metrics_events) == 1
    assert metrics_events[0].metrics.audio_ms > 0
    assert metrics_events[0].metrics.decode_ms == 17


def test_streaming_session_first_partial_includes_decode_completion_time():
    def transcribe(_audio: bytes) -> str:
        return "hello"

    session = StreamingSession(
        transcribe=transcribe,
        step_ms=100,
        agreement=1,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=100)
        ),
        decode_ms=25,
    )

    events = []
    for chunk in [
        AudioChunk(timestamp_ms=100, duration_ms=100, data=b"a", is_speech=True),
        AudioChunk(timestamp_ms=200, duration_ms=100, data=b"", is_speech=False),
    ]:
        events.extend(session.update(chunk))

    metrics = next(event.metrics for event in events if event.type == "metrics")
    assert metrics.first_partial_latency_ms == 25


def test_streaming_session_final_latency_includes_endpoint_decode_time():
    def transcribe(_audio: bytes) -> str:
        return "all done"

    session = StreamingSession(
        transcribe=transcribe,
        step_ms=500,
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)
        ),
        decode_ms=40,
    )

    events = []
    for chunk in [
        AudioChunk(timestamp_ms=100, duration_ms=100, data=b"a", is_speech=True),
        AudioChunk(timestamp_ms=200, duration_ms=100, data=b"", is_speech=False),
        AudioChunk(timestamp_ms=300, duration_ms=100, data=b"", is_speech=False),
    ]:
        events.extend(session.update(chunk))

    metrics = next(event.metrics for event in events if event.type == "metrics")
    assert metrics.final_latency_ms == 40


def test_streaming_session_decodes_short_utterance_at_endpoint():
    calls = []

    def transcribe(audio: bytes) -> str:
        calls.append(audio)
        return "short"

    session = StreamingSession(
        transcribe=transcribe,
        step_ms=500,
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)
        ),
    )

    events = []
    for chunk in [
        AudioChunk(timestamp_ms=100, duration_ms=100, data=b"a", is_speech=True),
        AudioChunk(timestamp_ms=200, duration_ms=100, data=b"", is_speech=False),
        AudioChunk(timestamp_ms=300, duration_ms=100, data=b"", is_speech=False),
    ]:
        events.extend(session.update(chunk))

    assert calls == [b"a"]
    assert [event.text for event in events if event.type == "final"] == ["short"]


def test_streaming_session_final_includes_already_stable_text():
    def transcribe(_audio: bytes) -> str:
        return "all done"

    session = StreamingSession(
        transcribe=transcribe,
        step_ms=100,
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)
        ),
    )

    events = []
    for chunk in [
        AudioChunk(timestamp_ms=100, duration_ms=100, data=b"a", is_speech=True),
        AudioChunk(timestamp_ms=200, duration_ms=100, data=b"b", is_speech=True),
        AudioChunk(timestamp_ms=300, duration_ms=100, data=b"", is_speech=False),
        AudioChunk(timestamp_ms=400, duration_ms=100, data=b"", is_speech=False),
    ]:
        events.extend(session.update(chunk))

    assert [event.text for event in events if event.type == "stable"] == ["all"]
    assert [event.text for event in events if event.type == "final"] == ["all done"]


def test_streaming_session_measures_decode_time_by_default():
    clock_values = iter([1.0, 1.025])

    session = StreamingSession(
        transcribe=lambda _audio: "timed",
        step_ms=100,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)
        ),
        clock=lambda: next(clock_values),
    )

    events = []
    for chunk in [
        AudioChunk(timestamp_ms=100, duration_ms=100, data=b"a", is_speech=True),
        AudioChunk(timestamp_ms=200, duration_ms=100, data=b"", is_speech=False),
        AudioChunk(timestamp_ms=300, duration_ms=100, data=b"", is_speech=False),
    ]:
        events.extend(session.update(chunk))

    metrics = next(event.metrics for event in events if event.type == "metrics")
    assert metrics.decode_ms == 25


def _indexed_chunk(i: int) -> bytes:
    # 100 ms of 16 kHz PCM16 whose first two bytes carry the chunk index
    return i.to_bytes(2, "little") + b"\x00" * 3198


def _timed_words_for(buffer: bytes):
    """One word per 100 ms chunk in the buffer: "w<i>", timed relative to the buffer."""
    from cscall.fusion import TimedWord

    words = []
    for k in range(len(buffer) // 3200):
        i = int.from_bytes(buffer[k * 3200:k * 3200 + 2], "little")
        words.append(TimedWord(k * 0.1, (k + 1) * 0.1, f" w{i}"))
    return words


def test_long_utterance_buffer_is_trimmed_at_committed_words_and_prompted():
    calls = []

    def transcribe_words(audio: bytes, prompt: str):
        calls.append((len(audio), prompt))
        return _timed_words_for(audio)

    session = StreamingSession(
        transcribe=None,
        transcribe_words=transcribe_words,
        trim_after_ms=500,
        step_ms=200,
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)
        ),
        decode_ms=5,
    )

    events = []
    for i in range(30):
        events.extend(session.update(
            AudioChunk(timestamp_ms=100 * (i + 1), duration_ms=100, data=_indexed_chunk(i), is_speech=True)))
    for t in (3100, 3200, 3300):
        events.extend(session.update(AudioChunk(timestamp_ms=t, duration_ms=100, data=b"", is_speech=False)))

    finals = [e.text for e in events if e.type == "final"]
    assert finals == [" ".join(f"w{i}" for i in range(30))]   # nothing lost or duplicated
    # without trimming the last decodes would see 3 s of audio; trimming keeps it bounded
    assert max(n for n, _ in calls) <= 10 * 3200
    assert any("w0" in prompt for _, prompt in calls[1:])       # committed text is the prompt
    metrics = next(e.metrics for e in events if e.type == "metrics")
    assert metrics.audio_ms == 3000                             # RTF bookkeeping unaffected


def test_short_utterance_is_not_trimmed():
    calls = []

    def transcribe_words(audio: bytes, prompt: str):
        calls.append(len(audio))
        return _timed_words_for(audio)

    session = StreamingSession(
        transcribe=None, transcribe_words=transcribe_words, trim_after_ms=10_000,
        step_ms=200, agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)),
        decode_ms=5,
    )
    for i in range(6):
        session.update(AudioChunk(timestamp_ms=100 * (i + 1), duration_ms=100, data=_indexed_chunk(i), is_speech=True))
    assert calls == sorted(calls)          # buffer only grows


def test_tail_survives_when_utterance_ends_right_after_a_trim():
    # step == chunk size, so the last decode happens on the last speech chunk and the
    # endpoint needs no final decode: the text after the trim must still be emitted
    session = StreamingSession(
        transcribe=None,
        transcribe_words=lambda audio, prompt: _timed_words_for(audio),
        trim_after_ms=300, step_ms=100, agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)),
        decode_ms=1,
    )
    events = []
    for i in range(12):
        events.extend(session.update(
            AudioChunk(timestamp_ms=100 * (i + 1), duration_ms=100, data=_indexed_chunk(i), is_speech=True)))
    for t in (1300, 1400, 1500):
        events.extend(session.update(AudioChunk(timestamp_ms=t, duration_ms=100, data=b"", is_speech=False)))
    assert [e.text for e in events if e.type == "final"] == [" ".join(f"w{i}" for i in range(12))]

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


def test_prompt_only_carries_text_whose_audio_was_trimmed_away():
    # Prompting Whisper with words that are still in the buffer makes it repeat them
    # (Phase C: "... और camry और camry और camry"). Before any trim the prompt is empty;
    # after a trim it holds exactly the committed text whose audio was cut.
    calls = []

    def transcribe_words(audio: bytes, prompt: str):
        words = _timed_words_for(audio)
        calls.append((prompt, [w.text.strip() for w in words]))
        return words

    session = StreamingSession(
        transcribe=None,
        transcribe_words=transcribe_words,
        trim_after_ms=800,
        step_ms=200,
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)
        ),
        decode_ms=5,
    )
    for i in range(20):
        session.update(AudioChunk(timestamp_ms=100 * (i + 1), duration_ms=100,
                                  data=_indexed_chunk(i), is_speech=True))

    for prompt, heard in calls:
        prompted = prompt.split()
        assert not set(prompted) & set(heard), (prompt, heard)   # never prompt with audible words
        if prompted:   # and the prompt ends right where the buffer starts
            assert int(prompted[-1][1:]) + 1 == int(heard[0][1:])
    assert calls[0][0] == ""
    assert any(p for p, _ in calls)   # trimming did happen, so some decode was prompted


def test_quiet_chunks_inside_an_utterance_reach_the_decoder_but_trailing_silence_does_not():
    # The energy VAD marks quiet consonants and short pauses as non-speech; dropping them
    # splices words together (Phase C: रेगिस्तान -> "इस तान"). Keep them once speech resumes.
    seen = []

    def transcribe_words(audio: bytes, prompt: str):
        seen.append(audio)
        return _timed_words_for(audio)

    session = StreamingSession(
        transcribe=None,
        transcribe_words=transcribe_words,
        step_ms=10_000,   # only the final decode
        agreement=2,
        endpoint_detector=EndpointDetector(
            EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=300)
        ),
        decode_ms=5,
    )
    speech = [0, 1, 2]
    for i in speech:
        session.update(AudioChunk(100 * (i + 1), 100, _indexed_chunk(i), True))
    session.update(AudioChunk(400, 100, _indexed_chunk(3), False))   # quiet chunk mid-utterance
    for i in (4, 5):
        session.update(AudioChunk(100 * (i + 1), 100, _indexed_chunk(i), True))
    events = []
    for i in (6, 7, 8):   # trailing silence -> endpoint
        events += session.update(AudioChunk(100 * (i + 1), 100, _indexed_chunk(i), False))

    finals = [e.text for e in events if e.type == "final"]
    assert finals == ["w0 w1 w2 w3 w4 w5"]
    metrics = next(e.metrics for e in events if e.type == "metrics")
    assert metrics.audio_ms == 600


def test_words_timed_after_the_end_of_the_audio_can_be_dropped():
    # Whisper sometimes keeps writing after the speech ends ("… creative ज़ोटी ज़ोटी").
    # A word that starts at or after the end of the buffer cannot have been spoken.
    from cscall.fusion import TimedWord

    def transcribe_words(audio: bytes, prompt: str):
        words = _timed_words_for(audio)
        end = len(audio) / 32  # ms
        return words + [TimedWord(end / 1000, end / 1000 + 0.2, " ghost"),
                        TimedWord(end / 1000 + 0.2, end / 1000 + 0.4, " ghost")]

    def run(drop: bool) -> str:
        session = StreamingSession(
            transcribe=None, transcribe_words=transcribe_words, step_ms=200, agreement=2,
            endpoint_detector=EndpointDetector(
                EndpointConfig(frame_ms=100, min_speech_ms=100, trailing_silence_ms=200)),
            decode_ms=5, drop_words_after_audio=drop,
        )
        events = []
        for i in range(6):
            events += session.update(AudioChunk(100 * (i + 1), 100, _indexed_chunk(i), True))
        for t in (700, 800):
            events += session.update(AudioChunk(t, 100, b"", False))
        return " ".join(e.text for e in events if e.type == "final")

    assert run(drop=True) == "w0 w1 w2 w3 w4 w5"
    assert "ghost" in run(drop=False)   # default behaviour unchanged


def test_streaming_session_adaptive_step_waits_for_as_much_audio_as_the_last_decode_took():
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
        decode_ms=300,  # every decode takes 3x the step
        adaptive_step=True,
    )

    for i, data in enumerate(b"abcdefgh"):
        session.update(
            AudioChunk(timestamp_ms=(i + 1) * 100, duration_ms=100, data=bytes([data]), is_speech=True)
        )

    # first decode after one step, then only after 300 ms more audio each time
    assert calls == [b"a", b"abcd", b"abcdefg"]

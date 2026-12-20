from types import SimpleNamespace

from cscall.asr_baseline import WhisperTranscriber
from cscall.fusion import TimedWord


class FakeModel:
    def __init__(self, segments_factory):
        self._segments_factory = segments_factory
        self.calls = []

    def transcribe(self, audio_path, **kwargs):
        self.calls.append((audio_path, kwargs))
        return self._segments_factory(), SimpleNamespace(language="hi")


def build_transcriber(model, language="hi"):
    transcriber = object.__new__(WhisperTranscriber)
    transcriber._model = model
    transcriber._language = language
    return transcriber


def test_transcribe_still_joins_segment_text_from_lazy_model():
    def segments():
        yield SimpleNamespace(text="  hello ")
        yield SimpleNamespace(text="world  ")

    model = FakeModel(segments)
    transcriber = build_transcriber(model)

    assert transcriber.transcribe("clip.wav") == "hello world"
    assert model.calls == [("clip.wav", {"language": "hi"})]


def test_transcribe_words_flattens_lazy_segments_and_skips_bad_words():
    def segments():
        yield SimpleNamespace(
            words=(
                SimpleNamespace(word="  hi ", start=0.0, end=0.2),
                SimpleNamespace(word="   ", start=0.2, end=0.4),
                SimpleNamespace(word="skip start", start=None, end=0.5),
            )
        )
        yield SimpleNamespace(
            words=(
                SimpleNamespace(word="there", start=0.2, end=0.5),
                SimpleNamespace(word="skip end", start=0.6, end=None),
                SimpleNamespace(word="  friend  ", start=0.5, end=0.9),
            )
        )

    model = FakeModel(segments)
    transcriber = build_transcriber(model)

    assert transcriber.transcribe_words("clip.wav") == [
        TimedWord(0.0, 0.2, "hi"),
        TimedWord(0.2, 0.5, "there"),
        TimedWord(0.5, 0.9, "friend"),
    ]
    assert model.calls == [
        (
            "clip.wav",
            {"language": "hi", "word_timestamps": True},
        )
    ]


def test_transcribe_passes_decoded_pcm16_wav_as_float_array(tmp_path):
    # 16 kHz mono PCM16 wavs are decoded in-process (no PyAV), so eval does not depend
    # on whichever PyAV build the runtime image ships.
    import wave

    import numpy as np

    path = tmp_path / "tone.wav"
    samples = (np.array([0, 16384, -16384, 32767], dtype=np.int16))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(samples.tobytes())

    model = FakeModel(lambda: iter([SimpleNamespace(text="ok")]))
    assert build_transcriber(model).transcribe(str(path)) == "ok"
    audio, kwargs = model.calls[0]
    assert isinstance(audio, np.ndarray) and audio.dtype == np.float32
    np.testing.assert_allclose(audio, samples / 32768.0)
    assert kwargs == {"language": "hi"}


def test_non_16k_wav_falls_back_to_path(tmp_path):
    import wave

    path = tmp_path / "hi_rate.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(b"\x00\x00" * 10)

    model = FakeModel(lambda: iter([SimpleNamespace(text="ok")]))
    build_transcriber(model).transcribe(str(path))
    assert model.calls[0][0] == str(path)


def test_transcribe_pcm16_converts_bytes_to_float_audio():
    import numpy as np

    samples = np.array([0, 16384, -32768], dtype=np.int16)
    model = FakeModel(lambda: iter([SimpleNamespace(text=" hi ")]))
    assert build_transcriber(model).transcribe_pcm16(samples.tobytes()) == "hi"
    audio, kwargs = model.calls[0]
    np.testing.assert_allclose(audio, samples / 32768.0)
    assert audio.dtype == np.float32 and kwargs == {"language": "hi"}


def test_transcribe_pcm16_words_requests_timestamps_and_passes_prompt():
    import numpy as np

    def segments():
        yield SimpleNamespace(words=(SimpleNamespace(word=" order", start=0.0, end=0.4),
                                     SimpleNamespace(word=" kahan", start=0.4, end=0.9)))

    model = FakeModel(segments)
    words = build_transcriber(model).transcribe_pcm16_words(
        np.zeros(8, dtype=np.int16).tobytes(), prompt="mera")
    assert [(w.start, w.end, w.text) for w in words] == [(0.0, 0.4, "order"), (0.4, 0.9, "kahan")]
    _audio, kwargs = model.calls[0]
    assert kwargs == {"language": "hi", "word_timestamps": True, "initial_prompt": "mera"}


def test_transcribe_pcm16_words_omits_empty_prompt():
    import numpy as np

    model = FakeModel(lambda: iter([]))
    build_transcriber(model).transcribe_pcm16_words(np.zeros(4, dtype=np.int16).tobytes(), prompt="")
    assert "initial_prompt" not in model.calls[0][1]


def test_hallucination_silence_threshold_is_passed_to_word_decodes_when_set():
    import numpy as np

    model = FakeModel(lambda: iter([]))
    t = build_transcriber(model)
    t._hallucination_silence_threshold = 1.5
    t.transcribe_pcm16_words(np.zeros(4, dtype=np.int16).tobytes())
    assert model.calls[0][1]["hallucination_silence_threshold"] == 1.5

    model = FakeModel(lambda: iter([]))
    build_transcriber(model).transcribe_pcm16_words(np.zeros(4, dtype=np.int16).tobytes())
    assert "hallucination_silence_threshold" not in model.calls[0][1]   # off by default

"""Baseline ASR using faster-whisper (the only module touching the model runtime)."""
import wave

import numpy as np
from faster_whisper import WhisperModel

from cscall.fusion import TimedWord


def load_audio(audio_path: str):
    """Decode a 16 kHz mono PCM16 wav to float32 in [-1, 1]; otherwise return the path.

    faster-whisper decodes paths through PyAV, whose API differs across builds (some
    runtime images ship one that rejects faster-whisper's arguments). The eval corpora
    are all 16 kHz mono PCM16, so read those directly and leave anything else
    (other rates, compressed formats) to faster-whisper.
    """
    try:
        with wave.open(audio_path, "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
                return audio_path
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError, OSError):
        return audio_path
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


class WhisperTranscriber:
    """Wraps a faster-whisper model behind a transcribe(path) -> str callable."""

    _hallucination_silence_threshold: float | None = None
    _beam_size: int | None = None  # None: faster-whisper's default (5)

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = None,
        hallucination_silence_threshold: float | None = None,
        beam_size: int | None = None,
        cpu_threads: int = 0,
    ):
        self._model = WhisperModel(
            model_size, device=device, compute_type=compute_type, cpu_threads=cpu_threads
        )
        self._language = language
        self._beam_size = beam_size
        # faster-whisper: with word timestamps, skip silent stretches longer than this
        # (seconds) when a hallucination is detected. Used by the streaming word decodes.
        self._hallucination_silence_threshold = hallucination_silence_threshold

    def _decode_kwargs(self) -> dict:
        kwargs: dict = {"language": self._language}
        if self._beam_size is not None:
            kwargs["beam_size"] = self._beam_size
        return kwargs

    def transcribe(self, audio_path: str) -> str:
        segments, _info = self._model.transcribe(
            load_audio(audio_path), **self._decode_kwargs()
        )
        return " ".join(seg.text.strip() for seg in segments).strip()

    def transcribe_pcm16(self, pcm: bytes) -> str:
        """Transcribe raw 16 kHz mono 16-bit PCM (e.g. a live stream buffer) in memory."""
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        segments, _info = self._model.transcribe(audio, **self._decode_kwargs())
        return " ".join(seg.text.strip() for seg in segments).strip()

    def transcribe_words(self, audio_path: str) -> list[TimedWord]:
        segments, _info = self._model.transcribe(
            audio_path,
            word_timestamps=True,
            **self._decode_kwargs(),
        )
        return _timed_words(segments)

    def transcribe_pcm16_words(self, pcm: bytes, prompt: str = "") -> list[TimedWord]:
        """Word-timed transcription of raw 16 kHz mono PCM16; prompt (e.g. text already
        committed in a stream) conditions the decoder on preceding context."""
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        kwargs: dict = {**self._decode_kwargs(), "word_timestamps": True}
        if prompt:
            kwargs["initial_prompt"] = prompt
        if self._hallucination_silence_threshold is not None:
            kwargs["hallucination_silence_threshold"] = self._hallucination_silence_threshold
        segments, _info = self._model.transcribe(audio, **kwargs)
        return _timed_words(segments)


def _timed_words(segments) -> list[TimedWord]:
    words: list[TimedWord] = []
    for segment in segments:
        for word in getattr(segment, "words", None) or []:
            text = (getattr(word, "word", "") or "").strip()
            start = getattr(word, "start", None)
            end = getattr(word, "end", None)
            if not text or start is None or end is None:
                continue
            words.append(TimedWord(start, end, text))
    return words

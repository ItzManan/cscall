from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

from cscall.fusion import TimedWord
from cscall.normalize import normalize_text
from cscall.streaming.endpointing import EndpointDetector
from cscall.streaming.local_agreement import AgreementUpdate, LocalAgreement
from cscall.streaming.metrics import MetricsTracker


@dataclass(frozen=True)
class AudioChunk:
    timestamp_ms: int
    duration_ms: int
    data: bytes
    is_speech: bool


@dataclass(frozen=True)
class StreamingEvent:
    type: str
    timestamp_ms: int
    text: str = ""
    metrics: object | None = None


class StreamingSession:
    """Re-decodes the current utterance buffer every step_ms and stabilises the text
    with LocalAgreement.

    With transcribe_words (audio, prompt) -> timed words, long utterances are bounded:
    once the buffer exceeds trim_after_ms, audio up to the end of the last committed
    word is dropped and the committed text is passed as the decoding prompt instead,
    so each decode costs O(trim_after_ms) rather than O(utterance length).
    """

    def __init__(
        self,
        transcribe: Callable[[bytes], str] | None,
        step_ms: int = 500,
        agreement: int = 2,
        endpoint_detector: EndpointDetector | None = None,
        decode_ms: int | Callable[[bytes], int] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        transcribe_words: Callable[[bytes, str], list[TimedWord]] | None = None,
        trim_after_ms: int = 10_000,
        prompt_chars: int = 200,
        preroll_ms: int = 300,
        drop_words_after_audio: bool = False,
        adaptive_step: bool = False,
    ):
        if step_ms < 1:
            raise ValueError("step_ms must be at least 1")
        if transcribe is None and transcribe_words is None:
            raise ValueError("need transcribe or transcribe_words")
        self._transcribe_words = transcribe_words
        self._trim_after_ms = trim_after_ms
        self._prompt_chars = prompt_chars
        self._utterance_audio_ms = 0
        self._last_words: list[TimedWord] = []
        self._tail_after_trim = ""   # uncommitted text when the buffer was last trimmed
        self._transcribe = transcribe
        self._step_ms = step_ms
        # live use: after a decode that took longer than step_ms, wait for at least that
        # much new audio before the next one, so a slow device (CPU) never falls behind
        self._adaptive_step = adaptive_step
        self._next_gap_ms = step_ms
        self._decode_ms = decode_ms
        self._clock = clock
        self._endpoint_detector = endpoint_detector or EndpointDetector()
        self._agreement_size = agreement
        self._agreement = LocalAgreement(agreement=agreement)
        self._metrics = MetricsTracker()
        self._buffer = bytearray()
        self._buffer_ms = 0
        self._audio_since_decode_ms = 0
        self._skip_next_decode = False
        self._in_utterance = False
        self._final_text = ""
        # audio heard before the detector confirms speech onset (it needs min_speech_ms);
        # without it the first word of every utterance is clipped
        self._preroll: deque[AudioChunk] = deque()
        self._preroll_ms = preroll_ms
        # a word Whisper times at or after the end of the buffer cannot have been spoken
        self._drop_words_after_audio = drop_words_after_audio
        # quiet chunks inside an utterance, appended once speech resumes (dropped if the
        # utterance ends instead, so trailing silence never reaches the decoder)
        self._pause: list[AudioChunk] = []
        # committed text whose audio has been trimmed out of the buffer: the decoder prompt
        self._prompt_text = ""

    def update(self, chunk: AudioChunk) -> list[StreamingEvent]:
        events: list[StreamingEvent] = []
        endpoint_events = self._endpoint_detector.update(
            chunk.timestamp_ms, chunk.is_speech
        )

        started = any(event.type == "start" for event in endpoint_events)
        if started:
            self._begin_utterance(chunk.timestamp_ms)
            for earlier in self._preroll:
                self._append_audio(earlier)
            self._preroll.clear()

        if not self._in_utterance:
            self._remember_preroll(chunk)
        elif not chunk.is_speech:
            self._pause.append(chunk)
        else:
            for quiet in self._pause:
                self._append_audio(quiet)
            self._pause.clear()
            self._append_audio(chunk)

            if self._adaptive_step:
                if self._audio_since_decode_ms >= self._next_gap_ms:
                    decoded_events, decode_ms = self._decode(chunk.timestamp_ms)
                    events.extend(decoded_events)
                    self._audio_since_decode_ms = 0
                    self._next_gap_ms = max(self._step_ms, decode_ms)
            elif self._audio_since_decode_ms >= self._step_ms:
                if self._skip_next_decode:
                    self._skip_next_decode = False
                    self._audio_since_decode_ms -= self._step_ms
                else:
                    decoded_events, _decode_ms = self._decode(chunk.timestamp_ms)
                    events.extend(decoded_events)
                    self._audio_since_decode_ms -= self._step_ms

        if any(event.type == "endpoint" for event in endpoint_events):
            events.extend(self._finalize(chunk.timestamp_ms))

        return events

    def _append_audio(self, chunk: AudioChunk) -> None:
        self._buffer.extend(chunk.data)
        self._buffer_ms += chunk.duration_ms
        self._utterance_audio_ms += chunk.duration_ms
        self._audio_since_decode_ms += chunk.duration_ms

    def _remember_preroll(self, chunk: AudioChunk) -> None:
        self._preroll.append(chunk)
        while sum(c.duration_ms for c in self._preroll) > self._preroll_ms:
            self._preroll.popleft()

    def flush(self, timestamp_ms: int) -> list[StreamingEvent]:
        if not self._in_utterance:
            return []
        return self._finalize(timestamp_ms)

    def _begin_utterance(self, timestamp_ms: int) -> None:
        self._metrics = MetricsTracker()
        self._agreement = LocalAgreement(agreement=self._agreement_size)
        self._buffer.clear()
        self._buffer_ms = 0
        self._utterance_audio_ms = 0
        self._audio_since_decode_ms = 0
        self._next_gap_ms = self._step_ms
        self._skip_next_decode = False
        self._in_utterance = True
        self._final_text = ""
        self._prompt_text = ""
        self._pause.clear()
        self._metrics.mark_utterance_start(timestamp_ms)

    def _decode(self, timestamp_ms: int, allow_trim: bool = True) -> tuple[list[StreamingEvent], int]:
        audio = bytes(self._buffer)
        decode_started_at = self._clock() if self._decode_ms is None else None
        if self._transcribe_words is not None:
            prompt = self._prompt_text[-self._prompt_chars:]
            words = _merge_punctuation(self._transcribe_words(audio, prompt))
            if self._drop_words_after_audio:
                words = [w for w in words if w.start * 1000 < self._buffer_ms]
            self._last_words = words
            hypothesis = " ".join(w.text.strip() for w in self._last_words)
        else:
            hypothesis = self._transcribe(audio)
        decode_ms = self._resolve_decode_ms(audio, decode_started_at)
        unique_audio_ms = max(0, self._utterance_audio_ms - self._metrics.snapshot().audio_ms)
        self._metrics.add_decode(audio_ms=unique_audio_ms, decode_ms=decode_ms)

        update: AgreementUpdate = self._agreement.update(hypothesis)
        events: list[StreamingEvent] = []

        if update.committed:
            self._final_text = _append_text(self._final_text, update.committed)
            self._metrics.mark_first_partial(timestamp_ms + decode_ms)
            events.append(
                StreamingEvent(
                    type="stable",
                    timestamp_ms=timestamp_ms,
                    text=update.committed,
                )
            )

        if update.unstable:
            self._metrics.mark_first_partial(timestamp_ms + decode_ms)
            events.append(
                StreamingEvent(
                    type="partial",
                    timestamp_ms=timestamp_ms,
                    text=update.unstable,
                )
            )

        if self._metrics.snapshot().rtf > 1:
            self._skip_next_decode = True

        self._tail_after_trim = ""
        if allow_trim:
            self._maybe_trim()
        return events, decode_ms

    def _maybe_trim(self) -> None:
        """Drop audio up to the end of the last committed word once the buffer is long."""
        n = self._agreement.committed_end   # committed words' extent in the latest decode
        if (
            self._transcribe_words is None
            or self._buffer_ms <= self._trim_after_ms
            or n == 0
            or n > len(self._last_words)
            or not self._buffer_ms
        ):
            return
        cut_ms = min(self._buffer_ms, round(self._last_words[n - 1].end * 1000))
        bytes_per_ms = len(self._buffer) / self._buffer_ms
        cut_bytes = int(cut_ms * bytes_per_ms) // 2 * 2
        if cut_bytes <= 0:
            return
        del self._buffer[:cut_bytes]
        self._buffer_ms -= cut_ms
        # the remaining audio starts after the committed words, so agreement restarts and
        # the committed text (exactly what was cut) becomes the prompt; the uncommitted
        # tail is remembered in case the utterance ends before the next decode
        self._prompt_text = self._final_text
        self._tail_after_trim = self._agreement.unstable_text
        self._agreement = LocalAgreement(agreement=self._agreement_size)
        self._last_words = []

    def _finalize(self, timestamp_ms: int) -> list[StreamingEvent]:
        events: list[StreamingEvent] = []
        final_decode_ms = 0
        if self._buffer and self._audio_since_decode_ms > 0:
            decoded_events, final_decode_ms = self._decode(timestamp_ms, allow_trim=False)
            events.extend(decoded_events)
            self._audio_since_decode_ms = 0

        self._metrics.mark_endpoint(timestamp_ms)
        self._metrics.mark_final(timestamp_ms + final_decode_ms)

        remaining_text = self._agreement.final_flush() or self._tail_after_trim
        self._tail_after_trim = ""
        final_text = _append_text(self._final_text, remaining_text)
        if final_text:
            events.append(
                StreamingEvent(
                    type="final",
                    timestamp_ms=timestamp_ms,
                    text=final_text,
                )
            )

        events.append(
            StreamingEvent(
                type="metrics",
                timestamp_ms=timestamp_ms,
                metrics=self._metrics.snapshot(),
            )
        )

        self._buffer.clear()
        self._buffer_ms = 0
        self._utterance_audio_ms = 0
        self._audio_since_decode_ms = 0
        self._skip_next_decode = False
        self._in_utterance = False
        self._final_text = ""
        self._prompt_text = ""
        self._pause.clear()
        return events

    def _resolve_decode_ms(self, audio: bytes, started_at: float | None) -> int:
        if self._decode_ms is None:
            assert started_at is not None
            return round((self._clock() - started_at) * 1000)
        if callable(self._decode_ms):
            return int(self._decode_ms(audio))
        return int(self._decode_ms)


def _append_text(existing: str, addition: str) -> str:
    """Join word-level commits with a single space."""
    if not addition:
        return existing
    if not existing:
        return addition
    return f"{existing} {addition}"


def _merge_punctuation(words: list[TimedWord]) -> list[TimedWord]:
    """Fold punctuation-only timed words into the previous word, mirroring how
    LocalAgreement tokenizes, so committed-word positions map onto timestamps."""
    out: list[TimedWord] = []
    for w in words:
        if not normalize_text(w.text) and out:
            prev = out[-1]
            out[-1] = TimedWord(prev.start, max(prev.end, w.end), prev.text.strip() + w.text.strip())
        elif normalize_text(w.text):
            out.append(w)
    return out

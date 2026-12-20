"""LocalAgreement-n over words: commit what n consecutive hypotheses agree on.

Each decode re-transcribes the whole utterance buffer, so a hypothesis restates the
already-committed words and then extends them. Words are compared on their
normalized form (case, punctuation, script-insensitive via normalize_text) but
emitted in the decoder's own surface form, so captions keep Devanagari/Latin text
and punctuation as Whisper wrote them.

Rules
  * Agreement is on the words after the committed ones. Where the committed words end
    in a new hypothesis is found by aligning their normalized forms (difflib), not by
    counting: decodes often drop, add or merge an early word, and slicing by count
    then repeats a committed word or loses a new one. Committed words the alignment
    cannot place count positionally, so a hypothesis that rewrites a committed word
    doesn't block new commits.
  * With agreement >= 2 the newest hypothesis's last word is held back: when the
    buffer ends mid-word, consecutive decodes can both emit the same cut-off word
    ("wor"), which must not be committed.
  * Committed words are never retracted.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Deque

from cscall.normalize import normalize_text


@dataclass
class AgreementUpdate:
    committed: str   # newly committed words (surface form), "" if none
    unstable: str    # current uncommitted tail (surface form)


@dataclass(frozen=True)
class _Word:
    surface: str
    key: str


def _words(text: str) -> list[_Word]:
    """Split on whitespace; tokens that normalize to nothing (lone punctuation)
    are attached to the previous word so they don't count as words."""
    out: list[_Word] = []
    for tok in text.split():
        key = normalize_text(tok)
        if not key:
            if out:
                out[-1] = _Word(out[-1].surface + " " + tok, out[-1].key)
            continue
        out.append(_Word(tok, key))
    return out


def _agreed_prefix_len(tails: list[list[_Word]]) -> int:
    n = min(len(t) for t in tails)
    i = 0
    while i < n and all(t[i].key == tails[0][i].key for t in tails[1:]):
        i += 1
    return i


class LocalAgreement:
    def __init__(self, agreement: int = 2):
        if agreement < 1:
            raise ValueError("agreement must be at least 1")
        self._agreement = agreement
        self._history: Deque[list[_Word]] = deque(maxlen=agreement)
        self._committed: list[_Word] = []
        self._unstable: list[_Word] = []
        self._committed_end = 0

    @property
    def committed_count(self) -> int:
        """Number of words committed so far (positions in the current hypotheses)."""
        return len(self._committed)

    @property
    def committed_end(self) -> int:
        """How many words of the newest hypothesis the committed words cover."""
        return self._committed_end

    def _align(self, words: list[_Word]) -> int:
        """Index in `words` just past the committed words."""
        n = len(self._committed)
        if n == 0:
            return 0
        blocks = [b for b in SequenceMatcher(
            None, [w.key for w in self._committed], [w.key for w in words], autojunk=False
        ).get_matching_blocks() if b.size]
        if not blocks:
            return min(n, len(words))
        last = blocks[-1]
        return min(len(words), last.b + last.size + (n - (last.a + last.size)))

    @property
    def unstable_text(self) -> str:
        return _join(self._unstable)

    def update(self, hypothesis: str) -> AgreementUpdate:
        words = _words(hypothesis)
        if not words:
            self._history.clear()
            return AgreementUpdate(committed="", unstable=_join(self._unstable))

        self._history.append(words)
        end = self._align(words)
        newest_tail = words[end:]
        new: list[_Word] = []
        if len(self._history) == self._agreement:
            tails = [h[self._align(h):] for h in self._history]
            agreed = _agreed_prefix_len(tails)
            if self._agreement >= 2:
                agreed = min(agreed, len(newest_tail) - 1)
            if agreed > 0:
                new = newest_tail[:agreed]
                self._committed.extend(new)
        self._committed_end = end + len(new)

        self._unstable = newest_tail[len(new):]
        return AgreementUpdate(committed=_join(new), unstable=_join(self._unstable))

    def final_flush(self) -> str:
        remaining = _join(self._unstable)
        self._history.clear()
        self._committed = []
        self._unstable = []
        self._committed_end = 0
        return remaining


def _join(words: list[_Word]) -> str:
    return " ".join(w.surface for w in words)

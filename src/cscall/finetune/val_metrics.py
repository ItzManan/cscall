"""Validation WER for checkpoint selection during training (Trainer compute_metrics).

Phase B1 showed val *loss* can disagree with WER: SpecAugment had the lowest val loss and
the worst held-out WER, because loss barely penalizes writing a word in the wrong script.
Scoring generated text with the same normalization as the eval avoids that. Torch-free.
"""
from typing import Callable

import jiwer
import numpy as np

from cscall.normalize import normalize_text


def make_wer_metric(tokenizer) -> Callable:
    def compute(pred) -> dict:
        ids = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        # -100 marks ignored label positions, and the Trainer also pads generated ids with
        # it when concatenating batches of different lengths
        ids = np.where(ids == -100, tokenizer.pad_token_id, ids)
        labels = np.where(pred.label_ids == -100, tokenizer.pad_token_id, pred.label_ids)
        hyps = [normalize_text(t) for t in tokenizer.batch_decode(ids, skip_special_tokens=True)]
        refs = [normalize_text(t) for t in tokenizer.batch_decode(labels, skip_special_tokens=True)]
        pairs = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
        if not pairs:
            return {"wer": float("nan")}
        o = jiwer.process_words([r for r, _ in pairs], [h for _, h in pairs])
        errors = o.substitutions + o.deletions + o.insertions
        return {"wer": errors / sum(len(r.split()) for r, _ in pairs)}

    return compute

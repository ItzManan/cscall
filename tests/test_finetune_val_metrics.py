import numpy as np

from cscall.finetune.val_metrics import make_wer_metric


class FakeTokenizer:
    pad_token_id = 0
    vocab = {1: "namaste", 2: "duniya", 3: "kaise", 4: "ho"}

    def batch_decode(self, ids, skip_special_tokens=True):
        return [" ".join(self.vocab[i] for i in row if i in self.vocab) for row in ids]


class Pred:
    def __init__(self, predictions, label_ids):
        self.predictions = predictions
        self.label_ids = label_ids


def test_val_wer_uses_eval_normalization_and_ignores_label_padding():
    metric = make_wer_metric(FakeTokenizer())
    preds = np.array([[1, 2, 0], [3, 3, 4]])
    labels = np.array([[1, 2, -100], [3, 4, -100]])  # -100 = ignored label positions

    out = metric(Pred(preds, labels))

    assert out == {"wer": 1 / 4}  # one inserted word over four reference words


def test_val_wer_accepts_generate_output_tuples():
    metric = make_wer_metric(FakeTokenizer())
    out = metric(Pred((np.array([[1, 2]]),), np.array([[1, 2]])))
    assert out == {"wer": 0.0}


def test_val_wer_handles_minus_100_padding_in_predictions():
    # Trainer pads generated ids with -100 when concatenating batches of different lengths
    class StrictTokenizer(FakeTokenizer):
        def batch_decode(self, ids, skip_special_tokens=True):
            assert (np.asarray(ids) >= 0).all(), "negative token id"
            return super().batch_decode(ids, skip_special_tokens)

    metric = make_wer_metric(StrictTokenizer())
    out = metric(Pred(np.array([[1, 2, -100]]), np.array([[1, 2, -100]])))
    assert out == {"wer": 0.0}

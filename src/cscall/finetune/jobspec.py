"""Turn a training spec from a kaggle/experiments/*.json file into (a) the recipe a model
is fingerprinted by and (b) the train_lora command line. Pure: no torch.

Spec keys use FineTuneConfig field names where one exists, so the recipe has a single
value per setting:
  language, batch_size, grad_accum, quantization      (as in Phase A)
  num_epochs, learning_rate, lora_r, lora_alpha, target_modules
  use_val, early_stopping_patience, spec_augment
  base_model (HF id, default openai/whisper-small), select_by ("loss" | "wer": which val
  metric picks the checkpoint and drives early stopping)
"""
from pathlib import Path
from typing import Optional

from cscall.finetune.config import recipe_for
from cscall.finetune.reuse import file_sha256

# spec key -> train_lora flag; bools are switches, lists are comma-joined
_FLAGS = {
    "language": "--language",
    "batch_size": "--batch-size",
    "grad_accum": "--grad-accum",
    "quantization": "--quantization",
    "num_epochs": "--epochs",
    "learning_rate": "--lr",
    "lora_r": "--lora-r",
    "lora_alpha": "--lora-alpha",
    "target_modules": "--target-modules",
    "early_stopping_patience": "--early-stopping-patience",
    "spec_augment": "--spec-augment",
    "base_model": "--base-model",
    "select_by": "--select-by",
    "no_grad_checkpointing": "--no-grad-checkpointing",
}
_NON_FLAG = {"use_val"}


def training_recipe(args: dict, val_manifest: Optional[str | Path]) -> dict:
    """Everything that determines the trained weights (besides the train manifest)."""
    recipe = recipe_for(args)
    if args.get("use_val") and val_manifest:
        # early stopping / best-checkpoint selection depends on the val clips
        recipe["val_manifest_sha256"] = file_sha256(val_manifest)
    return recipe


def train_cli_args(args: dict, train_manifest: str, val_manifest: Optional[str], output_dir: str) -> list[str]:
    unknown = set(args) - set(_FLAGS) - _NON_FLAG
    if unknown:
        raise ValueError(f"unknown training spec keys: {sorted(unknown)}")
    cli = ["--manifest", str(train_manifest), "--output-dir", str(output_dir)]
    if args.get("use_val"):
        if not val_manifest:
            raise ValueError("use_val set but the experiment has no val_manifest")
        cli += ["--val-manifest", str(val_manifest)]
    for key, flag in _FLAGS.items():
        if key not in args:
            continue
        v = args[key]
        if isinstance(v, bool):
            if v:
                cli.append(flag)
        elif isinstance(v, list):
            cli += [flag, ",".join(v)]
        else:
            cli += [flag, str(v)]
    return cli


# Streaming evals replay each clip through the live pipeline. Bump STREAM_PIPELINE when the
# session's behaviour changes (VAD, agreement, trimming) so old streamed hyps are not reused.
STREAM_PIPELINE = 3   # 2: prompt only with trimmed text; keep pauses. 3: align committed words
STREAM_DEFAULTS = {"chunk_ms": 100, "step_ms": 500, "agreement": 2, "energy_threshold": 200,
                   "drop_words_after_audio": False, "hallucination_silence_threshold": None}
_STREAM_FLAGS = {
    "chunk_ms": "--stream-chunk-ms",
    "step_ms": "--step-ms",
    "agreement": "--agreement",
    "energy_threshold": "--energy-threshold",
    "drop_words_after_audio": "--drop-words-after-audio",
    "hallucination_silence_threshold": "--hallucination-silence-threshold",
}


def stream_spec(spec: bool | dict) -> dict:
    """`"streaming": true` or a dict of overrides -> the full settings (fingerprinted)."""
    overrides = {} if spec is True else dict(spec)
    unknown = set(overrides) - set(STREAM_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown streaming spec keys: {sorted(unknown)}")
    return {**STREAM_DEFAULTS, **overrides, "pipeline": STREAM_PIPELINE}


def stream_variants(spec) -> list[tuple[str, dict]]:
    """An entry's "streaming" value -> [(hyps name suffix, settings)]. A list runs several
    variants; each dict may carry a "tag" that names it (stream_<tag>)."""
    out = []
    for one in spec if isinstance(spec, list) else [spec]:
        one = {} if one is True else dict(one)
        tag = one.pop("tag", None)
        out.append((f"stream_{tag}" if tag else "stream", stream_spec(one or True)))
    return out


def stream_cli_args(settings: dict) -> list[str]:
    cli = ["--streaming"]
    for key, flag in _STREAM_FLAGS.items():
        v = settings[key]
        if isinstance(v, bool):
            cli += [flag] if v else []
        elif v is not None:
            cli += [flag, str(v)]
    return cli

import json

from cscall.finetune.jobspec import train_cli_args, training_recipe
from cscall.finetune.reuse import train_fingerprint

PHASE_A_ARGS = {"language": "auto", "batch_size": 8, "grad_accum": 2, "quantization": "float16"}


def _manifest(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(json.dumps({"id": "1", "audio_path": "x.wav", "text": text}) + "\n")
    return p


def test_phase_a_recipe_unchanged(tmp_path):
    from cscall.finetune.config import FineTuneConfig

    train = _manifest(tmp_path, "train.jsonl", "a")
    assert training_recipe(PHASE_A_ARGS, val_manifest=None) == {**FineTuneConfig().to_dict(), **PHASE_A_ARGS}
    # and therefore the same fingerprint the Phase A job wrote
    assert train_fingerprint(train, training_recipe(PHASE_A_ARGS, None)) == train_fingerprint(
        train, {**FineTuneConfig().to_dict(), **PHASE_A_ARGS}
    )


def test_val_manifest_content_is_part_of_recipe(tmp_path):
    v1, v2 = _manifest(tmp_path, "v1.jsonl", "a"), _manifest(tmp_path, "v2.jsonl", "b")
    args = {**PHASE_A_ARGS, "use_val": True, "early_stopping_patience": 2}
    assert training_recipe(args, v1)["val_manifest_sha256"] != training_recipe(args, v2)["val_manifest_sha256"]
    assert "val_manifest_sha256" not in training_recipe(PHASE_A_ARGS, v1)  # not used -> not in recipe


def test_cli_args_map_config_names_to_flags():
    args = {**PHASE_A_ARGS, "use_val": True, "num_epochs": 6, "early_stopping_patience": 2,
            "learning_rate": 5e-4, "target_modules": ["q_proj", "fc1"], "lora_r": 32,
            "spec_augment": True}
    cli = train_cli_args(args, train_manifest="t.jsonl", val_manifest="v.jsonl", output_dir="o")
    joined = " ".join(cli)
    for frag in ["--manifest t.jsonl", "--val-manifest v.jsonl", "--output-dir o", "--language auto",
                 "--batch-size 8", "--grad-accum 2", "--quantization float16", "--epochs 6",
                 "--early-stopping-patience 2", "--lr 0.0005", "--target-modules q_proj,fc1",
                 "--lora-r 32", "--spec-augment"]:
        assert frag in joined, frag


def test_cli_args_without_val_or_extras():
    cli = train_cli_args(PHASE_A_ARGS, "t.jsonl", None, "o")
    assert "--val-manifest" not in cli and "--spec-augment" not in cli and "--epochs" not in cli


def test_unknown_key_is_rejected():
    import pytest

    with pytest.raises(ValueError, match="epochs"):
        train_cli_args({**PHASE_A_ARGS, "epochs": 6}, "t", None, "o")


def test_streaming_spec_fills_live_defaults_and_maps_to_baseline_flags():
    from cscall.cli import build_parser
    from cscall.finetune.jobspec import STREAM_PIPELINE, stream_cli_args, stream_spec

    s = stream_spec(True)
    assert s == {"chunk_ms": 100, "step_ms": 500, "agreement": 2, "energy_threshold": 200,
                 "drop_words_after_audio": False, "hallucination_silence_threshold": None,
                 "pipeline": STREAM_PIPELINE}
    assert stream_spec({"step_ms": 1000})["step_ms"] == 1000

    args = build_parser().parse_args(["baseline", "--manifest", "m.jsonl", *stream_cli_args(stream_spec({"step_ms": 1000}))])
    assert args.streaming and args.step_ms == 1000 and args.stream_chunk_ms == 100


def test_streaming_spec_rejects_unknown_keys():
    import pytest

    from cscall.finetune.jobspec import stream_spec

    with pytest.raises(ValueError, match="step"):
        stream_spec({"stepms": 1000})


def test_base_model_and_wer_selection_map_to_train_flags_and_change_the_fingerprint(tmp_path):
    train = _manifest(tmp_path, "train.jsonl", "a")
    val = _manifest(tmp_path, "val.jsonl", "b")
    args = {**PHASE_A_ARGS, "use_val": True, "base_model": "openai/whisper-large-v3-turbo",
            "select_by": "wer"}
    cli = train_cli_args(args, "t.jsonl", "v.jsonl", "out")
    assert cli[cli.index("--base-model") + 1] == "openai/whisper-large-v3-turbo"
    assert cli[cli.index("--select-by") + 1] == "wer"
    es = {**PHASE_A_ARGS, "use_val": True}
    assert train_fingerprint(train, training_recipe(es, val)) != train_fingerprint(
        train, training_recipe({**es, "select_by": "wer"}, val))
    # the default selection metric is not written into the recipe, so B1 fingerprints hold
    assert "select_by" not in training_recipe(es, val)


def test_streaming_variants_get_their_own_names_settings_and_flags():
    from cscall.cli import build_parser
    from cscall.finetune.jobspec import stream_cli_args, stream_variants

    variants = stream_variants([
        True,
        {"tag": "tailcut", "drop_words_after_audio": True},
        {"tag": "hst", "hallucination_silence_threshold": 2.0},
    ])
    assert [suffix for suffix, _ in variants] == ["stream", "stream_tailcut", "stream_hst"]
    settings = dict(variants)
    assert settings["stream"]["drop_words_after_audio"] is False
    assert settings["stream"]["hallucination_silence_threshold"] is None
    assert len({json.dumps(s, sort_keys=True) for s in settings.values()}) == 3   # distinct fingerprints

    args = build_parser().parse_args(["baseline", "--manifest", "m", *stream_cli_args(settings["stream_tailcut"])])
    assert args.drop_words_after_audio is True and args.hallucination_silence_threshold is None
    args = build_parser().parse_args(["baseline", "--manifest", "m", *stream_cli_args(settings["stream_hst"])])
    assert args.drop_words_after_audio is False and args.hallucination_silence_threshold == 2.0
    assert stream_variants({"step_ms": 1000})[0][0] == "stream"   # a single spec still works

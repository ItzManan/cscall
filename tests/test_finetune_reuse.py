import json

from cscall.finetune.reuse import (
    eval_fingerprint,
    find_hyps,
    find_latest_checkpoint,
    find_trained_model,
    train_fingerprint,
    write_hyps_meta,
    write_train_fingerprint,
)

RECIPE = {"language": "auto", "batch_size": 8, "grad_accum": 2, "lr": 1e-3}


def _manifest(tmp_path, name="train.jsonl", text="a"):
    p = tmp_path / name
    p.write_text(json.dumps({"id": "1", "audio_path": "x.wav", "text": text}) + "\n")
    return p


def _model(root, fp, *, ct2=True, checkpoints=()):
    d = root / "out" / "model_holdout"
    write_train_fingerprint(d, fp, RECIPE)
    if ct2:
        (d / "ct2").mkdir(parents=True)
        (d / "ct2" / "model.bin").write_bytes(b"0")
    for step in checkpoints:
        ck = d / "train" / f"checkpoint-{step}"
        ck.mkdir(parents=True)
        (ck / "trainer_state.json").write_text("{}")
    return d


def test_fingerprint_changes_with_manifest_and_recipe(tmp_path):
    m1, m2 = _manifest(tmp_path, "a.jsonl", "a"), _manifest(tmp_path, "b.jsonl", "b")
    assert train_fingerprint(m1, RECIPE) == train_fingerprint(m1, dict(RECIPE))
    assert train_fingerprint(m1, RECIPE) != train_fingerprint(m2, RECIPE)
    assert train_fingerprint(m1, RECIPE) != train_fingerprint(m1, {**RECIPE, "lr": 5e-4})


def test_finds_only_matching_finished_model(tmp_path):
    fp = train_fingerprint(_manifest(tmp_path), RECIPE)
    _model(tmp_path / "input_a", "someotherfp")
    assert find_trained_model([tmp_path], fp) is None
    d = _model(tmp_path / "input_b", fp)
    assert find_trained_model([tmp_path], fp) == d / "ct2"


def test_model_without_ct2_export_is_not_reused(tmp_path):
    _model(tmp_path, "fp1", ct2=False)
    assert find_trained_model([tmp_path], "fp1") is None


def test_latest_checkpoint_picks_highest_step(tmp_path):
    d = _model(tmp_path, "fp1", ct2=False, checkpoints=(99, 198, 297))
    assert find_latest_checkpoint([tmp_path], "fp1") == d / "train" / "checkpoint-297"
    assert find_latest_checkpoint([tmp_path], "other") is None


def test_find_hyps_reports_complete_and_partial(tmp_path):
    em = _manifest(tmp_path, "eval.jsonl")
    fp = eval_fingerprint(em, "small", {"device": "cuda"})
    assert find_hyps([tmp_path], "base", fp) == (None, False)

    partial = tmp_path / "run1" / "hyps_base.jsonl"
    partial.parent.mkdir()
    partial.write_text('{"id": "1", "hyp": "a"}\n')
    write_hyps_meta(partial, fp, n_clips=2)
    assert find_hyps([tmp_path], "base", fp) == (partial, False)

    full = tmp_path / "run2" / "hyps_base.jsonl"
    full.parent.mkdir()
    full.write_text('{"id": "1", "hyp": "a"}\n{"id": "2", "hyp": "b"}\n')
    write_hyps_meta(full, fp, n_clips=2)
    assert find_hyps([tmp_path], "base", fp) == (full, True)

    other_fp = eval_fingerprint(em, "small", {"device": "cpu"})
    assert find_hyps([tmp_path], "base", other_fp) == (None, False)


def test_finished_training_whose_export_failed_is_found_by_its_merged_model(tmp_path):
    # B2: training completed and the merged model was saved, then the CT2 export failed.
    from cscall.finetune.reuse import find_merged_model

    d = tmp_path / "out" / "model_turbo_wer"
    write_train_fingerprint(d, "fp1", RECIPE)
    (d / "merged").mkdir()
    (d / "merged" / "config.json").write_text("{}")
    assert find_merged_model([tmp_path], "fp1") is None          # no weights yet
    (d / "merged" / "model.safetensors").write_bytes(b"x")
    assert find_merged_model([tmp_path], "fp1") == d / "merged"
    assert find_merged_model([tmp_path], "other") is None

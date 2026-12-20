from cscall.finetune.config import FineTuneConfig, default_lora_target_modules


def test_defaults_are_t4_friendly():
    cfg = FineTuneConfig()
    assert cfg.base_model == "openai/whisper-small"
    assert cfg.lora_r == 16
    assert cfg.lora_alpha == 32
    assert cfg.batch_size <= 16  # fits a T4
    assert cfg.language == "hi"


def test_target_modules_are_attention_projections():
    mods = default_lora_target_modules()
    assert "q_proj" in mods
    assert "v_proj" in mods


def test_to_dict_roundtrip():
    cfg = FineTuneConfig(lora_r=8)
    d = cfg.to_dict()
    assert d["lora_r"] == 8
    assert "base_model" in d


def test_recipe_for_matches_phase_a_holdout_fingerprint_shape():
    # Phase A's job fingerprinted {**FineTuneConfig().to_dict(), **TRAIN_ARGS}; models
    # trained then must stay reusable, so recipe_for must produce the same dict.
    from cscall.finetune.config import FineTuneConfig, recipe_for

    args = {"language": "auto", "batch_size": 8, "grad_accum": 2, "quantization": "float16"}
    assert recipe_for(args) == {**FineTuneConfig().to_dict(), **args}


def test_recipe_for_applies_config_overrides_and_keeps_extras():
    from cscall.finetune.config import recipe_for

    r = recipe_for({"learning_rate": 5e-4, "target_modules": ["q_proj", "k_proj"],
                    "val_manifest": "v.jsonl", "early_stopping_patience": 2})
    assert r["learning_rate"] == 5e-4
    assert r["target_modules"] == ["q_proj", "k_proj"]
    assert r["val_manifest"] == "v.jsonl" and r["early_stopping_patience"] == 2
    assert r["lora_r"] == 16  # untouched default

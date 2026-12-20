from cscall.finetune.export_ct2 import build_convert_command


def test_command_targets_merged_model_dir():
    cmd = build_convert_command(
        merged_model_dir="out/merged", output_dir="out/ct2", quantization="int8"
    )
    assert cmd[0] == "ct2-transformers-converter"
    assert "--model" in cmd
    assert "out/merged" in cmd
    assert "--output_dir" in cmd
    assert "out/ct2" in cmd
    assert "--quantization" in cmd
    assert "int8" in cmd


def test_force_flag_included():
    cmd = build_convert_command("m", "o", "int8", force=True)
    assert "--force" in cmd


def test_invalid_quantization_raises():
    import pytest
    with pytest.raises(ValueError, match="quantization"):
        build_convert_command("m", "o", "float64")


def test_tokenizer_copied_so_ct2_dir_loads_offline():
    cmd = build_convert_command("m", "o", "int8")
    i = cmd.index("--copy_files")
    assert "tokenizer.json" in cmd[i + 1:]


def test_preprocessor_config_copied_so_mel_bins_match_the_base_model():
    # large-v3(-turbo) uses 128 mel bins; without preprocessor_config.json faster-whisper
    # assumes 80 and the exported model produces garbage.
    cmd = build_convert_command("m", "o", "int8")
    i = cmd.index("--copy_files")
    assert "preprocessor_config.json" in cmd[i + 1:]


def test_preprocessor_config_is_written_from_the_feature_extractor_when_missing(tmp_path):
    # transformers v5 saves a processor as processor_config.json, so the CT2 converter's
    # --copy_files preprocessor_config.json failed after B2's trainings finished.
    import json

    from cscall.finetune.export_ct2 import ensure_preprocessor_config

    class FakeFeatureExtractor:
        def to_dict(self):
            return {"feature_size": 128, "sampling_rate": 16000}

    assert ensure_preprocessor_config(tmp_path, FakeFeatureExtractor()) is True
    assert json.loads((tmp_path / "preprocessor_config.json").read_text())["feature_size"] == 128
    assert ensure_preprocessor_config(tmp_path, FakeFeatureExtractor()) is False   # kept if present

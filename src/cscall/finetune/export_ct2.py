"""Export a merged Whisper to CT2: build the ct2-transformers-converter command, and
make sure the merged dir has what the converter copies.

Fine-tuning produces LoRA adapters; before export they must be MERGED into the base
model (peft `merge_and_unload`) in the Colab notebook. This module only constructs
the converter command so it is unit-testable without running the heavy conversion.
"""
import argparse
import json
import subprocess
from pathlib import Path

_VALID_QUANT = {"int8", "int8_float16", "float16", "float32"}


def build_convert_command(
    merged_model_dir: str,
    output_dir: str,
    quantization: str = "int8",
    force: bool = False,
) -> list[str]:
    """Return argv for ct2-transformers-converter. Faster-whisper loads the result."""
    if quantization not in _VALID_QUANT:
        raise ValueError(
            f"quantization must be one of {sorted(_VALID_QUANT)}, got {quantization!r}"
        )
    cmd = [
        "ct2-transformers-converter",
        "--model", merged_model_dir,
        "--output_dir", output_dir,
        "--quantization", quantization,
        # Without tokenizer.json faster-whisper fetches a stock tokenizer from the
        # HF Hub at load time, so the exported dir would not load offline; without
        # preprocessor_config.json it assumes 80 mel bins (large-v3/turbo use 128).
        "--copy_files", "tokenizer.json", "preprocessor_config.json",
    ]
    if force:
        cmd.append("--force")
    return cmd


def ensure_preprocessor_config(model_dir, feature_extractor) -> bool:
    """Write preprocessor_config.json (mel bins etc.) if missing; True if written.

    transformers v5 saves a processor as a single processor_config.json, so the file the
    converter copies (and faster-whisper reads for the mel-bin count) is not there.
    """
    path = Path(model_dir) / "preprocessor_config.json"
    if path.exists():
        return False
    cfg = {}
    for k, v in feature_extractor.to_dict().items():
        try:
            json.dumps(v)
        except TypeError:
            continue   # arrays such as mel filters; faster-whisper rebuilds them
        cfg[k] = v
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return True


def main(argv=None) -> None:
    """Export an already-merged model (e.g. one whose training finished but export failed)."""
    p = argparse.ArgumentParser()
    p.add_argument("--merged", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--quantization", default="float16")
    p.add_argument("--base-model", default="openai/whisper-small",
                   help="where to take the feature extractor config from if it is missing")
    a = p.parse_args(argv)
    if not (Path(a.merged) / "preprocessor_config.json").exists():
        from transformers import WhisperFeatureExtractor

        ensure_preprocessor_config(a.merged, WhisperFeatureExtractor.from_pretrained(a.base_model))
    subprocess.run(build_convert_command(a.merged, a.out, a.quantization, force=True), check=True)


if __name__ == "__main__":
    main()

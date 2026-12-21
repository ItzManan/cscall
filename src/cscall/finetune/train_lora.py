"""Local Whisper LoRA fine-tuning entrypoint."""
import argparse
import dataclasses
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import Audio, Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from cscall.finetune.config import FineTuneConfig
from cscall.finetune.dataset import to_training_records
from cscall.finetune.export_ct2 import build_convert_command, ensure_preprocessor_config
from cscall.finetune.val_metrics import make_wer_metric
from cscall.manifest import load_manifest


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        batch = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features],
            return_tensors="pt",
        )
        labels_batch = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features],
            return_tensors="pt",
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        if labels[:, 0].eq(self.processor.tokenizer.bos_token_id).all():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def _device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _ct2_command(merged_dir: Path, ct2_dir: Path, quantization: str) -> list[str]:
    cmd = build_convert_command(str(merged_dir), str(ct2_dir), quantization, force=True)
    if shutil.which(cmd[0]):
        return cmd
    local_converter = Path(sys.executable).with_name(cmd[0])
    if local_converter.exists():
        cmd[0] = str(local_converter)
    return cmd


def build_dataset(manifest: str, processor: WhisperProcessor, limit: int | None) -> Dataset:
    records = to_training_records(load_manifest(manifest))
    if limit is not None:
        records = records[:limit]
    ds = Dataset.from_list(records).cast_column("audio_path", Audio(sampling_rate=16000))

    def prepare(batch: dict) -> dict:
        audio = batch["audio_path"]
        batch["input_features"] = processor.feature_extractor(
            audio["array"], sampling_rate=16000
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch["text"]).input_ids
        return batch

    return ds.map(prepare, remove_columns=ds.column_names)


def train(args: argparse.Namespace) -> None:
    overrides = {
        k: v for k, v in {
            "num_epochs": args.epochs,
            "learning_rate": args.lr,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "target_modules": args.target_modules.split(",") if args.target_modules else None,
            "base_model": args.base_model,
        }.items() if v is not None
    }
    cfg = dataclasses.replace(FineTuneConfig(), **overrides)
    print("Config:", json.dumps(cfg.to_dict()))
    device = _device()
    processor_kwargs = {"task": cfg.task}
    if args.language not in {"auto", "none", ""}:
        processor_kwargs["language"] = args.language
    processor = WhisperProcessor.from_pretrained(cfg.base_model, **processor_kwargs)
    ds = build_dataset(args.manifest, processor, args.limit)
    val_ds = build_dataset(args.val_manifest, processor, args.limit) if args.val_manifest else None

    # fp32 master weights: recent transformers load a checkpoint in its stored dtype, and
    # large-v3-turbo is stored in fp16, which breaks fp16 autocast training ("Input type
    # (float) and bias type (Half)"). Mixed precision still runs the math in fp16.
    model = WhisperForConditionalGeneration.from_pretrained(cfg.base_model, dtype=torch.float32)
    model.config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []
    if "language" in processor_kwargs:  # val WER must be decoded with the prompt trained on
        model.generation_config.language = args.language
        model.generation_config.task = cfg.task
    model.config.use_cache = False
    if args.spec_augment:
        # Whisper's built-in SpecAugment (train mode only): time + frequency masking.
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = 0.05
        model.config.mask_feature_prob = 0.05
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.target_modules,
            bias="none",
        ),
    )
    model.print_trainable_parameters()

    output_dir = Path(args.output_dir)
    by_wer = val_ds is not None and args.select_by == "wer"
    train_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir / "train"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_epochs,
        max_steps=args.max_steps,
        warmup_steps=cfg.warmup_steps,
        fp16=device == "cuda",
        gradient_checkpointing=not args.no_grad_checkpointing,
        # selecting by WER means decoding the val set every epoch
        predict_with_generate=by_wer,
        generation_max_length=225,
        logging_steps=1 if args.max_steps > 0 else 10,
        # Checkpoints are LoRA weights + optimizer state for them (small). With a val set,
        # evaluate and checkpoint every epoch and keep the best by val loss (plus the
        # latest, for resuming); otherwise keep just the latest if asked.
        eval_strategy="epoch" if val_ds is not None else "no",
        save_strategy="epoch" if (val_ds is not None or args.save_checkpoints) else "no",
        save_total_limit=2 if val_ds is not None else (1 if args.save_checkpoints else None),
        load_best_model_at_end=val_ds is not None,
        metric_for_best_model=("wer" if by_wer else "eval_loss") if val_ds is not None else None,
        greater_is_better=False if val_ds is not None else None,
        per_device_eval_batch_size=args.batch_size,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to="none",
        dataloader_pin_memory=device == "cuda",
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=train_args,
        train_dataset=ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor),
        processing_class=processor,
        compute_metrics=make_wer_metric(processor.tokenizer) if by_wer else None,
        callbacks=(
            [EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)]
            if val_ds is not None and args.early_stopping_patience > 0 else None
        ),
    )
    print(f"Training on {device} with {len(ds)} examples")
    if args.resume_from_checkpoint:
        print(f"Resuming from {args.resume_from_checkpoint}")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_history.json").write_text(json.dumps({
        "config": cfg.to_dict(),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "epochs_run": trainer.state.epoch,
        "log_history": trainer.state.log_history,
    }, indent=2) + "\n", encoding="utf-8")

    merged_dir = output_dir / "merged"
    merged = model.merge_and_unload()
    merged.generation_config.suppress_tokens = []
    merged.save_pretrained(merged_dir)
    processor.save_pretrained(merged_dir)
    ensure_preprocessor_config(merged_dir, processor.feature_extractor)
    print(f"Merged model saved to {merged_dir}")

    if not args.skip_ct2:
        cmd = _ct2_command(merged_dir, output_dir / "ct2", args.quantization)
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifests/codeswitch_train.jsonl")
    parser.add_argument("--output-dir", default="output_model/local")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--language", default="hi")
    parser.add_argument("--no-grad-checkpointing", action="store_true",
                        help="faster, needs more GPU memory (turbo on 16 GB: batch 2)")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--quantization", default="int8")
    parser.add_argument("--skip-ct2", action="store_true")
    parser.add_argument("--save-checkpoints", action="store_true",
                        help="save a resumable checkpoint each epoch (latest only)")
    parser.add_argument("--resume-from-checkpoint", default=None,
                        help="trainer checkpoint dir to continue from")
    parser.add_argument("--val-manifest", default=None,
                        help="validation manifest: eval each epoch, keep best by val loss")
    parser.add_argument("--early-stopping-patience", type=int, default=0,
                        help="stop after N epochs without val-loss improvement (needs --val-manifest)")
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--target-modules", default=None,
                        help="comma-separated LoRA targets, e.g. q_proj,k_proj,v_proj,out_proj,fc1,fc2")
    parser.add_argument("--base-model", default=None,
                        help="HF model id to adapt (default openai/whisper-small)")
    parser.add_argument("--select-by", choices=["loss", "wer"], default="loss",
                        help="val metric that picks the best checkpoint and drives early stopping")
    parser.add_argument("--spec-augment", action="store_true",
                        help="enable Whisper SpecAugment (time+frequency masking) during training")
    train(parser.parse_args(argv))


if __name__ == "__main__":
    main()

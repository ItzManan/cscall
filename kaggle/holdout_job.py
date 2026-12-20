"""Kaggle GPU job: speaker- and sentence-held-out retrain + eval (Phase A).

Inputs (mounted read-only under /kaggle/input):
  * itzmanan/cscall           - HiACC audio under data/raw/hiacc
  * itzmanan/cscall-code      - current code: cscall_code.tar
  * optional: earlier runs (kernel_sources) and/or itzmanan/cscall-artifacts. Any
    fingerprinted model, trainer checkpoint or eval output found there is reused
    (see cscall.finetune.reuse), so nothing that already finished is recomputed:
      - finished model for this exact split + recipe  -> skip training
      - checkpoint for it                             -> resume training from it
      - complete eval for the same clips/model/decode -> skip that eval
      - partial eval                                  -> continue from the last clip

The job always exits 0 so its outputs can be attached to the next run (Kaggle won't
attach outputs of a failed run). What happened is in out/status.json and out/job.log.
Pull results with:
  kaggle kernels output itzmanan/<kernel> -p <dir> --file-pattern '^out/[^/]*\\.(jsonl|log|json)$'
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import traceback
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "cscall"
OUT = WORK / "out"
INPUT_ROOTS = ["/kaggle/input"]

TRAIN_MANIFEST = "data/manifests/holdout/train.jsonl"
EVAL_MANIFEST = "data/manifests/holdout/eval.jsonl"
TRAIN_ARGS = {"language": "auto", "batch_size": 8, "grad_accum": 2, "quantization": "float16"}
DECODE = {"device": "cuda", "compute_type": "float16", "language": None}

OUT.mkdir(parents=True, exist_ok=True)
STATUS: dict = {"steps": {}}
ENV = dict(os.environ)


def log(msg: str) -> None:
    print(f"[job] {msg}", flush=True)
    with open(OUT / "job.log", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def save_status() -> None:
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=2) + "\n", encoding="utf-8")


def sh(cmd: list[str], logfile: str) -> None:
    log("$ " + " ".join(cmd))
    with open(OUT / logfile, "a", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, cwd=REPO, env=ENV, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            fh.write(line)
            fh.flush()
        if p.wait() != 0:
            raise RuntimeError(f"exit {p.returncode}: {' '.join(cmd)}")


def step(name: str, fn) -> bool:
    """Run one step; record ok/failed in status.json; never raise."""
    try:
        result = fn()
        STATUS["steps"][name] = result or "ok"
        log(f"step {name}: {STATUS['steps'][name]}")
        return True
    except Exception as e:  # noqa: BLE001 - keep going so finished work is still saved
        STATUS["steps"][name] = f"FAILED: {e}"
        log(f"step {name} FAILED: {e}\n{traceback.format_exc()}")
        return False
    finally:
        save_status()


def find_one(pattern: str) -> Path:
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise SystemExit(f"not found: {pattern}")
    return Path(hits[0])


# ---------------------------------------------------------------- setup
hiacc = find_one("/kaggle/input/**/data/raw/hiacc")
code_tar = find_one("/kaggle/input/**/cscall_code.tar")
if REPO.exists():
    shutil.rmtree(REPO)
REPO.mkdir(parents=True)
with tarfile.open(code_tar) as tf:
    tf.extractall(REPO, filter="data")
(REPO / "data/raw").mkdir(parents=True, exist_ok=True)
os.symlink(hiacc, REPO / "data/raw/hiacc")
sys.path.insert(0, str(REPO / "src"))
from cscall.finetune.config import FineTuneConfig  # noqa: E402  (pure, no torch)
from cscall.finetune.reuse import (  # noqa: E402
    eval_fingerprint, find_hyps, find_latest_checkpoint, find_trained_model,
    train_fingerprint, write_hyps_meta, write_train_fingerprint,
)

RECIPE = {**FineTuneConfig().to_dict(), **TRAIN_ARGS}
TRAIN_FP = train_fingerprint(REPO / TRAIN_MANIFEST, RECIPE)
STATUS.update(train_fingerprint=TRAIN_FP, recipe=RECIPE)
log(f"repo ready; hiacc={hiacc}; train fingerprint={TRAIN_FP}")


def install() -> None:
    sh([sys.executable, "-m", "pip", "install", "-q", "-e", ".[finetune]"], "pip.log")
    # Kaggle's torchao 0.10 makes current peft refuse to build LoRA layers; unused here.
    sh([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], "pip.log")
    # CTranslate2 is built for CUDA 12 + cuDNN 9; the image is CUDA 13. Use pip's CUDA 12 libs.
    sh([sys.executable, "-m", "pip", "install", "-q", "nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*"], "pip.log")
    libdirs = subprocess.run(
        [sys.executable, "-c",
         "import nvidia.cublas.lib as a, nvidia.cudnn.lib as b;"
         "print(list(a.__path__)[0] + ':' + list(b.__path__)[0])"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    ENV["LD_LIBRARY_PATH"] = libdirs + ":" + ENV.get("LD_LIBRARY_PATH", "")


def evaluate(name: str, model_path: str, model_id: str, manifest: str = EVAL_MANIFEST):
    n_clips = sum(1 for line in (REPO / manifest).read_text(encoding="utf-8").splitlines() if line.strip())
    fp = eval_fingerprint(REPO / manifest, model_id, DECODE)
    out = OUT / f"hyps_{name}.jsonl"
    prev, complete = find_hyps(INPUT_ROOTS, name, fp)
    if prev:
        shutil.copy(prev, out)
    write_hyps_meta(out, fp, n_clips)  # tag before decoding so a partial file is resumable
    if complete:
        return f"reused complete eval from {prev}"
    sh([sys.executable, "-m", "cscall.cli", "baseline", "--manifest", manifest,
        "--model", model_path, "--device", DECODE["device"], "--compute-type", DECODE["compute_type"],
        "--group-by", "cs_bucket", "--hyps-out", str(out), "--resume"], f"eval_{name}.log")
    return f"resumed from {prev}" if prev else None


def smoke() -> None:
    rows = (REPO / EVAL_MANIFEST).read_text(encoding="utf-8").splitlines()[:2]
    (REPO / "data/manifests/holdout/smoke_2.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    sh([sys.executable, "-m", "cscall.cli", "baseline", "--manifest", "data/manifests/holdout/smoke_2.jsonl",
        "--model", "small", "--device", DECODE["device"], "--compute-type", DECODE["compute_type"]],
        "eval_smoke.log")


MODEL: dict = {}


def train():
    found = find_trained_model(INPUT_ROOTS, TRAIN_FP)
    if found:
        MODEL["ct2"] = str(found)
        return f"reused trained model {found}"
    model_dir = OUT / "model_holdout"
    write_train_fingerprint(model_dir, TRAIN_FP, RECIPE)  # tag first: checkpoints become reusable
    cmd = [sys.executable, "-m", "cscall.finetune.train_lora", "--manifest", TRAIN_MANIFEST,
           "--language", TRAIN_ARGS["language"], "--batch-size", str(TRAIN_ARGS["batch_size"]),
           "--grad-accum", str(TRAIN_ARGS["grad_accum"]), "--quantization", TRAIN_ARGS["quantization"],
           "--output-dir", str(model_dir), "--save-checkpoints"]
    ck = find_latest_checkpoint(INPUT_ROOTS, TRAIN_FP)
    if ck:
        cmd += ["--resume-from-checkpoint", str(ck)]
    sh(cmd, "train.log")
    shutil.rmtree(model_dir / "merged", ignore_errors=True)  # CT2 export is what eval uses
    MODEL["ct2"] = str(model_dir / "ct2")
    return f"trained (resumed from {ck})" if ck else "trained"


# ---------------------------------------------------------------- run
# Order: cheap checks first, then base eval (independent of training), then training,
# then the trained model's eval. A failure in one step doesn't discard the others.
if step("install", install) and step("smoke", smoke):
    step("eval_base", lambda: evaluate("base", "small", "small"))
    if step("train", train):
        step("eval_holdout", lambda: evaluate("holdout", MODEL["ct2"], f"trained:{TRAIN_FP}"))
shutil.copy(REPO / "data/manifests/holdout/split_info.json", OUT / "split_info.json")
STATUS["done"] = True
save_status()
log("DONE: " + json.dumps(STATUS["steps"]))

"""Kaggle GPU job runner for cscall experiments.

Runs kaggle/experiments/<EXPERIMENT>.json:
  * zero_shot: evaluate hub models (e.g. "small", "large-v3-turbo") on eval_manifest
  * trainings: LoRA-train each spec on train_manifest (optionally early-stopped on
    val_manifest), then evaluate it on eval_manifest
  * per entry: "streaming": true (or {"step_ms": ...}, or a list of tagged variants) adds an eval that replays each clip
    through the live streaming pipeline (hyps_<name>_stream.jsonl, with per-clip latency);
    "offline": false skips the offline eval

Inputs (mounted read-only under /kaggle/input):
  * itzmanan/cscall       - HiACC audio under data/raw/hiacc
  * itzmanan/cscall-code  - current code: cscall_code.tar
  * optional: earlier runs (kernel_sources) / artifact datasets. Fingerprinted models,
    checkpoints and eval outputs found there are reused (cscall.finetune.reuse):
      finished model for the same split + recipe -> skip training
      merged model but no CT2 export (export failed) -> export only
      checkpoint for it                          -> resume training
      complete eval for same clips/model/decode  -> skip it; partial -> continue it

Fails fast: a 2-clip decode and a 2-step training on 16 clips run before anything long.
Always exits 0 so outputs can be attached to the next run (Kaggle only attaches
successful runs); per-step results are in out/status.json, details in out/job.log.

Pull results (small files only):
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

EXPERIMENT = "phaseB1"   # kaggle/experiments/<EXPERIMENT>.json

WORK = Path("/kaggle/working")
REPO = WORK / "cscall"
OUT = WORK / "out"
SCRATCH = Path("/kaggle/tmp")
INPUT_ROOTS = ["/kaggle/input"]

OUT.mkdir(parents=True, exist_ok=True)
STATUS: dict = {"experiment": EXPERIMENT, "steps": {}}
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
    """Run one step; record its outcome in status.json; never raise."""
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
if REPO.exists():
    shutil.rmtree(REPO)
# The code dataset holds cscall_code.tar, but Kaggle sometimes auto-extracts uploaded
# archives; accept either form.
code_tar = sorted(glob.glob("/kaggle/input/**/cscall_code.tar", recursive=True))
if code_tar:
    REPO.mkdir(parents=True)
    with tarfile.open(code_tar[0]) as tf:
        tf.extractall(REPO, filter="data")
else:
    exp = find_one(f"/kaggle/input/**/kaggle/experiments/{EXPERIMENT}.json")
    shutil.copytree(exp.parents[2], REPO)
log(f"code from {code_tar[0] if code_tar else 'extracted dataset'}")
(REPO / "data/raw").mkdir(parents=True, exist_ok=True)
os.symlink(hiacc, REPO / "data/raw/hiacc")
sys.path.insert(0, str(REPO / "src"))
from cscall.finetune.jobspec import (  # noqa: E402  (pure)
    stream_cli_args, stream_spec, stream_variants, train_cli_args, training_recipe,
)
from cscall.finetune.reuse import (  # noqa: E402
    eval_fingerprint, find_hyps, find_latest_checkpoint, find_merged_model, find_trained_model,
    train_fingerprint, write_hyps_meta, write_train_fingerprint,
)

X = json.loads((REPO / "kaggle/experiments" / f"{EXPERIMENT}.json").read_text(encoding="utf-8"))
TRAIN_M, VAL_M, EVAL_M = X["train_manifest"], X.get("val_manifest"), X["eval_manifest"]
DECODE = X["decode"]
STATUS["description"] = X.get("description")
log(f"experiment {EXPERIMENT}: {X.get('description')}")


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


def decode_args(model_path: str) -> list[str]:
    a = ["--model", model_path, "--device", DECODE["device"], "--compute-type", DECODE["compute_type"]]
    if DECODE.get("language"):
        a += ["--language", DECODE["language"]]
    return a


def smoke() -> None:
    """2-clip decode + 2-step training (incl. merge and CT2 export) on 16 clips with the
    most demanding spec."""
    rows = (REPO / EVAL_M).read_text(encoding="utf-8").splitlines()[:2]
    smoke_m = SCRATCH / "smoke_2.jsonl"
    SCRATCH.mkdir(parents=True, exist_ok=True)
    smoke_m.write_text("\n".join(rows) + "\n", encoding="utf-8")
    sh([sys.executable, "-m", "cscall.cli", "baseline", "--manifest", str(smoke_m), *decode_args("small")],
       "smoke.log")
    if any(e.get("streaming") for e in X.get("zero_shot", []) + X.get("trainings", [])):
        sh([sys.executable, "-m", "cscall.cli", "baseline", "--manifest", str(smoke_m), *decode_args("small"),
            *stream_cli_args(stream_spec(True))], "smoke.log")
    if X.get("trainings"):
        spec = max(X["trainings"], key=lambda t: len(t["args"]))["args"]
        cli = train_cli_args(spec, TRAIN_M, VAL_M, str(SCRATCH / "smoke_train"))
        sh([sys.executable, "-m", "cscall.finetune.train_lora", *cli,
            "--limit", "16", "--max-steps", "2"], "smoke.log")  # export too: B2 failed there
        shutil.rmtree(SCRATCH / "smoke_train", ignore_errors=True)


def evaluate(name: str, model_path: str, model_id: str, streaming: dict | None = None):
    """streaming: settings from stream_spec() -> replay clips through the live pipeline."""
    n_clips = sum(1 for line in (REPO / EVAL_M).read_text(encoding="utf-8").splitlines() if line.strip())
    decode = {**DECODE, "streaming": streaming} if streaming else DECODE  # offline fp unchanged
    fp = eval_fingerprint(REPO / EVAL_M, model_id, decode)
    out = OUT / f"hyps_{name}.jsonl"
    prev, complete = find_hyps(INPUT_ROOTS, name, fp)
    if prev:
        shutil.copy(prev, out)
    write_hyps_meta(out, fp, n_clips)  # tag before decoding so a partial file is resumable
    if complete:
        return f"reused complete eval from {prev}"
    sh([sys.executable, "-m", "cscall.cli", "baseline", "--manifest", EVAL_M, *decode_args(model_path),
        "--group-by", "cs_bucket", "--hyps-out", str(out), "--resume",
        *(stream_cli_args(streaming) if streaming else [])], f"eval_{name}.log")
    return f"resumed from {prev}" if prev else None


def train(name: str, args: dict, model: dict):
    recipe = training_recipe(args, REPO / VAL_M if VAL_M else None)
    fp = train_fingerprint(REPO / TRAIN_M, recipe)
    model["fingerprint"] = fp
    found = find_trained_model(INPUT_ROOTS, fp)
    if found:
        model["ct2"] = str(found)
        return f"reused trained model {found} (fp {fp})"
    model_dir = OUT / f"model_{name}"
    merged = find_merged_model(INPUT_ROOTS, fp)
    if merged:  # training finished in an earlier run but its export failed: export only
        write_train_fingerprint(model_dir, fp, recipe)
        hist = merged.parent / "train_history.json"
        if hist.exists():
            shutil.copy(hist, model_dir / "train_history.json")
            shutil.copy(hist, OUT / f"train_history_{name}.json")
        work = SCRATCH / f"merged_{name}"  # inputs are read-only; the export may add a file
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(merged, work)
        sh([sys.executable, "-m", "cscall.finetune.export_ct2", "--merged", str(work),
            "--out", str(model_dir / "ct2"), "--quantization", args.get("quantization", "float16"),
            "--base-model", recipe["base_model"]], f"export_{name}.log")
        shutil.rmtree(work, ignore_errors=True)
        model["ct2"] = str(model_dir / "ct2")
        return f"exported finished training from {merged} (fp {fp})"
    write_train_fingerprint(model_dir, fp, recipe)  # tag first: checkpoints become reusable
    cmd = [sys.executable, "-m", "cscall.finetune.train_lora",
           *train_cli_args(args, TRAIN_M, VAL_M, str(model_dir)), "--save-checkpoints"]
    ck = find_latest_checkpoint(INPUT_ROOTS, fp)
    if ck:
        cmd += ["--resume-from-checkpoint", str(ck)]
    sh(cmd, f"train_{name}.log")
    shutil.rmtree(model_dir / "merged", ignore_errors=True)  # CT2 export is what eval uses
    hist = model_dir / "train_history.json"
    if hist.exists():
        shutil.copy(hist, OUT / f"train_history_{name}.json")
    model["ct2"] = str(model_dir / "ct2")
    return f"trained fp {fp}" + (f" (resumed from {ck})" if ck else "")


def evals(entry: dict, model_path, model_id) -> None:
    """Offline eval (unless "offline": false), then a streaming one if "streaming" is set.
    model_path/model_id are callables: a trained model's path is known only after training."""
    name = entry["name"]
    if entry.get("offline", True):
        step(f"eval_{name}", lambda: evaluate(name, model_path(), model_id()))
    for suffix, settings in stream_variants(entry.get("streaming") or []):
        step(f"eval_{name}_{suffix}",
             lambda suffix=suffix, settings=settings: evaluate(f"{name}_{suffix}", model_path(), model_id(), settings))


# ---------------------------------------------------------------- run
if step("install", install) and step("smoke", smoke):
    for z in X.get("zero_shot", []):
        evals(z, lambda z=z: z["model"], lambda z=z: z["model"])
    for t in X.get("trainings", []):
        model: dict = {}
        if step(f"train_{t['name']}", lambda t=t, model=model: train(t["name"], t["args"], model)):
            evals(t, lambda model=model: model["ct2"], lambda model=model: f"trained:{model['fingerprint']}")
for f in ("split_info.json",):
    src = REPO / Path(EVAL_M).parent / f
    if src.exists():
        shutil.copy(src, OUT / f)
STATUS["done"] = True
save_status()
log("DONE: " + json.dumps(STATUS["steps"]))

# =====================================================================================
# SCRIPT ID: P2-ABL-COLAB-03        (2026-12-04)
# FordA leave-one-out ablation: the rows the local machine could not run, on Google Colab
# =====================================================================================
# Use: Runtime -> Change runtime type -> GPU (L4 preferred: same architecture as the local
# RTX 4060; T4 is fine). Paste this whole file into ONE Colab cell and run it.
#
# Drive folder: MyDrive/CMPE-401-Project-2/. Before the first run, put colab_bundle.zip (from the
# project folder) in it. The script reads the bundle from there every time (no upload prompt);
# to update the code, replace the zip in that folder and run again.
#
# Crash-saving: every finished (config, seed) run is copied to Google Drive as soon as it ends
# (MyDrive/CMPE-401-Project-2/runs/). Re-running the cell after a crash or disconnect restores them
# and skips them, so at most the run in progress is lost (a few minutes). Runs are not resumed
# mid-training on purpose: a checkpoint would not restore the dropout/augmentation random
# stream, so the run would no longer be reproducible from its seed.
#
# Autostop: when every job has finished (or the script fails), the results are zipped to
# MyDrive/CMPE-401-Project-2/colab_runs_<SCRIPT_ID>.zip, Drive is flushed, and the runtime is released
# (no more GPU time used). Set AUTO_STOP = False to keep the runtime. Pressing stop yourself
# saves everything but keeps the runtime.
#
# Bring back: download colab_runs_<SCRIPT_ID>.zip from that Drive folder into the project folder.
# =====================================================================================
SCRIPT_ID = "P2-ABL-COLAB-03"
AUTO_STOP = True

# (row of src/classification/ablation.py, seeds). "full" = the final model M8 itself, run on
# 2 seeds to measure how much Colab vs local hardware moves a run. Jobs already marked done in
# status.json on Drive (the -02 session) are skipped; missing seeds ran locally.
JOBS = [
    ("head size", [44, 45, 46]),                      # -02 (42-43 local)
    ("encoder block", [42, 43, 44, 45, 46]),          # -02
    ("STFT tokens only", [42, 43, 44, 45, 46]),       # -02
    ("full", [42, 43]),                               # -02, hardware check
    ("training budget", [44, 45, 46]),                # -03 (42-43 local)
    ("d_model", [42, 43, 44, 45, 46]),                # -03
    ("post-norm", [42, 43, 44, 45, 46]),              # -03
]

import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from google.colab import drive, runtime

DRIVE = Path("/content/drive/MyDrive/CMPE-401-Project-2")
PROJECT = Path("/content/p2")
RUNS = PROJECT / "results/search/runs"


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def copy_atomic(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def save_status(status: dict) -> None:
    tmp = DRIVE / "status.json.part"
    tmp.write_text(json.dumps(status, indent=2))
    os.replace(tmp, DRIVE / "status.json")


# ---- GPU, Drive, code bundle -------------------------------------------------------
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
if gpu.returncode != 0 or not gpu.stdout.strip():
    raise SystemExit(f"[{SCRIPT_ID}] no GPU: set Runtime -> Change runtime type -> GPU, then run again")
gpu_name = gpu.stdout.strip()

drive.mount("/content/drive")
(DRIVE / "runs").mkdir(parents=True, exist_ok=True)
bundle = DRIVE / "colab_bundle.zip"
if not bundle.exists():
    raise SystemExit(f"[{SCRIPT_ID}] put colab_bundle.zip (from the project folder) in Google Drive at "
                     f"MyDrive/{DRIVE.name}/ (the folder now exists), then run this cell again")
bundle_sha = hashlib.sha256(bundle.read_bytes()).hexdigest()[:12]

shutil.rmtree(PROJECT, ignore_errors=True)
with zipfile.ZipFile(bundle) as z:
    z.extractall(PROJECT)
if "def train_only" not in (PROJECT / "src/classification/ablation.py").read_text():
    raise SystemExit(f"[{SCRIPT_ID}] colab_bundle.zip in MyDrive/{DRIVE.name}/ is outdated: replace it with the "
                     "current one from the project folder and run again")
RUNS.mkdir(parents=True, exist_ok=True)
restored = 0
for f in (DRIVE / "runs").glob("*.json"):  # crash-saving: restore finished runs
    shutil.copyfile(f, RUNS / f.name)
    restored += 1

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "keras==3.15.1"], check=True)

log_path = DRIVE / f"log_{SCRIPT_ID}.txt"
status_path = DRIVE / "status.json"
status = json.loads(status_path.read_text()) if status_path.exists() else {"jobs": {}}
status.setdefault("sessions", []).append({"script_id": SCRIPT_ID, "gpu": gpu_name, "bundle_sha256": bundle_sha,
                                          "started": now(), "restored_runs": restored})
status["script_id"] = SCRIPT_ID
save_status(status)
print(f"[{SCRIPT_ID}] GPU {gpu_name}; bundle {bundle_sha}; {restored} finished runs restored from Drive", flush=True)

# ---- jobs: one subprocess per (row, seed), so a crash in one cannot take down the rest ----
crash, interrupted = None, False
try:
    env = {**os.environ, "KERAS_BACKEND": "torch", "PYTHONUNBUFFERED": "1"}
    for row, seeds in JOBS:
        for seed in seeds:
            key = f"{row} | s{seed}"
            if status["jobs"].get(key, {}).get("state") == "done":
                continue
            for attempt in (1, 2):
                before = {p.name for p in RUNS.glob("*.json")}
                t0 = time.time()
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"\n=== {now()} {SCRIPT_ID} {key} attempt {attempt} ===\n")
                    proc = subprocess.Popen([sys.executable, "-m", "src.classification.ablation", "--only", row,
                                             "--seeds", str(seed)], cwd=PROJECT, env=env, text=True,
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                    for line in proc.stdout:
                        log.write(line)
                        if line.startswith(("[ablation]", "[run]", "Traceback")) or "Error" in line:
                            print(line, end="", flush=True)
                    proc.wait()
                new = sorted({p.name for p in RUNS.glob("*.json")} - before)
                for name in new:  # save to Drive immediately
                    copy_atomic(RUNS / name, DRIVE / "runs" / name)
                ok = proc.returncode == 0
                status["jobs"][key] = {"state": "done" if ok else "failed", "attempts": attempt, "files": new,
                                       "minutes": round((time.time() - t0) / 60, 1), "gpu": gpu_name,
                                       "script_id": SCRIPT_ID, "finished": now()}
                save_status(status)
                print(f"[{SCRIPT_ID}] {key}: {'done' if ok else f'FAILED (exit {proc.returncode})'}"
                      f" in {status['jobs'][key]['minutes']} min", flush=True)
                if ok:
                    break
except KeyboardInterrupt:  # you pressed stop: save everything but keep the runtime
    crash, interrupted = "interrupted by user", True
    print(f"[{SCRIPT_ID}] interrupted; finished runs are on Drive", flush=True)
except Exception as e:  # still package and stop; the error is kept in status.json
    crash = repr(e)
    print(f"[{SCRIPT_ID}] stopped by {crash}", flush=True)

# ---- package, flush, stop ------------------------------------------------------------
failed = [k for k, v in status["jobs"].items() if v["state"] != "done"]
status["sessions"][-1]["finished"] = now()
status["failed"] = failed
status["sessions"][-1]["crash"] = crash
save_status(status)
out = DRIVE / f"colab_runs_{SCRIPT_ID}.zip"
tmp = out.with_name(out.name + ".part")
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((DRIVE / "runs").glob("*.json")):
        z.write(f, f"runs/{f.name}")
    z.write(DRIVE / "status.json", "status.json")
    z.write(log_path, log_path.name)
os.replace(tmp, out)
print(f"[{SCRIPT_ID}] finished; failed jobs: {failed or 'none'}; results: {out}", flush=True)
drive.flush_and_unmount()
if AUTO_STOP and not interrupted:
    print(f"[{SCRIPT_ID}] releasing the runtime", flush=True)
    runtime.unassign()

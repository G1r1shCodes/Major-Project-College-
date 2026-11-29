#!/usr/bin/env python3
"""
Run a queue of train_cls.py jobs on Kaggle, one job per GPU at a time (T4 x2 -> 2 jobs
in parallel, about twice the work per quota hour compared with using one GPU).

Use from a Kaggle kernel:
    import sys; from pathlib import Path
    sys.path.insert(0, str(next(Path("/kaggle/input").rglob("run_jobs.py")).parent))
    from run_jobs import run
    run(["--mode image --seed 0", "--mode lsc --pool lesion --seed 0", ...])

* The image cache is built once before the queue starts (parallel jobs would race on it).
* No new job starts after `budget_h` hours, so the kernel finishes (and its output is
  saved) before Kaggle's 12-hour limit. Jobs left over are printed at the end.
* Each job's console output goes to /kaggle/working/logs/<job>.txt.
"""
import json, os, re, shlex, shutil, subprocess, sys, time
from pathlib import Path

WORK = Path("/kaggle/working")


def run(jobs, budget_h=10.5, workers=3, poll_s=20, extra="", script="train_cls.py", keep_cache=False):
    """jobs: list of argument strings for `script` (train_cls.py or train_seg.py).
    extra: arguments added to every call. keep_cache: leave the image cache for a later run()
    call in the same kernel (otherwise it is deleted to keep the saved output small)."""
    scripts = Path(__file__).resolve().parent
    base = [sys.executable, str(scripts / script), "--splits", str(scripts / "splits.csv"),
            "--workers", str(workers)] + shlex.split(extra)
    subprocess.run(["nvidia-smi"], check=False)
    cache_args = ["--mode", "image", "--cache-only"] if script == "train_cls.py" else ["--cache-only"]
    subprocess.run(base + cache_args, check=True)

    import torch
    ngpu = max(1, torch.cuda.device_count())
    logs = WORK / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} jobs on {ngpu} GPU(s); budget {budget_h} h", flush=True)

    queue, running, finished = list(jobs), {}, []
    t0 = time.time()
    hours = lambda: (time.time() - t0) / 3600
    while queue or running:
        for g in range(ngpu):
            if g not in running and queue and hours() < budget_h:
                job = queue.pop(0)
                name = re.sub(r"[^A-Za-z0-9._-]+", "_", job.replace("--", "")).strip("_")
                f = open(logs / f"{name}.txt", "w")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
                p = subprocess.Popen(base + shlex.split(job), env=env, stdout=f,
                                     stderr=subprocess.STDOUT)
                running[g] = (p, job, f, time.time())
                print(f"[{hours() * 60:5.0f} min] gpu{g} START {job}", flush=True)
        for g, (p, job, f, ts) in list(running.items()):
            if p.poll() is not None:
                f.close()
                print(f"[{hours() * 60:5.0f} min] gpu{g} END (exit {p.returncode}, "
                      f"{(time.time() - ts) / 60:.0f} min) {job}", flush=True)
                finished.append((job, p.returncode))
                del running[g]
        if hours() >= budget_h and not running:
            break
        time.sleep(poll_s)

    if not keep_cache:
        shutil.rmtree(WORK / "cache", ignore_errors=True)   # keep the saved output small
    print("\n=== summary (val macro-F1 for model choice; test metrics) ===", flush=True)
    for r in sorted((WORK / "runs").glob("*/results.json")):
        j = json.load(open(r))
        t = j["test"]
        print(f"{r.parent.name:60s} valF1 {j['val']['macro_f1']:.4f} | test acc {t['accuracy']:.4f}  "
              f"F1 {t['macro_f1']:.4f}  balAcc {t['balanced_accuracy']:.4f}  ECE {t['ece_15bin']:.4f}")
    for r in sorted((WORK / "seg").glob("*/results.json")):           # segmenter runs
        j = json.load(open(r))
        parts = [f"{k} Dice {j[k]['dice_mean']:.4f} IoU {j[k]['iou_mean']:.4f}"
                 for k in ("val", "test", "oof_train") if k in j]
        print(f"seg {r.parent.name:10s} " + " | ".join(parts))
    failed = [j for j, rc in finished if rc != 0]
    if failed:
        print("FAILED:", failed)
    if queue:
        print(f"NOT STARTED (time budget): {queue}")

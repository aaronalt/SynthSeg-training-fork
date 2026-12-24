#!/usr/bin/env python3
"""
Step 2 of the CV plan: train one model per fold.

Reads splits.json written by cv_make_splits.py and runs scripts/custom/training.py
once per fold, with
    --train_dir <cv_dir>/fold_XX/train
    --val_dir   <cv_dir>/fold_XX/val      (synthetic validation, as in your normal runs)
    --model_dir <cv_dir>/models/fold_XX
Every other setting (pretrained checkpoint, augmentation, loss, lr, seed) comes from
training.py itself, so all folds use exactly the configuration of your main run.

Each fold runs in its own process (TensorFlow does not release GPU memory between
runs), one fold per GPU at a time. A fold that finished is marked with a DONE file
and skipped on re-runs, so the script can be restarted after an interruption.
A fold that failed is re-run from scratch next time; delete its models/fold_XX
folder first if you want to be sure nothing old is left in it.

Usage (on the GPU server, from the repository root)
---------------------------------------------------
  python scripts/custom/cv_run_folds.py --cv_dir /home/althause/data/CV_5FOLD --gpus 0 1 2 3
  # quick smoke test: 1 epoch on fold 0 only
  python scripts/custom/cv_run_folds.py --cv_dir ... --gpus 0 --folds 0 --dice_epochs 1
"""

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from queue import Queue
from threading import Lock, Thread

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
TRAINING_SCRIPT = HERE / 'training.py'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cv_dir', required=True, help='out_dir of cv_make_splits.py')
    ap.add_argument('--gpus', nargs='+', type=int, default=[0])
    ap.add_argument('--folds', nargs='+', type=int, default=None,
                    help='run only these fold indices (default: all)')
    ap.add_argument('--dice_epochs', type=int, default=None,
                    help='override dice_epochs in training.py (default: keep its value)')
    ap.add_argument('--dry_run', action='store_true', help='print the commands only')
    args = ap.parse_args()

    cv_dir = Path(args.cv_dir).resolve()
    splits = json.loads((cv_dir / 'splits.json').read_text())
    folds = splits['folds']
    if args.folds is not None:
        folds = [f for f in folds if f['fold'] in args.folds]

    models_root = cv_dir / 'models'
    models_root.mkdir(exist_ok=True)

    # Keep a copy of the exact training script used, for reproducibility.
    run_record = {
        'started': datetime.datetime.now().isoformat(timespec='seconds'),
        'training_script': str(TRAINING_SCRIPT),
        'training_script_sha256': sha256(TRAINING_SCRIPT),
        'dice_epochs_override': args.dice_epochs,
        'gpus': args.gpus,
        'folds': [f['fold'] for f in folds],
        'scheme': splits['scheme'],
        'k': splits['k'],
        'seed_splits': splits['seed'],
    }
    snapshot = models_root / f'training_{run_record["training_script_sha256"][:10]}.py'
    if not snapshot.exists() and not args.dry_run:
        shutil.copy2(TRAINING_SCRIPT, snapshot)

    jobs = []
    for f in folds:
        fold_dir = cv_dir / f['fold_dir']
        model_dir = models_root / f['fold_dir']
        if (model_dir / 'DONE').exists():
            print(f"{f['fold_dir']}: already done, skipping")
            continue
        cmd = [sys.executable, str(TRAINING_SCRIPT),
               '--train_dir', str(fold_dir / 'train'),
               '--val_dir', str(fold_dir / 'val'),
               '--model_dir', str(model_dir)]
        if args.dice_epochs is not None:
            cmd += ['--dice_epochs', str(args.dice_epochs)]
        jobs.append((f, model_dir, cmd))

    print(f"\n{len(jobs)} fold(s) to run on GPU(s) {args.gpus}")
    for f, _, cmd in jobs:
        print(f"  {f['fold_dir']} (val: {', '.join(f['val_subjects'])}): {' '.join(cmd)}")
    if args.dry_run or not jobs:
        return

    with open(models_root / 'cv_run_log.jsonl', 'a') as fh:
        fh.write(json.dumps(run_record) + '\n')

    queue = Queue()
    for j in jobs:
        queue.put(j)
    for _ in args.gpus:
        queue.put(None)

    results, lock = [], Lock()

    def worker(gpu):
        while True:
            job = queue.get()
            if job is None:
                return
            f, model_dir, cmd = job
            model_dir.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1')
            log_path = model_dir / 'train.log'
            t0 = time.time()
            print(f"[GPU {gpu}] start {f['fold_dir']}  log: {log_path}", flush=True)
            with open(log_path, 'w') as log:
                rc = subprocess.call(cmd, env=env, cwd=REPO_ROOT,
                                     stdout=log, stderr=subprocess.STDOUT)
            hours = (time.time() - t0) / 3600
            if rc == 0:
                (model_dir / 'DONE').write_text(
                    json.dumps({'finished': datetime.datetime.now().isoformat(timespec='seconds'),
                                'hours': round(hours, 2), 'gpu': gpu}))
            status = 'OK' if rc == 0 else f'FAILED (rc={rc})'
            print(f"[GPU {gpu}] {f['fold_dir']}: {status} after {hours:.2f} h", flush=True)
            with lock:
                results.append((f['fold_dir'], rc))

    threads = [Thread(target=worker, args=(g,)) for g in args.gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    failed = [name for name, rc in results if rc != 0]
    print(f"\nFinished: {len(results) - len(failed)} OK, {len(failed)} failed {failed or ''}")
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()

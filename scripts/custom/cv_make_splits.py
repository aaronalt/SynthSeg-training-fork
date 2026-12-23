#!/usr/bin/env python3
"""
Create subject-grouped cross-validation splits for SynthSeg fine-tuning.

Step 1 of the CV plan: CV over the pooled train+val label maps, with the
(3T, claustrum-only) test set kept fixed and never used here.

Every label map of a subject (lh/rh, t1w/t2w-cor/t2w-tra, all sessions) is
kept in the same fold, so no subject is ever in both train and val.

Schemes
-------
  loso   leave-one-subject-out: one fold per subject (default)
  kfold  grouped k-fold: subjects are assigned to k folds, largest subjects
         first, each to the fold that currently holds the fewest label maps
         (the same greedy rule as scikit-learn's GroupKFold), after a seeded
         shuffle so that ties are broken reproducibly.

Output (in --out_dir)
---------------------
  splits.json              full record: settings, subject -> files, folds
  splits_summary.csv       one row per fold
  fold_XX/train/           links to this fold's training label maps
  fold_XX/val/             links to the held-out label maps (use as val_path)

Nothing is trained here. Run it once, check splits_summary.csv, and reuse the
same out_dir for every CV experiment so all of them share identical splits.

Usage (on the GPU server)
-------------------------
  python cv_make_splits.py \
      --pool_dirs /home/althause/data/TRAIN_2 /home/althause/data/VAL_2 \
      --test_dir  /home/althause/data/TEST_2 \
      --out_dir   /home/althause/data/CV_LOSO \
      --scheme loso

  # 5-fold alternative
  python cv_make_splits.py ... --out_dir /home/althause/data/CV_5FOLD --scheme kfold --k 5
"""

import argparse
import csv
import datetime
import json
import os
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

SUBJECT_RE = re.compile(r'^(sub-\d+)[_.]')
NII_SUFFIXES = ('.nii.gz', '.nii', '.mgz')


def list_label_maps(directory):
    d = Path(directory)
    if not d.is_dir():
        sys.exit(f'ERROR: {d} is not a directory')
    files = sorted(p for p in d.iterdir()
                   if p.is_file() and p.name.endswith(NII_SUFFIXES))
    if not files:
        sys.exit(f'ERROR: no label maps found in {d}')
    return files


def subject_of(path):
    m = SUBJECT_RE.match(path.name)
    if not m:
        sys.exit(f'ERROR: cannot read a subject ID (sub-<digits>_ or sub-<digits>.) from {path.name}')
    return m.group(1)


def group_by_subject(pool_dirs):
    subjects = defaultdict(list)
    origin = {}
    for d in pool_dirs:
        for f in list_label_maps(d):
            sid = subject_of(f)
            if sid in origin and origin[sid] != str(d):
                print(f'WARNING: {sid} has label maps in both {origin[sid]} and {d}; '
                      f'they are pooled into one group.')
            origin.setdefault(sid, str(d))
            subjects[sid].append(f.resolve())
    names = [f.name for files in subjects.values() for f in files]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        sys.exit(f'ERROR: duplicate file names across pool dirs: {dupes}')
    return dict(sorted(subjects.items())), origin


def make_folds(subjects, scheme, k, seed):
    sids = list(subjects)
    if scheme == 'loso':
        return [[s] for s in sids]

    if k < 2 or k > len(sids):
        sys.exit(f'ERROR: k must be between 2 and the number of subjects ({len(sids)})')
    rng = random.Random(seed)
    rng.shuffle(sids)
    # stable sort keeps the shuffled order among subjects of equal size
    sids.sort(key=lambda s: len(subjects[s]), reverse=True)
    folds = [[] for _ in range(k)]
    load = [0] * k
    for s in sids:
        i = min(range(k), key=lambda j: (load[j], j))
        folds[i].append(s)
        load[i] += len(subjects[s])
    return [sorted(f) for f in folds]


def place(src, dst, copy):
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pool_dirs', nargs='+', required=True,
                    help='directories whose label maps are pooled for CV (e.g. TRAIN_2 VAL_2)')
    ap.add_argument('--out_dir', required=True, help='new directory for the splits')
    ap.add_argument('--test_dir', default=None,
                    help='fixed test set; only checked for subject overlap, never split')
    ap.add_argument('--scheme', choices=['loso', 'kfold'], default='loso')
    ap.add_argument('--k', type=int, default=5, help='number of folds for --scheme kfold')
    ap.add_argument('--seed', type=int, default=103)
    ap.add_argument('--copy', action='store_true',
                    help='copy files instead of symlinking (if the data will be moved)')
    ap.add_argument('--dry_run', action='store_true',
                    help='print the folds and write nothing')
    args = ap.parse_args()

    pool_dirs = [Path(d).resolve() for d in args.pool_dirs]
    subjects, origin = group_by_subject(pool_dirs)
    n_files = sum(len(v) for v in subjects.values())
    print(f'Pool: {len(subjects)} subjects, {n_files} label maps')
    for d in pool_dirs:
        n_sub = sum(1 for o in origin.values() if o == str(d))
        print(f'  {d}: {n_sub} subjects')

    if args.test_dir:
        test_sids = {subject_of(f) for f in list_label_maps(args.test_dir)}
        overlap = sorted(test_sids & set(subjects))
        if overlap:
            sys.exit(f'ERROR: test subjects also in the CV pool: {overlap}')
        print(f'Test set: {len(test_sids)} subjects, no overlap with the pool')

    folds = make_folds(subjects, args.scheme, args.k, args.seed)

    rows = []
    for i, val_sids in enumerate(folds):
        train_sids = [s for s in subjects if s not in val_sids]
        rows.append({
            'fold': i,
            'fold_dir': f'fold_{i:02d}',
            'val_subjects': val_sids,
            'train_subjects': train_sids,
            'n_val_subjects': len(val_sids),
            'n_train_subjects': len(train_sids),
            'n_val_files': sum(len(subjects[s]) for s in val_sids),
            'n_train_files': sum(len(subjects[s]) for s in train_sids),
        })

    # sanity checks: every subject is validated exactly once, never trained on in its own fold
    seen = [s for r in rows for s in r['val_subjects']]
    assert sorted(seen) == sorted(subjects), 'each subject must be held out exactly once'
    for r in rows:
        assert not set(r['val_subjects']) & set(r['train_subjects'])
        assert r['n_val_files'] + r['n_train_files'] == n_files

    print(f'\nScheme: {args.scheme}' + (f' (k={args.k}, seed={args.seed})' if args.scheme == 'kfold' else ''))
    print(f'{"fold":<8}{"val subjects":<40}{"val files":>10}{"train subj":>12}{"train files":>13}')
    for r in rows:
        print(f'{r["fold_dir"]:<8}{", ".join(r["val_subjects"]):<40}{r["n_val_files"]:>10}'
              f'{r["n_train_subjects"]:>12}{r["n_train_files"]:>13}')

    if args.dry_run:
        print('\nDry run: nothing written.')
        return

    out = Path(args.out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f'ERROR: {out} exists and is not empty. Splits are written once; '
                 f'choose a new --out_dir to make different splits.')
    out.mkdir(parents=True, exist_ok=True)

    for r in rows:
        fdir = out / r['fold_dir']
        for part, sids in (('train', r['train_subjects']), ('val', r['val_subjects'])):
            (fdir / part).mkdir(parents=True)
            for s in sids:
                for f in subjects[s]:
                    place(f, fdir / part / f.name, args.copy)

    record = {
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'scheme': args.scheme,
        'k': len(folds),
        'seed': args.seed,
        'pool_dirs': [str(d) for d in pool_dirs],
        'test_dir': str(Path(args.test_dir).resolve()) if args.test_dir else None,
        'linked': 'copy' if args.copy else 'symlink',
        'n_subjects': len(subjects),
        'n_label_maps': n_files,
        'subjects': {s: [str(f) for f in fs] for s, fs in subjects.items()},
        'folds': rows,
    }
    (out / 'splits.json').write_text(json.dumps(record, indent=2))

    with open(out / 'splits_summary.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['fold', 'fold_dir', 'val_subjects', 'n_val_files',
                    'n_train_subjects', 'n_train_files'])
        for r in rows:
            w.writerow([r['fold'], r['fold_dir'], ';'.join(r['val_subjects']),
                        r['n_val_files'], r['n_train_subjects'], r['n_train_files']])

    print(f'\nWrote {len(rows)} folds to {out}')


if __name__ == '__main__':
    main()

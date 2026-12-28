#!/usr/bin/env python3
"""
Summarise the test-set metrics of all CV folds.

Reads <seg_root>/fold_XX/<model_name>/metrics_tidy.csv (written by prediction.py) and
keeps, for each test image, only its own claustrum label: lh images -> label 138,
rh images -> label 139. (Each crop holds one hemisphere, so the other label scores
Dice 0 / maximal distance and must not be averaged in.)

Prints and saves:
  cv_test_per_fold.csv     mean of each metric per fold (over the test images)
  cv_test_summary.csv      across folds: mean and SD of the per-fold means, min, max
  cv_test_per_image.csv    every test image x fold, for per-subject plots and tests

The SD across folds describes how much the result depends on which subjects were
used for training. The folds share most of their training data, so it is not a
standard error and should not be used for confidence intervals.

Usage (on the server):
  python scripts/custom/cv_summarize_metrics.py
  python scripts/custom/cv_summarize_metrics.py --seg_root /home/althause/data/seg \
      --model_name dice_finetune_best --metrics dice hausdorff_95 precision recall
"""

import argparse
import re
import sys
from glob import glob
from pathlib import Path

import pandas as pd

HEMI_LABEL = {'lh': 138, 'rh': 139}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seg_root', default='/home/althause/data/seg')
    ap.add_argument('--model_name', default='dice_finetune_best',
                    help='checkpoint name without .h5 (the subfolder of each fold)')
    ap.add_argument('--metrics', nargs='+',
                    default=['dice', 'hausdorff_95', 'mean_distance', 'precision', 'recall'])
    ap.add_argument('--out_dir', default=None, help='default: <seg_root>')
    args = ap.parse_args()

    files = sorted(glob(str(Path(args.seg_root) / 'fold_*' / args.model_name / 'metrics_tidy.csv')))
    # only real folds (fold_00, fold_01, ...), not e.g. fold_00_smoketest
    files = [f for f in files if re.fullmatch(r'fold_\d+', Path(f).parts[-3])]
    if not files:
        sys.exit(f'No metrics_tidy.csv found under {args.seg_root}/fold_*/{args.model_name}/')

    frames = []
    for f in files:
        df = pd.read_csv(f)
        df['fold'] = Path(f).parts[-3]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    hemi = df['subject'].str.extract(r'\.(lh|rh)\.', expand=False)
    if hemi.isna().any():
        bad = df.loc[hemi.isna(), 'subject'].unique()[:5]
        sys.exit(f'Cannot read hemisphere (.lh. / .rh.) from: {list(bad)}')
    df = df[df['label'] == hemi.map(HEMI_LABEL)]
    df = df[df['metric'].isin(args.metrics)]
    df['subject_id'] = df['subject'].str.extract(r'^(sub-\d+)', expand=False)
    df['hemi'] = df['subject'].str.extract(r'\.(lh|rh)\.', expand=False)

    per_image = (df.pivot_table(index=['fold', 'subject_id', 'hemi'], columns='metric',
                                values='value').reset_index()[['fold', 'subject_id', 'hemi'] + args.metrics])
    per_fold = per_image.groupby('fold')[args.metrics].mean()
    per_fold.insert(0, 'n_images', per_image.groupby('fold').size())

    summary = pd.DataFrame({
        'mean_over_folds': per_fold[args.metrics].mean(),
        'sd_over_folds': per_fold[args.metrics].std(ddof=1),
        'min_fold': per_fold[args.metrics].min(),
        'max_fold': per_fold[args.metrics].max(),
    })

    n_img = per_fold['n_images']
    pd.set_option('display.width', 160)
    print(f'Folds found: {len(per_fold)}  ({", ".join(per_fold.index)})')
    if n_img.nunique() > 1:
        print(f'WARNING: folds have different numbers of test images: {n_img.to_dict()}')
    print(f'Test images per fold: {n_img.iloc[0]}\n')
    print('Per fold (mean over test images):')
    print(per_fold.round(4).to_string())
    print(f'\nAcross folds (n = {len(per_fold)}):')
    print(summary.round(4).to_string())

    out = Path(args.out_dir or args.seg_root)
    per_fold.to_csv(out / 'cv_test_per_fold.csv')
    summary.to_csv(out / 'cv_test_summary.csv')
    per_image.to_csv(out / 'cv_test_per_image.csv', index=False)
    print(f'\nSaved cv_test_per_fold.csv, cv_test_summary.csv, cv_test_per_image.csv in {out}')


if __name__ == '__main__':
    main()

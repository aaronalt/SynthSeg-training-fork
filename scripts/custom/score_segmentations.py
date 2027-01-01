"""
Score an existing set of claustrum segmentations (e.g. the outputs of the Mauri et al. tool, or the predictions
of one of our checkpoints) against the manual ground truths, with the same Dice as scripts/custom/validate.py:

  * each segmentation is resampled onto its ground-truth grid (nearest neighbour, using the image affines),
  * both are cropped to the ground-truth bounding box plus a margin (10 voxels, as SynthSeg's evaluation does;
    use --crop_margin 0 for the full volume),
  * Dice is computed for the hemisphere's claustrum label (lh: --lh_labels, rh: --rh_labels),
  * Dice is averaged first within each subject (over sessions and hemispheres), then across subjects.

Segmentations and ground truths are paired by subject + session + hemisphere, parsed from the whole file path,
so both 'sub-6608.ses-T4.lh.crop_synthseg.nii.gz' and 'sub-6608/ses-T4/anat/claustrum.lh.nii.gz' work.
A segmentation path without a session is used only if that subject has a single ground truth for the hemisphere.
Every ground truth must get a segmentation; extra segmentations (other subjects) are ignored.

Examples (from the repository root):
    # Mauri tool outputs (check the label values it prints first, see --lh_labels/--rh_labels)
    python scripts/custom/score_segmentations.py --seg_dir /path/to/claustrumSegmentation_SynthSeg \
        --gt_dir /home/althause/data/VAL_3T --name mauri_tool --lh_labels 1 --rh_labels 1

    # one of our checkpoints, scored the same way
    python scripts/custom/score_segmentations.py \
        --seg_dir /home/althause/data/models/final_7T_poly100/validation/dice_finetune_epoch100 \
        --gt_dir /home/althause/data/VAL_3T --name final_7T_poly100_epoch100
"""

import os
import re
import csv
import glob
import argparse
from collections import defaultdict

import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to

IMAGE_EXTENSIONS = ('.nii.gz', '.nii', '.mgz')


def parse_key(path):
    """(subject number, session, 'lh'/'rh') from a file path, or None if subject or hemisphere is missing."""
    text = path.lower()
    subject = re.search(r'sub-?(\d+)', text)
    session = re.search(r'ses-?([a-z0-9]+)', text)
    hemi = re.search(r'(?:^|[._/-])(lh|rh|left|right)(?=[._/-]|$)', text)
    if subject is None or hemi is None:
        return None
    session = session.group(1) if session else ''
    session = re.sub(r'^t(?=\d+$)', '', session)  # 'ses-T4' and 'ses-4' are the same session
    return (int(subject.group(1)), session, 'lh' if hemi.group(1) in ('lh', 'left') else 'rh')


def list_images(folder, recursive):
    pattern = os.path.join(folder, '**', '*') if recursive else os.path.join(folder, '*')
    return sorted(p for p in glob.glob(pattern, recursive=recursive)
                  if os.path.isfile(p) and p.lower().endswith(IMAGE_EXTENSIONS))


def crop_around(gt, seg, margin):
    if margin <= 0:
        return gt, seg
    idx = np.nonzero(gt)
    lower = [max(int(i.min()) - margin, 0) for i in idx]
    upper = [min(int(i.max()) + margin + 1, s) for i, s in zip(idx, gt.shape)]
    window = tuple(slice(lo, up) for lo, up in zip(lower, upper))
    return gt[window], seg[window]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seg_dir', required=True, help='folder with the segmentations (searched recursively)')
    parser.add_argument('--gt_dir', required=True, nargs='+', help='ground-truth folder(s), top level only')
    parser.add_argument('--name', required=True, help='method name, used in the output file name')
    parser.add_argument('--lh_labels', type=int, nargs='+', default=[138],
                        help='segmentation label value(s) counted as left claustrum (default 138)')
    parser.add_argument('--rh_labels', type=int, nargs='+', default=[139],
                        help='segmentation label value(s) counted as right claustrum (default 139)')
    parser.add_argument('--crop_margin', type=int, default=10,
                        help='voxels around the ground truth to evaluate in (default 10, as validate.py; 0 = full)')
    parser.add_argument('--exclude', nargs='*', default=['posteriors', 'resampled'],
                        help='skip segmentation paths containing any of these words')
    parser.add_argument('--max_centroid_mm', type=float, default=5.0,
                        help='warn when segmentation and ground-truth centres are further apart than this (mm)')
    parser.add_argument('--out_dir', default=None, help='where to save the CSV (default: --seg_dir)')
    args = parser.parse_args()

    # ground truths
    gt_by_key = {}
    for folder in args.gt_dir:
        if not os.path.isdir(folder):
            raise FileNotFoundError('Ground-truth folder does not exist: {}'.format(folder))
        for path in list_images(folder, recursive=False):
            key = parse_key(os.path.basename(path))
            if key is None:
                raise ValueError('Cannot read subject/hemisphere from ground truth {}'.format(path))
            if key in gt_by_key:
                raise ValueError('Two ground truths for {}: {} and {}'.format(key, gt_by_key[key], path))
            gt_by_key[key] = path
    if not gt_by_key:
        raise FileNotFoundError('No ground truths found in {}'.format(args.gt_dir))

    # segmentations
    seg_by_key = defaultdict(list)
    for path in list_images(args.seg_dir, recursive=True):
        relative = os.path.relpath(path, args.seg_dir)
        if any(word in relative.lower() for word in args.exclude):
            continue
        key = parse_key(relative)
        if key is not None:
            seg_by_key[key].append(path)

    # pair: exact subject+session+hemisphere, else a session-less segmentation if unambiguous
    gt_count = defaultdict(int)
    for subject, _, hemi in gt_by_key:
        gt_count[(subject, hemi)] += 1
    pairs, missing = [], []
    for key in sorted(gt_by_key):
        subject, session, hemi = key
        candidates = seg_by_key.get(key, [])
        if not candidates and gt_count[(subject, hemi)] == 1:
            candidates = seg_by_key.get((subject, '', hemi), [])
            if candidates:
                print('Note: {} paired with a segmentation without session: {}'.format(key, candidates))
        if len(candidates) > 1:
            raise ValueError('Several segmentations for {}: {}'.format(key, candidates))
        if not candidates:
            missing.append(key)
        else:
            pairs.append((key, candidates[0], gt_by_key[key]))
    if missing:
        raise ValueError('No segmentation found for {} ground truth(s): {}'.format(
            len(missing), ', '.join('sub-{} ses-{} {}'.format(*k) for k in missing)))
    print('Paired {} segmentations with ground truths'.format(len(pairs)))

    # score
    rows, label_values_seen = [], set()
    for (subject, session, hemi), path_seg, path_gt in pairs:
        gt_image, seg_image = nib.load(path_gt), nib.load(path_seg)
        seg_data = np.asarray(seg_image.dataobj)
        label_values_seen.update(np.unique(seg_data).astype(int).tolist())
        labels = args.lh_labels if hemi == 'lh' else args.rh_labels
        seg_binary = np.squeeze(np.isin(seg_data, labels))
        seg_mask = nib.Nifti1Image(seg_binary.astype(np.uint8), seg_image.affine)
        # alignment check in world coordinates (mm), on the original grids, before any resampling or cropping
        gt_full = np.squeeze(np.asarray(gt_image.dataobj)) > 0
        def centre_mm(mask, affine):
            return nib.affines.apply_affine(affine, np.argwhere(mask).mean(axis=0)) if mask.any() else None
        c_seg, c_gt = centre_mm(seg_binary, seg_image.affine), centre_mm(gt_full, gt_image.affine)
        centroid_mm = float(np.linalg.norm(c_seg - c_gt)) if c_seg is not None and c_gt is not None else np.nan
        seg = np.asarray(resample_from_to(seg_mask, (gt_image.shape[:3], gt_image.affine), order=0).dataobj) > 0
        gt = np.squeeze(np.asarray(gt_image.dataobj)) > 0
        gt, seg = crop_around(gt, seg, args.crop_margin)
        denominator = gt.sum() + seg.sum()
        dice = 2 * np.logical_and(gt, seg).sum() / denominator if denominator > 0 else np.nan
        rows.append({'subject': subject, 'session': session, 'hemisphere': hemi, 'dice': round(float(dice), 4),
                     'gt_voxels': int(gt.sum()), 'seg_voxels': int(seg.sum()),
                     'centroid_distance_mm': round(centroid_mm, 2),
                     'segmentation': path_seg, 'ground_truth': path_gt})

    print('Label values found in the segmentations: {}'.format(sorted(label_values_seen)))
    if not (set(args.lh_labels) | set(args.rh_labels)) & label_values_seen:
        raise ValueError('No segmentation file contains the requested labels (lh {}, rh {}). '
                         'Set --lh_labels/--rh_labels to the claustrum values listed above.'.format(
                             args.lh_labels, args.rh_labels))
    for r in rows:
        if r['seg_voxels'] == 0:
            print('WARNING: empty segmentation inside the evaluated region for sub-{} ses-{} {}'.format(
                r['subject'], r['session'], r['hemisphere']))
        if not r['centroid_distance_mm'] <= args.max_centroid_mm:
            print('WARNING: segmentation and ground-truth centres are {} mm apart for sub-{} ses-{} {}: '
                  'check that both are in the same space'.format(
                      r['centroid_distance_mm'], r['subject'], r['session'], r['hemisphere']))
    distances = [r['centroid_distance_mm'] for r in rows if not np.isnan(r['centroid_distance_mm'])]
    if distances:
        print('Centre distance segmentation vs ground truth: median {:.1f} mm, max {:.1f} mm'.format(
            np.median(distances), np.max(distances)))

    # subject-averaged Dice
    by_subject = defaultdict(list)
    for r in rows:
        by_subject[r['subject']].append(r['dice'])
    subject_means = np.array([np.mean(v) for v in by_subject.values()])
    print('\n{}'.format(args.name))
    print('  images: {}, subjects: {}'.format(len(rows), len(subject_means)))
    print('  mean Dice per image:              {:.3f}'.format(np.mean([r['dice'] for r in rows])))
    print('  mean Dice per subject (reported): {:.3f}  (SD across subjects {:.3f})'.format(
        subject_means.mean(), subject_means.std(ddof=1) if len(subject_means) > 1 else float('nan')))

    out_dir = args.out_dir or args.seg_dir
    path_csv = os.path.join(out_dir, 'scores_{}.csv'.format(args.name))
    with open(path_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print('  per-image scores saved to {}'.format(path_csv))


if __name__ == '__main__':
    main()

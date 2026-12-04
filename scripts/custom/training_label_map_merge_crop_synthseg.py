 #!/usr/bin/env python3
"""
Prepare training labels for claustrum segmentation using SynthSeg whole-brain segmentations.

Key steps:
1. Load SynthSeg segmentation and manual claustrum labels
2. Smooth segmentation labels to reduce staircase artifacts (OPTIONAL)
3. Find claustrum bounding box and calculate crop (OPTIONAL with skip_crop=True)
4. Crop both volumes to ROI (or use full volume)
5. Enforce 1-voxel white matter boundary around claustrum
6. Superimpose manual claustrum labels (138=left, 139=right)
7. Save training label volume

Based on Mauri et al. 2025 methodology.
"""
import subprocess
import argparse
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, generate_binary_structure, gaussian_filter, distance_transform_edt
from skimage.morphology import binary_erosion, ball
from pathlib import Path
import os
import re
from nilearn.image import resample_to_img, resample_img


def create_ellipsoid_kernel(a, b, c):
    """
    Create an ellipsoid structuring element
    a, b, c are semi-axes lengths
    """
    # Create a grid
    size = max(a, b, c) * 2 + 1
    center = size // 2
    z, y, x = np.ogrid[-center:center + 1, -center:center + 1, -center:center + 1]

    # Ellipsoid equation: (x/a)^2 + (y/b)^2 + (z/c)^2 <= 1
    ellipsoid = (x ** 2 / a ** 2 + y ** 2 / b ** 2 + z ** 2 / c ** 2) <= 1
    return ellipsoid

def smooth_segmentation_labels(label_data, sigma=0.5, preserve_labels=None):
    """
    Smooth segmentation labels to reduce staircase artifacts from upsampling.
    Uses probability-based smoothing to handle label overlaps properly.

    Args:
        label_data: 3D array of segmentation labels
        sigma: Smoothing strength (default 0.5, range 0.3-1.0)
               0.5 = gentle, 0.7 = moderate, 1.0 = aggressive
        preserve_labels: List of label values to exclude from smoothing

    Returns:
        Smoothed label array
    """
    print(f"  Smoothing labels with sigma={sigma}...")

    if preserve_labels is None:
        preserve_labels = []

    unique_labels = np.unique(label_data)
    unique_labels = unique_labels[unique_labels > 0]  # Exclude background

    # Create probability map for each label
    prob_maps = []
    label_list = []

    for label in unique_labels:
        if label in preserve_labels:
            continue

        mask = (label_data == label).astype(np.float32)
        smoothed = gaussian_filter(mask, sigma=sigma)
        prob_maps.append(smoothed)
        label_list.append(label)

    if len(prob_maps) == 0:
        return label_data

    # Stack probability maps
    prob_stack = np.stack(prob_maps, axis=-1)

    # Assign label with maximum probability at each voxel
    max_labels = np.argmax(prob_stack, axis=-1)
    smoothed_data = np.zeros_like(label_data)

    for i, label in enumerate(label_list):
        smoothed_data[max_labels == i] = label

    # Add back preserved labels (they override)
    for label in preserve_labels:
        smoothed_data[label_data == label] = label

    n_voxels_changed = np.sum(smoothed_data != label_data)
    print(f"  Smoothing complete: {n_voxels_changed} voxels modified")

    return smoothed_data


def get_session_for_filename(session):
    """
    Convert numeric session to T-format for filenames.
    Directory names use: ses-1, ses-2, ses-3
    Filenames use: ses-T1, ses-T2, ses-T3
    """
    if session.startswith('T'):
        return session  # Already in T-format
    else:
        return f'T{session}'  # Convert: 1 -> T1, 2 -> T2, etc.


def create_ellipsoid_kernel(a, b, c):
    """
    Create an ellipsoid structuring element for morphological operations.

    Args:
        a, b, c: Semi-axes lengths for the ellipsoid (x, y, z directions)
                 For claustrum: (0.5, 1.5, 0.5) = elongated in y-direction

    Returns:
        3D binary array representing the ellipsoid kernel
    """
    # Ensure minimum size to avoid degenerate kernels
    size = int(max(a, b, c) * 2 + 1)
    if size < 3:
        size = 3

    center = size // 2

    # Create meshgrid for ellipsoid equation
    z, y, x = np.ogrid[-center:center+1, -center:center+1, -center:center+1]

    # Ellipsoid equation: (x/a)^2 + (y/b)^2 + (z/c)^2 <= 1
    # Handle case where semi-axis is 0 or very small
    a = max(a, 0.1)
    b = max(b, 0.1)
    c = max(c, 0.1)

    ellipsoid = ((x**2) / (a**2) + (y**2) / (b**2) + (z**2) / (c**2)) <= 1

    return ellipsoid.astype(np.uint8)


def create_asymmetric_claustrum_kernel(a, b, c_dorsal, c_ventral):
    """
    Create asymmetric ellipsoid kernel for claustrum erosion.

    Erodes less in the dorsal (superior) direction and more in the
    ventral (inferior) direction, matching claustrum anatomy.

    Args:
        a: x semi-axis (medial-lateral / left-right)
        b: y semi-axis (anterior-posterior / front-back)
        c_dorsal: z semi-axis for superior/dorsal direction (smaller = less erosion)
        c_ventral: z semi-axis for inferior/ventral direction (larger = more erosion)

    Returns:
        3D binary array representing the asymmetric ellipsoid kernel
    """
    # Ensure minimum size
    size = int(max(a, b, c_dorsal, c_ventral) * 2 + 1)
    if size < 3:
        size = 3

    center = size // 2

    # Create meshgrid
    z, y, x = np.ogrid[-center:center+1, -center:center+1, -center:center+1]

    # Handle case where semi-axis is 0 or very small
    a = max(a, 0.1)
    b = max(b, 0.1)
    c_dorsal = max(c_dorsal, 0.1)
    c_ventral = max(c_ventral, 0.1)

    # Asymmetric ellipsoid: different c values for superior (z > 0) vs inferior (z < 0)
    # In NIfTI convention: z increases superiorly (positive z = dorsal/superior)
    c_used = np.where(z >= 0, c_dorsal, c_ventral)

    # Ellipsoid equation with asymmetric z-axis
    ellipsoid = ((x**2) / (a**2) + (y**2) / (b**2) + (z**2) / (c_used**2)) <= 1

    return ellipsoid.astype(np.uint8)


def reslice_to_target_resolution(source_img, target_img, interpolation='nearest'):
    """
    Reslice source image to match target image resolution and grid.

    Args:
        source_img: nibabel image to be resliced (e.g., NextBrain segmentation)
        target_img: nibabel image defining target space (e.g., manual claustrum labels)
        interpolation: 'nearest' for labels, 'continuous' for intensities

    Returns:
        Resliced nibabel image in target space
    """
    print(f"  Reslicing from {source_img.header.get_zooms()[:3]} mm "
          f"to {target_img.header.get_zooms()[:3]} mm")

    resliced = resample_to_img(
        source_img,
        target_img,
        interpolation=interpolation
    )

    print(f"  Original shape: {source_img.shape} → Resliced shape: {resliced.shape}")

    return resliced


def overlay_claustrum_only(subject, session, hemisphere, mod='T1_CONTROL', plane=None, prob=None,
                           cat_wm_threshold=0.3, insula_radius_mm=10.0):
    """
    SAFE MODE: Overlay updated claustrum labels onto an existing training label.

    Preserves all existing training label edits and only changes:
      - the old claustrum voxels (138/139) -> WM (2/41)
      - (T1w only, prob='cat') putamen voxels with CAT12 WM probability > cat_wm_threshold -> WM
      - (T1w only, prob='cat') insula voxels with CAT12 WM probability > cat_wm_threshold -> WM.
        SynthSeg has no insula label, so "insula" = cortex label (3/42) within
        insula_radius_mm of the new claustrum (Euclidean distance in mm)
      - the new claustrum voxels -> 138/139 (written last, so the claustrum always has priority)

    Args:
        subject: Subject ID (e.g., '6608')
        session: Session ID (e.g., '4' or 'T4')
        hemisphere: 'lh' or 'rh'
        mod: Modality ('T1_CONTROL' or 'T2')
        plane: Plane for T2w ('cor', 'tra')
        prob: 'cat' to apply the CAT12 WM filter to the putamen (T1_CONTROL only)
        cat_wm_threshold: CAT12 WM probability above which putamen/insula becomes WM (default 0.3)
        insula_radius_mm: cortex within this distance (mm) of the claustrum is treated as insula (default 10)

    Returns:
        Path to updated training label file, or None on error
    """
    base_dir = Path('/Volumes/VCSF_GROUP/DATA_inProgress/Aaron/7T/')

    print(f"\n{'=' * 60}")
    print(f"SAFE OVERLAY MODE - Updating claustrum only")
    print(f"{'=' * 60}")
    print(f"\nProcessing sub-{subject}, ses-{session}, hemi-{hemisphere}, mod-{mod}")

    modality = 't2w' if mod == 'T2' else 't1w'
    if mod == 'T2':
        modality = f't2w-{plane}'

    # Convert session for filename (directories use numeric, filenames use T-format)
    session_for_filename = get_session_for_filename(session)

    # Find existing training label
    training_label_dir = base_dir / 'derivatives' / 'training_labels_native' / f'{modality}'
    training_label_file = training_label_dir / f'sub-{subject}_ses-{session_for_filename}_{modality}_{hemisphere}_training_label.nii.gz'
    output_dir = base_dir / 'derivatives' / 'training_labels_native' / 'TRAIN_CV'
    output_dir.mkdir(parents=True, exist_ok=True)
    training_label_file_output = output_dir / f'sub-{subject}_ses-{session_for_filename}_{modality}_{hemisphere}_training_label.nii.gz'

    if not training_label_file.exists():
        print(f"  ERROR: Training label not found: {training_label_file}")
        return None

    claustrum_file = base_dir / 'derivatives' / 'claustrum_manual_labels' / f'{mod}' / f'sub-{subject}_ses-{session_for_filename}_{modality}_claustrum_label_{hemisphere}.nii.gz'
    if not claustrum_file.exists():
        print(f"  ERROR: Claustrum file not found: {claustrum_file}")
        return None

    print(f"  Loading existing training label: {training_label_file.name}")
    training_label = nib.load(training_label_file)
    training_data = np.rint(training_label.get_fdata()).astype(np.int16)

    print(f"  Loading updated claustrum label: {claustrum_file.name}")
    claustrum = nib.load(claustrum_file)

    # Reslice whenever the voxel grids differ (shape OR affine). Comparing only
    # voxel size and shape misses files with the same shape but a different
    # orientation (e.g. LAS vs RAS), which would overlay the claustrum flipped.
    if training_label.shape != claustrum.shape or not np.allclose(training_label.affine, claustrum.affine, atol=1e-3):
        print(f"  Grid mismatch - reslicing claustrum to training label space...")
        claustrum = reslice_to_target_resolution(claustrum, training_label, interpolation='nearest')
    claustrum_mask = claustrum.get_fdata() > 0

    claustrum_label = 138 if hemisphere == 'lh' else 139
    wm_label = 2 if hemisphere == 'lh' else 41

    # Old claustrum voxels -> WM (not background, which would leave a hole in the brain)
    old_claustrum = training_data == claustrum_label
    print(f"\n  Old claustrum: {int(old_claustrum.sum())} voxels (label {claustrum_label}) -> WM (label {wm_label})")
    training_data[old_claustrum] = wm_label

    # CAT12 WM filter on the putamen (T1w only)
    if prob == 'cat' and mod == 'T1_CONTROL':
        cat_wm_file = base_dir / 'Nifti' / f'sub-{subject}' / f'ses-{session_for_filename}' / 'anat' / 'mri' / f'p2sub-{subject}_ses-{session_for_filename}_T1w.nii'
        if not cat_wm_file.exists():
            print(f"  ERROR: CAT12 WM map not found: {cat_wm_file}")
            return None
        cat_wm = nib.load(cat_wm_file)
        if cat_wm.shape[:3] != training_label.shape[:3] or not np.allclose(cat_wm.affine, training_label.affine, atol=1e-3):
            print(f"  Resampling CAT12 WM ({cat_wm.header.get_zooms()[:3]} mm) to training label space...")
            cat_wm = resample_to_img(cat_wm, training_label, interpolation='nearest')
        cat_wm_data = cat_wm.get_fdata()

        cat_wm_positive = cat_wm_data > cat_wm_threshold

        # Insula proxy: cortex within insula_radius_mm of the new claustrum.
        # distance_transform_edt gives, for every voxel, the Euclidean distance (in mm,
        # via sampling=voxel size) to the nearest claustrum voxel.
        voxel_mm = np.array(training_label.header.get_zooms()[:3], float)
        dist_to_claustrum_mm = distance_transform_edt(~claustrum_mask, sampling=voxel_mm)
        near_claustrum = dist_to_claustrum_mm <= insula_radius_mm

        putamen_label = 12 if hemisphere == 'lh' else 51
        cortex_label = 3 if hemisphere == 'lh' else 42
        targets = {
            'putamen': training_data == putamen_label,
            f'insula (cortex <= {insula_radius_mm} mm from claustrum)': (training_data == cortex_label) & near_claustrum,
        }
        for name, region in targets.items():
            relabel_mask = region & cat_wm_positive & ~claustrum_mask
            print(f"  CAT12 WM > {cat_wm_threshold}: relabeling {int(relabel_mask.sum())} of "
                  f"{int(region.sum())} {name} voxels to WM (label {wm_label})")
            training_data[relabel_mask] = wm_label
    elif prob == 'cat':
        print(f"  CAT12 filter skipped (only applied to T1_CONTROL, this is {mod})")

    # New claustrum last -> always has priority
    print(f"  Adding {int(claustrum_mask.sum())} new claustrum voxels (label {claustrum_label})")
    training_data[claustrum_mask] = claustrum_label

    # Save updated training label (integer header, no inherited scaling)
    header = training_label.header.copy()
    header.set_data_dtype(np.int16)
    result = nib.Nifti1Image(training_data, training_label.affine, header)
    result.header.set_slope_inter(1, 0)
    nib.save(result, training_label_file_output)
    print(f"  ✓ Saved: {training_label_file_output}")

    return training_label_file_output


def process_all_subjects(skip_crop=True, smooth_labels=True, smooth_sigma=2.0, dry_run=False):
    """
    Process all subjects in T1_CONTROL and T2 directories.

    Args:
        skip_crop: Use full FOV (recommended for training)
        smooth_labels: Smooth SynthSeg labels
        smooth_sigma: Smoothing strength
        dry_run: If True, only print what would be processed

    Returns:
        Dictionary with 'successes' and 'failures' lists
    """
    base_dir = Path('/Volumes/VCSF_GROUP/DATA_inProgress/Aaron/3T/Nifti')
    claustrum_dir = base_dir / 'derivatives' / 'claustrum_manual_labels'

    # Regex patterns for parsing filenames
    t1_pattern = re.compile(r'sub-(\d+)_ses-(\w+)_t1w_claustrum_label_(lh|rh)\.nii\.gz')
    t2_pattern = re.compile(r'sub-(\d+)_ses-(\w+)_t2w-(cor|tra)_claustrum_label_(lh|rh)\.nii\.gz')

    successes = []
    failures = []

    # Process T1_CONTROL subjects
    t1_dir = claustrum_dir / 'T1_CONTROL'
    if t1_dir.exists():
        print(f"\n--- Scanning T1_CONTROL directory ---")
        t1_files = list(t1_dir.glob('*.nii.gz'))
        print(f"Found {len(t1_files)} files")

        for f in t1_files:
            match = t1_pattern.match(f.name)
            if match:
                subject, session, hemisphere = match.groups()
                print(f"\n  Found: sub-{subject}, ses-{session}, hemi-{hemisphere}")

                if not dry_run:
                    try:
                        result = prepare_training_labels_native_resolution(
                            subject=subject,
                            session=session,
                            hemisphere=hemisphere,
                            mod='T1_CONTROL',
                            plane=None,
                            skip_crop=skip_crop,
                            smooth_labels=smooth_labels,
                            smooth_sigma=smooth_sigma
                        )
                        if result:
                            successes.append(f"T1: sub-{subject}_ses-{session}_{hemisphere}")
                        else:
                            failures.append(f"T1: sub-{subject}_ses-{session}_{hemisphere} (returned None)")
                    except Exception as e:
                        failures.append(f"T1: sub-{subject}_ses-{session}_{hemisphere} ({str(e)})")
                        print(f"  ERROR: {e}")
            else:
                print(f"  Warning: Could not parse filename: {f.name}")
    else:
        print(f"\nWarning: T1_CONTROL directory not found: {t1_dir}")

    # Process T2 subjects
    t2_dir = claustrum_dir / 'T2'
    if t2_dir.exists():
        print(f"\n--- Scanning T2 directory ---")
        t2_files = list(t2_dir.glob('*.nii.gz'))
        print(f"Found {len(t2_files)} files")

        for f in t2_files:
            match = t2_pattern.match(f.name)
            if match:
                subject, session, plane, hemisphere = match.groups()
                print(f"\n  Found: sub-{subject}, ses-{session}, plane-{plane}, hemi-{hemisphere}")

                if not dry_run:
                    try:
                        result = prepare_training_labels_native_resolution(
                            subject=subject,
                            session=session,
                            hemisphere=hemisphere,
                            mod='T2',
                            plane=plane,
                            skip_crop=skip_crop,
                            smooth_labels=smooth_labels,
                            smooth_sigma=smooth_sigma
                        )
                        if result:
                            successes.append(f"T2-{plane}: sub-{subject}_ses-{session}_{hemisphere}")
                        else:
                            failures.append(f"T2-{plane}: sub-{subject}_ses-{session}_{hemisphere} (returned None)")
                    except Exception as e:
                        failures.append(f"T2-{plane}: sub-{subject}_ses-{session}_{hemisphere} ({str(e)})")
                        print(f"  ERROR: {e}")
            else:
                print(f"  Warning: Could not parse filename: {f.name}")
    else:
        print(f"\nWarning: T2 directory not found: {t2_dir}")

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    if dry_run:
        print("DRY RUN - No files were processed")
    else:
        print(f"Successes: {len(successes)}")
        for s in successes:
            print(f"  ✓ {s}")

        print(f"\nFailures: {len(failures)}")
        for f in failures:
            print(f"  ✗ {f}")

    print("=" * 70)

    return {'successes': successes, 'failures': failures}


def prepare_training_labels_native_resolution(subject, session, hemisphere,
                                              crop_size_mm=60,
                                              skip_crop=False,
                                              mod='T1_CONTROL',
                                              prob=None,
                                              plane=None,
                                              smooth_labels=True,
                                              smooth_sigma=0.5,
                                              claustrum_override=None,
                                              erosion=True,
                                              reverse_resample=False,
                                              cat_wm_threshold=0.3):
    """
    Prepare training labels at NATIVE resolution (no resampling)

    Args:
        subject: Subject ID (e.g., '6608')
        session: Session ID (e.g., '01')
        hemisphere: 'lh' or 'rh'
        crop_size_mm: Size of crop region in mm (default 60mm as per Mauri et al.)
        skip_crop: If True, don't crop - use full FOV (default False)
        mod: Modality ('T1_CONTROL' or 'T2')
        plane: Plane for T2w ('cor', 'sag', 'ax')
        smooth_labels: Whether to smooth labels to reduce staircase artifacts (default True)
        smooth_sigma: Smoothing strength, 0.5-1.0 recommended (default 0.5)
        cat_wm_threshold: With prob='cat', putamen/cortex voxels whose CAT12 WM
                          probability exceeds this are relabeled as WM (default 0.3)

    Returns:
        Tuple of (output_file_path, crop_info_dict)
    """

    base_dir = Path('/Volumes/VCSF_GROUP/DATA_inProgress/Aaron/7T')

    print(f"\nProcessing sub-{subject}, ses-{session}, hemi-{hemisphere}")

    modality = 't2w' if mod == 'T2' else 't1w'
    if mod == 'T2':
        modality = f't2w-{plane}'

    # Load data
    # synthSeg uses T-format (ses-T1), claustrumSegmentation_SynthSeg uses numeric (ses-1)
    session_for_filename = get_session_for_filename(session)

    # synthSeg: Both directory AND filename use T-format
    synthseg_file = base_dir / 'derivatives' / 'synthSeg' / f'sub-{subject}' / f'ses-{session_for_filename}' / 'anat' / f'sub-{subject}_ses-{session_for_filename}_T1w_synthseg.nii.gz'
    if mod == 'T2':
        synthseg_file = base_dir / 'derivatives' / 'synthSeg_t2w' / f'sub-{subject}_aligned_{plane}_t2w_synthseg.nii.gz'
    if claustrum_override:
        claustrum_file = Path(claustrum_override)
    cat_wm = base_dir / 'Nifti' / f'sub-{subject}' / f'ses-{session_for_filename}' / 'anat' / 'mri' / f'p2sub-{subject}_ses-{session_for_filename}_T1w.nii'
    cat_gm = base_dir / 'Nifti' / f'sub-{subject}' / f'ses-{session_for_filename}' / 'anat' / 'mri' / f'p1sub-{subject}_ses-{session_for_filename}_T1w.nii'
    if prob == 'cat':
        if mod not in ['T2']:
            claustrum_file = base_dir / 'derivatives' / 'claustrum_manual_labels' / 'T1_CONTROL' / f'sub-{subject}_ses-T{session}_t1w_claustrum_label_{hemisphere}.nii.gz'
        else:
            claustrum_file = base_dir / 'derivatives' / 'claustrum_manual_labels' / 'T2' / f'sub-{subject}_ses-T{session}_{modality}_claustrum_label_{hemisphere}.nii.gz'
    else:
        # claustrumSegmentation_SynthSeg: Directory uses numeric, filename has no session
        claustrum_file = base_dir / 'derivatives' / 'claustrum_manual_labels' / f'{mod}' / f'sub-{subject}_ses-{session_for_filename}_{modality}_claustrum_label_{hemisphere}.nii.gz'
        # claustrum_file = base_dir / 'derivatives' / 'claustrumSegmentation_SynthSeg' / f'sub-{subject}' / f'ses-{session}' / 'anat' / f'claustrum.{hemisphere}.nii.gz'

    if not synthseg_file.exists():
        print(f"  ERROR: SynthSeg file not found: {synthseg_file}")
        return None
    if not claustrum_file.exists():
        print(f"  ERROR: Claustrum file not found: {claustrum_file}")
        return None

    synthseg = nib.as_closest_canonical(nib.load(synthseg_file))
    claustrum = nib.as_closest_canonical(nib.load(claustrum_file))
    cat_gm = nib.load(cat_gm)  # Note: CAT12 is always T1w 0.66mm
    cat_wm = nib.load(cat_wm)

    # 1. Resample SynthSeg to Claustrum native space if they don't match
    if claustrum.shape != synthseg.shape or not np.allclose(claustrum.affine, synthseg.affine, atol=1e-3):
        print(
            f"  Resampling SynthSeg ({synthseg.header.get_zooms()[:3]}mm) to Claustrum space ({claustrum.header.get_zooms()[:3]}mm)...")
        synthseg = resample_to_img(synthseg, claustrum, interpolation='nearest')
        print(f"  Resampled SynthSeg shape: {synthseg.shape}")

    # 2. Resample CAT12 GM/WM to Claustrum native space if they don't match
    if claustrum.shape != cat_gm.shape or not np.allclose(claustrum.affine, cat_gm.affine, atol=1e-3):
        print(f"  Resampling CAT12 GM/WM ({cat_gm.header.get_zooms()[:3]}mm) to Claustrum space...")
        cat_gm = resample_to_img(cat_gm, claustrum, interpolation='nearest')
        cat_wm = resample_to_img(cat_wm, claustrum, interpolation='nearest')

    # 3. Extract data AFTER resampling so all shapes match the Claustrum exactly
    synthseg_data = synthseg.get_fdata().astype(np.int16)
    claustrum_data = claustrum.get_fdata().astype(np.int16)
    cat_gm_data = cat_gm.get_fdata()
    cat_wm_data = cat_wm.get_fdata()

    # 4. Lock voxel sizes to the Claustrum's native resolution
    voxel_sizes = np.array(claustrum.header.get_zooms()[:3])
    print(f"  Native resolution (Target): {voxel_sizes} mm")
    print(f"  Volume shape: {synthseg_data.shape}")

    if erosion:
        input_file = claustrum_file
        output_file = base_dir / 'claustrum_manual_labels' / 'erosion' / f'sub-{subject}_ses-{session_for_filename}_{modality}_erosion.nii.gz'
        output_file.parent.mkdir(parents=True, exist_ok=True)
        cmd = f"fslmaths {input_file} -bin {output_file}"  # Binarize mask
        subprocess.run(cmd, shell=True, check=True)

        # ----------------------------
        # Load your segmentation (must be binary 0/1)
        # ----------------------------

        nii = nib.load(output_file)
        seg = nii.get_fdata()

        # Ensure binary mask (in case values are >1)
        seg = (seg > 0).astype(np.uint8)

        # ----------------------------
        # Apply 3D erosion
        # ----------------------------
        # ball(radius) defines how many voxels to shrink
        # kernel = ball(1)  # radius=1 voxel shrink
        kernel = create_ellipsoid_kernel(1.25, 1.25, 0.5)
        eroded_seg = binary_erosion(seg, kernel).astype(np.uint8)

        # ----------------------------
        # Save the eroded segmentation
        # ----------------------------
        eroded_nii = nib.Nifti1Image(eroded_seg, affine=nii.affine, header=nii.header)
        nib.save(eroded_nii, output_file)

    # reduce staircase artifacts from upsampling
    if smooth_labels:
        print(f"\n  Smoothing SynthSeg labels...")
        before_smoothing = synthseg_data.copy()
        synthseg_data = smooth_segmentation_labels(
            synthseg_data,
            sigma=smooth_sigma,
            preserve_labels=[]
        )
        # Diagnostic: cortex/putamen voxels that smoothing turned into WM although CAT12 says not WM
        hemi_wm = 2 if hemisphere == 'lh' else 41
        hemi_gm = {'cortex': 3, 'putamen': 12} if hemisphere == 'lh' else {'cortex': 42, 'putamen': 51}
        for name, lab in hemi_gm.items():
            n = int(np.sum((before_smoothing == lab) & (synthseg_data == hemi_wm) & (cat_wm_data <= cat_wm_threshold)))
            print(f"    [check] smoothing turned {n} {name} voxels with CAT12 WM <= {cat_wm_threshold} into WM")
        del before_smoothing

    # 2. Resample CAT12 GM/WM to Claustrum native space if they don't match
    if claustrum.shape != cat_gm.shape or not np.allclose(claustrum.affine, cat_gm.affine, atol=1e-3):
        print(f"  Resampling CAT12 GM/WM ({cat_gm.header.get_zooms()[:3]}mm) to Claustrum space...")
        cat_gm = resample_to_img(cat_gm, claustrum, interpolation='nearest')
        cat_wm = resample_to_img(cat_wm, claustrum, interpolation='nearest')

    # Determine whether to crop
    if skip_crop:
        crop_start = np.array([0, 0, 0])
        crop_end = np.array(synthseg_data.shape)
        synthseg_cropped = synthseg_data
        claustrum_cropped = claustrum_data
        gm_cropped = cat_gm_data
        wm_cropped = cat_wm_data
        used_atlas = False

    else:
        claustrum_coords = np.where(claustrum_data > 0)

        if len(claustrum_coords[0]) == 0:
            return None

        min_coords = np.array([np.min(claustrum_coords[i]) for i in range(3)])
        max_coords = np.array([np.max(claustrum_coords[i]) for i in range(3)])
        center_coords = (min_coords + max_coords) // 2

        # Calculate crop with padding
        crop_voxels = (crop_size_mm / voxel_sizes / 2).astype(int)
        crop_start = np.maximum(0, center_coords - crop_voxels)
        crop_end = np.minimum(synthseg_data.shape, center_coords + crop_voxels)

        # Ensure we capture the full claustrum
        crop_start = np.minimum(crop_start, min_coords)
        crop_end = np.maximum(crop_end, max_coords + 1)
        used_atlas = False

        print(
            f"  Crop region: [{crop_start[0]}:{crop_end[0]}, {crop_start[1]}:{crop_end[1]}, {crop_start[2]}:{crop_end[2]}]")
        print(f"  Crop size: {crop_end - crop_start} voxels = {(crop_end - crop_start) * voxel_sizes} mm")

        # Crop both volumes
        synthseg_cropped = synthseg_data[
            crop_start[0]:crop_end[0],
            crop_start[1]:crop_end[1],
            crop_start[2]:crop_end[2]
        ]

        claustrum_cropped = claustrum_data[
            crop_start[0]:crop_end[0],
            crop_start[1]:crop_end[1],
            crop_start[2]:crop_end[2]
        ]

        # also crop the wm from cat12 segmentation
        gm_cropped = cat_gm_data[
            crop_start[0]:crop_end[0],
            crop_start[1]:crop_end[1],
            crop_start[2]:crop_end[2]
        ]
        wm_cropped = cat_wm_data[
            crop_start[0]:crop_end[0],
            crop_start[1]:crop_end[1],
            crop_start[2]:crop_end[2]
        ]

        print(f"  Cropped shape: {synthseg_cropped.shape}")

    # Enforce white matter boundary around claustrum
    # struct_element = generate_binary_structure(3, 1)  # 6-connectivity
    # claustrum_mask = claustrum_cropped > 0
    # claustrum_boundary = binary_dilation(claustrum_mask, structure=struct_element) & ~claustrum_mask
    struct_element = np.ones((3, 3, 3))
    claustrum_mask = claustrum_cropped > 0


    # Optional: Apply asymmetric ellipsoid erosion to create conservative validation labels
    if erosion:
        print(f"  Applying asymmetric ellipsoid erosion to claustrum mask...")
        # Asymmetric kernel: preserve dorsal (superior), erode ventral (inferior)
        kernel = create_asymmetric_claustrum_kernel(
            a=1.0,           # medial-lateral (left-right)
            b=1.5,           # anterior-posterior (front-back) - elongated claustrum shape
            c_dorsal=0.3,    # superior/dorsal - minimal erosion (preserve top)
            c_ventral=1.0    # inferior/ventral - more erosion (erode bottom)
        )
        claustrum_mask_eroded = binary_erosion(claustrum_mask, kernel)

        voxels_before = claustrum_mask.sum()
        voxels_after = claustrum_mask_eroded.sum()
        print(f"    Before erosion: {voxels_before} voxels")
        print(f"    After erosion:  {voxels_after} voxels")
        print(f"    Removed:        {voxels_before - voxels_after} voxels ({100*(voxels_before - voxels_after)/voxels_before:.1f}%)")
        print(f"    Kernel: dorsal erosion={0.3}, ventral erosion={1.0}")

        # Use eroded mask
        claustrum_mask = claustrum_mask_eroded

    claustrum_boundary = binary_dilation(claustrum_mask, structure=struct_element) & ~claustrum_mask
    # claustrum_boundary = claustrum_mask

    wm_label = 2 if hemisphere == 'lh' else 41
    gm_labels = (3, 12) if hemisphere == 'lh' else (42, 51)   # cortex (incl. insula), putamen
    shell_on_gm = claustrum_boundary & np.isin(synthseg_cropped, gm_labels)
    print(f"    [check] WM shell: {int(claustrum_boundary.sum())} voxels, of which {int(shell_on_gm.sum())} "
          f"are cortex/putamen (CAT12 WM <= {cat_wm_threshold}: {int((shell_on_gm & (wm_cropped <= cat_wm_threshold)).sum())})")

    # With CAT12: only let the shell overwrite cortex/putamen where CAT12 also says WM.
    # Shell voxels on other labels (WM, background, ...) are still set to WM.
    if prob == 'cat':
        keep_gm = shell_on_gm & ~(wm_cropped > cat_wm_threshold)
        claustrum_boundary = claustrum_boundary & ~keep_gm
        print(f"    WM shell restricted by CAT12: {int(keep_gm.sum())} cortex/putamen shell voxels left unchanged")

    print(f"  Setting {np.sum(claustrum_boundary)} boundary voxels to WM (label {wm_label})")
    synthseg_cropped[claustrum_boundary] = wm_label

    # Add claustrum labels
    claustrum_label = 138 if hemisphere == 'lh' else 139

    print(f"  Adding {np.sum(claustrum_mask)} claustrum voxels (label {claustrum_label})")
    synthseg_cropped[claustrum_mask] = claustrum_label

    # output_dir = base_dir / 'derivatives' / 'training_labels_native' / f'{modality}'
    output_dir = base_dir / 'derivatives' / 'training_labels_native' / 'TRAIN_CV'
    # mask WM using cat12
    if prob == 'cat':
        # Erode SynthSeg putamen/cortex: voxels where CAT12 WM probability exceeds
        # the threshold are overridden with the WM label
        if hemisphere == 'lh':
            cat_override_labels = {'putamen': 12, 'cortex': 3}
        else:
            cat_override_labels = {'putamen': 51, 'cortex': 42}

        cat_wm_positive = wm_cropped > cat_wm_threshold
        for name, label in cat_override_labels.items():
            relabel_mask = (synthseg_cropped == label) & cat_wm_positive & ~claustrum_mask
            n_relabeled = np.sum(relabel_mask)
            print(f"  CAT12 WM > {cat_wm_threshold}: relabeling {n_relabeled} {name} voxels "
                  f"(label {label}) to WM (label {wm_label})")
            synthseg_cropped[relabel_mask] = wm_label

        # wm_mask_target = (wm_cropped > 0.70) & (~claustrum_mask)
        # labels_being_replaced, counts = np.unique(synthseg_cropped[wm_mask_target], return_counts=True)

        # apply wm mask (cat12)
        # wm_binary = wm_cropped > 0.70
        # wm_to_update = wm_binary & ~claustrum_mask
        # synthseg_cropped[wm_to_update] = wm_label

        # Save at native resolution


        output_dir = base_dir / 'derivatives' / 'training_labels_native' / 'TRAIN_CV'

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        output_dir = Path(output_dir)

    # Create affine for output volume (Anchored to Claustrum)
    if skip_crop:
        new_affine = claustrum.affine.copy()
        output_file = output_dir / f'sub-{subject}_ses-{session_for_filename}_{modality}_{hemisphere}_training_label_fullFOV.nii.gz'
    else:
        new_affine = claustrum.affine.copy()
        new_affine[:3, 3] = claustrum.affine[:3, :3] @ crop_start + claustrum.affine[:3, 3]
        output_file = output_dir / f'sub-{subject}_ses-{session_for_filename}_{modality}_{hemisphere}_training_label.nii.gz'

    result = nib.Nifti1Image(synthseg_cropped.astype(np.int16), new_affine, claustrum.header)

    nib.save(result, output_file)

    print(f"  ✓ Saved: {output_file}")

    return output_file


# Test it
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('-sub', required = False)
    ap.add_argument('-ses', required=False)
    ap.add_argument('-hemi', required=False)
    ap.add_argument('-overlay', action="store_true", required=False)
    ap.add_argument('-mod', default='T1_CONTROL', required=False)
    ap.add_argument('-prob', default=None, required=False)
    ap.add_argument('-plane', default=None, required=False)
    ap.add_argument('-insula_radius', type=float, default=10.0, required=False,
                    help='With -overlay -prob cat: cortex within this many mm of the claustrum is filtered as insula')
    ap.add_argument('-reverse_resample', action="store_true", required=False)
    args = ap.parse_args()
    # Specific subject list: (subject_id, session)
    subjects = [
        #('7497', '2'),
        #('7360', '2')
        ('6351', '4')
        ]

    successes = []
    failures = []

    # sub-7907 uses manual labels from claustrum_manual_labels/T1_VCFS
    base_dir = Path('/Volumes/VCSF_GROUP/DATA_inProgress/Aaron/7T')
    manual_label_subjects = {
        '4488': base_dir / 'derivatives' / 'claustrum_manual_labels' / 'T2',
    }

    '''
    elif args.prob == 'cat':
        result = prepare_training_labels_native_resolution(
            subject=args.sub,
            session=args.ses,
            hemisphere=args.hemi,
            mod=args.mod,
            prob=args.prob,
            plane='cor',
            skip_crop=True,
            smooth_labels=True,
            erosion=False,
            smooth_sigma=5.0
        )
        if result:
            successes.append(f"sub-{args.sub}_ses-{args.ses}_{args.hemi}")
        else:
            failures.append(f"sub-{args.sub}_ses-{args.ses}_{args.hemi} (returned None)")
    '''

    for subject, session in subjects:
        for mod in ['T1_CONTROL', 'T2']:
            if mod == 'T1_CONTROL':
                for hemisphere in ['lh', 'rh']:
                    if args.overlay:
                        label = overlay_claustrum_only(subject, session, hemisphere, mod, prob=args.prob,
                                                       insula_radius_mm=args.insula_radius)
                        if label:
                            successes.append(f"overlay sub-{subject}_ses-{session}_{mod}_{hemisphere}")
                        else:
                            failures.append(f"overlay sub-{subject}_ses-{session}_{mod}_{hemisphere}")
                    else:
                        result = prepare_training_labels_native_resolution(
                            subject=subject,
                            session=session,
                            hemisphere=hemisphere,
                            mod=mod,
                            plane=None,
                            skip_crop=False,
                            smooth_labels=False,
                            erosion=False,
                            smooth_sigma=5.0,
                            prob=args.prob
                        )
                        if result:
                            successes.append(f"sub-{subject}_ses-{session}_{hemisphere}")
                        else:
                            failures.append(f"sub-{subject}_ses-{session}_{hemisphere} (returned None)")
            else:
                for plane in ['cor', 'tra']:
                    for hemisphere in ['lh', 'rh']:
                        if args.overlay:
                            label = overlay_claustrum_only(subject, session, hemisphere, mod, plane)
                            if label:
                                successes.append(f"overlay sub-{subject}_ses-{session}_{mod}-{plane}_{hemisphere}")
                            else:
                                failures.append(f"overlay sub-{subject}_ses-{session}_{mod}-{plane}_{hemisphere}")
                        else:
                            result = prepare_training_labels_native_resolution(
                            subject=subject,
                            session=session,
                            hemisphere=hemisphere,
                            mod=mod,
                            plane=plane,
                            skip_crop=False,
                            smooth_labels=False,
                            erosion=False,
                            smooth_sigma=5.0,
                            prob=args.prob
                        )
                            if result:
                                successes.append(f"sub-{subject}_ses-{session}_{hemisphere}")
                            else:
                                failures.append(f"sub-{subject}_ses-{session}_{hemisphere} (returned None)")

        print(successes)
        print(failures)
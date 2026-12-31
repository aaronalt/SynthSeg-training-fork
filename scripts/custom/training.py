"""
SynthSeg training script for claustrum segmentation
#######
compare with: res.params.0.86x1.1x0.86.batchNorm
"""

import os
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
import tensorflow as tf
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import datetime
import re
import json
import numpy as np
from pathlib import Path
from create_train_test_split_stratified import create_train_test_split, extract_test_from_validation
from training_feature_extraction import training
from SynthSeg.estimate_priors import build_intensity_stats
# === DATA SETUP ===
import shutil
from ext.lab2im import utils as lab2im_utils

# Enable TF32 for Ampere Tensor Cores (A30)
tf.config.experimental.enable_tensor_float_32_execution(True)

# set random seed
seed = 103
tf.keras.utils.set_random_seed(seed)

# === CONFIGURATION ===

# Subjects to exclude from training (poor labels)
EXCLUDE_SUBJECTS = []  # Add any bad subjects here
VERBOSE = False
version = 'res.params.random'

# Optional command-line overrides (used by cv_run_folds.py for cross-validation).
# With no arguments, this script behaves exactly as before.
import argparse
_cli = argparse.ArgumentParser()
_cli.add_argument('--train_dir', default=None, help='override TRAIN (e.g. CV fold_XX/train)')
_cli.add_argument('--val_dir', default=None, help='override VAL (e.g. CV fold_XX/val)')
_cli.add_argument('--model_dir', default=None, help='override the output model directory')
_cli.add_argument('--dice_epochs', type=int, default=None, help='override dice_epochs')
_cli.add_argument('--no_early_stopping', action='store_true', help='train for all dice_epochs')
_cli.add_argument('--lr_schedule', choices=['plateau', 'poly'], default='plateau',
                  help='plateau (default, previous behaviour) or poly (0.9, fixed in advance)')
_cli.add_argument('--no_pretrained', action='store_true',
                  help='random initialisation instead of the Mauri weights (ablation); everything else unchanged')
_args = _cli.parse_args()
os.environ['LR_SCHEDULE'] = _args.lr_schedule
if _args.no_early_stopping:
    os.environ['EARLY_STOPPING'] = '0'

# Experiment setup
experiment_name = f"experiment_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{version}"
path_model_dir = _args.model_dir or os.path.join('./models/test', experiment_name)
os.makedirs(path_model_dir, exist_ok=True)
log_dir = os.path.join(path_model_dir, 'logs')
os.makedirs(log_dir, exist_ok=True)

# Train, val, test sets
TRAIN = Path(_args.train_dir or '/home/althause/data/TRAIN_2')
VAL = Path(_args.val_dir or '/home/althause/data/VAL_2')
TEST = Path('/home/althause/data/TEST_2')
train_subjects = sorted(TRAIN.iterdir())
val_subjects = sorted(VAL.iterdir())
test_subjects = sorted(TEST.iterdir())
# Save split info
split_summary = {
    'experiment': experiment_name,
    'version': version,
    'train_subjects': sorted(train_subjects),
    'val_subjects': sorted(val_subjects),
    'test_subjects': sorted(test_subjects),
}


if VERBOSE:
    print("\n" + "="*70)
    print("TRAINING CONFIGURATION SUMMARY")
    print("="*70)
    print(f"Training: {count(train_subjects)} files")
    print(train_subjects)
    print(f"Validation subjects: {count(val_subjects)}")
    print(val_subjects)
    print(f"Test subjects: {count(test_subjects)}")
    print(test_subjects)
    print("="*70 + "\n")

# === MODEL PARAMETERS ===
# Pre-trained model
path_checkpoint = '/home/althause/data/weights/mauri_unet_weights_keras_finetune.h5'
if _args.no_pretrained:
    path_checkpoint = None  # recorded as "checkpoint": null in training_params.json
    print('--no_pretrained: training from random initialisation (no pretrained weights loaded)')
batchsize = 1

# Architecture parameters
n_levels = 5
nb_conv_per_level = 2
conv_size = 3
unet_feat_count = 24
activation = 'elu'
feat_multiplier = 2

# Training parameters
lr = 1e-3
wl2_epochs = 0  # 0 to Skip warmup - using pretrained weights
dice_epochs = 200
if _args.dice_epochs is not None:
    dice_epochs = _args.dice_epochs
steps_per_epoch = 1000
validation_steps = 80

# Generation and segmentation labels
path_generation_labels = np.array([0, 14, 15, 16, 24,
                                   2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 17, 18, 26, 28, 138,
                                   41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60, 139])
n_neutral_labels = 5
path_segmentation_labels = np.array([0, 0, 0, 0, 0,
                                   2, 3, 0, 0, 0, 0, 0, 0, 12, 0, 0, 18, 0, 0, 138,
                                   41, 42, 0, 0, 0, 0, 0, 0, 51, 0, 0, 54, 0, 0, 139])

# Label weights for Dice loss (Claustrum=1, others=0)
output_labels = np.unique(path_segmentation_labels)
label_weights = np.ones(len(output_labels))
for lbl in [138, 139]:
    label_weights[output_labels == lbl] = 10.0

# Weight of the HD95 boundary loss added to the soft Dice loss (0 = Dice only)
hd95_weight = 0

# Shape and resolution
target_res = 0.50
output_shape = 192
n_channels = 1

# GMM sampling
prior_distributions = 'normal'
path_generation_classes = np.array([0, 1, 2, 3, 4,
                                    5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
                                    5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18])

# Spatial deformation parameters
flipping = True
scaling_bounds = 0.2
rotation_bounds = 15
shearing_bounds = 0.015
translation_bounds = 15
nonlin_std = 2.0
bias_field_std = 0.3
noise_std = 30

# Acquisition resolution parameters
randomise_res = True
max_res_iso = 1.2
max_res_aniso = 1.2
data_res = None # [0.8594, 1.1, 0.8594]
thickness = None # [0.8594, 1.1, 0.8594]

# Load intensity priors
path_mri = '/home/althause/data/intensity_estimation/images'
path_training_labels = '/home/althause/data/intensity_estimation/labels'
'''
means, stds = build_intensity_stats(path_mri, path_training_labels, path_mri,
                                    estimation_labels=path_generation_labels,
                                    estimation_classes=path_generation_classes
                                    )
'''
means = np.load(os.path.join(path_mri, 'prior_means.npy'))
stds = np.load(os.path.join(path_mri, 'prior_stds.npy'))
path_mri = '/home/althause/data/intensity_estimation/images'
means = np.load(os.path.join(path_mri, 'prior_means.npy'))
stds = np.load(os.path.join(path_mri, 'prior_stds.npy'))

# === START TRAINING ===
skip_pretrain = False
training(TRAIN,
         path_model_dir,
         generation_labels=path_generation_labels,
         segmentation_labels=path_segmentation_labels,
         n_neutral_labels=n_neutral_labels,
         batchsize=batchsize,
         n_channels=n_channels,
         target_res=target_res,
         output_shape=output_shape,
         prior_distributions=prior_distributions,
         generation_classes=path_generation_classes,
         flipping=flipping,
         scaling_bounds=scaling_bounds,
         rotation_bounds=rotation_bounds,
         shearing_bounds=shearing_bounds,
         translation_bounds=translation_bounds,
         nonlin_std=nonlin_std,
         randomise_res=randomise_res,
         bias_field_std=bias_field_std,
         noise_std=noise_std,
         n_levels=n_levels,
         nb_conv_per_level=nb_conv_per_level,
         conv_size=conv_size,
         unet_feat_count=unet_feat_count,
         feat_multiplier=feat_multiplier,
         activation=activation,
         lr=lr,
         wl2_epochs=wl2_epochs,
         dice_epochs=dice_epochs,
         steps_per_epoch=steps_per_epoch,
         validation_steps=validation_steps,
         checkpoint=path_checkpoint,
         val_path=VAL,
         skip_pretrain=skip_pretrain,
         finetune=False,
         subjects_prob=None,
         val_subjects_prob=None,
         data_res=data_res,
         thickness=thickness,
         max_res_iso=max_res_iso,
         max_res_aniso=max_res_aniso,
         prior_means=means,
         prior_stds=stds,
         label_weights=label_weights,
         hd95_weight=hd95_weight,
         metric_type=['dice', 'ce'],      # 'dice', ['dice','moment'], ['dice','ce']
         loss_weights=[1.0, 1.0]          # e.g. CE:[1.0, 0.1]
         )

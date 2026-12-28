#!/usr/bin/env bash
# Step 5 of the CV plan: test every finished fold model on the fixed 3T test set.
# Runs scripts/custom/prediction.py once per fold (same code as your normal predictions).
# Folds without a DONE file (still training) are skipped; folds already evaluated
# (metrics.csv exists) are skipped too, so you can rerun this as more folds finish.
#
# Usage (from the repository root):
#   GPU=3 bash scripts/custom/cv_predict_folds.sh
#   GPU=3 MODEL_FILE=dice_finetune_best.h5 bash scripts/custom/cv_predict_folds.sh

CV_DIR=${CV_DIR:-/home/althause/data/CV_5FOLD}
MODEL_FILE=${MODEL_FILE:-dice_finetune_best.h5}
IMAGES=${IMAGES:-/home/althause/data/TEST_2}
SEG_ROOT=${SEG_ROOT:-/home/althause/data/seg}
GPU=${GPU:-0}

for fold_dir in "$CV_DIR"/models/fold_*; do
    fold=$(basename "$fold_dir")
    [[ "$fold" =~ ^fold_[0-9]+$ ]] || continue   # skip e.g. fold_00_smoketest
    out="$SEG_ROOT/$fold/${MODEL_FILE%.h5}"
    if [ ! -f "$fold_dir/DONE" ]; then
        echo "$fold: not finished training, skipping"; continue
    fi
    if [ -f "$out/metrics.csv" ]; then
        echo "$fold: already evaluated ($out/metrics.csv), skipping"; continue
    fi
    echo "$fold: predicting with $MODEL_FILE  (log: $out.log)"
    mkdir -p "$(dirname "$out")"
    CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 python scripts/custom/prediction.py \
        --model_dir "$fold_dir" --model_file "$MODEL_FILE" --images "$IMAGES" \
        > "$out.log" 2>&1 \
        && echo "$fold: done" || echo "$fold: FAILED, see $out.log"
done

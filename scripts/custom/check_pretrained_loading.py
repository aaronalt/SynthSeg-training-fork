"""
Check which layers of the claustrum UNet are actually initialised from a pretrained checkpoint.

Training (scripts/custom/training_feature_extraction.py) loads the pretrained weights with
    unet_model.load_weights(checkpoint, by_name=True, skip_mismatch=True)
which SILENTLY skips every layer whose name is not in the file or whose weight shapes differ.
This script builds the same UNet, loads the checkpoint in exactly the same way, and reports for every
layer with weights whether it was loaded, skipped because of a shape mismatch, or skipped because the
file has no layer of that name. Each "loaded" layer is confirmed by comparing its weights to the file.

Usage (from the repository root, on the cluster):
    python scripts/custom/check_pretrained_loading.py \
        --params /home/althause/data/models/final_7T_poly100/training_params.json
    # optional: --checkpoint other_weights.h5   (default: 'checkpoint' in training_params.json)
    #           --csv layer_loading_report.csv  (default: next to training_params.json)
"""

import os
import sys
import csv
import json
import argparse
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import h5py
import numpy as np

from ext.neuron import models as nrn_models


def read_h5_weights(path):
    """{layer name: [weight arrays]} from a Keras HDF5 file (weights-only or full model)."""
    with h5py.File(path, 'r') as f:
        group = f['model_weights'] if 'model_weights' in f else f
        if 'layer_names' not in group.attrs:
            raise ValueError('{} does not look like a Keras HDF5 weights file (top-level keys: {})'.format(
                path, list(f.keys())))
        weights = {}
        for layer_name in group.attrs['layer_names']:
            layer_name = layer_name.decode() if isinstance(layer_name, bytes) else layer_name
            layer_group = group[layer_name]
            names = [n.decode() if isinstance(n, bytes) else n for n in layer_group.attrs.get('weight_names', [])]
            if names:
                weights[layer_name] = [np.array(layer_group[n]) for n in names]
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--params', required=True, help='training_params.json of the experiment to check')
    parser.add_argument('--checkpoint', default=None, help='pretrained weights (default: from --params)')
    parser.add_argument('--csv', default=None, help='where to save the per-layer report')
    args = parser.parse_args()

    with open(args.params) as f:
        params = json.load(f)
    checkpoint = args.checkpoint or params.get('checkpoint')
    if not checkpoint:
        raise ValueError('No checkpoint in {}; pass --checkpoint'.format(args.params))
    path_csv = args.csv or os.path.join(os.path.dirname(os.path.abspath(args.params)), 'layer_loading_report.csv')

    # same network as in training: number of outputs = number of unique segmentation labels
    n_labels = len(np.unique(params['segmentation_labels']))
    print('Checkpoint: {}'.format(checkpoint))
    print('Building UNet with {} output labels {}'.format(n_labels, np.unique(params['segmentation_labels']).tolist()))
    net = nrn_models.unet(nb_features=params.get('unet_feat_count', 24),
                          input_shape=[None, None, None, params.get('n_channels', 1)],
                          nb_levels=params.get('n_levels', 5),
                          conv_size=params.get('conv_size', 3),
                          nb_labels=n_labels,
                          feat_mult=params.get('feat_multiplier', 2),
                          activation=params.get('activation', 'elu'),
                          nb_conv_per_level=params.get('nb_conv_per_level', 2),
                          batch_norm=-1,
                          name='unet')

    file_weights = read_h5_weights(checkpoint)
    before = {layer.name: [w.copy() for w in layer.get_weights()] for layer in net.layers if layer.get_weights()}

    # load exactly as training does
    net.load_weights(checkpoint, by_name=True, skip_mismatch=True)

    rows = []
    for layer in net.layers:
        weights = layer.get_weights()
        if not weights:
            continue
        model_shapes = [tuple(w.shape) for w in weights]
        n_params = int(sum(w.size for w in weights))
        if layer.name not in file_weights:
            status, file_shapes = 'NOT IN FILE (random init)', ''
        else:
            file_shapes = [tuple(w.shape) for w in file_weights[layer.name]]
            if file_shapes != model_shapes:
                status = 'SHAPE MISMATCH (random init)'
            elif all(np.allclose(a, b) for a, b in zip(weights, file_weights[layer.name])):
                status = 'loaded'
            else:
                status = 'NAME AND SHAPE MATCH BUT NOT LOADED'
        changed = any(not np.array_equal(a, b) for a, b in zip(weights, before[layer.name]))
        rows.append({'layer': layer.name, 'type': type(layer).__name__, 'status': status,
                     'model_shapes': model_shapes, 'file_shapes': file_shapes, 'n_params': n_params,
                     'changed_by_loading': changed})

    model_names = {r['layer'] for r in rows}
    unused = sorted(set(file_weights) - model_names)

    # report
    width = max(len(r['layer']) for r in rows)
    print('\n{:<{w}}  {:<22}  {:>9}  {}'.format('layer', 'type', 'params', 'status', w=width))
    for r in rows:
        print('{:<{w}}  {:<22}  {:>9}  {}{}'.format(
            r['layer'], r['type'], r['n_params'], r['status'],
            '' if r['status'] == 'loaded' else '   model {} vs file {}'.format(r['model_shapes'], r['file_shapes'] or '-'),
            w=width))

    total = sum(r['n_params'] for r in rows)
    loaded = sum(r['n_params'] for r in rows if r['status'] == 'loaded')
    n_loaded = sum(r['status'] == 'loaded' for r in rows)
    print('\nSUMMARY')
    print('  layers with weights in the model: {}'.format(len(rows)))
    print('  loaded from checkpoint:           {} layers, {:.1f}% of parameters'.format(n_loaded, 100 * loaded / total))
    for status in sorted({r['status'] for r in rows} - {'loaded'}):
        bad = [r['layer'] for r in rows if r['status'] == status]
        print('  {}: {} layer(s): {}'.format(status, len(bad), ', '.join(bad)))
    if unused:
        print('  layers in the file that the model does not use: {}'.format(', '.join(unused)))

    # train_model() then calls load_weights(checkpoint, by_name=True) WITHOUT skip_mismatch: check whether that
    # would raise, which tells whether any shape mismatch exists among layers with matching names
    try:
        net.load_weights(checkpoint, by_name=True)
        print('  second load without skip_mismatch (as in train_model): OK')
    except ValueError as error:
        print('  second load without skip_mismatch (as in train_model) would FAIL: {}'.format(str(error)[:200]))

    with open(path_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print('\nPer-layer report saved to {}'.format(path_csv))


if __name__ == '__main__':
    main()

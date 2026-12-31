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


def _decode(value):
    return value.decode() if isinstance(value, bytes) else value


def read_h5_weights(path):
    """Read every weight array in the file, whatever its layout.
    Returns ({layer name: [weight arrays]}, keras_standard), where keras_standard tells whether the file has the
    top-level 'layer_names' attribute that Keras needs to load weights by name. Group names written as
    '<layer>_<layer>' (as save_model_weights.py does) are mapped back to '<layer>'."""
    weights = {}
    with h5py.File(path, 'r') as f:
        group = f['model_weights'] if 'model_weights' in f else f
        keras_standard = 'layer_names' in group.attrs
        layer_keys = [_decode(n) for n in group.attrs['layer_names']] if keras_standard else list(group.keys())
        for key in layer_keys:
            arrays = []
            group[key].visititems(lambda name, obj: arrays.append(np.array(obj)) if isinstance(obj, h5py.Dataset) else None)
            if not arrays:
                continue
            half = (len(key) - 1) // 2
            layer_name = key[:half] if len(key) % 2 == 1 and key[:half] == key[half + 1:] and key[half] == '_' else key
            weights[layer_name] = arrays
    return weights, keras_standard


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

    file_weights, keras_standard = read_h5_weights(checkpoint)
    print('File has the Keras "layer_names" attribute needed for loading by name: {}'.format(
        'yes' if keras_standard else 'NO'))
    before = {layer.name: [w.copy() for w in layer.get_weights()] for layer in net.layers if layer.get_weights()}

    # load exactly as training does
    try:
        net.load_weights(checkpoint, by_name=True, skip_mismatch=True)
    except ValueError as error:
        print('\n>>> load_weights(by_name=True, skip_mismatch=True) CRASHED, so training would crash too: {}'.format(error))
        print('    Keras 2.15 cannot skip a Conv3D layer whose shape differs; remove that layer from the file '
              '(convert_mauri_weights.py --output does this).')
        sys.exit(1)

    # judge each layer by what actually happened to its weights, not by names
    rows = []
    for layer in net.layers:
        weights = layer.get_weights()
        if not weights:
            continue
        model_shapes = [tuple(w.shape) for w in weights]
        n_params = int(sum(w.size for w in weights))
        changed = any(not np.array_equal(a, b) for a, b in zip(weights, before[layer.name]))
        in_file = file_weights.get(layer.name)
        file_shapes = sorted(tuple(a.shape) for a in in_file) if in_file is not None else ''
        if changed:
            matches_file = in_file is not None and all(any(a.shape == b.shape and np.allclose(a, b) for b in in_file)
                                                       for a in weights)
            status = 'loaded' if matches_file else 'CHANGED BUT DIFFERENT FROM FILE'
        elif in_file is None:
            status = 'NOT LOADED (random init): no such layer in file'
        elif file_shapes != sorted(model_shapes):
            status = 'NOT LOADED (random init): shape mismatch'
        else:
            status = 'NOT LOADED (random init): layer is in file but Keras did not load it'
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
    if n_loaded == 0:
        print('\n  >>> NO layer was loaded: training with this checkpoint started from random initialisation. <<<')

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

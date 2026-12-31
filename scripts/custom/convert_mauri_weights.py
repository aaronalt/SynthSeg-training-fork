"""
Convert the hand-made Mauri weights file into a real Keras weights file that load_weights(by_name=True) can read.

Why: save_model_weights.py wrote mauri_unet_weights.h5 without the top-level 'layer_names' attribute and with
doubled group names ('unet_conv_downarm_0_0_unet_conv_downarm_0_0'). Keras then finds no layers and silently loads
nothing, so every training run "initialised from Mauri" actually started from random weights
(confirmed with scripts/custom/check_pretrained_loading.py).

What this script does:
  1. reads every weight array from the old file, by layer and by weight type (kernel, bias, gamma, beta,
     moving_mean, moving_variance), so the order in which the arrays were stored does not matter;
  2. builds the same UNet with Mauri's number of output labels and assigns each array to the weight of the same
     layer and type, failing on any missing layer, missing weight or shape mismatch;
  3. saves it with Keras's own save_weights (HDF5), which writes the format load_weights(by_name=True) expects:
       --output_full: the complete Mauri model (all layers, Mauri's label count), e.g. to run Mauri's network;
       --output:      the same without the output layer 'unet_likelihood', for fine-tuning. Our network has a
                      different number of labels, and Keras 2.15 crashes on load_weights(by_name=True,
                      skip_mismatch=True) when a Conv3D kernel shape differs, so the output layer must not be in
                      the file. It then stays randomly initialised in training, as intended.
  4. verifies the result: (a) the full file reloaded into a fresh Mauri-sized network equals the original arrays;
     (b) the fine-tuning file loaded as training does (our label count, by_name=True, skip_mismatch=True)
     initialises every layer except the output layer from Mauri.

Usage (on the cluster, from the repository root):
    python scripts/custom/convert_mauri_weights.py \
        --input /home/althause/data/weights/mauri_unet_weights.h5 \
        --output /home/althause/data/weights/mauri_unet_weights_keras_finetune.h5 \
        --output_full /home/althause/data/weights/mauri_unet_weights_keras_full.h5 \
        --params /home/althause/data/models/final_7T_poly100/training_params.json
Then point path_checkpoint in scripts/custom/training.py to the --output file.
"""

import os
import sys
import argparse
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import json
import h5py
import numpy as np

from ext.neuron import models as nrn_models


def read_old_file(path):
    """{layer name: {weight type: array}} from the file written by save_model_weights.py."""
    layers = {}
    with h5py.File(path, 'r') as f:
        for key in f.keys():
            half = (len(key) - 1) // 2
            undoubled = len(key) % 2 == 1 and key[half] == '_' and key[:half] == key[half + 1:]
            layer_name = key[:half] if undoubled else key
            if layer_name in layers:
                raise ValueError('Layer {} appears twice in {}'.format(layer_name, path))
            layers[layer_name] = {name: np.array(dataset) for name, dataset in f[key].items()
                                  if isinstance(dataset, h5py.Dataset)}
    return layers


def weight_type(variable):
    """'unet_conv_downarm_0_0/kernel:0' -> 'kernel'"""
    return variable.name.split('/')[-1].split(':')[0]


def build_unet(n_labels, arch):
    return nrn_models.unet(nb_features=arch['unet_feat_count'],
                           input_shape=[None, None, None, arch['n_channels']],
                           nb_levels=arch['n_levels'],
                           conv_size=arch['conv_size'],
                           nb_labels=n_labels,
                           feat_mult=arch['feat_multiplier'],
                           activation=arch['activation'],
                           nb_conv_per_level=arch['nb_conv_per_level'],
                           batch_norm=-1,
                           name='unet')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', required=True, help='old weights file written by save_model_weights.py')
    parser.add_argument('--output', required=True, help='Keras weights file for fine-tuning, no output layer (.h5)')
    parser.add_argument('--output_full', required=True, help='Keras weights file of the complete Mauri model (.h5)')
    parser.add_argument('--params', default=None,
                        help='training_params.json: architecture and our label count for the final check '
                             '(default: the architecture of scripts/custom/training.py and 11 labels)')
    args = parser.parse_args()
    paths = [os.path.abspath(p) for p in (args.input, args.output, args.output_full)]
    if len(set(paths)) != 3:
        raise ValueError('--input, --output and --output_full must be three different files; the old file is kept')
    if not (args.output.endswith('.h5') and args.output_full.endswith('.h5')):
        raise ValueError('--output and --output_full must end in .h5 so Keras writes the HDF5 format')

    arch = {'unet_feat_count': 24, 'n_levels': 5, 'conv_size': 3, 'feat_multiplier': 2, 'activation': 'elu',
            'nb_conv_per_level': 2, 'n_channels': 1}
    n_labels_ours = 11
    if args.params:
        with open(args.params) as f:
            params = json.load(f)
        arch = {k: params.get(k, v) for k, v in arch.items()}
        n_labels_ours = len(np.unique(params['segmentation_labels']))

    # 1. read
    old = read_old_file(args.input)
    if 'unet_likelihood' not in old or 'kernel' not in old['unet_likelihood']:
        raise ValueError('No unet_likelihood/kernel in {}; layers found: {}'.format(args.input, sorted(old)))
    n_labels_mauri = old['unet_likelihood']['kernel'].shape[-1]
    print('Read {} layers from {}; Mauri model has {} output labels'.format(len(old), args.input, n_labels_mauri))

    # 2. build the Mauri-sized UNet and assign every weight by layer name and weight type
    net = build_unet(n_labels_mauri, arch)
    assigned = set()
    for layer in net.layers:
        if not layer.weights:
            continue
        if layer.name not in old:
            raise ValueError('Layer {} of the network is missing from {}'.format(layer.name, args.input))
        new_values = []
        for variable in layer.weights:
            kind = weight_type(variable)
            if kind not in old[layer.name]:
                raise ValueError('{}: no "{}" weight in the file (has {})'.format(
                    layer.name, kind, sorted(old[layer.name])))
            value = old[layer.name][kind]
            if tuple(value.shape) != tuple(variable.shape):
                raise ValueError('{}/{}: file shape {} vs network shape {}. Check the architecture settings.'.format(
                    layer.name, kind, value.shape, tuple(variable.shape)))
            new_values.append(value)
        unused_kinds = set(old[layer.name]) - {weight_type(v) for v in layer.weights}
        if unused_kinds:
            raise ValueError('{}: file has weights the network does not use: {}'.format(layer.name, unused_kinds))
        layer.set_weights(new_values)
        assigned.add(layer.name)
    unused_layers = set(old) - assigned
    if unused_layers:
        raise ValueError('Layers in the file that the network does not have: {}'.format(sorted(unused_layers)))
    print('Assigned all weights of {} layers'.format(len(assigned)))

    # 3. save in Keras format: the full model, then a copy without the output layer for fine-tuning
    net.save_weights(args.output_full)
    print('Saved complete Mauri model ({} labels): {}'.format(n_labels_mauri, args.output_full))
    net.save_weights(args.output)
    with h5py.File(args.output, 'a') as f:
        del f['unet_likelihood']
        f.attrs['layer_names'] = [n for n in f.attrs['layer_names']
                                  if (n.decode() if isinstance(n, bytes) else n) != 'unet_likelihood']
    print('Saved fine-tuning weights (without unet_likelihood): {}'.format(args.output))

    # 4a. reload the full file into a fresh Mauri-sized network: every weight must equal the original arrays
    check = build_unet(n_labels_mauri, arch)
    check.load_weights(args.output_full, by_name=True)
    for layer in check.layers:
        for variable, value in zip(layer.weights, layer.get_weights()):
            if not np.array_equal(value, old[layer.name][weight_type(variable)]):
                raise RuntimeError('Reload check failed for {}'.format(variable.name))
    print('Check 1 passed: reloaded weights are identical to the original arrays ({} layers)'.format(len(assigned)))

    # 4b. load the fine-tuning file as training does: our label count, by_name=True, skip_mismatch=True,
    #     then again without skip_mismatch, as train_model() does
    ours = build_unet(n_labels_ours, arch)
    before = {layer.name: [w.copy() for w in layer.get_weights()] for layer in ours.layers if layer.weights}
    ours.load_weights(args.output, by_name=True, skip_mismatch=True)
    ours.load_weights(args.output, by_name=True)
    loaded, not_loaded = [], []
    for layer in ours.layers:
        if not layer.weights:
            continue
        values = layer.get_weights()
        is_loaded = all(np.array_equal(v, old[layer.name][weight_type(var)])
                        for var, v in zip(layer.weights, values)
                        if tuple(var.shape) == old[layer.name][weight_type(var)].shape) and \
            any(not np.array_equal(a, b) for a, b in zip(values, before[layer.name]))
        (loaded if is_loaded else not_loaded).append(layer.name)
    print('Check 2 (as in training, {} labels): {} layers loaded from Mauri, not loaded: {}'.format(
        n_labels_ours, len(loaded), not_loaded or 'none'))
    if not_loaded != ['unet_likelihood']:
        raise RuntimeError('Expected only unet_likelihood to stay randomly initialised, got {}'.format(not_loaded))
    print('\nDone. In scripts/custom/training.py set:\n    path_checkpoint = {!r}'.format(args.output))


if __name__ == '__main__':
    main()

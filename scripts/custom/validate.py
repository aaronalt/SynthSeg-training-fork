"""
If you use this code, please cite one of the SynthSeg papers:
https://github.com/BBillot/SynthSeg/blob/master/bibtex.bib

Copyright 2020 Benjamin Billot

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
compliance with the License. You may obtain a copy of the License at
https://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software distributed under the License is
distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
implied. See the License for the specific language governing permissions and limitations under the
License.
"""


# python imports
import sys
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' # Cleans up logs
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
os.environ['KERAS_BACKEND'] = 'tensorflow'
import re
import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.python.summary.summary_iterator import summary_iterator

# project imports
from SynthSeg.predict import predict

# third-party imports
from ext.lab2im import utils


def validate_training(image_dir,
                      gt_dir,
                      models_dir,
                      validation_main_dir,
                      labels_segmentation,
                      n_neutral_labels=None,
                      evaluation_labels=None,
                      step_eval=1,
                      min_pad=None,
                      cropping=None,
                      target_res=1.,
                      gradients=False,
                      flip=False,
                      topology_classes=None,
                      sigma_smoothing=0,
                      keep_biggest_component=False,
                      n_levels=5,
                      nb_conv_per_level=2,
                      conv_size=3,
                      unet_feat_count=24,
                      feat_multiplier=2,
                      activation='elu',
                      recompute=False):
    """This function validates models saved at different epochs of the same training.
    All models are assumed to be in the same folder.
    The results of each model are saved in a subfolder in validation_main_dir.
    :param image_dir: path of the folder with validation images.
    :param gt_dir: path of the folder with ground truth label maps.
    These are matched to the validation images by sorting order.
    :param models_dir: path of the folder with the models to validate.
    :param validation_main_dir: path of the folder where all the models validation subfolders will be saved.
    :param labels_segmentation: path of the numpy array containing all the segmentation labels used during training.
    :param n_neutral_labels: (optional) value of n_neutral_labels used during training. Used only if flip is True.
    :param evaluation_labels: (optional) label values to validate on. Must be a subset of the segmentation labels.
    Can be a sequence, a 1d numpy array, or the path to a numpy 1d array. Default is the same as segmentation_label_list
    :param step_eval: (optional) If step_eval > 1 skips models when validating, by validating on models step_eval apart.
    :param cropping: (optional) whether to crop the input to smaller size while being run through the network.
    The result is then given in the original image space. Can be an int, a sequence, or a 1d numpy array.
    :param target_res: (optional) target resolution at which the network operates (and thus resolution of the output
    segmentations). This must match the resolution of the training data ! target_res is used to automatically resampled
    the images with resolutions outside [target_res-0.05, target_res+0.05].
    Can be a sequence, a 1d numpy array. Set to None to disable the automatic resampling. Default is 1mm.
    :param flip: (optional) whether to perform test-time augmentation, where the input image is segmented along with
    a right/left flipped version on it. If set to True (default), be careful because this requires more memory.
    :param topology_classes: List of classes corresponding to all segmentation labels, in order to group them into
    classes, for each of which we will operate a smooth version of biggest connected component.
    Can be a sequence, a 1d numpy array, or the path to a numpy 1d array in the same order as segmentation_label_list.
    Default is None, where no topological analysis is performed.
    :param sigma_smoothing: (optional) If not None, the posteriors are smoothed with a gaussian kernel of the specified
    standard deviation.
    :param keep_biggest_component: (optional) whether to only keep the biggest component in the predicted segmentation.
    This is applied independently of topology_classes, and it is applied to the whole segmentation
    :param n_levels: (optional) number of level for the Unet. Default is 5.
    :param nb_conv_per_level: (optional) number of convolutional layers per level. Default is 2.
    :param conv_size: (optional) size of the convolution kernels. Default is 2.
    :param unet_feat_count: (optional) number of feature maps for the first level. Default is 24.
    :param feat_multiplier: (optional) multiply the number of feature by this number at each new level. Default is 1.
    :param activation: (optional) activation function. Can be 'elu', 'relu'.
    :param recompute: (optional) whether to recompute result files even if they already exist."""

    # create result folder
    utils.mkdir(validation_main_dir)

    # loop over models
    list_models = utils.list_files(models_dir, expr=['.h5'], cond_type='and')[::step_eval]
    print('Found {} model checkpoint(s) in {}'.format(len(list_models), models_dir))
    if not list_models:
        raise FileNotFoundError('No .h5 model checkpoints found in {}'.format(models_dir))
    # list_models = [p for p in list_models if int(os.path.basename(p)[-6:-3]) % 10 == 0]
    loop_info = utils.LoopInfo(len(list_models), 1, 'validating', True)
    for model_idx, path_model in enumerate(list_models):

        # build names and create folders
        model_val_dir = os.path.join(validation_main_dir, os.path.basename(path_model).replace('.h5', ''))
        dice_path = os.path.join(model_val_dir, 'dice.npy')
        utils.mkdir(model_val_dir)

        if (not os.path.isfile(dice_path)) | recompute:
            loop_info.update(model_idx)
            predict(path_images=image_dir,
                    path_segmentations=model_val_dir,
                    path_model=path_model,
                    labels_segmentation=labels_segmentation,
                    n_neutral_labels=n_neutral_labels,
                    min_pad=min_pad,
                    cropping=cropping,
                    target_res=target_res,
                    gradients=gradients,
                    flip=flip,
                    topology_classes=topology_classes,
                    sigma_smoothing=sigma_smoothing,
                    keep_biggest_component=keep_biggest_component,
                    n_levels=n_levels,
                    nb_conv_per_level=nb_conv_per_level,
                    conv_size=conv_size,
                    unet_feat_count=unet_feat_count,
                    feat_multiplier=feat_multiplier,
                    activation=activation,
                    gt_folder=gt_dir,
                    evaluation_labels=evaluation_labels,
                    recompute=recompute,
                    verbose=True)


def plot_validation_curves(list_validation_dirs, architecture_names=None, eval_indices=None,
                           skip_first_dice_row=True, size_max_circle=100, figsize=(11, 6), y_lim=None, fontsize=18,
                           list_linestyles=None, list_colours=None, plot_legend=False, draw_line=None,
                           subject_ids=None, save_path=None):
    """This function plots the validation curves of several networks, based on the results of validate_training().
    It takes as input a list of validation folders (one for each network), each containing subfolders with dice scores
    for the corresponding validated epoch.
    :param list_validation_dirs: list of all the validation folders of the trainings to plot.
    :param eval_indices: (optional) compute the average Dice on a subset of labels indicated by the specified indices.
    Can be a 1d numpy array, the path to such an array, or a list of 1d numpy arrays as long as list_validation_dirs.
    :param skip_first_dice_row: if eval_indices is None, skip the first row of the dice matrices (usually background)
    :param size_max_circle: (optional) size of the marker for epochs achieving the best validation scores.
    :param figsize: (optional) size of the figure to draw.
    :param fontsize: (optional) fontsize used for the graph.
    :param subject_ids: (optional) subject ID of each column of dice.npy, in the order predict() wrote them (sorted
    test images). If given, Dice is first averaged within each subject (over sessions and hemispheres), then across
    subjects, so every subject has equal weight however many sessions it has."""

    n_curves = len(list_validation_dirs)

    if eval_indices is not None:
        if isinstance(eval_indices, (np.ndarray, str)):
            if isinstance(eval_indices, str):
                eval_indices = np.load(eval_indices)
            eval_indices = np.squeeze(utils.reformat_to_n_channels_array(eval_indices, n_dims=len(eval_indices)))
            eval_indices = [eval_indices] * len(list_validation_dirs)
        elif isinstance(eval_indices, list):
            for (i, e) in enumerate(eval_indices):
                if isinstance(e, np.ndarray):
                    eval_indices[i] = np.squeeze(utils.reformat_to_n_channels_array(e, n_dims=len(e)))
                else:
                    raise TypeError('if provided as a list, eval_indices should only contain numpy arrays')
        else:
            raise TypeError('eval_indices can be a numpy array, a path to a numpy array, or a list of numpy arrays.')
    else:
        eval_indices = [None] * len(list_validation_dirs)

    # reformat model names
    if architecture_names is None:
        architecture_names = [os.path.basename(os.path.dirname(d)) for d in list_validation_dirs]
    else:
        architecture_names = utils.reformat_to_list(architecture_names, len(list_validation_dirs))

    # prepare legend labels
    if plot_legend is False:
        list_legend_labels = ['_nolegend_'] * n_curves
    elif plot_legend is True:
        list_legend_labels = architecture_names
    else:
        list_legend_labels = architecture_names
        list_legend_labels = ['_nolegend_' if i >= plot_legend else list_legend_labels[i] for i in range(n_curves)]

    # prepare linestyles
    if list_linestyles is not None:
        list_linestyles = utils.reformat_to_list(list_linestyles)
    else:
        list_linestyles = [None] * n_curves

    # prepare curve colours
    if list_colours is not None:
        list_colours = utils.reformat_to_list(list_colours)
    else:
        list_colours = [None] * n_curves

    # loop over architectures
    plt.figure(figsize=figsize)
    for idx, (net_val_dir, net_name, linestyle, colour, legend_label, eval_idx) in enumerate(zip(list_validation_dirs,
                                                                                                 architecture_names,
                                                                                                 list_linestyles,
                                                                                                 list_colours,
                                                                                                 list_legend_labels,
                                                                                                 eval_indices)):

        list_epochs_dir = utils.list_subfolders(net_val_dir, whole_path=False)

        # loop over epochs
        list_net_scores = list()
        list_epochs = list()
        for epoch_dir in list_epochs_dir:

            # build names and create folders
            path_epoch_scores = os.path.join(net_val_dir, epoch_dir, 'dice.npy')
            # epoch from the checkpoint name: dice_030, dice_finetune_epoch030 or dice_finetune_030_100
            epoch_match = re.match(r'^dice(?:_finetune)?_(?:epoch)?(\d+)(?:_\d+)?$', epoch_dir)
            if os.path.isfile(path_epoch_scores) and epoch_match is None:
                print('Skipping {}: no epoch number in a dice_<epoch> name'.format(epoch_dir))
                continue
            if os.path.isfile(path_epoch_scores):
                if eval_idx is not None:
                    list_net_scores.append(np.mean(np.abs(np.load(path_epoch_scores)[eval_idx, :])))
                else:
                    # dice.npy has shape (2, n_subjects), rows = [138, 139] (evaluation_labels, no background row).
                    # Each test image is one hemisphere and its GT holds only that hemisphere's label, so the
                    # other row is always exactly 0: the column max is each subject's correct-hemisphere Dice.
                    dice_scores = np.load(path_epoch_scores)
                    case_scores = np.max(dice_scores, axis=0)  # one Dice per image (subject/session/hemisphere)
                    if subject_ids is not None:
                        if len(subject_ids) != len(case_scores):
                            raise ValueError('{} has {} cases but {} subject IDs were given'.format(
                                path_epoch_scores, len(case_scores), len(subject_ids)))
                        subject_ids_arr = np.array(subject_ids)
                        case_scores = np.array([np.mean(case_scores[subject_ids_arr == s])
                                                for s in np.unique(subject_ids_arr)])
                    list_net_scores.append(np.mean(case_scores))
                list_epochs.append(int(epoch_match.group(1)))

        # plot validation scores for current architecture
        if list_net_scores:  # check that archi has been validated for at least 1 epoch
            list_net_scores = np.array(list_net_scores)
            list_epochs = np.array(list_epochs)
            list_epochs, idx = np.unique(list_epochs, return_index=True)
            list_net_scores = list_net_scores[idx]
            max_score = np.max(list_net_scores)
            epoch_max_score = list_epochs[np.argmax(list_net_scores)]
            print('\n'+net_name)
            print('epoch max score: %d' % epoch_max_score)
            print('max score: %0.3f' % max_score)
            if save_path is not None:  # per-epoch scores next to the figure, to inspect the curve numerically
                path_csv = os.path.splitext(save_path)[0] + '_{}.csv'.format(net_name)
                np.savetxt(path_csv, np.column_stack([list_epochs, list_net_scores]), delimiter=',',
                           header='epoch,mean_dice', comments='', fmt=['%d', '%.4f'])
                print('per-epoch scores saved to', path_csv)
            plt.plot(list_epochs, list_net_scores, label=legend_label, linestyle=linestyle, color=colour)
            plt.scatter(epoch_max_score, max_score, s=size_max_circle, color=colour)

    # finalise plot
    plt.grid()
    if draw_line is not None:
        draw_line = utils.reformat_to_list(draw_line)
        list_linestyles = ['dotted', 'dashed', 'solid', 'dashdot'][:len(draw_line)]
        for line, linestyle in zip(draw_line, list_linestyles):
            plt.axhline(line, color='black', linestyle=linestyle)
    plt.tick_params(axis='both', labelsize=fontsize)
    plt.ylabel('Scores', fontsize=fontsize)
    plt.xlabel('Epochs', fontsize=fontsize)
    if y_lim is not None:
        plt.ylim(y_lim[0], y_lim[1] + 0.01)  # set right/left limits of plot
    plt.title('Validation curves', fontsize=fontsize)
    if plot_legend:
        plt.legend(fontsize=fontsize)
    plt.tight_layout(pad=1)
    if save_path is not None:
        plt.savefig(save_path, dpi=150)
        print('validation curve saved to', save_path)
    plt.show()


def draw_learning_curve(path_tensorboard_files, architecture_names, figsize=(11, 6), fontsize=18,
                        y_lim=None, remove_legend=False):
    """This function draws the learning curve of several trainings on the same graph.
    :param path_tensorboard_files: list of tensorboard files corresponding to the models to plot.
    :param architecture_names: list of the names of the models
    :param figsize: (optional) size of the figure to draw.
    :param fontsize: (optional) fontsize used for the graph.
    """

    # reformat inputs
    path_tensorboard_files = utils.reformat_to_list(path_tensorboard_files)
    architecture_names = utils.reformat_to_list(architecture_names)
    assert len(path_tensorboard_files) == len(architecture_names), 'names and tensorboard lists should have same length'

    # loop over architectures
    plt.figure(figsize=figsize)
    for path_tensorboard_file, name in zip(path_tensorboard_files, architecture_names):

        path_tensorboard_file = utils.reformat_to_list(path_tensorboard_file)

        # extract loss at the end of all epochs
        list_losses = list()
        list_epochs = list()
        logging.getLogger('tensorflow').disabled = True
        for path in path_tensorboard_file:
            for e in summary_iterator(path):
                for v in e.summary.value:
                    if v.tag == 'loss' or v.tag == 'accuracy' or v.tag == 'epoch_loss':
                        list_losses.append(v.simple_value)
                        list_epochs.append(e.step)
        plt.plot(np.array(list_epochs), 1-np.array(list_losses), label=name, linewidth=2)

    # finalise plot
    plt.grid()
    if not remove_legend:
        plt.legend(fontsize=fontsize)
    plt.xlabel('Epochs', fontsize=fontsize)
    plt.ylabel('Scores', fontsize=fontsize)
    if y_lim is not None:
        plt.ylim(y_lim[0], y_lim[1] + 0.01)  # set right/left limits of plot
    plt.tick_params(axis='both', labelsize=fontsize)
    plt.title('Learning curves', fontsize=fontsize)
    plt.tight_layout(pad=1)
    plt.show()


def get_combined_sorted_files(image_files, ground_truth_files):
    """Return the second file set in the first set's subject/session/hemi order."""
    def get_key(file_path):
        name = file_path.name.lower()
        subject = re.search(r'sub-?(\d+)', name)
        session = re.search(r'ses-?([a-z0-9]+)', name)
        hemi = re.search(r'(?:^|[._-])(lh|rh)(?=[._-]|$)', name)
        if subject is None or hemi is None:
            return None
        return int(subject.group(1)), session.group(1) if session else '', hemi.group(1)
    ground_truth_by_key = {}
    for ground_truth_file in ground_truth_files:
        key = get_key(ground_truth_file)
        if key is None:
            raise ValueError('Could not extract subject ID and hemisphere from ground truth {}'.format(
                ground_truth_file))
        if key in ground_truth_by_key:
            raise ValueError('Duplicate ground truth for subject {} session {} {}'.format(*key))
        ground_truth_by_key[key] = ground_truth_file

    matched_ground_truth = []
    image_keys = set()
    for image_file in image_files:
        key = get_key(image_file)
        if key is None:
            raise ValueError('Could not extract subject ID and hemisphere from test image {}'.format(image_file))
        if key in image_keys:
            raise ValueError('Duplicate test image for subject {} session {} {}'.format(*key))
        image_keys.add(key)
        if key not in ground_truth_by_key:
            raise ValueError('No ground truth found for subject {} session {} {}'.format(*key))
        matched_ground_truth.append(ground_truth_by_key[key])

    if image_keys != set(ground_truth_by_key):
        raise ValueError('Ground-truth files contain subjects not present in the test images')
    return matched_ground_truth


if __name__ == '__main__':
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description='Validate all models in a given training run')
    parser.add_argument('--model_dir', required=True,
                        help='Model directory with training_params.json')
    parser.add_argument('--exp', required=True,
                        help='Training experiment name')
    parser.add_argument('--set', nargs='+', default=[], metavar='KEY=VALUE',
                        help='override values from training_params.json, e.g. --set target_res=0.35 flipping=false')
    parser.add_argument('--recompute', action='store_true',
                        help='redo all predictions and dice.npy instead of reusing existing results')
    args = parser.parse_args()

    ground_truth_dirs = [  # a list, so a single folder is not read as a string of characters
        '/home/althause/data/VAL_3T',
        # '/home/althause/data/claustrum_gt/3T/T1_VCFS_edit_08.26',
    ]
    image_extensions = ('.nii.gz', '.nii', '.mgz', '.npz')
    for directory in ground_truth_dirs:
        if not Path(directory).is_dir():
            raise FileNotFoundError('Ground-truth folder does not exist: {}'.format(directory))
    gt_all = [file_path for directory in ground_truth_dirs
              for file_path in Path(directory).iterdir()
              if file_path.is_file() and file_path.name.lower().endswith(image_extensions)]
    if not gt_all:
        raise FileNotFoundError('No ground-truth images found in {}'.format(ground_truth_dirs))
    print('Found {} ground-truth file(s) in {}'.format(len(gt_all), ground_truth_dirs))

    test = Path('/home/althause/data/VAL_3T_real')
    test_unsorted = test.glob('*.nii.gz')
    test_all = sorted(test_unsorted, key=lambda filepath: filepath.name.lower())
    gt_all = get_combined_sorted_files(test_all, gt_all)

    # Load training params
    json_path = os.path.join(args.model_dir, args.exp, 'training_params.json')
    with open(json_path, 'r') as f:
        params = json.load(f)
    for key_value in args.set:
        if '=' not in key_value:
            raise ValueError('--set expects KEY=VALUE, got {}'.format(key_value))
        key, value = key_value.split('=', 1)
        if key not in params:
            raise KeyError('--set {}: no such key in {}'.format(key, json_path))
        try:
            value = json.loads(value)  # numbers, true/false, lists
        except json.JSONDecodeError:
            pass  # keep as string
        print('Overriding {}: {} -> {}'.format(key, params[key], value))
        params[key] = value

    seg_labels = np.array(params['segmentation_labels'])
    topo_classes = np.array(params['generation_classes'])

    experiment_dir = os.path.join(args.model_dir, args.exp)
    validation_main_dir = os.path.join(experiment_dir, 'validation')

    validate_training(str(test),
                      gt_all,
                      experiment_dir,
                      validation_main_dir,
                      seg_labels,
                      n_neutral_labels=params.get('n_neutral_labels'),
                      evaluation_labels=[138, 139],
                      cropping=params.get('cropping', None),
                      target_res=params.get('target_res', 1.),
                      gradients=False,
                      flip=params.get('flipping', False),
                      topology_classes=topo_classes,
                      sigma_smoothing=params.get('sigma_smoothing', 0),
                      keep_biggest_component=params.get('keep_biggest_component', False),
                      n_levels=params.get('n_levels', 5),
                      nb_conv_per_level=params.get('nb_conv_per_level', 2),
                      conv_size=params.get('conv_size', 3),
                      unet_feat_count=params.get('unet_feat_count', 24),
                      feat_multiplier=params.get('feat_multiplier', 2),
                      activation=params.get('activation', 'elu'),
                      recompute=args.recompute)  # --recompute redoes every prediction and dice.npy
    print("Validation completed. Results saved in:", validation_main_dir)

    # subject ID of each dice.npy column: predict() processes the test images in this (sorted) order
    test_images_in_predict_order = utils.list_images_in_folder(str(test))
    subject_ids = [int(re.search(r'sub-?(\d+)', os.path.basename(p).lower()).group(1))
                   for p in test_images_in_predict_order]

    list_validation_dirs = [validation_main_dir]
    print("Validation directory:", validation_main_dir)
    plot_validation_curves(list_validation_dirs, architecture_names=[args.exp], eval_indices=None,
                           skip_first_dice_row=False, size_max_circle=100, figsize=(11, 6), y_lim=None, fontsize=18,
                           list_linestyles=None, list_colours=None, plot_legend=False, draw_line=None,
                           subject_ids=subject_ids,
                           save_path=os.path.join(validation_main_dir, 'validation_curve.png'))

    '''
    list_tensorboard_files = []
    for v in list_validation_dirs:
        tbf = v
    draw_learning_curve(path_tensorboard_files, architecture_names, figsize=(11, 6), fontsize=18,
                        y_lim=None, remove_legend=False)
                        '''
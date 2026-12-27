# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Main training loop."""

import os
import re
import time
import copy
import json
import pickle
import psutil
import numpy as np
import torch
import torch.nn as nn
import dnnlib
from torch_utils import distributed as dist
from torch_utils import training_stats
from torch_utils import misc
import ambient_utils
import wandb
from ambient_utils.classifier import analyze_classifier_trajectory
from collections import defaultdict
from scipy.stats import truncnorm
import matplotlib.pyplot as plt
import pandas as pd
#----------------------------------------------------------------------------

def sample_t(current_sigma, loc, scale):
    numpy_cutoff = current_sigma.squeeze().cpu().numpy()
    numpy_cutoff = (np.log(numpy_cutoff) - loc) / scale
    sampled = truncnorm.rvs(numpy_cutoff, np.inf, loc=loc, scale=scale)
    return torch.tensor(sampled, device=current_sigma.device).exp().view_as(current_sigma)


def apply_ema(data, window=3):
    return pd.Series(data).ewm(span=window, adjust=False).mean().values


def compute_scheduled_sigma_min(t_schedule, progress):
    """Compute sigma_min for corrupt images given schedule config and training progress [0,1].
    
    t_schedule: dict with keys 'type', 't_start', 't_end', and optionally 'switch_point'.
    progress: float in [0, 1] representing fraction of training completed.
    Returns: sigma_min value.
    """
    from scipy.stats import norm
    P_MEAN, P_STD = -1.2, 1.2
    
    def t_to_sigma(t_val):
        t_clipped = np.clip(t_val, 0.001, 0.999)
        return float(np.exp(P_STD * norm.ppf(t_clipped) + P_MEAN))
    
    stype = t_schedule['type']
    t_start = t_schedule.get('t_start', 0.0)
    t_end = t_schedule.get('t_end', 0.75)
    
    if stype == 'static':
        t_val = t_start
    elif stype == 'linear':
        t_val = t_start + (t_end - t_start) * progress
    elif stype == 'step':
        switch = t_schedule.get('switch_point', 0.5)
        t_val = t_start if progress < switch else t_end
    elif stype == 'cosine':
        # Smooth cosine interpolation from t_start to t_end
        t_val = t_start + (t_end - t_start) * (1 - np.cos(np.pi * progress)) / 2
    elif stype == 'warmup_linear':
        # Stay at t_start for warmup_frac, then linear to t_end
        warmup_frac = t_schedule.get('warmup_frac', 0.25)
        if progress < warmup_frac:
            t_val = t_start
        else:
            t_val = t_start + (t_end - t_start) * (progress - warmup_frac) / (1 - warmup_frac)
    elif stype == 'two_phase':
        # Linear from t_start to t_mid for first half, then t_mid to t_end for second half
        t_mid = t_schedule.get('t_mid', 0.5)
        if progress < 0.5:
            t_val = t_start + (t_mid - t_start) * (progress / 0.5)
        else:
            t_val = t_mid + (t_end - t_mid) * ((progress - 0.5) / 0.5)
    elif stype == 'piecewise':
        # Discrete schedule: a list of [training_fraction, T] control points with
        # linear interpolation between them. This is the representation the 4D
        # schedule search optimises over -- 5 points at fractions
        # [0, .25, .5, .75, 1] turn "find the best T(p) curve" into "find the
        # best 4-vector" (the first point is pinned at T=0).
        #
        # Any piecewise-linear schedule whose kinks land on control points is
        # reproduced EXACTLY, not approximated: warmup_linear with
        # warmup_frac=0.25 is [0, 0, .3167, .6333, .95] to within float error.
        # Schedules with curvature (cosine) genuinely are approximated, which is
        # what the Phase 0 cosine arms measure.
        pts = t_schedule.get('control_points')
        if not pts:
            raise ValueError("piecewise t_schedule requires a non-empty 'control_points' list")
        fracs = [float(p[0]) for p in pts]
        tvals = [float(p[1]) for p in pts]
        if any(b < a for a, b in zip(fracs, fracs[1:])):
            raise ValueError(f'piecewise control_points must be sorted by training fraction, got {fracs}')
        # np.interp clamps outside the knot range rather than extrapolating,
        # which is what we want: progress tips just past 1.0 on the final tick,
        # and linear extrapolation there would push T above the intended ceiling.
        t_val = float(np.interp(progress, fracs, tvals))
    elif stype == 'none':
        # No masking at all (T=0 means sigma_min=0, use full range)
        return 0.0
    elif stype == 'principled':
        # T comes from the online probe, not from progress, so there is no pure
        # function of `progress` to evaluate here. The training loop reads
        # ProbeController.current_T directly and never calls this branch;
        # reaching it means the wiring is broken, and silently returning 0.0
        # would train with all corrupt data at every noise level.
        raise ValueError(
            "t_schedule type 'principled' is set by the probe controller, not by "
            "compute_scheduled_sigma_min. This is a wiring bug.")
    else:
        raise ValueError(f"Unknown t_schedule type: {stype}")
    
    if t_val <= 0.001:
        return 0.0
    return t_to_sigma(t_val)


PER_GROUP_OFF_SIGMA = 999.0   # the sentinel: never eligible at any sampled sigma
EXACT_LEVELS = False          # set by training_loop(ambient_target='floor'): per-group levels 0 and 1 mean exactly 0 / never


def group_of(fname):
    """Group key of a dataset file: the filename prefix before the first underscore
    (b0_000100.jpg -> 'b0', g10_004512.png -> 'g10')."""
    return fname.split('_', 1)[0]


def per_group_state(spec, progress):
    """State of one group under a `per_group` schedule at training progress [0,1].

    A group spec is exactly one of
      {"control_points": [[frac, T], ...]}   piecewise-linear T, as the global 'piecewise'
      {"phases": [[frac, value], ...]}       step function; value holds from its frac until
                                             the next phase's frac. value is a number T,
                                             "annot" (the image's own annotation from the
                                             dataset file, e.g. Ambient-o's classifier) or
                                             "off" (never eligible).
    Returns ('T', sigma_min) | ('annot', None) | ('off', None).
    """
    if ('control_points' in spec) == ('phases' in spec):
        raise ValueError(f"per_group spec needs exactly one of control_points/phases: {spec}")
    if 'control_points' in spec:
        return ('T', compute_scheduled_sigma_min({'type': 'piecewise', 'control_points': spec['control_points']}, progress))
    phases = spec['phases']
    fracs = [float(p[0]) for p in phases]
    if not phases or fracs[0] > 0.0 or any(b < a for a, b in zip(fracs, fracs[1:])):
        raise ValueError(f"per_group phases must start at 0 and be sorted, got {fracs}")
    value = phases[0][1]
    for frac, v in phases:
        if progress >= float(frac):
            value = v
    if value == 'annot':
        return ('annot', None)
    if value == 'off':
        return ('off', None)
    if EXACT_LEVELS and float(value) <= 0.0:
        return ('T', 0.0)              # level 0 = every noise level (no clip to t = 0.001, i.e. sigma 0.0074)
    if EXACT_LEVELS and float(value) >= 1.0:
        return ('off', None)           # level 1 = never (no clip to t = 0.999, i.e. sigma 12.3), as on ImageNet
    return ('T', compute_scheduled_sigma_min({'type': 'static', 't_start': float(value)}, progress))


# ---------------------------------------------------------------------------------------------
# Learned per-image x per-time policy (t_schedule type 'policy').
# Every `every_kimg` the policy sets each corrupted image's threshold
#     T_i = sigmoid(theta . phi_i)
# from features of the model's state (progress, clean exposure so far and projected to the end)
# and of the image (Ambient-o classifier verdict a_i, standardised sharpness h_i), plus their
# time x image interactions. theta is found by black-box search over full runs (policy/).
POLICY_FEATURES = ('bias', 'p', 'passes', 'proj', 'a', 'h', 'p*a', 'p*h', 'proj*a', 'proj*h')


def policy_features(p, passes, proj, a, h):
    """phi for every image. p, passes, proj are scalars (passes in thousands); a, h arrays."""
    a = np.asarray(a, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    one = np.ones_like(a)
    return np.stack([one, p * one, passes * one, proj * one, a, h,
                     p * a, p * h, proj * a, proj * h], axis=-1)


def policy_T(theta, phi):
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (len(POLICY_FEATURES),):
        raise ValueError(f'policy theta must have {len(POLICY_FEATURES)} entries, got {theta.shape}')
    z = np.clip(phi @ theta, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))


def T_to_sigma_array(T):
    """Vectorised T -> sigma_min, identical to compute_scheduled_sigma_min's mapping."""
    from scipy.stats import norm
    T = np.asarray(T, dtype=np.float64)
    s = np.exp(1.2 * norm.ppf(np.clip(T, 0.001, 0.999)) - 1.2)
    return np.where(T <= 0.001, 0.0, s)


def compute_topdown_band(t_schedule, progress):
    """Top-down withdrawal: blurred images are eligible only BELOW an upper noise cutoff.

    A threshold schedule can only withdraw blur bottom-up (low noise first). The
    measured recovery times run the other way: after blur is withdrawn, the
    output's fine detail comes back within <=100 kimg at low noise but takes
    ~250-500 kimg at sigma ~0.85. So each level t is withdrawn exactly tau(t)
    kimg before the end, which with tau increasing in t withdraws from the top.

    t_schedule: {'type': 'topdown', 'tau_points': [[t, tau_kimg], ...] (tau
    non-decreasing in t, linearly interpolated), 'total_kimg': 2000}.
    Returns t_hi in [0, 1]: blurred images are eligible at noise level T < t_hi.
    """
    pts = t_schedule.get('tau_points')
    if not pts:
        raise ValueError("topdown t_schedule requires 'tau_points'")
    ts = np.array([float(p[0]) for p in pts]); taus = np.array([float(p[1]) for p in pts])
    if np.any(np.diff(ts) < 0) or np.any(np.diff(taus) < 0):
        raise ValueError(f'topdown tau_points must be sorted with tau non-decreasing in t, got {pts}')
    total = float(t_schedule.get('total_kimg', 2000))
    remaining = max(1.0 - float(progress), 0.0) * total
    if remaining >= taus[-1]:
        return 1.0
    grid = np.linspace(0.0, 1.0, 4001)
    ok = np.interp(grid, ts, taus) <= remaining
    return float(grid[ok].max()) if ok.any() else 0.0


def topdown_band_sigma(t_hi):
    """Upper sigma edge for a top-down band; inf = no restriction, 0 = never eligible."""
    from scipy.stats import norm
    if t_hi >= 0.999:
        return float('inf')
    if t_hi <= 0.001:
        return 0.0
    return float(np.exp(1.2 * norm.ppf(t_hi) - 1.2))


def sigma_min_to_t(sigma_min):
    """Inverse of the T -> sigma_min mapping, for logging the schedule in T units."""
    from scipy.stats import norm
    P_MEAN, P_STD = -1.2, 1.2
    if sigma_min <= 0:
        return 0.0
    return float(norm.cdf((np.log(sigma_min) - P_MEAN) / P_STD))


def training_loop(
    run_dir             = '.',      # Output directory.
    dataset_kwargs      = {},       # Options for training set.
    data_loader_kwargs  = {},       # Options for torch.utils.data.DataLoader.
    network_kwargs      = {},       # Options for model and preconditioning.
    loss_kwargs         = {},       # Options for loss function.
    optimizer_kwargs    = {},       # Options for optimizer.
    augment_kwargs      = None,     # Options for augmentation pipeline, None = disable.
    seed                = 0,        # Global random seed.
    batch_size          = 512,      # Total batch size for one training iteration.
    batch_gpu           = None,     # Limit batch size per GPU, None = no limit.
    total_kimg          = 200000,   # Training duration, measured in thousands of training images.
    ema_halflife_kimg   = 500,      # Half-life of the exponential moving average (EMA) of model weights.
    ema_rampup_ratio    = 0.05,     # EMA ramp-up coefficient, None = no rampup.
    lr_rampup_kimg      = 10000,    # Learning rate ramp-up duration.
    loss_scaling        = 1,        # Loss scaling factor for reducing FP16 under/overflows.
    kimg_per_tick       = 50,       # Interval of progress prints.
    snapshot_ticks      = 50,       # How often to save network snapshots, None = disable.
    state_dump_ticks    = 500,      # How often to dump training state, None = disable.
    resume_pkl          = None,     # Start from the given network snapshot, None = random initialization.
    resume_state_dump   = None,     # Start from the given training state, None = reset training state.
    resume_kimg         = 0,        # Start from the given training progress.
    cudnn_benchmark     = True,     # Enable torch.backends.cudnn.benchmark?
    device              = torch.device('cuda'),
    clip                = 1.0,
    cls_epsilon         = 0.05,
    cls_ema_window      = 32,
    overwrite_cls_labels_path = None, # if not None, the labels are read from this file instead of the dataset
    crop_size           = None,
    ambient_target      = 'legacy', # 'floor': ambient target = the image's noise floor (Ambient-o paper, ImageNet code)
    sampler_kwargs = {},
    t_schedule          = None,     # Dynamic T schedule config dict, None = use annotations as-is.
):
    global EXACT_LEVELS
    EXACT_LEVELS = (ambient_target == 'floor')
    dist.print0(f'ambient_target = {ambient_target} (exact per-group levels: {EXACT_LEVELS})')
    # Initialize.
    start_time = time.time()
    np.random.seed((seed * dist.get_world_size() + dist.get_rank()) % (1 << 31))
    torch.manual_seed(np.random.randint(1 << 31))
    torch.backends.cudnn.benchmark = cudnn_benchmark
    # torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    # Select batch size per GPU.
    batch_gpu_total = batch_size // dist.get_world_size()
    if batch_gpu is None or batch_gpu > batch_gpu_total:
        batch_gpu = batch_gpu_total
    num_accumulation_rounds = batch_gpu_total // batch_gpu
    assert batch_size == batch_gpu * num_accumulation_rounds * dist.get_world_size()

    if overwrite_cls_labels_path is not None:
        dataset_cls_labels = {}
        with open(overwrite_cls_labels_path, "r") as f:
            # import pdb; pdb.set_trace()
            # try:
            #     dataset_cls_labels = json.load(f)
            # except:
            #     # this should be a dictionary with keys the absolute filepaths and values the labels
            #     for line in f:
            #         json_item = json.loads(line)
            #         dataset_cls_labels[json_item['image_file']] = json_item['label']
            for line in f:
                json_item = json.loads(line)
                dataset_cls_labels[json_item['image_file']] = json_item['label']
    # import pdb; pdb.set_trace()

    # Load dataset.
    dist.print0('Loading dataset...')
    dataset_obj = ambient_utils.dataset.SyntheticallyCorruptedImageFolderDataset(**dataset_kwargs)
    # random indices for dataset visualization
    indices = [476716, 801177, 208667, 84697, 708005, 481119, 882784, 314948, 241315, 900832, 937237, 522057, 844026, 1021191, 789191, 668501]
    indices = [index % len(dataset_obj) for index in indices]
    images_to_save = [torch.tensor(dataset_obj[i]['image']) for i in indices]
    if dist.get_rank() == 0:
        ambient_utils.save_images(torch.stack(images_to_save), os.path.join(run_dir, "dataset.png"), save_wandb=True)
    # ambient_utils' __getitem__ reseeds the GLOBAL numpy and torch (CPU+CUDA) RNGs with the image index, and the
    # preview above ran it in this process. Without reseeding here, every rank, every --seed and every resume would
    # share one sigma/noise stream (and --seed would not change the network init). Mix in rank and resume point.
    np.random.seed((seed * dist.get_world_size() + dist.get_rank() + 1000003 * int(resume_kimg)) % (1 << 31))
    torch.manual_seed(np.random.randint(1 << 31))

    # check if there is a file annotations.jsonl in the dataset_kwargs.path
    annotations_file = os.path.join(dataset_kwargs["path"], "annotations.jsonl")
    annotations = defaultdict(lambda: (0., 0.))
    lines_read = 0
    if os.path.exists(annotations_file):
        # read sigmas from the file
        sigmas_path = os.path.join(dataset_kwargs["path"], "sigmas.txt")
        # make sure that the the filepath exists
        if os.path.exists(sigmas_path):
            with open(sigmas_path, "r") as f:
                sigmas = [float(line.strip()) for line in f]
            device = "cuda" if torch.cuda.is_available() else "cpu"
            sigmas = torch.tensor(sigmas, device=device)
            sigmas = sigmas.sort(dim=0)[0]
        with open(annotations_file, "r") as f:
            for line in f:
                lines_read += 1
                line_json = json.loads(line)
                filename = line_json["filename"]
                # raw probabilities are stored that need to be processed
                if "probabilities" in line_json:
                    probs = line_json["probabilities"]
                    probs = np.array(probs).mean(axis=-1)
                    ema_probs = apply_ema(probs, window=cls_ema_window)
                    first_confusion = analyze_classifier_trajectory(torch.tensor(ema_probs).to(device), sigmas, epsilon=cls_epsilon)['first_confusion']
                    annotations[filename] = (first_confusion.cpu().item(), 0.)
                elif any(key.startswith("crop_predictions") for key in line_json):
                    patch_size_to_probs = {}
                    for key, value in line_json.items():
                        if key.startswith("crop_predictions"):
                            patch_size = int(key.split("_")[-1])
                            patch_size_to_probs[patch_size] = np.mean(value)
                    
                    # get the biggest crop size for which the probability is above 0.3
                    for patch_size in sorted(patch_size_to_probs.keys(), reverse=True):
                        if patch_size_to_probs[patch_size] > 0.25:
                            break
                    else:
                        patch_size = 1
                    
                    patch_to_sigma = {
                        1: 0.01,
                        4: 0.05,
                        8: 0.15,
                        16: 0.2,
                        24: 0.35,
                        32: 0.55,
                        48: 0.7,
                        64: 1.0,
                    }
                    sigma_max = patch_to_sigma[patch_size]
                    annotations[filename] = (300.0, sigma_max)

                # if single time
                elif "annotation" in line_json or "sigma" in line_json:
                    annotations[filename] = (line_json["annotation"], 0.) if "annotation" in line_json else (line_json["sigma"], 0)
                elif "sigma_min" in line_json and "sigma_max" in line_json:
                    # `sigma_band_max` (optional) restricts the image to the noise band
                    # [sigma_min, sigma_band_max) instead of [sigma_min, inf). Datasets
                    # written before restricted buckets existed omit it and stay 2-tuples,
                    # so their gating is unchanged. See InfiniteSampler in torch_utils/misc.py.
                    if "sigma_band_max" in line_json:
                        annotations[filename] = (line_json["sigma_min"], line_json["sigma_max"],
                                                 line_json["sigma_band_max"])
                    else:
                        annotations[filename] = (line_json["sigma_min"], line_json["sigma_max"])
                else:
                    raise ValueError(f"Could not parse line {line}")
    
    if dist.get_rank() == 0:
        # save the processed annotations to a file inside the run_dir
        with open(os.path.join(run_dir, "annotations_processed.jsonl"), "w") as f:
            for filename, annotation in annotations.items():
                f.write(f"{filename}: {annotation}\n")

        # print the number of annotations
        print(f"Num annotations: {len(list(annotations.keys()))}, Lines read: {lines_read}")
        # print the average min annotation
        print(f"Average min annotation: {np.mean([x[0] for x in annotations.values()])}")
        # print the average min annotation excluding values that are exactly 0
        print(f"Average min annotation excluding 0: {np.mean([x[0] for x in annotations.values() if (x[0] != 0 and x[0] != 300)])}")
        # print the average max annotation
        print(f"Average max annotation: {np.mean([x[1] for x in annotations.values()])}")
        # print the average max annotation excluding values that are exactly 0
        print(f"Average max annotation excluding 0: {np.mean([x[1] for x in annotations.values() if x[1] != 0])}")
    # NOTE: this must stay a plain dict -- `annotations` is a defaultdict backed
    # by a lambda, which cannot be pickled when the dataset is sent to the
    # DataLoader workers. It is a *copy*, so any later mutation of `annotations`
    # must be mirrored here explicitly (see the dynamic-T block below); the
    # sampler reads image eligibility from this dict, not from `annotations`.
    dataset_obj.annotations = dict(annotations)
    print('Rank', dist.get_rank(), 'Size', dist.get_world_size())
    print('Sampler kwargs', sampler_kwargs)
    dataset_sampler = misc.InfiniteSampler(
        dataset=dataset_obj, 
        rank=dist.get_rank(), 
        num_replicas=dist.get_world_size(),
        seed=(seed + 1000003 * int(resume_kimg)) % (1 << 31),  # a resumed run must not replay the first segment's data order
        **sampler_kwargs,
    )
    print('Constructed sampler')
    print(dataset_obj, dataset_sampler, batch_gpu, data_loader_kwargs)
    # data_loader_kwargs['num_workers'] = 0
    # data_loader_kwargs['prefetch_factor'] = None
    dataloader = torch.utils.data.DataLoader(dataset=dataset_obj, sampler=dataset_sampler, batch_size=batch_gpu, **data_loader_kwargs)
    print('Constructed dataloader')
    try:
        dataset_iterator = iter(dataloader)
    except RuntimeError as e:
        print("DataLoader failed:", e)
    print('Constructed dataloder iterator')
    
    # Construct network.
    dist.print0('Constructing network...')
    interface_kwargs = dict(img_resolution=dataset_obj.resolution, img_channels=dataset_obj.num_channels, label_dim=dataset_obj.label_dim)
    net = dnnlib.util.construct_class_by_name(**network_kwargs, **interface_kwargs) # subclass of torch.nn.Module
    net.train().requires_grad_(True).to(device)
    with torch.no_grad():
        images = torch.zeros([batch_gpu, net.img_channels, net.img_resolution, net.img_resolution], device=device)
        sigma = torch.ones([batch_gpu], device=device)
        labels = torch.zeros([batch_gpu, net.label_dim], device=device)
        misc.print_module_summary(net, [images, sigma, labels], max_nesting=2, verbose=dist.get_rank() == 0)

    # Setup optimizer.
    dist.print0('Setting up optimizer...')
    loss_fn = dnnlib.util.construct_class_by_name(**loss_kwargs)
    optimizer = dnnlib.util.construct_class_by_name(params=net.parameters(), **optimizer_kwargs) # subclass of torch.optim.Optimizer
    augment_pipe = dnnlib.util.construct_class_by_name(**augment_kwargs) if augment_kwargs is not None else None # training.augment.AugmentPipe
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device], broadcast_buffers=True, find_unused_parameters=True)
    ema = copy.deepcopy(net).eval().requires_grad_(False)

    # Resume training from previous snapshot.
    if resume_pkl is not None:
        dist.print0(f'Loading network weights from "{resume_pkl}"...')
        if dist.get_rank() != 0:
            torch.distributed.barrier() # rank 0 goes first
        with dnnlib.util.open_url(resume_pkl, verbose=(dist.get_rank() == 0)) as f:
            data = pickle.load(f)
        if dist.get_rank() == 0:
            torch.distributed.barrier() # other ranks follow
        misc.copy_params_and_buffers(src_module=data['ema'], dst_module=net, require_all=False)
        misc.copy_params_and_buffers(src_module=data['ema'], dst_module=ema, require_all=False)
        del data # conserve memory
    if resume_state_dump:
        dist.print0(f'Loading training state from "{resume_state_dump}"...')
        data = torch.load(resume_state_dump, map_location=torch.device('cpu'), weights_only=False)
        misc.copy_params_and_buffers(src_module=data['net'], dst_module=net, require_all=True)
        optimizer.load_state_dict(data['optimizer_state'])
        del data # conserve memory

    # Train.
    dist.print0(f'Training for {total_kimg} kimg...')
    dist.print0()
    cur_nimg = resume_kimg * 1000
    cur_tick = 0
    tick_start_nimg = cur_nimg
    tick_start_time = time.time()
    maintenance_time = tick_start_time - start_time
    dist.update_progress(cur_nimg // 1000, total_kimg)
    stats_jsonl = None
    
    # Identify corrupt filenames (sigma_min=999 placeholder) for dynamic T scheduling
    corrupt_filenames = set()
    # Indexed rather than destructured: restricted-bucket annotations are 3-tuples.
    sentinel_filenames = {fname for fname, ann in annotations.items() if ann[0] >= 900}
    # per_group: every group (filename prefix) listed in the schedule follows its own
    # curve or phases; files outside the listed groups (the clean images) are untouched.
    group_files, group_orig, group_last, group_logged = {}, {}, {}, {}
    is_per_group = isinstance(t_schedule, dict) and t_schedule.get('type') == 'per_group'
    if is_per_group:
        groups = t_schedule.get('groups') or {}
        if not groups:
            raise ValueError("per_group t_schedule needs a non-empty 'groups' dict")
        if any(len(ann) > 2 for ann in annotations.values()):
            raise ValueError('per_group cannot be combined with restricted-bucket annotations (sigma_band_max).')
        for fname, ann in annotations.items():
            g = group_of(fname)
            if g in groups:
                group_files.setdefault(g, []).append(fname)
                group_orig[fname] = ann[0]
        for g, spec in groups.items():
            if g not in group_files:
                raise ValueError(f"per_group group '{g}' matches no file in the dataset")
            uses_annot = any(p[1] == 'annot' for p in spec.get('phases', []))
            if uses_annot and any(group_orig[f] >= 900 for f in group_files[g]):
                raise ValueError(f"group '{g}' asks for 'annot' but its files carry the 999 sentinel, "
                                 "not a real annotation")
            per_group_state(spec, 0.0)   # validate the spec before training starts
        corrupt_filenames = set(group_orig)
        stray = sentinel_filenames - corrupt_filenames
        if stray:
            raise ValueError(f'{len(stray)} sentinel images belong to no scheduled group and would be unusable')
        dist.print0(f'per_group schedule over {len(groups)} groups: '
                    + ', '.join(f'{g}={len(group_files[g])}' for g in sorted(group_files)))
    elif t_schedule is not None:
        # The schedule rewrites annotations as plain (sigma_min, 0.0) pairs below, which
        # would silently drop any band and turn a restricted bucket back into an
        # overlapping one. Refuse rather than train something other than what was asked.
        if any(len(ann) > 2 for ann in annotations.values()):
            raise ValueError(
                '--t_schedule cannot be combined with restricted-bucket annotations '
                '(sigma_band_max): the schedule would overwrite the band and the run '
                'would silently revert to overlapping buckets.'
            )
        corrupt_filenames = sentinel_filenames
        dist.print0(f'Dynamic T schedule: {t_schedule}, corrupt images: {len(corrupt_filenames)}')
        if len(corrupt_filenames) == 0:
            raise ValueError(
                '--t_schedule was given but the dataset contains no images annotated with the '
                'sigma_min=999 sentinel. The schedule would have no effect; check the dataset.'
            )
    elif len(sentinel_filenames) > 0:
        # Without a schedule the sentinel is never replaced, so these images can
        # never be drawn by the sampler and the run silently degenerates to clean-only.
        raise ValueError(
            f'{len(sentinel_filenames)} images carry the sigma_min=999 sentinel but no '
            '--t_schedule was provided. Refusing to train: these images would be unusable.'
        )
    # Clean exposure: how much of the batch has been clean images, integrated over training.
    # The exposure controller steers on this, so it is measured from the batches actually drawn
    # rather than predicted from T -- the prefetch lag and the sampler's own rejection put the
    # analytic share several points off (measured 0.054 at T=0, not 0.019).
    n_clean_images = sum(1 for fname, ann in annotations.items()
                         if ann[0] == 0.0 and fname not in sentinel_filenames
                         and fname not in corrupt_filenames)
    cum_clean_kimg = 0.0
    last_exposure_nimg = cur_nimg
    last_scheduled_sigma_min = None
    current_sigma_min = 0.0
    current_band_max = float('inf')   # top-down schedules only; inf = no upper cutoff
    current_band_t = 1.0
    last_band_max = None
    progress_t_value = 0.0
    tick_corrupt_seen = 0
    tick_batch_seen = 0
    tick_corrupt_frac = float('nan')

    # Learned policy (type 'policy'): per-image features, loaded once, in a fixed file order.
    is_policy = isinstance(t_schedule, dict) and t_schedule.get('type') == 'policy'
    if is_policy:
        pol_theta = np.asarray(t_schedule['theta'], dtype=np.float64)
        policy_T(pol_theta, np.zeros((1, len(POLICY_FEATURES))))          # validates the length
        feats = json.load(open(t_schedule['features_path']))
        pol_files = sorted(corrupt_filenames)
        missing = [f for f in pol_files if f not in feats]
        if missing:
            raise ValueError(f'{len(missing)} corrupt images have no policy features, e.g. {missing[:3]}')
        pol_a = np.array([feats[f][0] for f in pol_files])
        pol_h = np.array([feats[f][1] for f in pol_files])
        pol_groups = np.array([group_of(f) for f in pol_files])
        pol_every = float(t_schedule.get('every_kimg', 50))
        pol_next_kimg = cur_nimg / 1000.0
        # Clean exposure is tracked here independently of any probe, and persisted so a
        # preempted-and-resumed run does not restart it from zero.
        pol_state_path = os.path.join(run_dir, 'policy_state.json')
        pol_cum_clean_kimg = 0.0
        pol_clean_frac = n_clean_images / max(1, n_clean_images + len(pol_files))
        if os.path.exists(pol_state_path):
            _ps = json.load(open(pol_state_path))
            pol_cum_clean_kimg, pol_clean_frac = _ps['cum_clean_kimg'], _ps['clean_frac']
        dist.print0(f'policy: {len(pol_files)} images, every {pol_every:g} kimg, theta={pol_theta.round(3).tolist()}')

    # Online probe. `probe` is an orthogonal key on the schedule dict: it turns
    # probing on, and `type: principled` separately says to *obey* the result.
    # Any existing schedule can therefore be probed without being steered by it,
    # which is what the ground-truth logging runs do -- they follow a schedule we
    # already know is good and record what the probe would have said.
    probe_ctrl = None
    probe_cfg = t_schedule.get('probe') if isinstance(t_schedule, dict) else None
    dist.print0(f'Clean images in this dataset: {n_clean_images}')
    if probe_cfg is not None:
        from training.probe import ProbeController
        probe_ctrl = ProbeController(probe_cfg, run_dir, device)
        if probe_ctrl.n_clean is None:
            probe_ctrl.n_clean = n_clean_images
        if probe_ctrl.restore():
            dist.print0(f'Probe: resumed after {probe_ctrl.n_probes} probes, '
                        f'T={probe_ctrl.current_T:.3f}, next at {probe_ctrl.next_kimg:.0f} kimg')
        else:
            probe_ctrl.next_kimg = cur_nimg / 1000.0
        dist.print0(f'Probe: every {probe_ctrl.every_kimg:g} kimg, '
                    f'{probe_ctrl.n_images} images x {probe_ctrl.n_draws} draws x '
                    f'{probe_ctrl.n_levels} levels, metric={probe_ctrl.metric} '
                    f'rule={probe_ctrl.rule} alpha={probe_ctrl.alpha} '
                    f'monotone={probe_ctrl.monotone}')
    elif isinstance(t_schedule, dict) and t_schedule.get('type') == 'principled':
        raise ValueError("t_schedule type 'principled' requires a 'probe' config; "
                         "without it there is nothing to read T from.")

    while True:

        # Update dynamic T schedule
        if t_schedule is not None and len(corrupt_filenames) > 0:
            progress = cur_nimg / (total_kimg * 1000)

            if probe_ctrl is not None and probe_ctrl.due(cur_nimg):
                # `hold_until` keeps T at t_init through the early phase; the
                # probe still runs and logs, it just does not steer yet.
                driving = (t_schedule.get('type') == 'principled'
                           and progress >= probe_ctrl.hold_until)
                rec = probe_ctrl.step(ema, cur_nimg, total_kimg, apply_to_schedule=driving)
                dist.print0(
                    f"Probe {rec['probe_index']:>3d} @ {rec['kimg']:>7.1f} kimg  "
                    f"T_raw {rec['T_raw']:.3f}  T_smoothed {rec['T_smoothed']:.3f}  "
                    f"({'driving' if driving else 'logging only'}, "
                    f"{rec['probe']['probe_seconds']:.1f}s)")

            if is_policy:
                if cur_nimg / 1000.0 >= pol_next_kimg:
                    n_c = max(1, n_clean_images)
                    passes = pol_cum_clean_kimg * 1000.0 / n_c / 1000.0            # thousands of passes
                    remaining_kimg = max(0.0, total_kimg - cur_nimg / 1000.0)
                    proj = passes + pol_clean_frac * remaining_kimg * 1000.0 / n_c / 1000.0
                    T_all = policy_T(pol_theta, policy_features(progress, passes, proj, pol_a, pol_h))
                    sig_all = T_to_sigma_array(T_all)
                    for fname, s_i in zip(pol_files, sig_all.tolist()):
                        annotations[fname] = (s_i, 0.0)
                        dataset_obj.annotations[fname] = (s_i, 0.0)
                    progress_t_value = float(T_all.mean())
                    current_sigma_min = float('nan')
                    by_g = ' '.join(f'{g}={T_all[pol_groups == g].mean():.3f}' for g in sorted(set(pol_groups)))
                    dist.print0(f'policy @ {cur_nimg / 1e3:.1f} kimg: p={progress:.3f} passes={passes:.3f}k '
                                f'proj={proj:.3f}k mean T {by_g}')
                    pol_next_kimg += pol_every
            elif is_per_group:
                numeric_T = []
                for g, spec in t_schedule['groups'].items():
                    state = per_group_state(spec, progress)
                    if state[0] == 'T':
                        numeric_T.append(sigma_min_to_t(state[1]))
                    elif state[0] == 'off':
                        numeric_T.append(1.0)
                    if state == group_last.get(g):
                        continue
                    for fname in group_files[g]:
                        s = (state[1] if state[0] == 'T' else
                             group_orig[fname] if state[0] == 'annot' else PER_GROUP_OFF_SIGMA)
                        annotations[fname] = (s, 0.0)
                        dataset_obj.annotations[fname] = (s, 0.0)
                    group_last[g] = state
                    # A ramp changes T every iteration; log only a change of mode or a move of
                    # >= 0.05 in T since the last logged value, not every step.
                    t_now = sigma_min_to_t(state[1]) if state[0] == 'T' else None
                    logged = group_logged.get(g)
                    if (logged is None or logged[0] != state[0]
                            or (t_now is not None and abs(t_now - logged[1]) >= 0.05)):
                        group_logged[g] = (state[0], t_now)
                        dist.print0(f'per_group {g}: {state[0]}'
                                    + (f' T={t_now:.3f}' if t_now is not None else '')
                                    + f' at {cur_nimg / 1e3:.1f} kimg')
                # Logged T: mean over groups with a number (off counts as 1); nan if all 'annot'.
                progress_t_value = float(np.mean(numeric_T)) if numeric_T else float('nan')
                current_sigma_min = float('nan')
            elif t_schedule.get('type') == 'principled':
                # The probe fills in for the schedule; before the first probe
                # this is t_init (0.0 by default: all corrupt data eligible).
                if hasattr(probe_ctrl, 'tick') and progress >= probe_ctrl.hold_until:
                    probe_ctrl.tick(progress)
                if getattr(probe_ctrl, 'controller', '') == 'topdown_live':
                    # The probe sets the TOP of the blur window, not a threshold: blurred
                    # images stay eligible below it and are withdrawn from the highest
                    # noise levels first (see ProbeController._topdown_live).
                    current_sigma_min = 0.0
                    current_band_t = probe_ctrl.band_t
                    current_band_max = topdown_band_sigma(current_band_t)
                else:
                    current_sigma_min = compute_scheduled_sigma_min(
                        {'type': 'static', 't_start': probe_ctrl.current_T}, progress)
            elif t_schedule.get('type') == 'topdown':
                # Blur eligible at every noise level BELOW the cutoff; the sampler
                # ANDs the third field on top (see InfiniteSampler). An infinite
                # cutoff is written as the plain 2-tuple, bit-identical to T=0.
                current_sigma_min = 0.0
                current_band_t = compute_topdown_band(t_schedule, progress)
                current_band_max = topdown_band_sigma(current_band_t)
            else:
                current_sigma_min = compute_scheduled_sigma_min(t_schedule, progress)
            if not (is_per_group or is_policy):   # these wrote their own annotations above
                progress_t_value = sigma_min_to_t(current_sigma_min)
            if not (is_per_group or is_policy) and (current_sigma_min != last_scheduled_sigma_min
                                     or current_band_max != last_band_max):
                ann = ((current_sigma_min, 0.0) if current_band_max == float('inf')
                       else (current_sigma_min, 0.0, current_band_max))
                for fname in corrupt_filenames:
                    annotations[fname] = ann
                    # Mirror into the dict the sampler reads, otherwise the
                    # schedule only changes the loss weighting and never the
                    # set of images eligible at the sampled sigma.
                    dataset_obj.annotations[fname] = ann
                last_scheduled_sigma_min = current_sigma_min
                last_band_max = current_band_max

        # Accumulate gradients.
        optimizer.zero_grad(set_to_none=True)
        for round_idx in range(num_accumulation_rounds):
            with misc.ddp_sync(ddp, (round_idx == num_accumulation_rounds - 1)):
                dataset_item = next(dataset_iterator)
                images = dataset_item["image"].to(device)    
                labels = dataset_item["label"].to(device)  # attention: this is NOT the label for good or bad image. This is more like a class label (dog, cat, etc.)
                cls_labels = dataset_item.get("corruption_label", torch.zeros_like(labels)).to(device)

                if overwrite_cls_labels_path is not None:
                    cls_labels = torch.tensor([dataset_cls_labels[x] for x in dataset_item['filename']], device=device)
                
                batch_annotations = [annotations[x] for x in dataset_item['filename']]

                if ambient_target == 'floor':
                    # Ambient-o (paper Sec. 3.1, App. E; our ImageNet code): a low-quality image used at sigma_t above
                    # its floor is noised to the floor and the loss targets that noised image. With crops (sigma_max
                    # > 0) the original rule is kept.
                    sigma_tn = torch.tensor([x[0] if x[1] == 0 else min(x[0], x[1]) for x in batch_annotations], device=device)
                else:
                    sigma_tn = torch.tensor([min(x[0], x[1]) for x in batch_annotations], device=device)
                sigma_t = torch.tensor([dataset_sampler.sampled_sigmas[x] for x in dataset_item['filename']], device=device)

                # ambient-crops: this means that the image is used in the (0, t_min) range
                sigma_tn = torch.where(sigma_tn > sigma_t, torch.zeros_like(sigma_tn), sigma_tn)
                if os.environ.get('AMBIENT_DEBUG') == '1' and cur_tick < 2 and round_idx == 0 and dist.get_rank() == 0:
                    for fn, a, st, stn in list(zip(dataset_item['filename'], batch_annotations, sigma_t.tolist(), sigma_tn.tolist()))[:12]:
                        print(f'AMBIENT_DEBUG tick {cur_tick} {fn} ann={tuple(round(float(v), 4) for v in a)} sigma_t={st:.4f} sigma_tn={stn:.4f}')

                x0, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
                x_tn = x0 + dataset_item["noise"].to(device).to(images.dtype) * sigma_tn[:, None, None, None]

                if crop_size is not None:
                    # get a random crop of the image
                    crop_start_h = torch.randint(0, images.shape[2] - crop_size + 1, (1,))
                    crop_end_h = crop_start_h + crop_size
                    crop_start_w = torch.randint(0, images.shape[3] - crop_size + 1, (1,))
                    crop_end_w = crop_start_w + crop_size
                    x_tn[:, :, :crop_start_h, :] = 0
                    x_tn[:, :, crop_end_h:, :] = 0
                    x_tn[:, :, :, :crop_start_w] = 0
                    x_tn[:, :, :, crop_end_w:] = 0
                    
                loss, x0_pred, sigma, noisy_input = loss_fn(net=ddp, x0=x0, x_tn=x_tn, sigma_tn=sigma_tn, sigma_t=sigma_t, labels=labels, augment_labels=augment_labels, cls_labels=cls_labels)
                bucket_indices = ambient_utils.utils.bucketize(sigma.squeeze(), 4)

                # every 100 steps save the images
                if cur_tick % 100 == 0 and dist.get_rank() == 0:
                    ambient_utils.save_images(images, os.path.join(run_dir, f"batch_images_{cur_tick}.png"), save_wandb=True)
                    ambient_utils.save_images(x_tn, os.path.join(run_dir, f"current_sigma_images_{cur_tick}.png"), save_wandb=True)
                    ambient_utils.save_images(noisy_input, os.path.join(run_dir, f"inputs_{cur_tick}.png"), save_wandb=True)
                    if 'CLS' not in network_kwargs.class_name:
                        ambient_utils.save_images(x0_pred, os.path.join(run_dir, f"outputs_{cur_tick}.png"), save_wandb=True)
                
                training_stats.report('Loss/loss', loss)

                for bucket_idx in range(4):
                    training_stats.report(f'Loss/bucket_{bucket_idx}', loss[bucket_indices == bucket_idx])

                # What fraction of the batch is corrupt data? For dynamic-T runs
                # this is the schedule's actual effect: T controls eligibility, so
                # raising T pushes this fraction down. Logged because a silent
                # drop to ~0 is exactly how the sentinel bug hid for two rounds
                # of experiments.
                #
                # NB the reported fraction lags the printed T slightly: the
                # DataLoader prefetches num_workers*prefetch_factor*batch images
                # (4096 at our settings), chosen under the previous threshold.
                # That is 0.2% of a 2000-kimg run, but it dominates very short
                # smoke tests, so don't read the first few ticks of those.
                if len(corrupt_filenames) > 0:
                    is_corrupt = torch.tensor(
                        [1.0 if fn in corrupt_filenames else 0.0
                         for fn in dataset_item['filename']], device=device)
                    training_stats.report('Data/corrupt_fraction', is_corrupt)
                    training_stats.report('Data/scheduled_sigma_min',
                                          torch.full_like(is_corrupt, float(current_sigma_min)))
                    tick_corrupt_seen += int(is_corrupt.sum().item())
                    tick_batch_seen += is_corrupt.numel()

                loss.sum().mul(loss_scaling / batch_gpu_total).backward()

        torch.nn.utils.clip_grad_norm_(ddp.parameters(), clip)

        # Update weights.
        for g in optimizer.param_groups:
            g['lr'] = optimizer_kwargs['lr'] * min(cur_nimg / max(lr_rampup_kimg * 1000, 1e-8), 1)
        for param in net.parameters():
            if param.grad is not None:
                torch.nan_to_num(param.grad, nan=0, posinf=1e5, neginf=-1e5, out=param.grad)
        optimizer.step()

        # Update EMA.
        ema_halflife_nimg = ema_halflife_kimg * 1000
        if ema_rampup_ratio is not None:
            ema_halflife_nimg = min(ema_halflife_nimg, cur_nimg * ema_rampup_ratio)
        ema_beta = 0.5 ** (batch_size / max(ema_halflife_nimg, 1e-8))
        for p_ema, p_net in zip(ema.parameters(), net.parameters()):
            p_ema.copy_(p_net.detach().lerp(p_ema, ema_beta))

        # Perform maintenance tasks once per tick.
        cur_nimg += batch_size
        done = (cur_nimg >= total_kimg * 1000)
        if (not done) and (cur_tick != 0) and (cur_nimg < tick_start_nimg + kimg_per_tick * 1000):
            continue

        # Print status line, accumulating the same information in training_stats.
        tick_end_time = time.time()
        tick_corrupt_frac = (tick_corrupt_seen / tick_batch_seen) if tick_batch_seen else float('nan')
        # The first ticks are unusable for this: the DataLoader prefetches thousands of images
        # under the previous annotations, so tick 0 reports corrupt 0.000 whatever the schedule
        # says. Counting them would credit the run with ~50 kimg of clean exposure it never had
        # -- on a 400-kimg total that is a tenth of the control variable.
        if probe_ctrl is not None and tick_batch_seen and np.isfinite(tick_corrupt_frac) and cur_tick >= 2:
            _clean_frac = 1.0 - tick_corrupt_frac
            cum_clean_kimg += _clean_frac * (cur_nimg - last_exposure_nimg) / 1000.0
            probe_ctrl.observed_clean_kimg = cum_clean_kimg
            probe_ctrl.observed_clean_frac = _clean_frac
            if progress_t_value <= 1e-6:
                # the clean share while blur is still in use, i.e. the controller's `a`
                probe_ctrl.clean_frac_at_zero = _clean_frac
        if is_policy and tick_batch_seen and np.isfinite(tick_corrupt_frac) and cur_tick >= 2:
            pol_clean_frac = 1.0 - tick_corrupt_frac
            pol_cum_clean_kimg += pol_clean_frac * (cur_nimg - last_exposure_nimg) / 1000.0
            if dist.get_rank() == 0:
                with open(pol_state_path + '.tmp', 'w') as _f:
                    json.dump({'cum_clean_kimg': pol_cum_clean_kimg, 'clean_frac': pol_clean_frac,
                               'kimg': cur_nimg / 1e3}, _f)
                os.replace(pol_state_path + '.tmp', pol_state_path)
        if cur_tick < 2:
            last_exposure_nimg = cur_nimg     # skipped span, not credited either way
        last_exposure_nimg = cur_nimg
        tick_corrupt_seen = 0
        tick_batch_seen = 0
        fields = []
        fields += [f"tick {training_stats.report0('Progress/tick', cur_tick):<5d}"]
        fields += [f"kimg {training_stats.report0('Progress/kimg', cur_nimg / 1e3):<9.1f}"]
        fields += [f"time {dnnlib.util.format_time(training_stats.report0('Timing/total_sec', tick_end_time - start_time)):<12s}"]
        fields += [f"sec/tick {training_stats.report0('Timing/sec_per_tick', tick_end_time - tick_start_time):<7.1f}"]
        fields += [f"sec/kimg {training_stats.report0('Timing/sec_per_kimg', (tick_end_time - tick_start_time) / (cur_nimg - tick_start_nimg) * 1e3):<7.2f}"]
        fields += [f"maintenance {training_stats.report0('Timing/maintenance_sec', maintenance_time):<6.1f}"]
        fields += [f"cpumem {training_stats.report0('Resources/cpu_mem_gb', psutil.Process(os.getpid()).memory_info().rss / 2**30):<6.2f}"]
        fields += [f"gpumem {training_stats.report0('Resources/peak_gpu_mem_gb', torch.cuda.max_memory_allocated(device) / 2**30):<6.2f}"]
        fields += [f"reserved {training_stats.report0('Resources/peak_gpu_mem_reserved_gb', torch.cuda.max_memory_reserved(device) / 2**30):<6.2f}"]
        if t_schedule is not None:
            fields += [f"T {progress_t_value:<5.3f}"]
            if current_band_max != float('inf'):
                fields += [f"Thi {current_band_t:<5.3f}"]
            fields += [f"corrupt {tick_corrupt_frac:<5.3f}"]
        if probe_ctrl is not None:
            # Cumulative probe cost as a fraction of wall clock -- the budget the
            # method has to stay inside to be worth calling cheap.
            share = probe_ctrl.total_seconds / max(tick_end_time - start_time, 1e-9)
            fields += [f"probes {probe_ctrl.n_probes:<3d}"]
            fields += [f"Traw {probe_ctrl.raw_T:<5.3f}"]
            fields += [f"probe_ovh {100 * share:<4.1f}%"]
            if probe_ctrl.controller == "exposure":
                fields += [f"cleanep {cum_clean_kimg * 1000.0 / max(n_clean_images, 1):<6.0f}"]
                if probe_ctrl.withdraw_kimg is not None:
                    fields += [f"drop@ {probe_ctrl.withdraw_kimg:<6.0f}"]
        torch.cuda.reset_peak_memory_stats()
        dist.print0(' '.join(fields))

        # Check for abort.
        if (not done) and dist.should_stop():
            done = True
            dist.print0()
            dist.print0('Aborting...')

        # Save network snapshot.
        if (snapshot_ticks is not None) and (done or cur_tick % snapshot_ticks == 0):
            data = dict(ema=ema, loss_fn=loss_fn, augment_pipe=augment_pipe, dataset_kwargs=dict(dataset_kwargs))
            for key, value in data.items():
                if isinstance(value, torch.nn.Module):
                    value = copy.deepcopy(value).eval().requires_grad_(False)
                    misc.check_ddp_consistency(value)
                    data[key] = value.cpu()
                del value # conserve memory
            if dist.get_rank() == 0:
                with open(os.path.join(run_dir, f'network-snapshot-{cur_nimg//1000:06d}.pkl'), 'wb') as f:
                    pickle.dump(data, f)
            del data # conserve memory

        # Save full dump of the training state.
        if (state_dump_ticks is not None) and (done or cur_tick % state_dump_ticks == 0) and cur_tick != 0 and dist.get_rank() == 0:
            torch.save(dict(net=net, optimizer_state=optimizer.state_dict()), os.path.join(run_dir, f'training-state-{cur_nimg//1000:06d}.pt'))
            # KEEP_LAST_DUMPS=k keeps only the k newest resumable checkpoints (state dump + its
            # same-kimg snapshot). Dumping every tick for preemption otherwise leaves ~36GB per
            # run until it finishes, which a shared 1TB scratch cannot hold for 20 runs at once.
            # KEEP_SNAPSHOTS=1 prunes only the state dumps and keeps every network snapshot (training curves).
            keep = int(os.environ.get('KEEP_LAST_DUMPS', '0'))
            keep_snaps = os.environ.get('KEEP_SNAPSHOTS', '0') == '1'
            if keep > 0:
                dumps = sorted(f for f in os.listdir(run_dir) if re.fullmatch(r'training-state-\d{6}\.pt', f))
                for old in dumps[:-keep]:
                    kimg_tag = old[len('training-state-'):-len('.pt')]
                    for stale in (old,) if keep_snaps else (old, f'network-snapshot-{kimg_tag}.pkl'):
                        try:
                            os.remove(os.path.join(run_dir, stale))
                        except FileNotFoundError:
                            pass

        # Update logs.
        training_stats.default_collector.update()
        if dist.get_rank() == 0:
            if stats_jsonl is None:
                stats_jsonl = open(os.path.join(run_dir, 'stats.jsonl'), 'at')
            stats_jsonl.write(json.dumps(dict(training_stats.default_collector.as_dict(), timestamp=time.time())) + '\n')
            # report to wandb
            for key, value in training_stats.default_collector.as_dict().items():
                wandb.log({key: value}, step=cur_tick * snapshot_ticks)
            stats_jsonl.flush()
        dist.update_progress(cur_nimg // 1000, total_kimg)

        # Update state.
        cur_tick += 1
        tick_start_nimg = cur_nimg
        tick_start_time = time.time()
        maintenance_time = tick_start_time - tick_end_time
        if done:
            break

    # Done.
    dist.print0()
    dist.print0('Exiting...')

#----------------------------------------------------------------------------


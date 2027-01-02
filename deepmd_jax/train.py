import datetime
import time
from functools import partial
from typing import List, Union

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import acceleration
from .data import (
    Dataset, batch_rows, compute_lattice_candidate, get_atomic_stats,
    prediction_capacity, prediction_lattice, set_sampling_stream, stabilize_neighbor_capacity, wrap_frames,
)
from .dpmodel import DPModel
from .utils import (
    _native_model, assert_type_idx_in_valid_types, check_training_health, checked_update, compress_model,
    dplr_charges, get_max_nbrs,
    get_p3mlr_fn, get_p3mlr_grid_size, load_model, neighborlist_is_efficient, pack_type_params,
    save_model, selected_type_blocks, type_blocks, validate_species, validation_sampling,
)


_BLOCKED_NEIGHBOR_MARGIN = 1e-4


def _dataset_params(model_type, selection, prefix, config):
    components = {'atomic': 3, 'atomic_scalar': 1, 'atomic_t2': 9}
    return dict(atomic_sel=selection, atomic_data_prefix=prefix if model_type in components else None,
                atomic_components=components.get(model_type), deepmd_type_map=config.get('deepmd_type_map'))


def _validate_wannier_data(model, dataset, ntypes):
    """Check every source, rejecting unmapped index assumptions across formats."""
    for leaf in dataset.get_leaves():
        validate_species(
            model.params, leaf.type_idx, dataset.chemical_types, ntypes,
            deepmd_type_map=getattr(leaf, "deepmd_type_map", None),
            require_matching_metadata=True,
        )


def train(
    *,
    model_type: str = None,
    rcut: float = None,
    train_data_path: Union[str, List[str]] = None,
    val_data_path: Union[str, List[str]] = None,
    save_path: str = 'model.pkl',
    step: int = 1000000,
    mp: bool = False,
    atomic_sel: List[int] = None,
    embed_widths: List[int] = [32, 32, 64],
    embed_mp_widths: List[int] = [64, 64, 64],
    fit_widths: List[int] = None,
    axis_neurons: int=12,
    lr: float = None,
    batch_size: int = None,
    val_batch_size_ratio: int = 4,
    compress: bool = True,
    print_every: int = 1000,
    atomic_data_prefix: str = None,
    s_pref_e: float = 0.02,
    l_pref_e: float = 1,
    s_pref_f: float = 1000,
    l_pref_f: float = 1,
    s_pref_v: float = 0,
    l_pref_v: float = 0,
    dplr_wannier_model_path: str = None,
    dplr_q_atoms: List[float] = None,
    dplr_q_wc: List[float] = None,
    dplr_beta: float = 0.4,
    dplr_resolution: float = 5,
    lr_limit: float = 1e-6,
    beta2: float = 0.99,
    decay_steps: int = 5000,
    getstat_bs: int = 64,
    label_bs: int = 256,
    print_loss_smoothing: int = 20,
    compress_Ngrids: int = 1024,
    compress_r_min: float = 0.6,
    seed: int = None,
    loss: str = 'l1-mixed',
    hybrid: bool = False,
    obs_s_pref: float = 0.005,
    obs_l_pref: float = 0.1,
    obs_train_data_path: Union[str, List[str], List[List[str]]] = None,
    obs_batch_size: int = 8,
    obs_temperature: Union[float, list] = None,
    obs_target: Union[float, str, list, None] = None,
    obs_step_every: int = 1,
    use_neighbor_list_when_possible: bool = True,
    init_model_path: str = None,
    fitting_only: bool = False,
    adjust_energy_bias: bool = False,
    training_layout: str = "auto",
):
    '''
        Entry point for training deepmd-jax models.

        Input arguments:
            model_type:
                 'energy' (standard force field),
                 'atomic' (predicts per-atom 3-vectors, e.g. Wannier centroid),
                 'atomic_t2' (predicts per-atom symmetric 3x3 tensors, e.g. polarizability),
                 'atomic_scalar' (predicts one invariant scalar per selected atom),
                 'dplr' (force field w/ long-range electrostatics).
            rcut: cutoff radius (Angstrom) for the model.
            save_path: path to save the trained model.
            train_data: path to training data (str) or list of paths to training data (List[str]).
            val_data: path to validation data (str) or list of paths to validation data (List[str]).
            step: number of primary optimizer updates. Zero saves the initialized model.
                Depending on dataset size, expect 1e5-1e7 for energy models and 1e5-1e6 for wannier models.
            mp: whether to use message passing model for more accuracy at a higher cost.
            atomic_sel: Selects the atom types for prediction. Must be provided for atomic models.
            embed_widths: Widths of the embedding neural network.
            embed_mp_widths: Widths of the embedding neural network in message passing. Only used when mp == True.
            fit_widths: Widths of the fitting neural network.
            axis_neurons: Number of axis neurons to project the atomic features before the fitting network. Recommended range: 8-16.
            lr: learning rate at start. If None, defaults to 0.002 for energy and 0.01 for atomic models.
            batch_size: training batch size in frames. If None, use the label_bs budget with a minimum of one frame.
            val_batch_size_ratio: validation batch size / batch_size. Increase for stabler validation loss.
            compress: whether to compress the model after training for faster inference.
            print_every: interval for printing loss and validation.
            atomic_data_prefix: prefix for .npy label files. Defaults to 'atomic_dipole', 'atomic_polarizability', or 'atomic_energy'.
            s_pref_e: starting prefactor for energy loss.
            l_pref_e: limit prefactor for energy loss.
            s_pref_f: starting prefactor for force loss.
            l_pref_f: limit prefactor for force loss.
            s_pref_v: starting per-atom virial-loss prefactor; set nonzero for virial training, recommended same as s_pref_e.
            l_pref_v: limit virial-loss prefactor; recommended same as l_pref_e. Both default to zero (disabled).
                Energy models only; requires configurational virial labels in eV (virial.npy or extended XYZ).
            dplr_wannier_model_path: path to the Deep Wannier model, only used in 'dplr'.
            dplr_q_atoms: charge of atomic cores for each atom type, only used in 'dplr'.
            dplr_q_wc: charge of wannier center/centroid for each type in atomic_sel of the wannier model, only used in 'dplr'.
            dplr_beta: inverse spread of the smoothed point charge distribution, only used in 'dplr'.
            dplr_resolution: higher resolution means denser grid: resolution = 1 / (grid length * beta); only used in 'dplr'.
            lr_limit: learning rate at end of training.
            beta2: adam optimizer parameter.
            decay_steps: learning rate exponentially decays every decay_steps.
            getstat_bs: batch size for initial model statistics and chunk size for optional energy-bias correction.
            label_bs: label budget for automatic batching; always take at least one frame.
            print_loss_smoothing: smoothing factor for loss printing.
            compress_Ngrids: Number of intervals used in compression.
            compress_r_min: A safe lower bound for interatomic distance in the compressed model.
            loss: loss function type, 'l1-mixed' or 'l2'.
                    'l1-mixed': MAE over configs/atoms, but RMS within each force/atomic vector or virial tensor; more robust to data outliers.
                    'l2': MSE over all entries. This was the old default.
            use_neighbor_list_when_possible: use a simple training neighborlist when the lattice candidate count is one.
            init_model_path: initialize from a saved model, retaining its architecture, type mapping, statistics, and biases; architecture arguments are ignored. Starts a new optimizer.
            fitting_only: train only fitting networks; requires init_model_path. Otherwise all network parameters are trained.
            seed: controls parameter initialization, training sampling and independent validation sampling.
            training_layout: auto, native, blocked or vectorized. Does not change the checkpoint format.
            adjust_energy_bias: refit per-type biases to mean training energy residuals for a loaded energy/dplr model; ignored otherwise. Defaults to False.
        --- Input arguments specific for hybrid ab initio and empirical models:
            hybrid: whether to train hybrid ab initio and empirical models.
            obs_train_data_path: paths to training data with trajectories with observable values.
            obs_batch_size: training batch size for observable loss in number of frames.
            obs_s_pref: starting prefactor for observable loss.
            obs_l_pref: limit prefactor for observable loss.
            obs_temperature: Temperature of the system (K). Used in the reweighting of observables.
            obs_target: Target value of the observable to be learned. Can be a float or a path to a .npy file containing (single or multiple) values for each configuration in different lines.
            obs_step_every: evaluate and optimize observable loss function every this many steps.
    '''
    
    TIC = time.time()
    acceleration.maybe_enable_env_compilation_cache()
    if jax.device_count() > 1:
        print('# Note: Currently only one device will be used for training.')

    params = {}
    if init_model_path is not None:
        model, variables = load_model(init_model_path, replicate=False)
        params = dict(model.params)
        model_type, rcut, mp = params['type'], params['rcut'], params.get('use_mp', False)
        atomic_sel = list(params['nsel']) if params['atomic'] else None
    if model_type is None or rcut is None or train_data_path is None:
        raise ValueError('Provide train_data_path, and model_type and rcut unless init_model_path is set.')
    if batch_size is not None and (not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
        raise ValueError("batch_size must be a positive integer.")
    if step < 0 or int(step) != step or decay_steps <= 0:
        raise ValueError("step must be a nonnegative integer and decay_steps must be positive.")
    if fitting_only and init_model_path is None:
        raise ValueError('fitting_only requires init_model_path.')
    use_virial = s_pref_v != 0 or l_pref_v != 0
    if use_virial and model_type != 'energy':
        raise ValueError("Nonzero s_pref_v or l_pref_v requires model_type='energy'; virial training is not supported otherwise.")

    if init_model_path is None:
        if fit_widths is None:
            if model_type not in ('atomic', 'atomic_t2'):
                fit_widths = [128, 128, 128]
            else:
                width = embed_mp_widths[-1] if mp else embed_widths[-1]
                fit_widths = [width, width, width]
        for i in range(len(embed_widths)-1):
            if embed_widths[i+1] % embed_widths[i] != 0:
                raise ValueError('embed_widths[i] must divide embed_widths[i+1]')
        if mp:
            if embed_widths[-1] != embed_mp_widths[0]:
                raise ValueError('embed_widths[-1] must equal embed_mp_widths[0].')
            for previous, current in zip(embed_mp_widths, embed_mp_widths[1:]):
                if current % previous and previous % current:
                    raise ValueError("Adjacent MP widths must be integer multiples of one another.")
        for i in range(len(fit_widths)-1):
            if fit_widths[i+1] != fit_widths[i] != 0:
                print('# Warning: it is recommended to use the same width for all layers in the fitting network.')
        if model_type in ('atomic', 'atomic_t2'):
            if mp:
                if embed_mp_widths[-1] != fit_widths[-1]:
                    raise ValueError('For atomic mp models, embed_mp_widths[-1] must equal fit_widths[-1].')
            else:
                if embed_widths[-1] != fit_widths[-1]:
                    raise ValueError('For atomic models, embed_widths[-1] must equal fit_widths[-1].')
    assert loss in ('l1-mixed', 'l2'), 'loss must be "l1-mixed" or "l2"'
    # load dataset
    if 'atomic' in model_type and atomic_data_prefix is None:
        atomic_data_prefix = params.get('atomic_data_prefix') or {'atomic':'atomic_dipole', 'atomic_t2':'atomic_polarizability', 'atomic_scalar':'atomic_energy'}[model_type]
    if model_type in ('energy', 'dplr'):
        labels = ['coord', 'box', 'force', 'energy'] + (['virial'] if use_virial else [])
    elif 'atomic' in model_type:
        labels = ['coord', 'box', atomic_data_prefix]
        print(f'# Using {atomic_data_prefix}.npy as dataset labels.')
        assert type(atomic_sel) == list, ' Must provide atomic_sel properly for an atomic model.'
    else:
        raise ValueError('model_type should be "energy", "atomic", "atomic_t2", "atomic_scalar", or "dplr".')
    data_params = _dataset_params(model_type, atomic_sel, atomic_data_prefix, params)
    train_data = Dataset(
        train_data_path, labels, data_params, chemical_types=params.get('chemical_types'),
    )
    ntypes = params.get('ntypes', train_data.ntypes)
    if getattr(train_data, 'deepmd_type_map', None) is not None:
        data_params['deepmd_type_map'] = train_data.deepmd_type_map

    may_share_capacity = (
        training_layout in ('auto', 'blocked') and not hybrid and jax.device_count() == 1
        and (not mp or model_type in ('energy', 'dplr'))
    )
    neighbor_margin = _BLOCKED_NEIGHBOR_MARGIN if may_share_capacity else 0.0

    def prepare_data(data):
        valid_types = params.get('valid_types', train_data.valid_types)
        for leaf in data.get_leaves():
            assert_type_idx_in_valid_types(leaf.type_idx, valid_types)
        data.fill_type(ntypes)
        data.compute_lattice_candidate(rcut, use_neighbor_list_when_possible, mp, neighbor_margin=neighbor_margin)
    if params and train_data.chemical_types is not None and params.get('chemical_types') is None:
        raise ValueError('init_model_path has no chemical_types; use DeepMD data with the original type indices.')
    # Statistics and initialization draw frames before the first optimization step.
    if seed is None:
        seed = int(np.random.randint(65536))
    training_stream = np.random.RandomState(int(seed) % (2 ** 32))
    set_sampling_stream(train_data, training_stream)
    prepare_data(train_data)
    chemical_types = train_data.chemical_types

    # Setup for hybrid training
    if hybrid:
        if model_type != 'energy':
            raise ValueError('For hybrid models model_type has to be energy')
        labels_obs = [l for l in labels if l not in ('force', 'virial')] + ['observable']
        # Validate and normalize obs_train_data_path
        if obs_train_data_path is None:
            raise ValueError('Must provide obs_train_data_path for hybrid models.')
        if isinstance(obs_train_data_path, str):
            obs_train_data_path = [obs_train_data_path]
        elif isinstance(obs_train_data_path, list):
            if len(obs_train_data_path) == 0:
                raise ValueError('obs_train_data_path list cannot be empty.')
            for i, path in enumerate(obs_train_data_path):
                if not isinstance(path, str):
                    raise ValueError(f'obs_train_data_path[{i}] must be a string, got {type(path).__name__}')
        else:
            raise ValueError(f'obs_train_data_path must be a string or list of strings, got {type(obs_train_data_path).__name__}')
        # Validate and normalize obs_temperature
        if obs_temperature is None:
            raise ValueError('Must provide obs_temperature for hybrid models.')
        if isinstance(obs_temperature, (int, float)):
            obs_temperature = [obs_temperature]
        elif isinstance(obs_temperature, list):
            if len(obs_temperature) == 0:
                raise ValueError('obs_temperature list cannot be empty.')
        else:
            raise ValueError(f'obs_temperature must be a number or list of numbers, got {type(obs_temperature).__name__}')
        for i, temp in enumerate(obs_temperature):
            if not isinstance(temp, (int, float)):
                raise ValueError(f'obs_temperature[{i}] must be a number, got {type(temp).__name__}')
            if temp <= 0:
                raise ValueError(f'obs_temperature[{i}] must be positive, got {temp} K')
        # Validate and normalize obs_target
        if obs_target is None:
            raise ValueError('Must provide obs_target for hybrid models')
        if isinstance(obs_target, (int, float)):
            obs_target = [obs_target]
        elif isinstance(obs_target, str):
            try:
                obs_target = [np.load(obs_target)]
            except Exception as e:
                raise ValueError(f'Failed to load obs_target from file {obs_target}: {e}')
        elif isinstance(obs_target, list):
            if len(obs_target) == 0:
                raise ValueError('obs_target list cannot be empty.')
            parsed_obs_target = []
            for i, item in enumerate(obs_target):
                if isinstance(item, str):
                    try:
                        loaded = np.load(item)
                        parsed_obs_target.append(loaded)
                    except Exception as e:
                        raise ValueError(f'Failed to load obs_target[{i}] from file {item}: {e}')
                elif isinstance(item, (int, float)):
                    parsed_obs_target.append(item)
                else:
                    raise ValueError(f'obs_target[{i}] must be a number or path string, got {type(item).__name__}')
            obs_target = parsed_obs_target
        else:
            raise ValueError(f'obs_target must be a number, file path, or list, got {type(obs_target).__name__}')
        n_temps = len(obs_temperature)
        n_targets = len(obs_target)
        n_paths = len(obs_train_data_path)
        if n_temps != n_targets:
            raise ValueError(f'Length mismatch: obs_temperature has {n_temps} entries, but obs_target has {n_targets} entries. They must be equal.')
        if n_temps != n_paths:
            raise ValueError(f'Length mismatch: obs_temperature has {n_temps} entries, but obs_train_data_path has {n_paths} entries. They must be equal.')
        # Load observable data
        train_data_obs = []
        for i in range(n_paths):
            single_data_obs = Dataset(
                obs_train_data_path[i], labels_obs, data_params, chemical_types=chemical_types,
            )
            set_sampling_stream(single_data_obs, training_stream)
            prepare_data(single_data_obs)
            train_data_obs.append(single_data_obs)

    use_val_data = val_data_path is not None
    if use_val_data:
        val_data = Dataset(
            val_data_path, labels, data_params, chemical_types=chemical_types,
        )
        prepare_data(val_data)
    else:
        val_data = None

    # Subtract the long-range labels before fitting the residual potential.
    if model_type == 'dplr':

        if init_model_path is not None:
            dplr_q_atoms, dplr_q_wc = params['dplr_q_atoms'], params['dplr_q_wc']
            dplr_beta, dplr_resolution = params['dplr_beta'], params['dplr_resolution']
        elif type(dplr_wannier_model_path) is not str:
            raise ValueError('Must properly provide dplr_wannier_model_path (path to your trained Wannier model) for model_type "dplr".')
        if type(dplr_q_atoms) is not list:
            raise ValueError('Must properly provide dplr_q_atoms for model_type "dplr".')
        if type(dplr_q_wc) is not list:
            raise ValueError('Must properly provide dplr_q_wc for model_type "dplr".')
        wc_model, wc_variables = params['dplr_wannier_model_and_variables'] if init_model_path is not None else load_model(dplr_wannier_model_path, replicate=False)
        _validate_wannier_data(wc_model, train_data, ntypes)
        if use_val_data:
            _validate_wannier_data(wc_model, val_data, ntypes)
        if len(dplr_q_atoms) != ntypes or not np.isfinite(dplr_q_atoms).all():
            raise ValueError("dplr_q_atoms requires one finite charge per type.")
        if len(dplr_q_wc) != len(wc_model.params['nsel']) or not np.isfinite(dplr_q_wc).all():
            raise ValueError('dplr_q_wc must correspond to atomic_sel of the Wannier model.')
        subsets = train_data.get_flattened_data()
        if use_val_data:
            subsets += val_data.get_flattened_data()
        print('# Building short-range dataset...', end='')
        tic_sr = time.time()
        batch_cache = {}
        for subset in subsets:
            process_long_range_subset(
                subset, dplr_q_atoms, dplr_q_wc, dplr_beta, dplr_resolution, wc_model, wc_variables,
                batch_cache=batch_cache, use_neighbor_list_when_possible=use_neighbor_list_when_possible,
            )
        batch_cache.clear()
        print(' Done. Time: %d s' % (time.time() - tic_sr))

    if init_model_path is None:
        atomic_stats = get_atomic_stats(train_data, atomic_sel) if 'atomic' in model_type else None

        params = {
            'type': model_type,
            'atomic_data_prefix': atomic_data_prefix if 'atomic' in model_type else None,
            'embed_widths': embed_widths[:-1] if mp else embed_widths,
            'embedMP_widths': embed_widths[-1:] + embed_mp_widths if mp else None,
            'fit_widths': fit_widths,
            'axis': axis_neurons,
            'Ebias': atomic_stats[0] if model_type == 'atomic_scalar' else (None if 'atomic' in model_type else train_data.fit_energy()),
            'rcut': rcut,
            'use_2nd': True,
            'use_mp': mp,
            'atomic': 'atomic' in model_type,
            'hybrid': hybrid,
            'nsel': atomic_sel if 'atomic' in model_type else None,
            'out_norm': atomic_stats[1] if 'atomic' in model_type else 1.,
            **train_data.get_stats(rcut, getstat_bs),
        }
        if model_type == 'dplr':
            params.update({
                'dplr_wannier_model_and_variables': (wc_model, wc_variables),
                'dplr_q_atoms': dplr_q_atoms,
                'dplr_q_wc': dplr_q_wc,
                'dplr_beta': dplr_beta,
                'dplr_resolution': dplr_resolution,
            })

    train_leaves = train_data.get_leaves()
    max_leaf_counts = np.max(
        [np.bincount(leaf.type_idx, minlength=params["ntypes"]) for leaf in train_leaves],
        axis=0,
    )
    n_compositions = len({
        (
            tuple(leaf.type_idx),
            bool(leaf.lattice_args["use_neighborlist"]),
            int(leaf.lattice_args["lattice_max"]),
        )
        for leaf in train_leaves
    })
    layout = acceleration.training_layout(
        training_layout, model_type, mp=mp, hybrid=hybrid,
        single_device=jax.device_count() == 1, device=jax.devices()[0],
        complete_types=len(params["valid_types"]) > 0,
        steps=step,
        type_counts=max_leaf_counts,
        nsel=params.get("nsel"),
        n_compositions=n_compositions,
    )
    # Restart requires a layout that accepts separate type-pair weights.
    if init_model_path is not None and layout == "vectorized" and not params["atomic"] and not mp:
        if training_layout != "auto":
            raise ValueError("Use native or blocked when restarting a non-MP energy checkpoint")
        layout = "native"
    block_training = layout == "blocked"
    print(f"# Training layout: {layout}")
    if init_model_path is None:
        params["batch_types"] = layout != "native"
        model = DPModel(params)

        batch, type_idx, lattice_args = train_data.get_batch(1)
        static_args = _get_static_args(type_idx, lattice_args)
        key = jax.random.PRNGKey(seed)
        positions = batch['coord'][0]
        box = batch['box'][0]
        if block_training:
            # Native module paths and RNG keys follow active valid_types order.
            valid = [int(t) for t in params['valid_types']]
            count = len(valid)
            nsel_pos = [valid.index(int(t)) for t in params['nsel']] if params['atomic'] else None
            native = DPModel(dict(params, batch_types=False))
            dummy = jnp.zeros((count, 3), dtype=positions.dtype)
            arguments = nn.FrozenDict(type_idx=tuple(valid))
            # Avoid compiling a separate initialization graph for every type pair.
            initial = native.lazy_init(
                key, jax.ShapeDtypeStruct(dummy.shape, dummy.dtype), jax.ShapeDtypeStruct((3, 3), dummy.dtype),
                arguments,
            )
            variables = {'params': pack_type_params(initial['params'], count, mp, atomic=params['atomic'], nsel=nsel_pos)}
        elif layout == 'vectorized' and not params['atomic'] and not mp:
            # Always create the stacked parameters, even if the sampled leaf omits a trained species.
            valid = tuple(int(t) for t in params['valid_types'])
            shape = jax.ShapeDtypeStruct((len(valid), 3), jax.dtypes.canonicalize_dtype(positions.dtype))
            cell = jax.ShapeDtypeStruct((3, 3), jax.dtypes.canonicalize_dtype(box.dtype))
            variables = model.lazy_init(key, shape, cell, nn.FrozenDict(type_idx=valid))
        elif mp:
            # Avoid compiling a separate random-initialization graph for every pair.
            shape = jax.ShapeDtypeStruct(positions.shape, jax.dtypes.canonicalize_dtype(positions.dtype))
            cell = jax.ShapeDtypeStruct(box.shape, jax.dtypes.canonicalize_dtype(box.dtype))
            variables = model.lazy_init(key, shape, cell, static_args)
        else:
            variables = jax.jit(model.init, static_argnums=3)(key, positions, box, static_args)
    else:
        params["batch_types"] = layout != "native"
        if block_training:
            valid = [int(t) for t in params['valid_types']]
            nsel_pos = [valid.index(int(t)) for t in params['nsel']] if params['atomic'] else None
            variables = {'params': pack_type_params(variables['params'], len(valid), mp, atomic=params['atomic'], nsel=nsel_pos)}
        model = DPModel(dict(params, is_compressed=False, hybrid=hybrid, atomic_data_prefix=atomic_data_prefix))
        variables = {'params': variables['params']}
        print('# Training %s.' % ('fitting networks only' if fitting_only else 'all network parameters'))
        if adjust_energy_bias and not params['atomic']:
            model = _adjust_energy_bias(model, variables, train_data, getstat_bs)
    print('# Model params:', {k:v for k,v in model.params.items() if k not in ('dplr_wannier_model_and_variables', 'batch_types')})
    print('# Model initialized with parameter count %d.' %
           sum(i.size for i in jax.tree_util.tree_flatten(variables)[0]))
    
    # initialize optimizer
    if lr is None:
        lr = 0.002 if 'atomic' not in model_type else 0.01
    if step < decay_steps * 10:
        decay_steps = max(step // 10, 1)
    lr_scheduler = optax.exponential_decay(
        init_value=lr,
        transition_steps=decay_steps,
        decay_rate=(lr_limit / lr) ** (decay_steps / max(step - decay_steps, 1)),
        staircase=True,
    )
    optimizer = optax.adam(
        learning_rate = lr_scheduler, b2 = beta2,
    )
    if fitting_only:
        def fitting_label(path, value):
            return 'fit' if path[1].key.startswith(('fitting_net_', 'stacked_fitting_net_')) else 'freeze'

        labels = jax.tree_util.tree_map_with_path(fitting_label, variables)
        optimizer = optax.multi_transform({'fit': optimizer, 'freeze': optax.set_to_zero()}, labels)
    opt_state = optimizer.init(variables)

    loss_fn, loss_and_grad_fn = model.get_loss_fn(order=loss)
    print(f'# Using {loss} loss function.')
    if hybrid:
        _, loss_and_grad_obs = model.get_observable_loss_fn()
    print('# Optimizer initialized with initial lr = %.1e. Starting training...' % lr)

    if 'atomic' not in model_type:
        quantities = 'efv' if use_virial else 'ef'
        state = {'loss_avg': 0., 'iteration': 0, **{'l%s_avg'%q: 0. for q in quantities}}
    else:
        state = {'loss_avg': 0., 'iteration': 0}
    if hybrid:
        state_obs = {
            k: dict(lobs_avg=0., obs_term_avg=0., obs_mean=0., logweights=[0.], ESS=1.)
            for k in range(len(obs_train_data_path))
        }

    # Match the strong scalar loss types returned by the first optimizer step.
    if not hybrid and params.get('batch_types', False):
        state['iteration'] = jnp.asarray(0)
        for key in state:
            if key != 'iteration':
                state[key] = jnp.zeros((), dtype=jnp.float32)

    # Donate only whole, single-device trees on the measured training paths.
    reuse_buffers = (
        acceleration.long_run() and jax.device_count() == 1 and not hybrid and not fitting_only
        and init_model_path is None and not mp and not use_virial
        and ((model_type == "atomic" and layout == "vectorized")
             or (model_type == "energy" and layout == "blocked"))
    )
    donated = ("variables", "opt_state") if reuse_buffers else ()

    @partial(jax.jit, static_argnames=("static_args",), donate_argnames=donated)
    def train_step(batch, variables, opt_state, state, static_args, healthy):
        r = lr_scheduler(state['iteration']) / lr
        if 'atomic' not in model_type:
            pref = {q: s*r + l*(1-r) for q, s, l in zip(quantities,
                    (s_pref_e, s_pref_f, s_pref_v), (l_pref_e, l_pref_f, l_pref_v))}
            (loss_total, losses), grads = loss_and_grad_fn(variables, batch, pref, static_args)
            for key, value in zip(['loss_avg'] + ['l%s_avg'%q for q in quantities],
                                  [loss_total, *losses]):
                state[key] = state[key] * (1-1/print_loss_smoothing) + value
        else:
            loss_total, grads = loss_and_grad_fn(variables, batch, static_args)
            state['loss_avg'] = state['loss_avg'] * (1-1/print_loss_smoothing) + loss_total
        variables, opt_state, healthy = checked_update(optimizer, variables, opt_state, loss_total, grads, healthy)
        state['iteration'] += 1
        return variables, opt_state, state, healthy
    
    @partial(jax.jit, static_argnames=('static_args', 'obs_position'))
    def train_step_obs(batch, variables, opt_state, state_obs, static_args, iteration, healthy, obs_position=0):
        # JIT needs the current step as an argument to update the loss weight.
        fraction = lr_scheduler(iteration) / lr
        pref = {'obs': obs_s_pref * fraction + obs_l_pref * (1 - fraction)}
        (loss_total, (loss_obs_raw, obs_avg, obs_batch, logweights)), grads = loss_and_grad_obs(
            variables, batch, pref, static_args, obs_temperature[obs_position], obs_target[obs_position],
        )
        state_obs[obs_position]['lobs_avg'] = (
            state_obs[obs_position]['lobs_avg'] * (1 - 1 / print_loss_smoothing)
            + jnp.sqrt(loss_obs_raw) * 1 / print_loss_smoothing
        )
        state_obs[obs_position]['obs_term_avg'] = obs_avg
        state_obs[obs_position]['obs_mean'] = jnp.mean(obs_batch, axis=0)
        state_obs[obs_position]['logweights'] = logweights
        weights = jnp.exp(logweights)
        state_obs[obs_position]['ESS'] = jnp.sum(weights)**2 / jnp.sum(weights ** 2)
        variables, opt_state, healthy = checked_update(optimizer, variables, opt_state, loss_total, grads, healthy)
        return variables, opt_state, state_obs, healthy
    
    @partial(jax.jit, static_argnames=('static_args',), compiler_options=acceleration.md_compiler_options(one_shot=True))
    def val_step(batch, variables, static_args):
        if 'atomic' not in model_type:
            pref = dict.fromkeys(quantities, 1)
            _, losses = loss_fn(variables, batch, pref, static_args)
            return losses
        else:
            return loss_fn(variables, batch, static_args)
        
    # configure batch size
    if batch_size is None:
        print(f'# Auto batch size = max(1, {label_bs} // nlabels_per_frame)')
    else:
        print(f'# Batch size = {batch_size}')
    if hybrid:
        print(f'# Observable loss batch size = {obs_batch_size}')
    def get_batch_train():
        if batch_size is None:
            return train_data.get_batch(label_bs, 'label')
        else:
            return train_data.get_batch(batch_size)

    def get_batch_train_obs(obs_position=0):
        return train_data_obs[obs_position].get_batch(obs_batch_size)

    def get_batch_val():
        ret = []
        for _ in range(val_batch_size_ratio):
            if batch_size is None:
                ret.append(val_data.get_batch(label_bs, 'label'))
            else:
                ret.append(val_data.get_batch(batch_size))
        return ret
        
    def print_step():
        beta_smoothing = print_loss_smoothing * (1 - (1-1/print_loss_smoothing)**(iteration+1))
        line = f'Iter {displayed_step:7d}'
        L_train = state["loss_avg"] / beta_smoothing
        line += f' L {L_train if loss == "l1-mixed" else L_train ** 0.5:7.5f}'
        if 'atomic' not in model_type:
            for q in quantities:
                value = state['l%s_avg'%q] / beta_smoothing
                line += f' L{q.upper()} {value if loss == "l1-mixed" else value ** 0.5:7.5f}'
        if hybrid:
            for obs_position in range(len(obs_train_data_path)):
                line += f' LOBS{obs_position} {float(state_obs[obs_position]["lobs_avg"]):7.5f}'
                line += f' ESS{obs_position} {float(state_obs[obs_position]["ESS"]):7.5f}'
                for obs_item  in range(len(state_obs[obs_position]["obs_term_avg"])):
                    line += f' OBS_REW_{obs_position}_{obs_item} {float(state_obs[obs_position]["obs_term_avg"][obs_item]):7.5f}'
                    line += f' OBS_{obs_position}_{obs_item} {float(state_obs[obs_position]["obs_mean"][obs_item]):7.5f}'
        if use_val_data:
            if 'atomic' not in model_type:
                for q, value in zip(quantities, loss_val.mean(0)):
                    line += f' L{q.upper()}val {value if loss == "l1-mixed" else value ** 0.5:7.5f}'
            else:
                Lval = loss_val.mean()
                line += f' Lval {Lval if loss == "l1-mixed" else Lval ** 0.5:7.5f}'
        line += f' Time {time.time() - tic:.6f}s'
        print(line, flush=True)

    plans = {}
    if 'embeddings' in variables['params']:
        plans = block_training_plans([train_data, val_data], params)

    validation_stream = np.random.RandomState(np.random.SeedSequence(seed).generate_state(1))
    healthy = jnp.bool_(True)
    tic = time.time()
    updates = int(step)
    for iteration in range(updates):
        displayed_step = iteration + 1
        last = iteration + 1 == updates
        report = bool(print_every) and (iteration == 0 or last or displayed_step % print_every == 0)
        batch, type_idx, lattice_args = get_batch_train()
        static_args = _get_static_args(type_idx, lattice_args)
        batch, static_args = planned_batch(batch, static_args, plans)
        variables, opt_state, state, healthy = train_step(
            batch, variables, opt_state, state, static_args, healthy,
        )

        if hybrid and iteration % obs_step_every == 0:
            for i in range(len(obs_train_data_path)):
                batch, type_idx, lattice_args = get_batch_train_obs(obs_position=i)
                static_args = _get_static_args(type_idx, lattice_args)
                variables, opt_state, state_obs, healthy = train_step_obs(
                    batch, variables, opt_state, state_obs, static_args, state['iteration'], healthy, obs_position=i,
                )

        if report or last:
            check_training_health(healthy, displayed_step)
        if not report:
            continue

        if use_val_data:
            with validation_sampling(validation_stream):
                val_batch = get_batch_val()
            loss_val = []
            for v_batch, type_idx, lattice_args in val_batch:
                static_args = _get_static_args(type_idx, lattice_args)
                v_batch, static_args = planned_batch(v_batch, static_args, plans)
                loss_val.append(val_step(v_batch, variables, static_args))
            loss_val = np.asarray(loss_val)
            if not np.isfinite(loss_val).all():
                raise FloatingPointError(f"Nonfinite validation loss at step {displayed_step}.")

        print_step()
        tic = time.time()

    model, variables = _native_model(model, variables)
    # compress, save, and finish
    if compress:
        model, variables = compress_model(
            model, variables, compress_Ngrids, compress_r_min,
        )
    save_model(save_path, model, variables)
    print(f'# Training finished in {datetime.timedelta(seconds=int(time.time() - TIC))}.')


def _inference_variables(model, variables):
    """Pack ordinary single-device DP checkpoints once, outside the frame map."""
    config = model.params
    if (type(model) is not DPModel or jax.device_count() != 1
            or config.get("atomic_t2_head_version") == "full9"
            or config.get("hybrid", False)
            or "embedding_net_0" not in variables["params"]
            or len(config.get("valid_types", ())) == 0):
        return variables
    atomic = config.get("atomic", False)
    valid = [int(t) for t in config["valid_types"]]
    count = len(valid)
    mp = config.get("use_mp", False)
    selected = [valid.index(int(t)) for t in config["nsel"]] if atomic else None
    packed = pack_type_params(variables["params"], count, mp, atomic=atomic, nsel=selected)
    result = {"params": packed}
    if not config.get("is_compressed"):
        return result

    tables = variables["compress_var"]
    pairs = len(selected) * count if atomic else count ** 2
    sizes = (pairs, count ** 2, count ** 2) if mp else (pairs,)
    groups = {}
    start = 0
    for group, size in enumerate(sizes):
        entries = [tables[f"embedding_net_{i}"] for i in range(start, start + size)]
        groups[str(group)] = jax.tree.map(lambda *arrays: jnp.stack(arrays), *entries)
        start += size
    if atomic and not mp:
        result["wannier_tables"] = groups["0"]
    else:
        result["message_tables"] = groups
    return result


def test(
    model_path: str,
    data_path: Union[str, List[str]],
    batch_size: int = 1,
):
    '''
        Testing a trained model on one or more datasets.
        Input arguments:
            model_path: path to the trained model.
            data_path: path, or list of paths, to the data for evaluation.
            batch_size: Increase for potentially faster evaluation, but requires more memory.
    '''
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if jax.device_count() > 1:
        print('# Note: Currently only one device will be used for evaluation.')

    model, variables = load_model(model_path, replicate=False)
    variables = _inference_variables(model, variables)
    if model.params['type'] in ('energy', 'dplr'):
        labels = ['coord', 'box', 'force', 'energy']
        atomic_sel = None
    elif 'atomic' in model.params['type']:
        labels = ['coord', 'box', model.params['atomic_data_prefix']]
        atomic_sel = model.params['nsel']
    else:
        raise ValueError('Model type should be "energy", "atomic", "atomic_t2", "atomic_scalar", or "dplr".')
    data_params = _dataset_params(
        model.params['type'], atomic_sel, model.params.get('atomic_data_prefix'), model.params,
    )
    test_data = Dataset(data_path, labels, data_params, chemical_types=model.params.get('chemical_types'))
    for leaf in test_data.get_leaves():
        assert_type_idx_in_valid_types(leaf.type_idx, model.params['valid_types'])
    test_data.fill_type(model.params['ntypes'])
    test_data.compute_lattice_candidate(
        model.params['rcut'], mp=model.params.get('use_mp', False),
    )
    if 'dplr' in model.params['type']:
        wc_model = model.params["dplr_wannier_model_and_variables"][0]
        _validate_wannier_data(wc_model, test_data, model.params["ntypes"])
        subsets = test_data.get_flattened_data()
        batch_cache = {}
        for subset in subsets:
            process_long_range_subset(
                subset, model.params['dplr_q_atoms'], model.params['dplr_q_wc'], model.params['dplr_beta'],
                model.params['dplr_resolution'], *model.params['dplr_wannier_model_and_variables'],
                keep_long_range=True, batch_cache=batch_cache, max_batch_size=batch_size,
            )
        batch_cache.clear()

    if model.params['type'] in ('energy', 'dplr'):
        evaluate_fn = model.energy_and_force
        stats = {
            'energy': {'sq': 0.0, 'abs': 0.0, 'count': 0},
            'force': {'sq': 0.0, 'abs': 0.0, 'count': 0},
            'force_l1_sum': 0.0,
            'force_l1_count': 0,
            'energy_l1_sum': 0.0,
            'energy_l1_count': 0,
        }
    else:
        key = model.params['atomic_data_prefix']
        evaluate_fn = lambda variables, coord, box, static_args: model.apply(variables, coord, box, static_args)
        stats = {
            key: {'sq': 0.0, 'abs': 0.0, 'count': 0},
            'l1_sum': 0.0,
            'l1_count': 0,
        }
    test_results = []

    evaluate_fn = jax.jit(
        jax.vmap(evaluate_fn, in_axes=(None, 0, 0, None)),
        static_argnames=('static_args',),
        compiler_options=acceleration.md_compiler_options(one_shot=True),
    )

    for leaf in test_data.get_leaves():
        leaf.pointer = 0
        remaining = leaf.nframes
        while remaining > 0:
            bs = min(batch_size, remaining)
            batch, type_idx, lattice_args = leaf.get_batch(bs)
            remaining -= bs

            static_args = _get_static_args(type_idx, lattice_args)
            rows = batch_rows(0, bs, min(batch_size, leaf.nframes))
            pred = evaluate_fn(variables, batch['coord'][rows], batch['box'][rows], static_args)
            pred = jax.tree.map(lambda value: value[:bs], jax.device_get(pred))
            source_index = batch.get('_source_index')

            if model.params['type'] in ('energy', 'dplr'):
                E_pred, F_pred = pred
                E_true = batch['energy']
                F_true = batch['force']
                E_lr = F_lr = None
                if model.params['type'] == 'dplr':
                    E_lr = batch['_dplr_long_range_energy']
                    F_lr = batch['_dplr_long_range_force']
                    E_pred = E_pred + E_lr
                    F_pred = F_pred + F_lr
                    E_true = E_true + E_lr
                    F_true = F_true + F_lr

                type_idx_arr = np.asarray(type_idx, dtype=int)
                for i in range(E_pred.shape[0]):
                    result = {
                        'box': np.asarray(batch['box'][i]).copy(),
                        'type_idx': type_idx_arr.copy(),
                        'predicted_energy': float(np.asarray(E_pred[i])),
                        'true_energy': float(np.asarray(E_true[i])),
                        'predicted_force': np.asarray(F_pred[i]).copy(),
                        'true_force': np.asarray(F_true[i]).copy(),
                    }
                    if model.params['type'] == 'dplr':
                        result['long_range_energy'] = float(np.asarray(E_lr[i]))
                        result['long_range_force'] = np.asarray(F_lr[i]).copy()
                    if source_index is not None:
                        result['_source_index'] = int(np.asarray(source_index[i]))
                    test_results.append(result)

                natoms = F_pred.shape[1]
                dE = (E_pred - E_true) / natoms
                stats['energy']['sq'] += (dE**2).sum()
                stats['energy']['abs'] += np.abs(dE).sum()
                stats['energy']['count'] += dE.size
                stats['energy_l1_sum'] += np.abs(dE).sum()
                stats['energy_l1_count'] += dE.size

                diffF = F_pred - F_true
                stats['force']['sq'] += (diffF**2).sum()
                stats['force']['abs'] += np.abs(diffF).sum()
                stats['force']['count'] += diffF.size
                per_atom = (diffF**2).mean(-1)**0.5
                stats['force_l1_sum'] += per_atom.sum()
                stats['force_l1_count'] += per_atom.size
            else:
                key = model.params['atomic_data_prefix']
                pred_val = pred[0]
                true_val = batch['atomic']

                type_idx_arr = np.asarray(type_idx, dtype=int)
                for i in range(pred_val.shape[0]):
                    result = {
                        'box': np.asarray(batch['box'][i]).copy(),
                        'type_idx': type_idx_arr.copy(),
                        'atomic_data_prefix': key,
                        'predicted_atomic': np.asarray(pred_val[i]).copy(),
                        'true_atomic': np.asarray(true_val[i]).copy(),
                    }
                    if source_index is not None:
                        result['_source_index'] = int(np.asarray(source_index[i]))
                    test_results.append(result)

                diff = pred_val - true_val
                stats[key]['sq'] += (diff**2).sum()
                stats[key]['abs'] += np.abs(diff).sum()
                stats[key]['count'] += diff.size
                per_atom = (diff**2).mean(tuple(range(2, diff.ndim)))**0.5
                stats['l1_sum'] += per_atom.sum()
                stats['l1_count'] += per_atom.size

    rmse = {}
    mae = {}
    l1_mixed = {}

    if model.params['type'] in ('energy', 'dplr'):
        rmse['energy'] = (stats['energy']['sq'] / stats['energy']['count'])**0.5
        mae['energy'] = stats['energy']['abs'] / stats['energy']['count']
        rmse['force'] = (stats['force']['sq'] / stats['force']['count'])**0.5
        mae['force'] = stats['force']['abs'] / stats['force']['count']
        l1_mixed['energy'] = stats['energy_l1_sum'] / stats['energy_l1_count']
        l1_mixed['force'] = stats['force_l1_sum'] / stats['force_l1_count']
    else:
        key = model.params['atomic_data_prefix']
        rmse[key] = (stats[key]['sq'] / stats[key]['count'])**0.5
        mae[key] = stats[key]['abs'] / stats[key]['count']
        l1_mixed[key] = stats['l1_sum'] / stats['l1_count']

    if test_results and '_source_index' in test_results[0]:
        test_results.sort(key=lambda result: result['_source_index'])
        for result in test_results:
            del result['_source_index']

    def _metric_dict_to_float(metric):
        return {key: float(np.asarray(value).item()) for key, value in metric.items()}

    error_metrics = {
        'rmse': _metric_dict_to_float(rmse),
        'mae': _metric_dict_to_float(mae),
        'l1_mixed': _metric_dict_to_float(l1_mixed),
    }
    return error_metrics, test_results


def evaluate(
    model_path: str,
    coord: np.ndarray,
    box: np.ndarray,
    type_idx: np.ndarray,
    batch_size: int = 1,
):
    '''
        Evaluating a trained model on a set of configurations (without knowing ground truth).
        Input arguments:
            model_path: path to the trained model.
            coord: atomic coordinates of shape (n_frames, n_atoms, 3).
            box: simulation box of shape (n_frames) + (,) or (1,) or (3,) or (9), or (3,3).
            type_idx: atomic type indices of shape (Natoms,). If the model was trained with
                chemical_types (extxyz path), type_idx is interpreted as atomic numbers (Z).
            batch_size: Increase for potentially faster evaluation, but requires more memory.
    '''
    return Predictor(model_path, type_idx).evaluate(coord, box, batch_size)


class Predictor:
    """Reuse a checkpoint and compiled inference for one ordered species sequence."""

    def __init__(self, model_path: str, type_idx: np.ndarray):
        self.model, self.variables = load_model(model_path, replicate=False)
        config = self.model.params
        self.variables = _inference_variables(self.model, self.variables)
        types = np.asarray(type_idx)
        if types.ndim != 1 or not types.size or not np.issubdtype(types.dtype, np.integer):
            raise ValueError("Expected one integer type per atom.")
        elements = config.get("chemical_types")
        if elements is not None:
            lookup = {z: i for i, z in enumerate(elements)}
            if not all(z in lookup for z in types):
                raise ValueError("Atomic number absent from chemical_types.")
            types = np.array([lookup[z] for z in types])
        validate_species(config, types)
        self.types = tuple(map(int, types))
        self.batch_cache = {}
        self._capacity_cache = {}
        self._wc_capacity_cache = {}
        self._compiled_widths = set()
        if config["type"] == "dplr":
            wc, _ = config["dplr_wannier_model_and_variables"]
            validate_species(
                wc.params, types, elements, config["ntypes"],
                deepmd_type_map=config.get("deepmd_type_map"),
                require_matching_metadata=True,
            )
        if config["type"] in ("energy", "dplr"):
            predict = self.model.energy_and_force
        elif config["type"] in ("atomic", "atomic_t2", "atomic_scalar"):
            def predict(variables, coord, box, static):
                return self.model.apply(variables, coord, box, static)[0]
        else:
            raise ValueError("Unsupported model type for evaluate().")
        self.predict = jax.jit(
            jax.vmap(predict, (None, 0, 0, None)), static_argnums=3,
            compiler_options=acceleration.md_compiler_options(one_shot=True),
        )

    def evaluate(self, coord: np.ndarray, box: np.ndarray, batch_size: int = 1) -> dict:
        """Predict in input order from Cartesian angstrom coordinates and row-vector cells."""
        coord = np.asarray(coord)
        box = np.asarray(box)
        frames = len(coord)
        if not frames or coord.shape != (frames, len(self.types), 3) or batch_size < 1:
            raise ValueError("Expected nonempty (frames, atoms, 3) coordinates and positive batch size.")
        if box.shape in ((frames,), (frames, 1), (frames, 3)):
            box = box.reshape(frames, 1, -1) * np.eye(3, dtype=box.dtype)
        elif box.shape == (frames, 9):
            box = box.reshape(frames, 3, 3)
        if box.shape != (frames, 3, 3):
            raise ValueError("Expected one cell per frame.")
        # Match DatasetLeaf's periodic coordinate convention before differentiation.
        coord = wrap_frames(coord, box)
        config = self.model.params
        lattice = prediction_lattice(coord, box, self.types, config, capacity_cache=self._capacity_cache)
        static = _get_static_args(self.types, lattice)
        outputs = []
        width = batch_size if (static, batch_size) in self._compiled_widths else min(frames, batch_size)
        self._compiled_widths.add((static, width))
        for start in range(0, frames, width):
            stop = min(start + width, frames)
            rows = batch_rows(start, stop, width)
            result = self.predict(self.variables, coord[rows], box[rows], static)
            outputs.append(jax.tree.map(lambda value: value[:stop - start], jax.device_get(result)))
        if config["atomic"]:
            return {config["atomic_data_prefix"]: np.concatenate(outputs)}
        energy, force = map(np.concatenate, zip(*outputs))
        if config["type"] == "dplr":
            # Preprocessing subtracts the long-range contribution from its labels.
            # Negate once on each side to reuse its exact energy and force convention.
            data = dict(coord=coord, box=box, energy=-energy, force=-force)
            process_long_range_subset(
                dict(data=data, types=self.types, metadata=None), config["dplr_q_atoms"], config["dplr_q_wc"],
                config["dplr_beta"], config["dplr_resolution"], *config["dplr_wannier_model_and_variables"],
                batch_cache=self.batch_cache, max_batch_size=batch_size,
                capacity_cache=self._wc_capacity_cache,
            )
            energy, force = -data["energy"], -data["force"]
        return {"energy": energy, "force": force}


def split_training_buckets(entries):
    """Bound padding for heterogeneous compositions without compiling once per leaf.

    Compare the padded center/neighbor area of a merged bucket with the sum of
    its members' individual areas. Only split when at least 20% is avoidable.
    """
    if len(entries) < 2 or max(max(entry[2]) for entry in entries) <= 32:
        return [entries]

    def shape(entry):
        blocks = int(np.sum((entry[2] + 15) // 16))
        tiles = np.maximum(1, (entry[3] + 7) // 8)
        return np.r_[blocks, tiles]

    def cost(layout):
        return int(layout[0] * layout[1:].sum())

    layouts = np.stack([shape(entry) for entry in entries])
    individual = [cost(layout) for layout in layouts]
    if len(entries) * cost(layouts.max(axis=0)) <= 1.25 * sum(individual):
        return [entries]

    # Place large leaves first. Prefer a compatible existing shape, but cap
    # specialization at four shapes per active-count and lattice signature.
    groups = []
    for index in sorted(range(len(entries)), key=individual.__getitem__, reverse=True):
        def extra_work(group):
            layout, members = group
            combined = np.maximum(layout, layouts[index])
            return (len(members) + 1) * cost(combined) - len(members) * cost(layout)

        if groups:
            layout, members = min(groups, key=extra_work)
            if len(groups) >= 4 or extra_work((layout, members)) <= 1.25 * individual[index]:
                np.maximum(layout, layouts[index], out=layout)
                members.append(entries[index])
                continue
        groups.append((layouts[index].copy(), [entries[index]]))
    return [members for _, members in groups]


def _training_block_size(counts, default):
    """Choose a common block length for a bucket of active species counts.

    Rows represent compositions, columns represent species. The same rule
    applies to center counts and to a single row of neighbor capacities.
    """
    counts = np.maximum(1, np.asarray(counts))
    largest = int(counts.max())
    if largest <= 2 * default:
        return largest
    if counts.shape[1] < 3:
        return default

    def block_count(size):
        return int(np.max(np.sum((counts + size - 1) // size, axis=1)))

    # Allow one extra slot of work per block for gathering weights. Never
    # increase padded storage compared with the original fixed block length.
    capacity = default * block_count(default)
    candidates = []
    for size in range(default // 2, 2 * default + 1):
        blocks = block_count(size)
        if size * blocks <= capacity:
            candidates.append(((size + 1) * blocks, blocks, size))
    return min(candidates)[2]


def block_training_plans(datasets, config):
    """Share compatible training shapes while keeping true atom counts dynamic."""
    is_atomic = bool(config.get("atomic", False))
    if is_atomic and config.get("use_mp"):
        # Build all six type_blocks arrays from static type_idx in block_energy.
        # Selected output rows depend on composition and must be known at trace time.
        return {}
    nsel_list = [int(t) for t in config.get("nsel", ())] if is_atomic else []
    groups = {}
    columns_by_static = {}
    for dataset in datasets:
        if dataset is None:
            continue
        for leaf in dataset.get_leaves():
            lattice = leaf.lattice_args
            kinds = tuple(leaf.type_idx)
            images = tuple(lattice["lattice_cand"])
            limit = lattice["lattice_max"]
            if lattice["use_neighborlist"] and limit == 1:
                capacities = np.asarray(lattice["max_nbrs"])
            elif len(images) == 1 or lattice["ortho"]:
                copies = images if limit > 1 else ()
                capacity_cutoff = config["rcut"] + _BLOCKED_NEIGHBOR_MARGIN
                measured = getattr(leaf, "_single_image_neighbor_capacity", None) if len(images) == 1 else None
                if measured is not None and measured[0] >= capacity_cutoff:
                    capacity = measured[1]
                else:
                    capacity = get_max_nbrs(
                        leaf.data["coord"], leaf.data["box"], kinds, tuple(leaf.type_count), capacity_cutoff,
                        lattice.get("ortho", False), copies,
                    )
                capacities = np.asarray(capacity) + int(len(images) > 1 and not copies)
            else:
                continue
            active = np.unique(kinds)
            columns = capacities[active]
            # Training and validation may share one dispatch key even when dense
            # leaves have different neighbor maxima. Pool each species before
            # splitting buckets so a smaller plan cannot replace a larger one.
            static = _get_static_args(kinds, lattice)
            if static in columns_by_static:
                pooled = columns_by_static[static]
                np.maximum(pooled, columns, out=pooled)
                continue
            columns_by_static[static] = columns

            all_counts = np.bincount(kinds, minlength=config["ntypes"])[active]
            if is_atomic:
                active_set = set(int(a) for a in active)
                sel_present = tuple(t for t in nsel_list if t in active_set)
                if not sel_present:
                    continue
                kinds_arr = np.asarray(kinds, dtype=np.int32)
                sel_counts = np.array([int(np.sum(kinds_arr == t)) for t in sel_present], dtype=np.int32)
                key = (len(active), sel_present, images, limit)
                groups.setdefault(key, []).append((kinds, lattice, sel_counts, columns, all_counts))
            else:
                key = (len(active), images, limit)
                groups.setdefault(key, []).append((kinds, lattice, all_counts, columns))

    result = {}
    buckets = [(key, group) for key, entries in groups.items() for group in split_training_buckets(entries)]
    if is_atomic:
        for (_count, _sel_present, images, limit), entries in buckets:
            block_size = _training_block_size([entry[2] for entry in entries], 16)
            sel_blocks = max(1, max(int(np.sum((entry[2] + block_size - 1) // block_size)) for entry in entries))
            all_blocks = max(1, max(int(np.sum((entry[4] + block_size - 1) // block_size)) for entry in entries))
            padded_sel_atoms = max(1, max(int(np.sum(entry[2])) for entry in entries))
            bounds = np.max([entry[3] for entry in entries], axis=0)
            tile_size = _training_block_size([bounds], 8)
            tiles = tuple(map(int, np.maximum(1, (bounds + tile_size - 1) // tile_size)))
            width = tile_size * max(tiles)
            ortho = all(entry[1].get("ortho", False) for entry in entries)
            cell = dict(lattice_cand=images, lattice_max=limit, ortho=ortho, verified_capacity=True)
            template = nn.FrozenDict(
                block_width=width,
                lattice=cell,
                padded_atoms=all_blocks * block_size,
                padded_sel_atoms=padded_sel_atoms,
                tile_counts=tiles,
            )
            if limit > 1 and ortho:
                template = template.copy({"compact_images": True})
            for kinds, lattice, _, _, _ in entries:
                result[_get_static_args(kinds, lattice)] = (
                    template,
                    selected_type_blocks(
                        kinds,
                        nsel_list,
                        config["valid_types"],
                        block_size,
                        sel_blocks=sel_blocks,
                        all_blocks=all_blocks,
                        padded_sel_atoms=padded_sel_atoms,
                    ),
                )
        return result

    for (_count, images, limit), entries in buckets:
        block_size = _training_block_size([entry[2] for entry in entries], 16)
        blocks = max(int(np.sum((entry[2] + block_size - 1) // block_size)) for entry in entries)
        bounds = np.max([entry[3] for entry in entries], axis=0)
        tile_size = _training_block_size([bounds], 8)
        tiles = tuple(map(int, np.maximum(1, (bounds + tile_size - 1) // tile_size)))
        width = tile_size * max(tiles)
        ortho = all(entry[1].get("ortho", False) for entry in entries)
        cell = dict(lattice_cand=images, lattice_max=limit, ortho=ortho, verified_capacity=True)
        template = nn.FrozenDict(
            block_width=width, lattice=cell, padded_atoms=blocks * block_size, tile_counts=tiles,
        )
        if limit > 1 and ortho:
            template = template.copy({"compact_images": True})
        for kinds, lattice, _, _ in entries:
            result[_get_static_args(kinds, lattice)] = template, type_blocks(kinds, block_size, blocks)
    return result


def planned_batch(batch, static, plans):
    """Attach runtime indices only to leaves sharing a compatible layout."""
    if static not in plans:
        return batch, static
    template, runtime = plans[static]
    batch = dict(batch)
    if 'padded_atoms' in template:
        padding = template['padded_atoms'] - batch['coord'].shape[1]
        if padding > 0:
            batch['coord'] = np.pad(batch['coord'], ((0, 0), (0, padding), (0, 0)))
            if 'force' in batch:
                batch['force'] = np.pad(batch['force'], ((0, 0), (0, padding), (0, 0)))
    if 'padded_sel_atoms' in template and 'atomic' in batch:
        sel_padding = template['padded_sel_atoms'] - batch['atomic'].shape[1]
        if sel_padding > 0:
            extra_axes = ((0, 0),) * (batch['atomic'].ndim - 2)
            batch['atomic'] = np.pad(batch['atomic'], ((0, 0), (0, sel_padding)) + extra_axes)
    return dict(batch, runtime=runtime), template


def _get_static_args(type_idx, lattice_args):
    return nn.FrozenDict({'type_idx': tuple(type_idx),
                          'lattice': lattice_args,
                          'use_neighborlist': lattice_args['use_neighborlist'],
                          'max_nbrs': lattice_args['max_nbrs']})


def _adjust_energy_bias(model, variables, data, bs):
    @partial(jax.jit, static_argnums=3, compiler_options=acceleration.md_compiler_options(one_shot=True))
    def predict_energy(variables, coord, box, static_args):
        return jax.lax.map(lambda x: model.energy(variables, *x, static_args), (coord, box))
    energy_mean = []
    for leaf in data.get_leaves():
        static_args = _get_static_args(leaf.type_idx, leaf.lattice_args)
        residual = 0.
        for i in range(0, leaf.nframes, bs):
            pred = np.asarray(predict_energy(variables, leaf.data['coord'][i:i+bs],
                                            leaf.data['box'][i:i+bs], static_args))
            residual += np.subtract(leaf.data['energy'][i:i+bs], pred, dtype=np.float64).sum()
        energy_mean.append(residual / leaf.nframes)
    delta = data.fit_energy(energy_mean, model.params['valid_types']) / model.params['out_norm']
    model = DPModel(dict(model.params, Ebias=np.asarray(model.params['Ebias']) + delta))
    print('# Energy bias correction:', delta)
    return model


def _preprocessing_variables(model, variables):
    """Pack single-device Wannier heads without changing the checkpoint."""
    config = model.params
    if (type(model) is not DPModel or jax.device_count() != 1 or not config.get("atomic")
            or config.get("type") != "atomic"
            or "embedding_net_0" not in variables["params"]):
        return variables

    count = len(config["valid_types"])
    selected = config["nsel"]
    mp = config.get("use_mp", False)
    packed = pack_type_params(variables["params"], count, mp, atomic=True, nsel=selected)
    if mp:
        # Normalization keys use trained-species positions; projections follow nsel order.
        positions = [list(config["valid_types"]).index(t) for t in selected]
        packed["atomic_layer_norms"] = jnp.stack([
            variables["params"][f"layer_norm_{i}_{j}"] for i in positions for j in range(count)
        ])
    result = {"params": packed}
    if config.get("is_compressed"):
        tables = variables["compress_var"]
        if mp:
            # The final message network takes vector inputs and is never tabulated.
            groups = []
            start = 0
            for size in (len(selected) * count, count ** 2, count ** 2):
                entries = [tables[f"embedding_net_{i}"] for i in range(start, start + size)]
                groups.append(jax.tree.map(lambda *arrays: jnp.stack(arrays), *entries))
                start += size
            result["message_tables"] = {str(i): group for i, group in enumerate(groups)}
            return result
        entries = [tables[f"embedding_net_{i}"] for i in range(len(selected) * count)]
        result["wannier_tables"] = jax.tree.map(lambda *arrays: jnp.stack(arrays), *entries)
    return result


def process_long_range_subset(subset, dplr_q_atoms, dplr_q_wc, dplr_beta, dplr_resolution,
                              wc_model, wc_variables, keep_long_range=False,
                              use_neighbor_list_when_possible=True, *, batch_cache=None, max_batch_size=None,
                              capacity_cache=None):
    '''
        subtracting long range energy and force, keeping short range part only, for dplr models.
    '''
    data, type_idx, _ = subset.values()
    assert_type_idx_in_valid_types(type_idx, wc_model.params["valid_types"])
    if batch_cache is None:
        batch_cache = {}
    lattice_args = compute_lattice_candidate(data['box'], wc_model.params['rcut'])
    type_idx = np.asarray(type_idx)
    width = max(wc_model.params.get('embed_widths') or (64,))
    if wc_model.params.get('use_mp'):
        # Both moment networks and vector messages coexist during differentiation.
        width = max(2 * width, 3 * max(wc_model.params['embedMP_widths']))
    itemsize = max(4, data['coord'].dtype.itemsize, data['box'].dtype.itemsize)
    budget = acceleration.inspect_device().available_vram_bytes // 4

    # For small single-image MP systems the per-species contraction order is
    # both faster and more accurate in FP32 than flattening all target blocks.
    # Keep weights as runtime arguments to avoid constant-folding large tables.
    one_image = len(lattice_args["lattice_cand"]) == 1
    dtype = jax.dtypes.canonicalize_dtype(np.result_type(data["coord"].dtype, data["box"].dtype))
    ordered_mp = (one_image and dtype == np.float32 and jax.device_count() == 1
                  and wc_model.params.get("use_mp", False) and wc_model.params.get("type") == "atomic"
                  and len(wc_model.params["valid_types"]) <= 2 and 8 * itemsize * len(type_idx) ** 2 * width <= budget)
    # Above the small-cell regime, measure actual neighbor capacity even if
    # dense MP fits in memory. Keep ordered contractions for dense systems.
    probe_neighbors = not ordered_mp or len(type_idx) > 384
    use_neighborlist = bool(use_neighbor_list_when_possible and one_image and probe_neighbors)
    type_count = tuple(np.bincount(type_idx, minlength=wc_model.params['ntypes']))
    max_nbrs = None
    if use_neighborlist:
        types_tuple = tuple(map(int, type_idx))
        args = (data['coord'], data['box'], types_tuple, type_count, wc_model.params['rcut'], lattice_args['ortho'])
        if max_batch_size is None:
            measured = tuple(map(int, np.asarray(get_max_nbrs(*args))))
        else:
            measured = prediction_capacity(*args)
        use_mp_wc = bool(wc_model.params.get('use_mp', False))
        cache_key = (types_tuple, bool(lattice_args['ortho']), float(wc_model.params['rcut']), use_mp_wc)
        max_nbrs = stabilize_neighbor_capacity(
            measured,
            type_count,
            natoms=len(types_tuple),
            use_mp=use_mp_wc,
            cache=capacity_cache,
            cache_key=cache_key,
        )
        if max_nbrs is None:
            use_neighborlist = False
    if use_neighborlist:
        ordered_mp = False
    lattice_args.update({'use_neighborlist': use_neighborlist,
                         'max_nbrs': max_nbrs,
                         'verified_capacity': bool(use_neighborlist)})
    qatoms, qwc = dplr_charges(
        type_idx, dplr_q_atoms, dplr_q_wc, wc_model.params['nsel'], wc_model.params['ntypes'],
    )
    static_args = _get_static_args(type_idx, lattice_args)

    grouped_frames = {}
    for frame_index, box in enumerate(data['box']):
        grid = get_p3mlr_grid_size(box, dplr_beta, resolution=dplr_resolution)
        grouped_frames.setdefault(grid, []).append(frame_index)

    if keep_long_range:
        data['_dplr_long_range_energy'] = np.empty_like(data['energy'])
        data['_dplr_long_range_force'] = np.empty_like(data['force'])

    # Bound simultaneous descriptor activations and FFT workspaces. Leave room
    # for differentiation, allocator fragmentation and other resident models.
    active_counts = np.asarray(type_count)
    active_counts = active_counts[active_counts > 0]
    block_size = min(64, max(active_counts))
    padded_atoms = int(np.sum((active_counts + block_size - 1) // block_size)) * block_size
    target_width = max(max_nbrs) if max_nbrs and max(max_nbrs) else max(active_counts)
    pair_count = padded_atoms * len(active_counts) * int(target_width) * lattice_args["lattice_max"]
    # Account for geometric search scratch independently of descriptor activations.
    search_bytes = 24 * padded_atoms ** 2 if max_nbrs else 0
    charges = np.concatenate((qatoms, qwc))

    if not ordered_mp:
        wc_variables = _preprocessing_variables(wc_model, wc_variables)
    # Keep tables as runtime operands. Autotuning one-shot grid specializations
    # costs much more time than it saves over these short preprocessing runs.
    options = {"xla_gpu_autotune_level": 0} if jax.default_backend() == "gpu" else None

    def make_batch(grid, reference_box):
        p3mlr = get_p3mlr_fn(reference_box, dplr_beta, grid)

        def lr_energy(coord, box, variables):
            wc = wc_model.wc_predict(variables, coord, box, static_args) if len(qwc) else coord[:0]
            return p3mlr(jnp.concatenate((coord, wc)), jnp.asarray(charges), box)

        energy_gradient = jax.value_and_grad(lr_energy)
        if ordered_mp or not one_image:
            def image_batch(coords, boxes, variables):
                return jax.lax.map(lambda frame: energy_gradient(*frame, variables), (coords, boxes))

            return jax.jit(image_batch, compiler_options=options)
        return jax.jit(jax.vmap(energy_gradient, in_axes=(0, 0, None)), compiler_options=options)

    for grid, frame_indices in grouped_frames.items():
        # The box and model weights are dynamic operands. With an explicit
        # grid, P3MLR does not specialize on the reference cell dimensions.
        key = (id(wc_model), static_args, grid, float(dplr_beta), ordered_mp,
               charges.dtype.str, charges.shape, charges.tobytes())
        evaluate = batch_cache.get(key)
        if evaluate is None:
            evaluate = make_batch(grid, data['box'][frame_indices[0]])
            # Bound retained executable families for heterogeneous datasets.
            if len(batch_cache) >= 8:
                batch_cache.pop(next(iter(batch_cache)))
            batch_cache[key] = evaluate
        frame_bytes = search_bytes + itemsize * (8 * pair_count * width + 32 * int(np.prod(grid)))
        batch_size = min(16, len(frame_indices), max(1, budget // max(1, frame_bytes)))
        if max_batch_size is not None:
            batch_size = min(batch_size, max_batch_size)
        for start in range(0, len(frame_indices), batch_size):
            indices = frame_indices[start:start + batch_size]
            # Repeat a valid frame to avoid compiling another shape for a short tail.
            padded = indices + [indices[-1]] * (batch_size - len(indices))
            energy, gradient = jax.device_get(evaluate(data['coord'][padded], data['box'][padded], wc_variables))
            energy = energy[:len(indices)].reshape(data['energy'][indices].shape)
            force = -gradient[:len(indices)]
            # Match the original JAX subtraction even when host labels are
            # float64 but the active JAX policy canonicalizes them to float32.
            for key, correction in (('energy', energy), ('force', force)):
                labels = data[key]
                label_dtype = jax.dtypes.canonicalize_dtype(labels.dtype)
                dtype = np.result_type(label_dtype, correction.dtype)
                labels[indices] = np.subtract(labels[indices], correction, dtype=dtype)
            if keep_long_range:
                data['_dplr_long_range_energy'][indices] = energy
                data['_dplr_long_range_force'][indices] = force

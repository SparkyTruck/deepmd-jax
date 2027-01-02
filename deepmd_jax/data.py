from functools import partial
from os.path import abspath
from pathlib import Path
from time import time
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from ase.io import read
from flax.core import FrozenDict
from jax import vmap

from .utils import packed_pairs, shift, get_relative_coord, get_max_nbrs, neighborlist_is_efficient, sr, validate_type_names


@partial(jax.jit, static_argnums=(2,3,4,5))
def _get_stats_batch(coord, box, type_idx, type_count, rcut, lattice_args):
    def one_frame(coord, box):
        if len(lattice_args['lattice_cand']) == 1:
            capacities = lattice_args['max_nbrs'] if lattice_args['use_neighborlist'] else None
            sorted_coord = coord[np.argsort(type_idx, kind='stable')]
            _, radius = packed_pairs(sorted_coord, box, type_count, rcut, capacities)
            widths = type_count if capacities is None else capacities
            # Restore the original reduction order without padded slots.
            keep = np.arange(max(widths)) < np.asarray(widths)[:, None]
            radial = sr(radius.transpose(0, 2, 1, 3)[:, :, keep], rcut)
            sr_nM = [radial[i, :size] for i, size in enumerate(type_count)]
        else:
            # Compute all retained images once in stable type order, then split just the center axis.
            sorted_coord = coord[np.argsort(type_idx, kind="stable")]
            _, distances = get_relative_coord(sorted_coord, box, (len(coord),), lattice_args, None, K=1)
            radial = sr(distances[0][0], rcut)
            sr_nM = jnp.split(radial, np.cumsum(type_count)[:-1], axis=0)
        sr_sum = jnp.array([s.sum() for s in sr_nM])
        sr_sum2 = jnp.array([(s**2).sum() for s in sr_nM])
        sr_count = jnp.array([(s > 1e-15).sum() for s in sr_nM])
        Nnbrs = (jnp.concatenate(sr_nM, axis=0) > 0).sum(1).mean() + 1
        return jnp.array([sr_sum, sr_sum2, sr_count, Nnbrs*jnp.ones_like(sr_sum)])
    return jax.lax.map(lambda x: one_frame(*x), (coord, box))


def read_deepmd_types(
    path: str | Path, expected_type_map: tuple[str, ...] | None = None, *, require_map: bool = True
) -> tuple[np.ndarray, tuple[str, ...] | None]:
    """Read native atom IDs and validate their names against the dataset or model map.

    Shorter maps may omit unused trailing species. Shared indices must have
    identical names and are never remapped in the atom array.
    """
    root = Path(path)
    type_path = root / 'type.raw'
    map_path = root / 'type_map.raw'
    tokens = [token for line in type_path.read_text().splitlines() for token in line.split('#', 1)[0].split()]
    try:
        type_idx = np.asarray([int(token) for token in tokens], dtype=int)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f'{type_path} must contain integer atom type IDs.') from exc
    if not type_idx.size or np.any(type_idx < 0):
        raise ValueError(f'{type_path} must contain nonnegative atom type IDs and at least one atom.')

    if not require_map and not map_path.exists():
        return type_idx, None

    type_map = tuple(map_path.read_text().split())
    if not type_map or len(type_map) != len(set(type_map)):
        raise ValueError(f'{map_path} must contain nonempty, distinct atom type names.')
    if type_idx.max() >= len(type_map):
        raise ValueError(f'{type_path} has an index outside {map_path}: {type_idx.max()}.')
    if expected_type_map is not None:
        merge_deepmd_type_maps({str(map_path): type_map, 'expected type map': tuple(expected_type_map)})
        if type_idx.max() >= len(expected_type_map):
            raise ValueError(f'{type_path} has an index outside the expected type map: {type_idx.max()}.')
    return type_idx, type_map


def merge_deepmd_type_maps(mappings: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    """Return the longest compatible map, checking common indices across systems."""
    reference_name, reference = max(mappings.items(), key=lambda item: len(item[1]))
    for name, mapping in mappings.items():
        if tuple(mapping) != reference[:len(mapping)]:
            raise ValueError(f'Inconsistent type_map.raw order: {name}={mapping}, {reference_name}={reference}.')
    return reference


def deepmd_set_dirs(path: str | Path) -> list[Path]:
    """Return existing native set directories in established lexical order."""
    directories = sorted(directory for directory in Path(path).glob('set.*') if directory.is_dir())
    if not directories:
        raise FileNotFoundError(f'No set.* directories found under {path}.')
    return directories


def read_deepmd_set(directory: Path, labels: list[str], natoms: int) -> dict[str, np.ndarray]:
    """Read one aligned set, accepting flattened or Cartesian position and cell arrays."""
    arrays = {label: np.load(directory / f'{label}.npy') for label in labels}
    coord, box = arrays['coord'], arrays['box']
    if coord.ndim < 2:
        raise ValueError(f'{directory}/coord.npy must have a frame axis and {natoms} atoms.')
    frames = coord.shape[0]
    if not frames or any(array.ndim == 0 or array.shape[0] != frames for array in arrays.values()):
        shapes = {label: array.shape for label, array in arrays.items()}
        raise ValueError(f'Inconsistent frame counts in {directory}: {shapes}.')
    if coord.shape[1:] not in ((natoms * 3,), (natoms, 3)) or box.shape[1:] not in ((9,), (3, 3)):
        raise ValueError(f'Invalid coordinate or box shape in {directory}: {coord.shape}, {box.shape}.')
    if 'force' in arrays and arrays['force'].shape[1:] not in ((natoms * 3,), (natoms, 3)):
        raise ValueError(f'Expected three force components per atom in {directory}.')
    if 'energy' in arrays and arrays['energy'].size != frames:
        raise ValueError(f'Expected one energy per frame in {directory}.')
    arrays['coord'] = coord.reshape(frames, natoms, 3)
    arrays['box'] = box.reshape(frames, 3, 3)
    return arrays


def _classify_path(p):
    return 'extxyz' if isinstance(p, str) and p.lower().endswith(('.xyz', '.extxyz')) else 'dp'


def _flatten_paths(paths):
    for p in paths:
        if isinstance(p, list):
            yield from _flatten_paths(p)
        else:
            yield p


def Dataset(paths, labels, params=None, chemical_types=None):
    """
    Create a dataset object from file paths.

    This function dispatches to the appropriate dataset class based on the input paths
    and formats. It supports DeepMD (DP) format (.npy files in directories) and
    extended XYZ format (.xyz/.extxyz files).

    Parameters
    ----------
    paths : str or list of str
        File paths to load data from. For DP format, paths should be strings pointing
        to directories containing 'type.raw' and 'set.*/' subdirectories with .npy files.
        For extxyz format, paths should be strings ending in '.xyz' or '.extxyz'.
        If paths is a list, it creates a composite dataset from multiple subsets.
    labels : list of str
        List of data labels to load, e.g., ['coord', 'energy', 'force'].
    params : dict, optional
        Additional parameters for dataset configuration, such as 'atomic_sel'.
    chemical_types : list of int, optional
        List of atomic numbers defining the chemical types. If None, inferred from data.

    Returns
    -------
    DatasetLeaf, DatasetGroup, ExtXYZDataset, or DPDataset
        - DatasetLeaf: For single composition groups.
        - DatasetGroup: For composite datasets with multiple subsets.
        - ExtXYZDataset: For extxyz files, groups frames by ordered species into DatasetLeaf subsets.
        - DPDataset: For a DP format directory.

    Constraints:
    - Mixing DP directories and extxyz files in the same paths list is not supported.
    """
    flat_paths = [paths] if isinstance(paths, str) else list(_flatten_paths(paths))
    if len(flat_paths) == 1:
        path = flat_paths[0]
        if _classify_path(path) == 'extxyz':
            return ExtXYZDataset([path], labels, params, chemical_types)
        return DPDataset(path, labels, params, chemical_types)

    formats = {_classify_path(p) for p in flat_paths}
    if len(formats) > 1:
        raise ValueError('Mixing DP and extxyz paths is not supported: %s' % (paths,))

    if formats == {'extxyz'}:
        return ExtXYZDataset(flat_paths, labels, params, chemical_types)
    leaves = [DPDataset(p, labels, params, chemical_types) for p in flat_paths]
    return DatasetGroup(leaves, chemical_types)


def set_sampling_stream(dataset, stream: np.random.RandomState) -> None:
    """Share one training stream across nested system choices and frame permutations."""
    dataset._sampling_rng = stream
    if isinstance(dataset, DatasetGroup):
        for subset in dataset.subsets:
            set_sampling_stream(subset, stream)


class DatasetLeaf:
    """
    Internal dataset class for in-memory data of a single composition.

    Data is stored in the input atom order. The model receives ``type_idx`` and
    handles type sorting internally.
    """
    _sampling_rng = np.random

    def __init__(self, labels, params, type_arr, data, paths=None):
        self.chemical_types = getattr(self, 'chemical_types', None)
        self.type_idx = np.asarray(type_arr, dtype=int)
        if self.type_idx.ndim != 1 or not self.type_idx.size or np.any(self.type_idx < 0):
            raise ValueError("Expected a nonempty vector of nonnegative atom type IDs.")
        self.type = self.type_idx
        self.data = data
        self.natoms = len(self.type_idx)
        self.nframes = len(data['coord'])
        if not self.nframes or any(len(data[label]) != self.nframes for label in labels):
            raise ValueError("All labels must have the same nonzero number of frames.")
        self.pointer = self.nframes
        self.type_count = np.bincount(self.type_idx)
        self.ntypes = len(self.type_count)
        self.valid_types = np.flatnonzero(self.type_count)
        self.atomic_label = params.get('atomic_data_prefix') or next((key for key in labels if 'atomic' in key), None)
        self.nsel = params.get('atomic_sel')
        if self.atomic_label is not None and self.nsel is None:
            raise ValueError("An atomic label requires atomic_sel.")
        if self.nsel is not None:
            if len(set(self.nsel)) != len(self.nsel) or any(t < 0 for t in self.nsel):
                raise ValueError("atomic_sel must contain distinct nonnegative type IDs.")
            self.nsel = [t for t in self.nsel if t < self.ntypes]
        if self.atomic_label is not None:
            self.nlabels = int(np.isin(self.type_idx, self.nsel).sum())
            if not self.nlabels:
                raise ValueError('atomic_sel must select at least one atom in every dataset subset.')
        else:
            self.nlabels = self.natoms
        for label in labels:
            if label in ('coord', 'force'):
                data[label] = data[label].reshape(self.nframes, self.natoms, 3)
            elif label == 'energy':
                data[label] = data[label].reshape(self.nframes)
            elif label in ('virial', 'box'):
                data[label] = data[label].reshape(self.nframes, 3, 3)
            elif label == self.atomic_label:
                values = data[label].reshape(self.nframes, self.nlabels, -1)
                components = params.get('atomic_components')
                allowed = (components,) if components else ((1,) if params.get('atomic_scalar') else (3, 9))
                if values.shape[-1] not in allowed:
                    raise ValueError(f'Expected {allowed} components per selected atom for {label}.')
                data[label] = values[..., 0] if values.shape[-1] == 1 else values
        self.data['coord'] = np.array(vmap(shift)(self.data['coord'], self.data['box']))
        if paths is not None:
            print('# Dataset loaded: %d frames/%d atoms. Path:' % (self.nframes, self.natoms),
                  ''.join(['\n# \t\'%s\'' % abspath(path) for path in paths]))

    def count_max(self):
        return np.array(self.type_count)

    def fill_type(self, ntypes):
        self.type_count = np.pad(self.type_count, (0, ntypes - len(self.type_count)))

    def _get_stats(self, rcut, bs):
        if not hasattr(self, 'lattice_args'):
            raise AttributeError("lattice_args not set. Call compute_lattice_candidate(rcut) before get_stats.")
        batch = self.get_batch(bs)[0]
        s = np.array(_get_stats_batch(batch['coord'], batch['box'], tuple(self.type_idx),
                                      tuple(self.type_count), rcut, FrozenDict(self.lattice_args)))
        # DatasetGroup weights these per-frame moments by each subset's frame count.
        return s.mean(axis=0)

    def get_stats(self, rcut, bs):
        total, squared, count, neighbors = self._get_stats(rcut, bs)
        active = self.valid_types
        active_count = count[active]
        denominator = np.where(active_count > 0, active_count, 1.0)
        mean = total[active] / denominator
        variance = squared[active] / denominator - mean ** 2
        if not np.isfinite(variance).all():
            raise ValueError("Nonfinite radial statistics. Check coordinates and cell dimensions.")
        if np.any(variance <= 0):
            # A constant environment has no measured scale. Keep its centered value finite.
            warnings.warn(f"Using unit radial scale for types {active[variance <= 0].tolist()} "
                          "with no neighbors or zero variance.", RuntimeWarning, stacklevel=2)
        self.params = dict(ntypes=self.ntypes, rcut=rcut, valid_types=active, sr_mean=mean,
                           sr_std=np.sqrt(np.where(variance > 0, variance, 1.)), Nnbrs=neighbors[0])
        if self.chemical_types is not None:
            self.params['chemical_types'] = self.chemical_types
        if getattr(self, 'deepmd_type_map', None) is not None:
            self.params['deepmd_type_map'] = self.deepmd_type_map
        return self.params

    def get_batch(self, batch_size, type='frame'):
        if type == 'label':
            batch_size = max(1, int(batch_size) // self.nlabels)
        if self.pointer + batch_size > self.nframes:
            self.pointer = 0
            perm = self._sampling_rng.permutation(self.nframes)
            self.data = {l: self.data[l][perm] for l in self.data}
        batch = {
            'atomic' if l == self.atomic_label else l:
            self.data[l][self.pointer:min(self.pointer + batch_size, self.nframes)]
            for l in self.data
        }
        self.pointer += batch_size
        return batch, tuple(self.type_idx), self.lattice_args

    def compute_lattice_candidate(self, rcut, use_neighbor_list_when_possible=True, mp=False, *, neighbor_margin=0.0):
        self.lattice_args = compute_lattice_candidate(self.data['box'], rcut)
        self._single_image_neighbor_capacity = None
        use_neighborlist = bool(use_neighbor_list_when_possible and
                                len(self.lattice_args['lattice_cand']) == 1)
        if use_neighborlist:
            type_idx, type_count = tuple(self.type_idx), tuple(self.type_count)
            tic = time()
            capacity_cutoff = rcut + neighbor_margin
            max_nbrs = get_max_nbrs(
                self.data['coord'], self.data['box'], type_idx, type_count, capacity_cutoff, self.lattice_args["ortho"],
            )
            max_nbrs = tuple(map(int, np.asarray(max_nbrs)))
            # Keep the measured bound for blocked plans even when the native neighbor list is rejected.
            self._single_image_neighbor_capacity = (capacity_cutoff, max_nbrs)
            print('# Neighborlist max neighbors per type:', max_nbrs,
                  'Time: %.2f s' % (time() - tic))
            if not neighborlist_is_efficient(max_nbrs, self.natoms, mp):
                use_neighborlist, max_nbrs = False, None
        else:
            max_nbrs = None
        self.lattice_args.update({'use_neighborlist': use_neighborlist,
                                  'max_nbrs': max_nbrs,
                                  'verified_capacity': bool(use_neighborlist)})

    def fit_energy(self, energy_mean=None, valid_types=None):
        '''Fit per-type biases to energy means in get_leaves() order.'''
        type_count, label_mean = [np.array(x) for x in zip(*self._get_energy_stats())]
        type_count = type_count[:, self.valid_types if valid_types is None else valid_types]
        return np.linalg.lstsq(type_count, label_mean if energy_mean is None else energy_mean, rcond=1e-3)[0].astype(np.float32)

    def _get_atomic_stats(self, atomic_sel):
        label = self.data[self.atomic_label]
        label_types = np.repeat(self.type_idx[np.isin(self.type_idx, atomic_sel)], np.prod(label.shape[2:], dtype=int))
        label = label.reshape(len(label), -1)
        ntypes = len(self.type_count)
        return np.array([
            len(label) * np.bincount(label_types, minlength=ntypes),
            np.bincount(label_types, label.sum(0,dtype=np.float64), minlength=ntypes),
            np.bincount(label_types, np.einsum('ij,ij->j',label,label,dtype=np.float64), minlength=ntypes)
        ])[:,atomic_sel]

    def _get_energy_stats(self):
        return [(self.type_count, self.data['energy'].mean())]

    def get_flattened_data(self):
        return [{'data': self.data, 'type_idx': self.type_idx, 'lattice_args': self.lattice_args}]

    def get_leaves(self):
        return [self]


class DPDataset(DatasetLeaf):
    """
    Dataset for DeepMD (DP) format directories.

    Loads data from DP training directories containing type.raw and set.*/ subdirs
    with .npy files. Concatenates data across all sets in the directory.
    """
    def __init__(self, path, labels, params=None, chemical_types=None):
        self.chemical_types = tuple(chemical_types) if chemical_types is not None else None
        params = params or {}
        type_arr, self.deepmd_type_map = read_deepmd_types(
            path, params.get('deepmd_type_map'), require_map=params.get('verify_type_map', False),
        )
        validate_type_names(self.deepmd_type_map, self.chemical_types)
        # Validate each set before concatenation so opposing frame offsets cannot cancel.
        chunks = [read_deepmd_set(directory, labels, len(type_arr)) for directory in deepmd_set_dirs(path)]
        data = {label: np.concatenate([chunk.pop(label) for chunk in chunks]) for label in labels}
        super().__init__(labels, params, type_arr, data, paths=[path])


def get_atomic_stats(dataset, atomic_sel):
    if not atomic_sel or any(t < 0 or t >= dataset.ntypes for t in atomic_sel):
        raise ValueError('atomic_sel must contain types present in the training dataset.')
    count, label_sum, label_sum2 = sum(leaf._get_atomic_stats(atomic_sel) for leaf in dataset.get_leaves())
    if not count.all():
        raise ValueError('No atomic labels found for selected type(s) %s.'
                         % np.asarray(atomic_sel)[count == 0].tolist())
    Ebias = np.zeros(dataset.ntypes, dtype=np.float32)
    Ebias[atomic_sel] = label_sum / count
    out_norm = np.ones(dataset.ntypes, dtype=np.float32)
    out_norm[atomic_sel] = np.sqrt(np.maximum(label_sum2 / count - (label_sum / count)**2, 0.))
    return Ebias, np.where(out_norm > 0, out_norm, 1.).astype(np.float32)


class DatasetGroup:
    """
    Composite dataset made from multiple subset datasets.

    A DatasetGroup represents a mixture of DatasetLeaf subsets. Sampling across
    subsets is weighted by subset size, stored in self.prob, so larger subsets are
    selected more often during batch generation.
    """
    _sampling_rng = np.random

    def __init__(self, subsets, chemical_types=None):
        if not subsets:
            raise ValueError("No dataset frames found.")
        self.subsets = subsets
        maps = {str(i): subset.deepmd_type_map for i, subset in enumerate(subsets)
                if getattr(subset, 'deepmd_type_map', None) is not None}
        self.chemical_types = tuple(chemical_types) if chemical_types is not None else None
        self.nframes = sum([subset.nframes for subset in self.subsets])
        self.ntypes = max([subset.ntypes for subset in self.subsets])
        if maps:
            shared = merge_deepmd_type_maps(maps)
            # An unmapped legacy subset must not erase the known order, but
            # retain the map only when it covers every type ID used by the group.
            if len(shared) >= self.ntypes:
                self.deepmd_type_map = shared
        [subset.fill_type(self.ntypes) for subset in self.subsets]
        self.prob = np.array([subset.nframes for subset in self.subsets]) / self.nframes
        self.type_count = self.count_max()
        self.valid_types = np.arange(self.ntypes)[self.type_count > 0]
        if self.chemical_types is None:
            cts = {s.chemical_types for s in self.subsets if s.chemical_types is not None}
            if len(cts) > 1:
                raise ValueError('Inconsistent chemical_types across subsets: %s' % cts)
            if cts:
                self.chemical_types = cts.pop()

    def count_max(self):
        return np.array([subset.count_max() for subset in self.subsets]).max(0)

    def fill_type(self, ntypes):
        for subset in self.subsets:
            subset.fill_type(ntypes)

    def _get_stats(self, rcut, bs):
        s = np.stack([subset._get_stats(rcut, bs) for subset in self.subsets], axis=-1)
        return (s * self.prob).sum(-1)

    get_stats = DatasetLeaf.get_stats

    def get_batch(self, batch_size, type='frame'):
        subset = self._sampling_rng.choice(len(self.subsets), p=self.prob)
        return self.subsets[subset].get_batch(batch_size, type)

    def compute_lattice_candidate(self, rcut, use_neighbor_list_when_possible=True, mp=False, *, neighbor_margin=0.0):
        for subset in self.subsets:
            subset.compute_lattice_candidate(rcut, use_neighbor_list_when_possible, mp, neighbor_margin=neighbor_margin)
        buckets = {}
        for leaf in self.get_leaves():
            la = leaf.lattice_args
            if la and la.get('use_neighborlist') and la.get('max_nbrs'):
                key = (tuple(int(t) for t in leaf.type_idx), la['lattice_cand'], la['lattice_max'], la['ortho'])
                buckets.setdefault(key, []).append(leaf)
        for leaves in buckets.values():
            if len(leaves) > 1:
                pooled = tuple(int(x) for x in np.max([l.lattice_args['max_nbrs'] for l in leaves], axis=0))
                min_sum = min(sum(l.lattice_args['max_nbrs']) for l in leaves)
                if sum(pooled) <= int(1.35 * min_sum) + 4 and neighborlist_is_efficient(pooled, leaves[0].natoms, mp):
                    for l in leaves:
                        l.lattice_args['max_nbrs'] = pooled

    fit_energy = DatasetLeaf.fit_energy

    def _get_energy_stats(self):
        return sum([subset._get_energy_stats() for subset in self.subsets], [])

    def get_flattened_data(self):
        return sum([subset.get_flattened_data() for subset in self.subsets], [])

    def get_leaves(self):
        return sum([s.get_leaves() for s in self.subsets], [])


class ExtXYZDataset(DatasetGroup):
    """
    Dataset for extended XYZ (.xyz/.extxyz) files.

    Parses frames using ASE and groups them by composition before constructing
    internal DatasetLeaf subsets. Each composition group becomes one leaf.
    """
    def __init__(self, paths, labels, params=None, chemical_types=None):
        raw_frames = []
        all_zs = set()
        for path in paths:
            atoms_list = read(path, index=':')
            if not isinstance(atoms_list, list):
                atoms_list = [atoms_list]
            for atoms in atoms_list:
                if not np.all(atoms.pbc) or atoms.cell.rank != 3 or not np.isfinite(atoms.cell.volume) or atoms.cell.volume <= 0:
                    raise ValueError("ExtXYZ requires three periodic axes and a nonsingular cell.")
                zs = np.asarray(atoms.get_atomic_numbers(), dtype=int)
                all_zs.update(zs.tolist())
                entry = {'_zs': zs, '_source_index': len(raw_frames)}
                for l in labels:
                    if l == 'box':
                        entry['box'] = np.asarray(atoms.get_cell().array, dtype=np.float32)
                    elif l == 'coord':
                        entry['coord'] = np.asarray(atoms.get_positions(), dtype=np.float32)
                    elif l == 'force':
                        entry['force'] = np.asarray(atoms.get_forces(), dtype=np.float32)
                    elif l == 'energy':
                        entry['energy'] = np.asarray(atoms.get_potential_energy(), dtype=np.float32)
                    elif l == 'virial':
                        entry[l] = np.asarray(atoms.info[l] if l in atoms.info else
                                              -atoms.get_stress(voigt=False)*atoms.get_volume(), dtype=np.float32)
                    else:
                        if l in atoms.arrays:
                            entry[l] = np.asarray(atoms.arrays[l], dtype=np.float32)
                            if params and (l == params.get('atomic_data_prefix') or 'atomic' in l):
                                entry['_atomic_array'] = l
                        elif l in atoms.info:
                            entry[l] = np.asarray(atoms.info[l], dtype=np.float32)
                        else:
                            raise ValueError('Label %s not found in extxyz frame from %s' % (l, path))
                raw_frames.append(entry)

        if chemical_types is None:
            chemical_types = tuple(sorted(all_zs))
        else:
            unknown = all_zs - set(chemical_types)
            if unknown:
                raise ValueError(
                    'Atomic numbers %s in extxyz files not in chemical_types=%s'
                    % (sorted(unknown), chemical_types))
        self.chemical_types = chemical_types
        if len(set(chemical_types)) != len(chemical_types):
            raise ValueError("chemical_types must contain distinct atomic numbers.")
        validate_type_names((params or {}).get("deepmd_type_map"), chemical_types)
        z_to_idx = {z: i for i, z in enumerate(chemical_types)}

        groups = {}
        for entry in raw_frames:
            zs = entry.pop('_zs')
            types = np.array([z_to_idx[int(z)] for z in zs], dtype=int)
            # ASE arrays cover every atom. Frame metadata can already be selected.
            label = entry.pop('_atomic_array', None)
            if label is not None and params.get('atomic_sel') is not None:
                entry[label] = entry[label][np.isin(types, params['atomic_sel'])]
            grp = groups.setdefault(tuple(types), {'type': types, 'frames': []})
            grp['frames'].append(entry)

        subsets = []
        for grp in groups.values():
            frames = grp['frames']
            data = {l: np.stack([f[l] for f in frames]) for l in labels}
            data['_source_index'] = np.asarray([f['_source_index'] for f in frames], dtype=np.int64)
            subsets.append(DatasetLeaf(labels, params or {}, grp['type'], data))

        super().__init__(subsets, chemical_types=chemical_types)
        print('# Dataset loaded (extxyz): %d frames in %d species-order group(s). Path:'
              % (len(raw_frames), len(subsets)),
              ''.join(['\n# \t\'%s\'' % abspath(p) for p in paths]))


_octants = np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1


@jax.jit
def _image_bound(cell, sites, keep, capacity, cutoff, radius):
    """Bound the number of simultaneous images by subdividing the fractional cell."""
    depth = 14
    last = 0.5 ** (depth + 1)
    levels = jnp.arange(depth + 1)
    lanes = jnp.arange(min(32, max(1, 32768 // (len(sites) - 1))))
    shell = last * jnp.linalg.norm(_octants @ cell, axis=1).max()

    def visit(state):
        stack, counts, keep, capacity, radius = state
        level = jnp.where(counts, levels, -1).max()
        start = jnp.maximum(counts[level] - len(lanes), 0)
        half_width = 0.5 ** (level + 2)
        centers = (stack[level, start + lanes, None, :] + half_width * _octants).reshape(-1, 3)
        # At the root, inversion symmetry covers the opposite half of the cell.
        active = (lanes[:, None] < counts[level] - start) & ((level != 0) | (_octants[:, 0] < 0))
        active = active.reshape(-1, 1)
        delta = (centers @ cell)[:, None] - sites
        distance_sq = (delta * delta).sum(-1)
        extent = (half_width - last) * abs(cell).sum(0)
        lower = jnp.linalg.norm(jnp.maximum(abs(delta) - extent, 0.), axis=-1) - shell

        final = level + 1 == depth
        hit = active & jnp.where(final, lower <= cutoff, distance_sq < cutoff * cutoff)
        seen = hit.any(0)
        keep = keep | seen | seen[::-1]
        capacity = jnp.maximum(capacity, hit.sum(1).max())

        wide = active & (distance_sq < radius * radius)
        shrink = (wide & ~keep).any() | (wide.sum(1) > capacity).any()
        radius = jnp.where(final, cutoff, jnp.where(shrink, (radius + cutoff) / 2, radius))
        near = active & (lower <= radius)
        split = (near & ~keep).any(1) | (near.sum(1) > capacity)
        stack = stack.at[level + 1].set(centers[jnp.nonzero(split, size=len(centers))[0]])
        counts = counts.at[level].set(start).at[level + 1].set(split.sum())
        return stack, counts, keep, capacity, radius

    # Depth-first traversal needs only one batch of pending children per level.
    stack = jnp.zeros((depth + 1, 8 * len(lanes), 3))
    state = stack, (levels == 0).astype(int), keep, capacity, radius
    return jax.lax.while_loop(lambda state: state[1].any(), visit, state)[2:]


def batch_rows(start: int, stop: int, width: int) -> slice | np.ndarray:
    """Pad a nonempty partial batch by repeating its last real periodic cell and coordinates."""
    if stop - start == width:
        return slice(start, stop)
    return np.minimum(start + np.arange(width), stop - 1)


_shift_frames = jax.jit(vmap(shift))


def wrap_frames(coord, box):
    """Wrap Cartesian coordinates in bounded batches using DatasetLeaf's cell convention."""
    width = min(8, len(coord))
    chunks = []
    for start in range(0, len(coord), width):
        stop = min(start + width, len(coord))
        rows = batch_rows(start, stop, width)
        chunks.append(np.asarray(_shift_frames(coord[rows], box[rows]))[:stop - start])
    return np.concatenate(chunks)


def prediction_capacity(coord, box, types, counts, cutoff, ortho):
    """Reduce per-species maxima over fixed-size frame blocks, including the tail."""
    width = min(8, len(coord))
    maxima = []
    for start in range(0, len(coord), width):
        rows = batch_rows(start, min(start + width, len(coord)), width)
        maxima.append(get_max_nbrs(coord[rows], box[rows], types, counts, cutoff, ortho))
    return tuple(map(int, np.max(jax.device_get(maxima), axis=0)))


def stabilize_neighbor_capacity(
    measured: tuple[int, ...],
    counts: tuple[int, ...],
    *,
    natoms: int,
    use_mp: bool,
    cache: dict | None = None,
    cache_key: tuple | None = None,
) -> tuple[int, ...] | None:
    """Monotonically bucket per-species neighbor limits across streaming chunks."""
    if cache is None or cache_key is None:
        return measured if neighborlist_is_efficient(measured, natoms, use_mp) else None

    previous = cache.get(cache_key)
    if previous is not None and all(curr <= prev for curr, prev in zip(measured, previous)):
        return previous

    padded = []
    for index, (curr, total) in enumerate(zip(measured, counts)):
        prev_val = 0 if previous is None else previous[index]
        target = max(curr, prev_val)
        if total <= 0 or target <= 0:
            padded.append(0)
            continue
        if previous is None or curr > prev_val:
            grown = max(target + 2, int(np.ceil(target * 1.15)))
            aligned = ((grown + 3) // 4) * 4
            target = min(int(total), aligned)
        padded.append(int(target))
    candidate = tuple(padded)
    if neighborlist_is_efficient(candidate, natoms, use_mp):
        cache[cache_key] = candidate
        return candidate

    exact_high = measured if previous is None else tuple(max(c, p) for c, p in zip(measured, previous))
    if neighborlist_is_efficient(exact_high, natoms, use_mp):
        cache[cache_key] = exact_high
        return exact_high
    return None


def prediction_lattice(coord, box, types, config, *, capacity_cache: dict | None = None):
    """Bound neighbor capacities over all frames before compiling a predictor."""
    lattice = compute_lattice_candidate(box, config["rcut"], print_info=False)
    lattice.update(use_neighborlist=False, max_nbrs=None)
    if len(lattice["lattice_cand"]) == 1:
        types = tuple(map(int, types))
        counts = tuple(np.bincount(types, minlength=config["ntypes"]))
        measured = prediction_capacity(coord, box, types, counts, config["rcut"], lattice["ortho"])
        cache_key = (types, bool(lattice["ortho"]), float(config["rcut"]), bool(config.get("use_mp", False)))
        limits = stabilize_neighbor_capacity(
            measured,
            counts,
            natoms=len(types),
            use_mp=bool(config.get("use_mp", False)),
            cache=capacity_cache,
            cache_key=cache_key,
        )
        if limits is not None:
            lattice.update(use_neighborlist=True, max_nbrs=limits, verified_capacity=True)
    return lattice


def compute_lattice_candidate(boxes, rcut, print_info=True):
    """Return candidate translations and an image capacity shared by all cells."""
    cells = np.asarray(boxes, dtype=np.float64)
    rcut = float(rcut)
    if (cells == cells[:1]).all():
        cells = cells[:1]
    ortho = not cells[:, [0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]].any()
    limits = np.ceil(rcut * np.linalg.norm(np.linalg.inv(cells), axis=1) - 0.5).astype(int)
    pending = np.flatnonzero(limits.any(1))
    pending = pending[np.argsort(abs(np.linalg.det(cells[pending])))]
    metric = cells @ cells.transpose(0, 2, 1)
    candidates = {(0, 0, 0)}
    capacity = np.int64(1)

    while len(pending):
        index, pending = pending[0], pending[1:]
        limit = limits[index]
        translations = np.indices(2 * limit + 1).reshape(3, -1).T - limit
        # Symmetric padding preserves reversal under inversion and shares compiled shapes.
        width = 1 << max(5, (len(translations) - 1).bit_length())
        pad = (width + 1 - len(translations)) // 2
        sites = np.pad(translations @ cells[index], ((pad, pad), (0, 0)), constant_values=np.inf)
        keep = np.pad([tuple(vector) in candidates for vector in translations], pad)
        radius = rcut * (1 + bool(len(pending)))
        keep, capacity, radius = jax.device_get(
            _image_bound(cells[index], sites, keep, capacity, rcut, radius)
        )
        candidates.update(map(tuple, translations[keep[pad:pad + len(translations)]]))

        # Skip cells whose metric cannot bring an additional image inside the cutoff.
        difference = metric[pending] - (rcut / float(radius)) ** 2 * metric[index]
        covered = (limits[pending] <= limit).all(1)
        covered &= np.linalg.eigvalsh(difference)[:, 0] > 1e-12 * metric[index].trace()
        identical = (cells[pending] == cells[index]).all((1, 2))
        pending = pending[~(covered | identical)]

    if print_info:
        print('# Lattice vectors for neighbor images: Max %d out of %d candidates.' % (capacity, len(candidates)))
    return dict(lattice_cand=tuple(sorted(candidates)), lattice_max=int(capacity), ortho=ortho)

"""Simulation-only helpers that depend on jax_md.

Split out of md.py so that the training path (which imports utils.py) does not
pull in jax_md. Everything here is internal infrastructure for Simulation.
"""
import glob
import os
from joblib import Parallel, delayed, cpu_count, parallel_config
from typing import Callable

import jax
import jax.numpy as jnp
import jax_md
import numpy as np
from ase import Atoms
from jax.sharding import PartitionSpec as PSpec

from . import _print as print
from .pimd import force_stress as pimd_force_stress
from .utils import split, reorder_by_device, get_mask_by_device, Neighbors


_DUMP_KINDS = ('position', 'velocity', 'centroid')
_DUMP_MODES = ('overwrite', 'append')


def _normalize_dump_mode(dump_mode):
    if dump_mode not in _DUMP_MODES:
        raise ValueError(
            "dump_mode must be 'overwrite' or 'append'; got %r."
            % (dump_mode,))
    return dump_mode


def _normalize_dump_content(dump_content, n_bead):
    is_pimd = n_bead > 1
    if isinstance(dump_content, str):
        requested = (dump_content,)
    else:
        try:
            requested = tuple(dump_content)
        except TypeError as exc:
            raise ValueError(
                "dump_content must be 'all', 'positions', a dump kind string, "
                "or an iterable of dump kind strings.") from exc
    if len(requested) == 0:
        raise ValueError("dump_content must not be empty when dump_prefix is set.")
    bad_types = [item for item in requested if not isinstance(item, str)]
    if bad_types:
        raise ValueError(
            "dump_content entries must be strings; got %r." % (bad_types,))
    expanded = []
    for item in requested:
        if item == 'all':
            expanded.extend(_DUMP_KINDS if is_pimd else ('position', 'velocity'))
        elif item == 'positions':
            expanded.extend(('position', 'centroid') if is_pimd else ('position',))
        else:
            expanded.append(item)
    requested = tuple(expanded)
    unknown = sorted(set(requested) - set(_DUMP_KINDS))
    if unknown:
        raise ValueError(
            "Unknown dump_content entries %s. Allowed entries are %s, "
            "'positions', or 'all'."
            % (unknown, list(_DUMP_KINDS)))
    if 'centroid' in requested and not is_pimd:
        raise ValueError(
            "dump_content includes 'centroid', which is only meaningful when "
            "n_bead > 1.")
    return tuple(kind for kind in _DUMP_KINDS if kind in requested)


def _requested_dumps_from_prefix(dump_prefix, dump_content, n_bead):
    if dump_prefix is None:
        if not (isinstance(dump_content, str)
                and dump_content in ('all', 'positions')):
            raise ValueError("dump_content requires dump_prefix to be set.")
        return {}
    prefix = os.fspath(dump_prefix)
    if prefix == '':
        raise ValueError("dump_prefix must be a non-empty path prefix.")
    content = _normalize_dump_content(dump_content, n_bead)
    return {kind: f"{prefix}_{kind}.xyz" for kind in content}


def _bead_dump_path(path, bead):
    root, ext = os.path.splitext(os.fspath(path))
    return f"{root}_bead{bead}{ext}"


def _remove_dump_target(path, bead_split=False):
    path = os.fspath(path)
    if os.path.exists(path):
        os.remove(path)
    if bead_split:
        root, ext = os.path.splitext(path)
        for bead_path in glob.glob(f"{root}_bead*{ext}"):
            if os.path.exists(bead_path):
                os.remove(bead_path)


def _dump_float_formats(dtype):
    dtype = np.dtype(dtype)
    if dtype.kind == 'f' and dtype.itemsize <= 4:
        return '.8f', '.8f'
    return '.15f', '.15f'


def _format_lattice(cell, fmt):
    cell = np.asarray(cell)
    if cell.shape == (3,):
        cell = np.diag(cell)
    values = np.reshape(cell.T, 9, order='F')
    return ' '.join(format(float(x), fmt) for x in values)


def _format_pbc(pbc):
    return ' '.join('T' if flag else 'F' for flag in pbc)


def _write_xyz_frame(path, atoms, data, cell, step=None):
    coord_fmt, scalar_fmt = _dump_float_formats(data.dtype)
    line_fmt = f'%-2s %{coord_fmt} %{coord_fmt} %{coord_fmt}\n'
    symbols = atoms.get_chemical_symbols()
    comment = []
    if np.asarray(cell).any():
        comment.append(f'Lattice="{_format_lattice(cell, scalar_fmt)}"')
    comment.append('Properties=species:S:1:pos:R:3')
    if step is not None:
        comment.append(f'step={int(step)}')
    comment.append(f'pbc="{_format_pbc(atoms.get_pbc())}"')

    # Local function: subprocesses must not import DeepMD/JAX to format text.
    def format_block(symbols_n, data_n3):
        fields_n4 = np.empty((len(data_n3), 4), dtype=object)
        fields_n4[:,0], fields_n4[:,1:] = symbols_n, data_n3
        return (line_fmt * len(fields_n4)) % tuple(fields_n4.ravel())
    n_jobs = min(8, cpu_count(only_physical_cores=True), max(1, len(data)//32768))
    blocks = ((symbols[start:start+16384], data[start:start+16384]) for start in range(0, len(data), 16384))
    lines = [f'{len(symbols)}\n', ' '.join(comment) + '\n']
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(''.join(lines))
        if n_jobs == 1:
            handle.writelines(format_block(*block) for block in blocks)
        else:
            with parallel_config(backend='loky', inner_max_num_threads=1), Parallel(
                    n_jobs=n_jobs, return_as='generator', batch_size=1, pre_dispatch=n_jobs, max_nbytes=None) as parallel:
                handle.writelines(parallel(delayed(format_block)(*block) for block in blocks))


def iso_pressure(energy_fn, position, box, n_atoms, kT, **kwargs):
    """Isotropic pressure (eV/Å³); PIMD strains the centroid, not the internal modes."""
    if position.ndim == 3:
        _, strain = pimd_force_stress(energy_fn, position, box, jnp.ones((3,1), position.dtype), **kwargs)
        dUdeps = strain[0]
    else:
        dUdeps = jax.grad(lambda eps: energy_fn(position, box=box, perturbation=1+eps, **kwargs))(jnp.zeros((), position.dtype))
    V = jnp.abs(jnp.linalg.det(box)) if box.ndim == 2 else jnp.prod(box)
    return (n_atoms * kT - dUdeps / 3.0) / V


def min_image_unwrap(previous_position, current_position, box):
    '''Unwrap a step's real-space positions against the previous step,
    undoing the box-length jumps the periodic shift_fn may have introduced.
    '''
    if box.size == 3:
        return previous_position + (current_position - previous_position + box/2) % box - box/2
    delta_frac = (current_position - previous_position) @ jnp.linalg.inv(box)
    return previous_position + (delta_frac - jnp.round(delta_frac)) @ box


def print_run_profile(steps, elapsed_time, natoms, dt):
    '''Per-run timing summary.'''
    steps_per_microsecond_per_atom = 1e-6 * steps * natoms / (elapsed_time + 1e-6)
    nanosecond_per_day = 1e-6 * steps * dt * (86400 / elapsed_time)
    print('# Finished %d steps in %dh %dm %ds.' %
          (steps, elapsed_time // 3600, (elapsed_time % 3600) // 60, elapsed_time % 60))
    print('# Performance: %.3f ns/day, %.3f step/μs/atom' %
          (nanosecond_per_day, steps_per_microsecond_per_atom))


def prepare_dumps(type_idx, type_symbols, n_bead, default_interval,
                  dump_interval=None, dump_prefix=None, dump_content='positions',
                  dump_mode='overwrite'):
    '''Validate dump kwargs and build a list of (kind, path, ase.Atoms) entries.

    Preferred usage is ``dump_prefix='traj'`` with the default
    ``dump_content='positions'``. Use ``dump_content='all'`` or a subset of
    ``('position', 'velocity', 'centroid')`` to include velocities. Generated
    classical files are named ``{dump_prefix}_{kind}.xyz``. Under PIMD,
    position and velocity are split into one file per bead.

    Returns ``([], None)`` if nothing was requested. Existing dump files are
    truncated by default; pass ``dump_mode='append'`` to keep appending frames.
    '''
    requested = _requested_dumps_from_prefix(dump_prefix, dump_content, n_bead)
    if not requested:
        return [], None
    dump_mode = _normalize_dump_mode(dump_mode)
    if type_symbols is None:
        raise ValueError(
            "Simulation.run(dump_prefix=...) requires `type_symbols=[...]` "
            "at Simulation(...) construction so XYZ output can label atoms.")
    is_pimd = n_bead > 1
    if 'centroid' in requested and not is_pimd:
        raise ValueError("Centroid dumping is only meaningful when n_bead > 1.")
    interval = int(dump_interval) if dump_interval is not None else int(default_interval)
    if interval <= 0:
        raise ValueError(f"dump_interval must be positive; got {interval}")
    symbols_N = np.array(type_symbols, dtype=object)[type_idx]
    dumps = []
    for kind, path in requested.items():
        split_beads = is_pimd and kind != 'centroid'
        if dump_mode == 'overwrite' and jax.process_index() == 0:
            _remove_dump_target(path, bead_split=split_beads)
        for bead in range(n_bead) if split_beads else (None,):
            atoms = Atoms(symbols=list(symbols_N),
                          positions=np.zeros((len(symbols_N), 3)),
                          pbc=True)
            dumps.append((kind, _bead_dump_path(path, bead) if split_beads else path, atoms, bead))
    return dumps, interval


def write_dump_frame(dumps, frame, step=None):
    '''Append one frame to each dump file.

    When provided, ``step`` is written into the XYZ comment/metadata line.
    '''
    if jax.process_index() != 0:
        return
    if frame['box'].shape == (3,):
        cell = np.concatenate([np.array(frame['box']), [90, 90, 90]])
    else:
        cell = np.array(frame['box'])
    for kind, path, atoms, bead in dumps:
        data = frame.get(kind)
        if data is None:
            raise ValueError(f"Missing {kind} frame for XYZ dump.")
        data = np.asarray(data)
        if bead is not None:
            data = data[bead]
        elif data.ndim == 3:
            data = data.reshape(-1, 3)
        atoms.set_positions(data)
        atoms.set_cell(cell)
        if step is None:
            atoms.info.pop('step', None)
        else:
            atoms.info['step'] = int(step)
        _write_xyz_frame(path, atoms, data, np.asarray(atoms.cell.array), step=step)


def get_type_mask_fns(type_count, K=None):
    '''
        Returned type_mask_fns filter nbrs.idx by atom type.
        Padded ghost atoms are excluded.
        This can be used to postprocess neighbor indices,
        and can also be added as a custom_mask_function in jax_md.neighbor_list.
    '''
    type_mask_fns = []
    K = jax.device_count() if K is None else K
    full_mask = get_mask_by_device(type_count, sharded=False, K=K)
    type_count_each = -(-np.array(type_count)//K)        # type_count for each device after padding
    type_idx_each = np.cumsum([0] + list(type_count_each)) # type_idx for each device after padding
    N_each = type_idx_each[-1] # number of atoms for each device after padding
    for i in range(len(type_count)):
        # filter neighbor atoms by type i; idx = nbrs.idx returned by jax_md
        def mask_fn(idx, i=i):
            if K>1: idx = jax.lax.with_sharding_constraint(idx, PSpec('atom'))
            valid_center_atom = full_mask[:,None]
            valid_type_neighbor_atom = idx%N_each >= type_idx_each[i]
            valid_type_neighbor_atom *= idx%N_each < type_idx_each[i+1]
            valid_neighbor_atom = (idx-type_idx_each[i]-(idx//N_each)*(N_each-type_count_each[i]) < type_count[i])
            is_neighbor = (idx < N_each * K)
            filter = valid_center_atom * valid_type_neighbor_atom * valid_neighbor_atom * is_neighbor
            return jnp.where(filter, idx, N_each * K)
        type_mask_fns.append(mask_fn)
    return type_mask_fns


def get_idx_mask_fn(type_count, K=None):
    '''
        Returned idx_mask_fn that filters out ghost atoms from nbrs.idx.
    '''
    K = jax.device_count() if K is None else K
    full_mask = get_mask_by_device(type_count, sharded=False, K=K)
    idx_mask_out = np.arange(len(full_mask))[~full_mask]
    def idx_mask_fn(idx):
        if K>1: idx = jax.lax.with_sharding_constraint(idx, PSpec('atom'))
        filter = full_mask[:,None] * jnp.isin(idx, idx_mask_out, invert=True)
        return jnp.where(filter, idx, len(full_mask))
    return idx_mask_fn


@jax_md.dataclasses.dataclass
class TypedNeighborList():
    '''
        Wraps jax_md.partition.NeighborList with typed lists.
    '''
    nbrs: jax_md.partition.NeighborList
    knbr: list = jax_md.dataclasses.static_field()
    nbrs_nm: Neighbors
    reference_box: jax.Array
    did_buffer_overflow: bool = False
    @property
    def idx(self) -> jax.Array:
        return self.nbrs.idx
    @property
    def reference_position(self) -> jax.Array:
        return self.nbrs.reference_position


@jax_md.dataclasses.dataclass
class typed_neighbor_list_fn():
    '''A struct containing functions to allocate and update neighbor lists.'''
    allocate: Callable = jax_md.dataclasses.static_field()
    update: Callable = jax_md.dataclasses.static_field()


def box_heights(box):
    return box if box.ndim == 1 else 1 / jnp.linalg.norm(jnp.linalg.inv(box), axis=0)

def box_scale(box, reference):
    return (reference / box).max() if box.ndim == 1 else jnp.linalg.norm(jnp.linalg.solve(box, reference), ord=2)

def neighbor_position(coord, box, reference):
    if box.ndim == 1: return (coord % box) * (reference / box)
    return ((coord @ jnp.linalg.inv(box)) % 1) * box_heights(reference)

def typed_neighbor_list(box, type_idx, type_count, rcut, buffer_ratio=1.2, K=None, mask_self=True):
    '''
        Returns a typed neighbor list function that can be used to allocate and update neighbor lists.
        allocate_fn() and update_fn() accept real space coordinates but processes internally in fractional coordinates.
    '''
    K = jax.device_count() if K is None else K
    type_idx = np.array(type_idx, dtype=int)
    type_count = tuple(type_count)
    reference_box = box.astype(jnp.float32)
    search_box = box_heights(reference_box)
    displacement = jax_md.space.periodic(search_box)[0]
    # Each reciprocal face height bounds that fractional component of any image.
    metric = displacement if box.ndim == 1 else lambda a,b,**kw: jnp.abs(displacement(a,b,**kw)).max()
    type_mask_fns = get_type_mask_fns(type_count, K)
    idx_mask_fn = get_idx_mask_fn(type_count, K)

    def canonicalize(coord, box=reference_box):
        # Map real positions to the fixed search torus in float32.
        coord = neighbor_position(coord.astype(jnp.float32), box.astype(jnp.float32), reference_box)
        # shrink by 1e-7 from the boundary to avoid numerical issues
        coord = coord * (1-5e-7)
        # sort by type, pad each type, and partition to multiple devices
        coord = reorder_by_device(coord, type_idx, K)
        return coord

    # allocate function: non-jit-compatible
    def allocate_fn(coord, box=reference_box, knbr_override=None):
        '''
            If knbr_override (a list matching the len(type_count) of per-type neighbor
            capacities) is provided, skip the measurement step and build the neighbor
            list at that capacity. Used by PIMD to allocate multiple replicas that
            share a common layout.
        '''
        coord = canonicalize(coord, box)
        # Measure the exact size of max neighbors for each atom type (still needed
        # to size the underlying jax_md neighbor list).
        def allocate_nbr(capacity):
            return jax_md.partition.neighbor_list(metric, search_box, rcut,
                capacity_multiplier=capacity, custom_mask_function=idx_mask_fn).allocate(coord)
        test_nbr = allocate_nbr(1.)
        if knbr_override is None:
            knbr = np.array([
                    (type_mask(test_nbr.idx) < len(coord)).sum(1).max()
                    for type_mask in type_mask_fns
                ])
            # Bloat knbr by buffer_ratio; also ensure if buffer_ratio += 0.05, knbr at least +1
            knbr = np.where(knbr == 0,
                            1,
                            1 + (knbr * buffer_ratio +
                                np.maximum(20 - knbr,0) * max(buffer_ratio-1.2,0)))
            knbr = list(knbr.astype(int))
            print(f'# Neighborlist allocated with size {np.array(knbr) - 1}, rcut_plus_skin = {rcut}, buffer_ratio = {buffer_ratio}')
        else:
            knbr = list(int(k) for k in knbr_override)
        # infer a total buffer from the max neighbors of each type
        total_buffer_ratio = (sum(knbr)+1.01) / max(1, test_nbr.idx.shape[1])
        # Allocate the neighbor list with the inferred buffer ratio
        nbrs = allocate_nbr(total_buffer_ratio * 1.1)
        if K>1: nbrs = nbrs.set(idx=jax.lax.with_sharding_constraint(nbrs.idx, PSpec('atom')))
        nbrs_nm, overflow = get_nm(nbrs, knbr)
        return TypedNeighborList(nbrs=nbrs,
                                 knbr=knbr,
                                 nbrs_nm=nbrs_nm,
                                 did_buffer_overflow=overflow,
                                 reference_box=reference_box)

    # update function: jit-compatible
    def update_fn(coord, typed_nbrs, box=reference_box):
        coord = canonicalize(coord, box)
        typed_nbrs = typed_nbrs.set(nbrs=typed_nbrs.nbrs.update(coord))
        nbrs_nm, overflow = get_nm(typed_nbrs.nbrs, typed_nbrs.knbr)
        return typed_nbrs.set(nbrs_nm=nbrs_nm,
                              did_buffer_overflow=overflow|typed_nbrs.did_buffer_overflow)

    def get_nm(nbrs, knbr):
        '''
            Get neighbor idx as a nested list of device-sharded arrays.
            nbrs_nm[i][j] for type i center atoms with neighbor type j.
            Entries stand for atom indices after device partitioning.
        '''

        # ensure idx is sharded by device
        nbr_idx = nbrs.idx
        if not nbr_idx.shape[1]: nbr_idx = jnp.full((len(nbr_idx),1),len(nbr_idx),nbr_idx.dtype)
        if K>1: nbr_idx = jax.lax.with_sharding_constraint(nbr_idx, PSpec('atom'))
        type_count_each = -(-np.array(type_count)//K)        # type_count for each device after padding
        type_idx_each = np.cumsum([0] + list(type_count_each)) # type_idx for each device after padding
        N = type_idx_each[-1]*K
        # Sort once by type, then shard index; ghosts remain at N.
        keys_Nm = [jnp.where(n < N, n-off-(n//type_idx_each[-1])*(type_idx_each[-1]-count)+K*off, N)
                   for n,off,count in zip((fn(nbr_idx) for fn in type_mask_fns),type_idx_each,type_count_each)]
        ordered_Nm = jax.lax.sort(jnp.stack(keys_Nm).min(0), dimension=-1, is_stable=False)
        nbrs_idx = []
        for off,count,k in zip(type_idx_each,type_count_each,knbr):
            idx_Nk = jnp.take_along_axis(ordered_Nm, (ordered_Nm < K*off).sum(-1,keepdims=True)+jnp.arange(k),
                                       axis=-1, mode='fill', fill_value=N)-K*off
            nbrs_idx.append(jnp.where(idx_Nk < K*count, idx_Nk, N))
        nbrs_nm = list(zip(*[split(n, type_count_each, K=K) for n in nbrs_idx]))
        overflow = nbrs.did_buffer_overflow | jnp.array([
                                    (idx.max(axis=1)<type_idx_each[-1]*K).any()
                                    for idx in nbrs_idx
                                    ]).any()
        nbrs_nm = [[n[:,:-1] for n in nbrs_m] for nbrs_m in nbrs_nm]
        if not mask_self: # Self images; keep JAX-MD's self-excluding capacity contract.
            nbrs_nm = [[jnp.concatenate([n,jnp.arange(len(n))[:,None]],axis=-1) if i==j else n
                        for j,n in enumerate(row)] for i,row in enumerate(nbrs_nm)]
        return Neighbors(nbrs_nm), overflow

    return typed_neighbor_list_fn(allocate=allocate_fn, update=update_fn)

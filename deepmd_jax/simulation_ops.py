"""Accelerated pure-JAX simulation operators and optional CUDA FFI dispatch.

Provides algorithmically optimized energy, force, virial, and atomic-property
(Wannier center) evaluation for native DeepMD-JAX models:
  - Standard short-range DP models (compressed and uncompressed).
  - Short-range DP+MP message-passing models (compressed and uncompressed).
  - Native DPLR long-range electrostatic models.
  - Native DPLR+MP models across all valid (SR_mp, WC_mp) combinations.

When ``use_cuda_ffi=False``, all operations execute strictly in pure JAX with
zero dependency on ``nvcc``, ``cupo_ffi.py``, or ``libcupo_dpjax_portable.so``.
When ``use_cuda_ffi=True``, supported float32 operators dispatch to CUDA FFI
handlers if the shared library is present and fall back independently per
operator to the optimized pure-JAX implementation otherwise.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache
from types import ModuleType
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .acceleration import CUDA_MP_FRONTEND_MAX_ROWS, _resolve_cuda_operators


@lru_cache(maxsize=1)
def backend() -> ModuleType:
    """Resolve the optional CUDA FFI module once per process when available.

    If no library can be built or loaded, use JAX. Actual symbol or
    registration failures on an existing library propagate as RuntimeError.
    """
    portable = sys.modules[__name__]
    return _resolve_cuda_operators(portable, "cupo_ffi")


def resolve_operators(use_cuda_ffi: bool) -> ModuleType:
    """Select pure-JAX or CUDA-FFI operator module before JIT tracing.

    Args:
        use_cuda_ffi: If False, return the pure-JAX module without importing or
            probing any CUDA extension.

    Returns:
        The selected operator module.
    """
    if not use_cuda_ffi:
        return sys.modules[__name__]
    return backend()


def split_float64_to_fltflt(value: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a float64 constant on the host into non-overlapping float32 (hi, lo)."""
    arr64 = np.asarray(value, dtype=np.float64)
    hi = arr64.astype(np.float32)
    lo = (arr64 - hi.astype(np.float64)).astype(np.float32)
    return hi, lo


def is_orthorhombic_box(box: np.ndarray | jax.Array) -> bool:
    """Return True when ``box`` represents an axis-aligned orthorhombic cell."""
    box_np = np.asarray(box)
    if box_np.ndim <= 1 or box_np.size <= 3:
        return True
    diag = np.diag(np.diag(box_np))
    return bool(np.allclose(box_np, diag, rtol=0.0, atol=1e-12) and np.all(np.diag(box_np) > 0.0))


def compute_box_and_reciprocal(box: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Convert scalar, (3,), or (3, 3) box into row-vector cell and inverse cell.

    Args:
        box: Simulation cell as scalar, (3,) lengths, or (3, 3) row-vector matrix.

    Returns:
        Tuple ``(box_33, recp_33)`` where ``coord @ recp_33`` gives fractional
        coordinates and ``image @ box_33`` converts lattice images to Cartesian.
    """
    if box.size == 1:
        box_33 = box.reshape(()) * jnp.eye(3, dtype=box.dtype)
    elif box.ndim == 1:
        box_33 = jnp.diag(box)
    else:
        box_33 = box
    recp_cross = jnp.cross(jnp.roll(box_33, -1, axis=0), jnp.roll(box_33, -2, axis=0))
    volume = jnp.sum(box_33[0] * recp_cross[0])
    recp_33 = recp_cross.T / volume
    return box_33, recp_33


def minimum_image_shift(
    delta: jax.Array,
    box_33: jax.Array,
    recp_33: jax.Array,
    is_ortho: bool,
) -> jax.Array:
    """Apply minimum-image convention matching native shift() at half-box boundaries."""
    from .utils import shift

    del recp_33
    return shift(delta, box_33, ortho=is_ortho)


class SpatialFlatNeighbors(NamedTuple):
    """Spatially sorted flat neighbor table covering all species in one buffer."""

    nbrs_flat: jax.Array               # (N, M_total) int32 indices into spatially sorted atoms
    spatial_perm: jax.Array            # (N,) int32 mapping sorted slot -> original input atom index
    spatial_inv_perm: jax.Array | None = None  # (N,) int32 mapping original input atom -> sorted slot


@dataclass(frozen=True)
class StaticNeighborMetadata:
    """Immutable host metadata for a fixed stoichiometry and capacity vector."""

    ntypes: int
    n_atoms: int
    m_total: int
    type_counts: tuple[int, ...]
    capacities: tuple[int, ...]
    base_type_perm_np: np.ndarray
    base_inv_perm_np: np.ndarray
    sorted_types_np: np.ndarray
    type_offsets_np: np.ndarray
    cap_offsets_np: np.ndarray
    slot_types_np: np.ndarray


def get_static_neighbor_metadata(
    types: np.ndarray,
    ntypes: int,
    capacities: tuple[int, ...],
) -> StaticNeighborMetadata:
    """Build or retrieve cached static species and neighbor-slot index tables."""
    types_arr = np.asarray(types, dtype=np.int32)
    cap_tuple = tuple(int(c) for c in capacities)
    return _cached_neighbor_metadata(types_arr.tobytes(), int(ntypes), cap_tuple)


@lru_cache(maxsize=32)
def _cached_neighbor_metadata(type_bytes: bytes, ntypes: int, cap_tuple: tuple[int, ...]) -> StaticNeighborMetadata:
    """Bound host metadata retained across simulations and neighbor-list reallocations."""
    types_arr = np.frombuffer(type_bytes, dtype=np.int32)
    base_perm = np.argsort(types_arr, kind="stable").astype(np.int32)
    base_inv_perm = np.empty_like(base_perm)
    if len(base_perm) > 0:
        base_inv_perm[base_perm] = np.arange(len(base_perm), dtype=np.int32)
    sorted_types = types_arr[base_perm].astype(np.int32)
    counts = tuple(int(c) for c in np.bincount(types_arr, minlength=ntypes))
    type_offsets = np.cumsum((0,) + counts, dtype=np.int32)
    cap_offsets = np.cumsum((0,) + cap_tuple, dtype=np.int32)
    m_total = int(cap_offsets[-1])
    slot_types = np.repeat(np.arange(ntypes, dtype=np.int32), cap_tuple)
    meta = StaticNeighborMetadata(
        ntypes=int(ntypes),
        n_atoms=int(len(types_arr)),
        m_total=m_total,
        type_counts=counts,
        capacities=cap_tuple,
        base_type_perm_np=base_perm,
        base_inv_perm_np=base_inv_perm,
        sorted_types_np=sorted_types,
        type_offsets_np=type_offsets,
        cap_offsets_np=cap_offsets,
        slot_types_np=slot_types,
    )
    return meta


def _morton_key_3d(fractional: jax.Array) -> jax.Array:
    """Interleave 10 bits per fractional axis into a 30-bit 3D Morton code."""
    axes = jnp.clip((fractional * 1024.0).astype(jnp.int32), 0, 1023)
    for shift_bits, bit_mask in (
        (16, 0x030000FF),
        (8, 0x0300F00F),
        (4, 0x030C30C3),
        (2, 0x09249249),
    ):
        axes = (axes | (axes << shift_bits)) & bit_mask
    return axes[:, 0] | (axes[:, 1] << 1) | (axes[:, 2] << 2)


def pack_spatial_neighbors_from_typed(
    indices_nm: list[list[jax.Array]],
    position_n3: jax.Array,
    box: jax.Array,
    types: np.ndarray,
    ntypes: int,
    enable_morton: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pack per-(type_i, type_j) neighbor arrays into one Morton-ordered flat buffer.

    Executed only when the Verlet-skin neighbor list rebuilds (typically once
    every 15-30 MD steps). Atoms are reordered strictly within each chemical
    species block by 3D Morton code so species offsets remain static while
    spatially adjacent atoms share L1/L2 cache lines.

    Args:
        indices_nm: Nested `[ntypes][ntypes]` arrays of local target indices,
            with shape `(count_i, cap_j)` or `(1, count_i, cap_j)`.
        position_n3: Cartesian coordinates of shape `(N, 3)` in raw atom order.
        box: Simulation cell as `(3,)` or `(3, 3)`.
        types: Integer atom types of shape `(N,)`.
        ntypes: Total number of model atom types.
        enable_morton: Whether to apply within-species 3D Morton ordering.

    Returns:
        Tuple `(flat_idx, spatial_perm, spatial_inv_perm)`.
    """
    first_nonempty_row = next((row for row in indices_nm if row), [])
    capacities = tuple(int(entry.shape[-1]) for entry in first_nonempty_row)
    meta = get_static_neighbor_metadata(types, ntypes, capacities)
    n_atoms = meta.n_atoms
    if n_atoms == 0:
        empty_i32 = jnp.zeros((0,), dtype=jnp.int32)
        return jnp.zeros((0, 0), dtype=jnp.int32), empty_i32, empty_i32

    base_perm = jnp.asarray(meta.base_type_perm_np, dtype=jnp.int32)
    atom_iota = jnp.arange(n_atoms, dtype=jnp.int32)

    if enable_morton and n_atoms > 1:
        _, recp_33 = compute_box_and_reciprocal(box.astype(jnp.float32))
        base_coord = position_n3.astype(jnp.float32)[base_perm]
        fractional = jnp.matmul(base_coord, recp_33)
        fractional = fractional - jnp.floor(fractional)
        morton = _morton_key_3d(fractional)
        sorted_types_dev = jnp.asarray(meta.sorted_types_np, dtype=jnp.int32)
        local_order = jnp.lexsort((morton, sorted_types_dev)).astype(jnp.int32)
        spatial_perm = base_perm[local_order]
        spatial_inv_perm = jnp.zeros_like(atom_iota).at[spatial_perm].set(atom_iota)
        base_to_spatial = jnp.zeros_like(atom_iota).at[local_order].set(atom_iota)
    else:
        local_order = atom_iota
        spatial_perm = base_perm
        spatial_inv_perm = jnp.asarray(meta.base_inv_perm_np, dtype=jnp.int32)
        base_to_spatial = atom_iota

    if meta.m_total == 0:
        return jnp.zeros((n_atoms, 0), dtype=jnp.int32), spatial_perm, spatial_inv_perm

    row_blocks = []
    for species_i, count_i in enumerate(meta.type_counts):
        if count_i == 0:
            continue
        col_blocks = []
        for species_j, (count_j, offset_j, cap_j) in enumerate(
            zip(meta.type_counts, meta.type_offsets_np[:-1], meta.capacities)
        ):
            if cap_j == 0:
                continue
            group = indices_nm[species_i][species_j]
            if group.ndim == 3:
                group = group[0]
            group_i32 = group.astype(jnp.int32)
            if count_j == 0:
                col_blocks.append(jnp.full((count_i, cap_j), n_atoms, dtype=jnp.int32))
            else:
                # Handle wrapped negative indices in single-bead packed buffers cleanly.
                normalized = jnp.where(group_i32 < 0, group_i32 + count_j, group_i32)
                is_valid = (normalized >= 0) & (normalized < count_j)
                safe_base = jnp.where(is_valid, normalized + int(offset_j), 0)
                mapped = jnp.where(is_valid, base_to_spatial[safe_base], n_atoms)
                # Reestablish spatial ordering after the typed list was sorted by input index.
                col_blocks.append(jnp.sort(mapped, axis=1) if enable_morton else mapped)
        row_blocks.append(jnp.concatenate(col_blocks, axis=1))

    flat_base = jnp.concatenate(row_blocks, axis=0)
    flat_spatial = flat_base[local_order]
    return flat_spatial, spatial_perm, spatial_inv_perm


def merge_bead_neighbors(flat, permutation, types, ntypes, capacities):
    """Combine bead-local spatial rows into one species-major graph with no cross-bead edges."""
    beads, atoms, width = flat.shape
    combined_types = np.tile(types, beads)
    meta = get_static_neighbor_metadata(combined_types, ntypes, capacities)
    # Spatial rows are already grouped by species within each bead.
    order = np.argsort(np.tile(np.sort(types), beads), kind="stable")
    inverse = jnp.asarray(np.argsort(order), dtype=jnp.int32)
    offsets = jnp.arange(beads, dtype=jnp.int32)[:, None] * atoms
    original = (permutation + offsets).reshape(-1)[order]
    valid = (flat >= 0) & (flat < atoms)
    local = jnp.where(valid, flat, 0) + offsets[..., None]
    targets = jnp.where(valid, inverse[local], beads * atoms)
    rows = targets.reshape(beads * atoms, width)[order]
    return SpatialFlatNeighbors(rows, original, jnp.argsort(original)), meta


def extract_spatial_neighbors(
    neighbors: Any,
    types: np.ndarray,
    ntypes: int,
) -> tuple[SpatialFlatNeighbors, StaticNeighborMetadata]:
    """Retrieve pre-packed spatial neighbors or pack typed indices on the fly."""
    from .utils import Neighbors, neighbor_data

    if isinstance(neighbors, SpatialFlatNeighbors):
        raise ValueError("StaticNeighborMetadata requires typed capacities when called directly.")

    nbr_obj = neighbor_data(neighbors)
    indices = nbr_obj.idx_nm
    first_nonempty_row = next((row for row in indices if row), [])
    capacities = tuple(int(entry.shape[-1]) for entry in first_nonempty_row)
    meta = get_static_neighbor_metadata(types, ntypes, capacities)

    if isinstance(neighbors, Neighbors) and neighbors.flat_idx is not None:
        return (
            SpatialFlatNeighbors(
                nbrs_flat=neighbors.flat_idx,
                spatial_perm=neighbors.spatial_perm,
                spatial_inv_perm=neighbors.spatial_inv_perm,
            ),
            meta,
        )

    # Fallback on-the-fly packing (no Morton sort needed) for direct non-Simulation calls.
    n_atoms = meta.n_atoms
    base_perm = jnp.asarray(meta.base_type_perm_np, dtype=jnp.int32)
    base_inv = jnp.asarray(meta.base_inv_perm_np, dtype=jnp.int32)
    if meta.m_total == 0 or n_atoms == 0:
        return SpatialFlatNeighbors(jnp.zeros((n_atoms, 0), dtype=jnp.int32), base_perm, base_inv), meta

    row_blocks = []
    for species_i, count_i in enumerate(meta.type_counts):
        if count_i == 0:
            continue
        col_blocks = []
        for species_j, (count_j, offset_j, cap_j) in enumerate(
            zip(meta.type_counts, meta.type_offsets_np[:-1], meta.capacities)
        ):
            if cap_j == 0:
                continue
            group = indices[species_i][species_j]
            if group.ndim == 3:
                group = group[0]
            group_i32 = group.astype(jnp.int32)
            if count_j == 0:
                col_blocks.append(jnp.full((count_i, cap_j), n_atoms, dtype=jnp.int32))
            else:
                normalized = jnp.where(group_i32 < 0, group_i32 + count_j, group_i32)
                is_valid = (normalized >= 0) & (normalized < count_j)
                col_blocks.append(jnp.where(is_valid, normalized + int(offset_j), n_atoms))
        row_blocks.append(jnp.concatenate(col_blocks, axis=1))
    flat_idx = jnp.concatenate(row_blocks, axis=0)
    return SpatialFlatNeighbors(flat_idx, base_perm, base_inv), meta


class PackedCompressedTables(NamedTuple):
    """Host-packed quintic polynomial tables and two-float knot spacing metadata."""

    poly_table: np.ndarray  # (n_center_groups * n_valid_types, Ngrids, 6, W) float32/float64
    table_meta: np.ndarray  # (n_center_groups * n_valid_types, 4): [srmin, srmax, delta_hi, delta_lo]
    sr_stats: np.ndarray    # (n_center_groups, 2): [sr_mean, 1 / sr_std]
    knots_f64: np.ndarray   # (n_center_groups * n_valid_types, Ngrids) float64 exact knot positions
    ngrids: int
    w_dim: int
    n_nbr_types: int


class DevicePackedTables(NamedTuple):
    """Device-resident polynomial tables to avoid multi-MB inline HLO constants."""

    poly_table: jax.Array
    table_meta: jax.Array
    sr_stats: jax.Array
    knots_f64: np.ndarray
    knot_hi: jax.Array
    knot_lo: jax.Array | None
    ngrids: int
    w_dim: int
    n_nbr_types: int


def materialize_tables_on_device(
    tables: PackedCompressedTables,
    dtype: Any,
) -> DevicePackedTables:
    """Place packed polynomial tables onto the active JAX device once before JIT."""
    target_dtype = jnp.dtype(dtype)
    if target_dtype == jnp.float32:
        khi_np, klo_np = split_float64_to_fltflt(tables.knots_f64)
        knot_hi = jax.device_put(jnp.asarray(khi_np, dtype=jnp.float32))
        knot_lo = jax.device_put(jnp.asarray(klo_np, dtype=jnp.float32))
    else:
        knot_hi = jax.device_put(jnp.asarray(tables.knots_f64, dtype=target_dtype))
        knot_lo = None
    return DevicePackedTables(
        poly_table=jax.device_put(jnp.asarray(tables.poly_table, dtype=target_dtype)),
        table_meta=jax.device_put(jnp.asarray(tables.table_meta, dtype=target_dtype)),
        sr_stats=jax.device_put(jnp.asarray(tables.sr_stats, dtype=target_dtype)),
        knots_f64=tables.knots_f64,
        knot_hi=knot_hi,
        knot_lo=knot_lo,
        ngrids=tables.ngrids,
        w_dim=tables.w_dim,
        n_nbr_types=tables.n_nbr_types,
    )


_COMPRESSED_TABLE_CACHE: dict[tuple[Any, ...], tuple[object, PackedCompressedTables]] = {}


def pack_compressed_table_range(
    compress_var_dict: dict[str, dict[str, Any]],
    start_index: int,
    n_center_groups: int,
    n_nbr_types: int,
    center_sr_mean: np.ndarray | list[float] | tuple[float, ...],
    center_sr_std: np.ndarray | list[float] | tuple[float, ...],
    concat_second_start: int | None = None,
) -> PackedCompressedTables:
    """Pack a contiguous group of ``embedding_net_*`` polynomial tables on the host.

    When ``concat_second_start`` is provided (used for MP Stage-1 first+second
    radial embeddings), concatenates the two ``(Ngrids, 6, C)`` tables along the
    channel axis into a single ``(Ngrids, 6, 2*C)`` table so both embeddings are
    evaluated and contracted in one pass.
    """
    n_pairs = int(n_center_groups) * int(n_nbr_types)
    # Retain the checkpoint precision for X64 runs, including normalization and grid bounds.
    table_dtype = np.float64 if jax.config.x64_enabled else np.float32
    indices_to_track = list(range(start_index, start_index + n_pairs))
    if concat_second_start is not None:
        indices_to_track.extend(range(concat_second_start, concat_second_start + n_pairs))
    # Keep every source alive while its identity is part of the cache key.
    leaves = tuple(
        compress_var_dict[f"embedding_net_{idx}"][field]
        for idx in indices_to_track
        for field in ("poly_coeff", "srmin", "srmax")
    )
    identities = tuple(map(id, leaves))
    mean_tuple = tuple(float(x) for x in center_sr_mean)
    std_tuple = tuple(float(x) for x in center_sr_std)
    cache_key = (table_dtype, identities, int(n_center_groups), int(n_nbr_types), mean_tuple, std_tuple)
    cached = _COMPRESSED_TABLE_CACHE.get(cache_key)
    if cached is not None:
        return cached[1]

    tables = []
    metas = []
    knots_list = []
    for offset in range(n_pairs):
        entry = compress_var_dict[f"embedding_net_{start_index + offset}"]
        coeff_np = np.asarray(jax.device_get(entry["poly_coeff"]), dtype=np.float64)
        if concat_second_start is not None:
            entry2 = compress_var_dict[f"embedding_net_{concat_second_start + offset}"]
            coeff2_np = np.asarray(jax.device_get(entry2["poly_coeff"]), dtype=np.float64)
            coeff_np = np.concatenate([coeff_np, coeff2_np], axis=-1)
        srmin_f64 = float(np.asarray(jax.device_get(entry["srmin"])))
        srmax_f64 = float(np.asarray(jax.device_get(entry["srmax"])))
        ngrids = int(coeff_np.shape[0])
        delta_f64 = (srmax_f64 - srmin_f64) / float(ngrids)
        delta_hi = np.float32(delta_f64)
        delta_lo = np.float32(delta_f64 - float(delta_hi))
        tables.append(coeff_np)
        if table_dtype == np.float64:
            metas.append([srmin_f64, srmax_f64, delta_f64, 0.0])
        else:
            metas.append([srmin_f64, srmax_f64, delta_hi, delta_lo])
        knots_list.append(srmin_f64 + np.arange(ngrids, dtype=np.float64) * delta_f64)

    poly_table = np.ascontiguousarray(np.stack(tables, axis=0), dtype=table_dtype)
    table_meta = np.ascontiguousarray(np.asarray(metas, dtype=table_dtype))
    knots_f64 = np.ascontiguousarray(np.stack(knots_list, axis=0), dtype=np.float64)
    sr_mean_np = np.asarray(mean_tuple, dtype=np.float64)
    sr_std_np = np.asarray(std_tuple, dtype=np.float64)
    sr_stats = np.ascontiguousarray(
        np.stack([sr_mean_np, 1.0 / sr_std_np], axis=-1),
        dtype=table_dtype,
    )
    packed = PackedCompressedTables(
        poly_table=poly_table,
        table_meta=table_meta,
        sr_stats=sr_stats,
        knots_f64=knots_f64,
        ngrids=int(poly_table.shape[1]),
        w_dim=int(poly_table.shape[3]),
        n_nbr_types=int(n_nbr_types),
    )
    if len(_COMPRESSED_TABLE_CACHE) >= 16:
        _COMPRESSED_TABLE_CACHE.clear()
    _COMPRESSED_TABLE_CACHE[cache_key] = (leaves, packed)
    return packed


def get_packed_compressed_tables(
    compress_var_dict: dict[str, dict[str, Any]],
    ntypes: int,
    sr_mean: tuple[float, ...] | list[float],
    sr_std: tuple[float, ...] | list[float],
) -> PackedCompressedTables:
    """Backwards-compatible helper packing ``ntypes * ntypes`` polynomial tables."""
    return pack_compressed_table_range(
        compress_var_dict=compress_var_dict,
        start_index=0,
        n_center_groups=ntypes,
        n_nbr_types=ntypes,
        center_sr_mean=sr_mean,
        center_sr_std=sr_std,
    )


def p3m_tsc_spread(
    frac_coord: jax.Array,
    charges: jax.Array,
    grid_shape: tuple[int, int, int],
) -> jax.Array:
    """Spread charges at fractional coordinates onto a 3D mesh with analytic VJP.

    Args:
        frac_coord: Fractional particle coordinates ``coord @ inv_box`` of shape
            ``(N_q, 3)``. Periodic wrapping into ``[0, 1)`` is performed inside.
        charges: Particle charges in elementary charge units, shape ``(N_q,)``.
        grid_shape: Mesh dimensions ``(Mx, My, Mz)``.

    Returns:
        Real-space charge density grid of shape ``(Mx, My, Mz)``.
    """
    mx, my, mz = (int(m) for m in grid_shape)
    stencil = np.array([-1, 0, 1], dtype=np.int32)

    @jax.custom_vjp
    def _spread(f_coord: jax.Array, q_vec: jax.Array) -> jax.Array:
        dtype = f_coord.dtype
        mesh_f = jnp.array([mx, my, mz], dtype=dtype)
        wrapped = f_coord - jnp.floor(f_coord)
        scaled = wrapped * mesh_f
        center = jnp.rint(scaled).astype(jnp.int32)
        offset = scaled - center.astype(dtype)

        wx = jnp.stack(
            [0.5 * (offset[:, 0] - 0.5) ** 2, 0.75 - offset[:, 0] ** 2, 0.5 * (offset[:, 0] + 0.5) ** 2],
            axis=-1,
        )
        wy = jnp.stack(
            [0.5 * (offset[:, 1] - 0.5) ** 2, 0.75 - offset[:, 1] ** 2, 0.5 * (offset[:, 1] + 0.5) ** 2],
            axis=-1,
        )
        wz = jnp.stack(
            [0.5 * (offset[:, 2] - 0.5) ** 2, 0.75 - offset[:, 2] ** 2, 0.5 * (offset[:, 2] + 0.5) ** 2],
            axis=-1,
        )

        ix = ((center[:, 0:1] + stencil) % mx) * (my * mz)
        iy = ((center[:, 1:2] + stencil) % my) * mz
        iz = (center[:, 2:3] + stencil) % mz
        flat_idx = (ix[:, :, None, None] + iy[:, None, :, None] + iz[:, None, None, :]).reshape(-1)
        weights = q_vec[:, None, None, None] * wx[:, :, None, None] * wy[:, None, :, None] * wz[:, None, None, :]
        grid_1d = jnp.zeros(mx * my * mz, dtype=dtype).at[flat_idx].add(weights.reshape(-1))
        return grid_1d.reshape((mx, my, mz))

    def _spread_fwd(f_coord: jax.Array, q_vec: jax.Array):
        dtype = f_coord.dtype
        mesh_f = jnp.array([mx, my, mz], dtype=dtype)
        wrapped = f_coord - jnp.floor(f_coord)
        scaled = wrapped * mesh_f
        center = jnp.rint(scaled).astype(jnp.int32)
        offset = scaled - center.astype(dtype)

        wx = jnp.stack(
            [0.5 * (offset[:, 0] - 0.5) ** 2, 0.75 - offset[:, 0] ** 2, 0.5 * (offset[:, 0] + 0.5) ** 2],
            axis=-1,
        )
        wy = jnp.stack(
            [0.5 * (offset[:, 1] - 0.5) ** 2, 0.75 - offset[:, 1] ** 2, 0.5 * (offset[:, 1] + 0.5) ** 2],
            axis=-1,
        )
        wz = jnp.stack(
            [0.5 * (offset[:, 2] - 0.5) ** 2, 0.75 - offset[:, 2] ** 2, 0.5 * (offset[:, 2] + 0.5) ** 2],
            axis=-1,
        )

        ix = ((center[:, 0:1] + stencil) % mx) * (my * mz)
        iy = ((center[:, 1:2] + stencil) % my) * mz
        iz = (center[:, 2:3] + stencil) % mz
        flat_idx = (ix[:, :, None, None] + iy[:, None, :, None] + iz[:, None, None, :]).reshape(-1)
        weights = q_vec[:, None, None, None] * wx[:, :, None, None] * wy[:, None, :, None] * wz[:, None, None, :]
        grid_1d = jnp.zeros(mx * my * mz, dtype=dtype).at[flat_idx].add(weights.reshape(-1))
        return grid_1d.reshape((mx, my, mz)), (center, offset, q_vec)

    def _spread_bwd(residuals, grad_grid: jax.Array):
        center, offset, q_vec = residuals
        wx = jnp.stack(
            [0.5 * (offset[:, 0] - 0.5) ** 2, 0.75 - offset[:, 0] ** 2, 0.5 * (offset[:, 0] + 0.5) ** 2],
            axis=-1,
        )
        wy = jnp.stack(
            [0.5 * (offset[:, 1] - 0.5) ** 2, 0.75 - offset[:, 1] ** 2, 0.5 * (offset[:, 1] + 0.5) ** 2],
            axis=-1,
        )
        wz = jnp.stack(
            [0.5 * (offset[:, 2] - 0.5) ** 2, 0.75 - offset[:, 2] ** 2, 0.5 * (offset[:, 2] + 0.5) ** 2],
            axis=-1,
        )
        dwx = jnp.stack([offset[:, 0] - 0.5, -2.0 * offset[:, 0], offset[:, 0] + 0.5], axis=-1)
        dwy = jnp.stack([offset[:, 1] - 0.5, -2.0 * offset[:, 1], offset[:, 1] + 0.5], axis=-1)
        dwz = jnp.stack([offset[:, 2] - 0.5, -2.0 * offset[:, 2], offset[:, 2] + 0.5], axis=-1)

        ix = ((center[:, 0:1] + stencil) % mx) * (my * mz)
        iy = ((center[:, 1:2] + stencil) % my) * mz
        iz = (center[:, 2:3] + stencil) % mz
        flat_idx = (ix[:, :, None, None] + iy[:, None, :, None] + iz[:, None, None, :]).reshape(-1)
        g27 = grad_grid.reshape(-1)[flat_idx].reshape((-1, 3, 3, 3))

        grad_q = jnp.einsum("nijk,ni,nj,nk->n", g27, wx, wy, wz)
        gx = jnp.einsum("nijk,ni,nj,nk->n", g27, dwx, wy, wz) * (q_vec * float(mx))
        gy = jnp.einsum("nijk,ni,nj,nk->n", g27, wx, dwy, wz) * (q_vec * float(my))
        gz = jnp.einsum("nijk,ni,nj,nk->n", g27, wx, wy, dwz) * (q_vec * float(mz))
        return jnp.stack([gx, gy, gz], axis=-1), grad_q

    _spread.defvjp(_spread_fwd, _spread_bwd)
    return _spread(frac_coord, charges)


def fused_compressed_descriptor(
    coord_hi: jax.Array,
    coord_lo: jax.Array | None,
    box: jax.Array,
    spatial_nbrs: SpatialFlatNeighbors,
    meta: StaticNeighborMetadata,
    packed_tables: PackedCompressedTables | DevicePackedTables,
    rcut: float,
    nnbrs: float,
    use_2nd: bool = True,
    strict_bounds: bool = False,
    *,
    is_ortho: bool = True,
    center_rows_np: np.ndarray | jax.Array | None = None,
    center_group_np: np.ndarray | jax.Array | None = None,
    slot_nbr_types_np: np.ndarray | jax.Array | None = None,
    batch_size: int | None = None,
) -> jax.Array:
    """Contract quintic radial embeddings with environment channels in bounded batches.

    Supports orthorhombic and general triclinic cells, 4-channel (``use_2nd=False``)
    and 10-channel (``use_2nd=True``) environment matrices, subset center selection
    (e.g. Wannier centers on Oxygen only), absent species, and float32/float64.
    """
    from .utils import environment_matrix, endpoint_slope

    dtype = coord_hi.dtype
    x_dim = 10 if use_2nd else 4
    w_dim = packed_tables.w_dim
    n_centers = meta.n_atoms if center_rows_np is None else int(len(center_rows_np))
    if n_centers == 0 or meta.m_total == 0:
        return jnp.zeros((n_centers, x_dim, w_dim), dtype=dtype)

    order = spatial_nbrs.spatial_perm
    high = coord_hi[order]
    has_low = coord_lo is not None
    low = jax.lax.stop_gradient(coord_lo[order]) if has_low else None
    box_33, recp_33 = compute_box_and_reciprocal(box.astype(dtype))

    center_rows_dev = (
        jnp.arange(meta.n_atoms, dtype=jnp.int32)
        if center_rows_np is None
        else jnp.asarray(center_rows_np, dtype=jnp.int32)
    )
    center_groups_dev = (
        jnp.asarray(meta.sorted_types_np, dtype=jnp.int32)
        if center_group_np is None
        else jnp.asarray(center_group_np, dtype=jnp.int32)
    )
    slot_types_dev = (
        jnp.asarray(meta.slot_types_np, dtype=jnp.int32)
        if slot_nbr_types_np is None
        else jnp.asarray(slot_nbr_types_np, dtype=jnp.int32)
    )

    if isinstance(packed_tables, DevicePackedTables):
        statistics = packed_tables.sr_stats.astype(dtype)
        coefficients = packed_tables.poly_table.astype(dtype)
        bounds = packed_tables.table_meta.astype(dtype)
        if dtype == jnp.float32 and packed_tables.knot_lo is not None:
            knot_hi = packed_tables.knot_hi
            knot_lo = packed_tables.knot_lo
        else:
            knot_hi = jnp.asarray(packed_tables.knots_f64, dtype=dtype)
            knot_lo = None
    else:
        statistics = jnp.asarray(packed_tables.sr_stats, dtype=dtype)
        coefficients = jnp.asarray(packed_tables.poly_table, dtype=dtype)
        bounds = jnp.asarray(packed_tables.table_meta, dtype=dtype)
        if dtype == jnp.float32:
            knot_hi, knot_lo = map(jnp.asarray, split_float64_to_fltflt(packed_tables.knots_f64))
        else:
            knot_hi = jnp.asarray(packed_tables.knots_f64, dtype=dtype)
            knot_lo = None

    n_nbr_types = int(packed_tables.n_nbr_types)
    rcut_val = float(rcut)
    rcut_sq = rcut_val * rcut_val
    inv_nnbrs = float(1.0 / float(nnbrs))

    endpoint = bounds[:, 1] - knot_hi[:, -1]
    if knot_lo is not None:
        endpoint -= knot_lo[:, -1]
    slopes = endpoint_slope(coefficients[:, -1], endpoint)

    def contract(local_idx: jax.Array) -> jax.Array:
        valid_center = local_idx < n_centers
        safe_local = jnp.minimum(local_idx, n_centers - 1)
        atom_rows = center_rows_dev[safe_local]
        c_group = center_groups_dev[safe_local]

        neighbors = spatial_nbrs.nbrs_flat[atom_rows]
        safe_nbrs = jnp.minimum(jnp.maximum(neighbors, 0), meta.n_atoms - 1)
        delta = high[safe_nbrs] - high[atom_rows, None, :]
        delta = minimum_image_shift(delta, box_33, recp_33, is_ortho)
        if low is not None:
            delta = delta + (low[safe_nbrs] - low[atom_rows, None, :])
        squared = jnp.sum(delta * delta, axis=-1)
        active = (
            valid_center[:, None]
            & (neighbors >= 0)
            & (neighbors < meta.n_atoms)
            & (squared > 1e-28)
            & (squared < rcut_sq)
        )
        radius = jnp.sqrt(jnp.where(active, squared, 1.0))
        inv_radius = jnp.where(active, 1.0 / radius, 0.0)
        fraction = radius * (1.0 / rcut_val)
        radial = (1.0 - fraction) ** 2 * (1.0 + 2.0 * fraction) * inv_radius
        radial = jnp.where(active, radial, 0.0)

        mean = statistics[c_group, 0, None]
        scale = statistics[c_group, 1, None]
        value = (radial - mean) * scale

        pair = c_group[:, None] * n_nbr_types + slot_types_dev[None, :]

        # Rematerialized bead maps cannot capture traced endpoint slopes in a custom VJP.
        tables = (bounds, coefficients, knot_hi, knot_lo, slopes)

        @jax.custom_vjp
        def eval_poly(u_in: jax.Array, act_mask: jax.Array, p_idx: jax.Array, data) -> jax.Array:
            bounds, coefficients, knot_hi, knot_lo, slopes = data
            tbl = bounds[p_idx]
            bounded = jnp.where(u_in > tbl[..., 1], tbl[..., 1], u_in)
            b_idx = jnp.clip(((bounded - tbl[..., 0]) / tbl[..., 2]).astype(jnp.int32), 0, packed_tables.ngrids - 1)
            off = (bounded - knot_hi[p_idx, b_idx]) - knot_lo[p_idx, b_idx] if knot_lo is not None else (bounded - knot_hi[p_idx, b_idx])
            if strict_bounds:
                off = jnp.where(u_in >= tbl[..., 0], off, jnp.nan)
            off = jnp.where(act_mask, off, 0.0)[..., None]
            poly_acc = coefficients[p_idx, b_idx, 0]
            for deg in range(1, 6):
                poly_acc = poly_acc * off + coefficients[p_idx, b_idx, deg]
            excess = jnp.where(act_mask, u_in - bounded, 0.0)
            return poly_acc + excess[..., None] * slopes[p_idx]

        def eval_poly_fwd(u_in: jax.Array, act_mask: jax.Array, p_idx: jax.Array, data):
            return eval_poly(u_in, act_mask, p_idx, data), (u_in, act_mask, p_idx, data)

        def eval_poly_bwd(res, g_poly: jax.Array):
            u_in, act_mask, p_idx, data = res
            bounds, coefficients, knot_hi, knot_lo, _ = data
            tbl = bounds[p_idx]
            bounded = jnp.where(u_in > tbl[..., 1], tbl[..., 1], u_in)
            b_idx = jnp.clip(((bounded - tbl[..., 0]) / tbl[..., 2]).astype(jnp.int32), 0, packed_tables.ngrids - 1)
            off = (bounded - knot_hi[p_idx, b_idx]) - knot_lo[p_idx, b_idx] if knot_lo is not None else (bounded - knot_hi[p_idx, b_idx])
            off = jnp.where(act_mask, off, 0.0)[..., None]
            dp = 5.0 * coefficients[p_idx, b_idx, 0]
            for deg, factor in ((1, 4.0), (2, 3.0), (3, 2.0), (4, 1.0)):
                dp = dp * off + factor * coefficients[p_idx, b_idx, deg]
            g_u = jnp.where(act_mask, jnp.sum(g_poly * dp, axis=-1), 0.0)
            return g_u, None, None, None

        eval_poly.defvjp(eval_poly_fwd, eval_poly_bwd)
        polynomial = eval_poly(value, active, pair, tables)

        direction = delta * inv_radius[..., None]
        matrix = environment_matrix(radial * scale, direction.swapaxes(1, 2), use_2nd)
        return jnp.matmul(matrix, polynomial) * inv_nnbrs

    if batch_size is not None and batch_size > 0:
        batch = max(1, int(batch_size))
    elif meta.ntypes <= 2 and dtype == jnp.float32:
        batch = max(1, min(4096, 32000000 // max(1, meta.m_total * w_dim)))
    else:
        batch = max(1, min(512, 8000000 // max(1, meta.m_total * w_dim)))
    rows_iota = jnp.arange(n_centers, dtype=jnp.int32)
    if batch >= n_centers:
        return contract(rows_iota)
    blocks = (n_centers + batch - 1) // batch
    padded = jnp.pad(rows_iota, (0, blocks * batch - n_centers), constant_values=n_centers)
    features = jax.lax.map(jax.checkpoint(contract), padded.reshape(blocks, batch))
    return features.reshape(-1, x_dim, w_dim)[:n_centers]


def _eval_embedding_mlp_single_pair(
    inputs: jax.Array,
    net_params: dict[str, Any],
    widths: tuple[int, ...],
    in_bias_only: bool = False,
    out_linear_only: bool = False,
    dt_layers: tuple[int, ...] = (),
) -> jax.Array:
    """Evaluate one native ``embedding_net`` MLP with pure dense GEMMs."""
    x = inputs
    for layer_idx, width in enumerate(widths):
        if layer_idx == 0 and in_bias_only:
            bias = jnp.asarray(net_params["bias"], dtype=x.dtype)
            x = jnp.tanh(x + bias)
        elif layer_idx == 0:
            dense = net_params["Dense_0"]
            kernel = jnp.asarray(dense["kernel"], dtype=x.dtype)
            bias = jnp.asarray(dense["bias"], dtype=x.dtype)
            x = jnp.tanh(jnp.matmul(x, kernel) + bias)
        else:
            prev_width = widths[layer_idx - 1]
            ratio = width / prev_width
            if ratio >= 1.0 and float(ratio).is_integer():
                repeat_factor = int(ratio)
                x_prev = jnp.repeat(x, repeat_factor, axis=-1) if repeat_factor > 1 else x
            else:
                shrink_factor = int(round(1.0 / ratio))
                x_prev = x.reshape(x.shape[:-1] + (shrink_factor, width)).mean(axis=-2)

            dense_idx = layer_idx - 1 if in_bias_only else layer_idx
            dense = net_params[f"Dense_{dense_idx}"]
            kernel = jnp.asarray(dense["kernel"], dtype=x.dtype)
            if out_linear_only and layer_idx == len(widths) - 1:
                repeat_factor = int(width // prev_width)
                linear_out = jnp.matmul(x, kernel)
                x = jnp.repeat(linear_out, repeat_factor, axis=-1) if repeat_factor > 1 else linear_out
            else:
                bias = jnp.asarray(dense["bias"], dtype=x.dtype)
                y = jnp.tanh(jnp.matmul(x, kernel) + bias)
                if layer_idx in dt_layers:
                    dt = jnp.asarray(net_params[f"dt{layer_idx}"], dtype=x.dtype)
                    x = y * dt + x_prev
                else:
                    x = y + x_prev
    return x


def uncompressed_radial_descriptor(
    coord: jax.Array,
    box: jax.Array,
    spatial_nbrs: SpatialFlatNeighbors,
    meta: StaticNeighborMetadata,
    params: dict[str, Any],
    embed_start: int,
    embed_widths: tuple[int, ...],
    center_groups_info: list[tuple[int, int, int, float, float]],
    nbr_groups_info: list[tuple[int, int, int]],
    n_nbr_types: int,
    rcut: float,
    nnbrs: float,
    use_2nd: bool,
    is_ortho: bool,
    concat_second_start: int | None = None,
) -> jax.Array:
    """Evaluate uncompressed radial embeddings in L2-friendly per-(z, b) tiles."""
    from .utils import environment_matrix

    dtype = coord.dtype
    x_dim = 10 if use_2nd else 4
    c_width = int(embed_widths[-1])
    w_dim = 2 * c_width if concat_second_start is not None else c_width
    total_centers = sum(item[2] for item in center_groups_info)
    if total_centers == 0 or meta.m_total == 0:
        return jnp.zeros((total_centers, x_dim, w_dim), dtype=dtype)

    high = coord[spatial_nbrs.spatial_perm]
    box_33, recp_33 = compute_box_and_reciprocal(box.astype(dtype))
    rcut_val = float(rcut)
    rcut_sq = rcut_val * rcut_val
    inv_nnbrs = float(1.0 / float(nnbrs))

    group_outputs = []
    for z_idx, start_atom, count_z, sr_mean_z, inv_sr_std_z in center_groups_info:
        if count_z == 0:
            continue
        tile_size = min(128, count_z)

        def eval_center_tile(local_offsets: jax.Array, z_idx=z_idx, start_atom=start_atom,
                             count_z=count_z, sr_mean_z=sr_mean_z, inv_sr_std_z=inv_sr_std_z) -> jax.Array:
            valid_c = local_offsets < count_z
            atom_rows = start_atom + jnp.minimum(local_offsets, count_z - 1)
            acc = jnp.zeros((local_offsets.shape[0], x_dim, w_dim), dtype=dtype)
            for b_valid_idx, cap_start, cap_b in nbr_groups_info:
                if cap_b == 0:
                    continue
                nbrs_b = spatial_nbrs.nbrs_flat[atom_rows, cap_start : cap_start + cap_b]
                safe_nbrs = jnp.minimum(jnp.maximum(nbrs_b, 0), meta.n_atoms - 1)
                delta = high[safe_nbrs] - high[atom_rows, None, :]
                delta = minimum_image_shift(delta, box_33, recp_33, is_ortho)
                squared = jnp.sum(delta * delta, axis=-1)
                active = (
                    valid_c[:, None]
                    & (nbrs_b >= 0)
                    & (nbrs_b < meta.n_atoms)
                    & (squared > 1e-28)
                    & (squared < rcut_sq)
                )
                radius = jnp.sqrt(jnp.where(active, squared, 1.0))
                inv_radius = jnp.where(active, 1.0 / radius, 0.0)
                fraction = radius * (1.0 / rcut_val)
                radial = jnp.where(active, (1.0 - fraction) ** 2 * (1.0 + 2.0 * fraction) * inv_radius, 0.0)
                u_val = ((radial - sr_mean_z) * inv_sr_std_z)[..., None]

                pair_idx = z_idx * n_nbr_types + b_valid_idx
                emb1 = _eval_embedding_mlp_single_pair(
                    u_val,
                    params[f"embedding_net_{embed_start + pair_idx}"],
                    embed_widths,
                )
                if concat_second_start is not None:
                    emb2 = _eval_embedding_mlp_single_pair(
                        u_val,
                        params[f"embedding_net_{concat_second_start + pair_idx}"],
                        embed_widths,
                    )
                    emb = jnp.concatenate([emb1, emb2], axis=-1)
                else:
                    emb = emb1

                direction = delta * inv_radius[..., None]
                matrix = environment_matrix(radial * inv_sr_std_z, direction.swapaxes(1, 2), use_2nd)
                acc = acc + jnp.matmul(matrix, emb)
            return acc * inv_nnbrs

        iota_z = jnp.arange(count_z, dtype=jnp.int32)
        if count_z <= tile_size:
            group_outputs.append(eval_center_tile(iota_z))
        else:
            n_blocks = (count_z + tile_size - 1) // tile_size
            padded = jnp.pad(iota_z, (0, n_blocks * tile_size - count_z), constant_values=count_z)
            mapped = jax.lax.map(jax.checkpoint(eval_center_tile), padded.reshape(n_blocks, tile_size))
            group_outputs.append(mapped.reshape(-1, x_dim, w_dim)[:count_z])

    return jnp.concatenate(group_outputs, axis=0)


def mp_pair_frontend(
    coord: jax.Array,
    box_33: jax.Array,
    recp_33: jax.Array,
    spatial_perm: jax.Array,
    atom_rows: jax.Array,
    valid_rows: jax.Array,
    nbrs_b: jax.Array,
    sv_center_zb: jax.Array,
    sv_target_z: jax.Array,
    poly_zb: jax.Array,
    knot_hi_zb: jax.Array,
    knot_lo_zb: jax.Array | None,
    meta_zb: tuple[float, float, float, float],
    bias0_zb: jax.Array,
    sr_mean_z: float,
    inv_sr_std_z: float,
    scale_zb: float,
    rcut: float,
    n_atoms: int,
    ngrids: int,
    use_2nd: bool,
    is_ortho: bool,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX MP Stage-3 pair frontend: geometry + direct poly + SV field + layer 0."""
    from .utils import environment_matrix, endpoint_slope

    high = coord[spatial_perm]
    safe_nbrs = jnp.minimum(jnp.maximum(nbrs_b, 0), n_atoms - 1)
    delta = high[safe_nbrs] - high[atom_rows, None, :]
    delta = minimum_image_shift(delta, box_33, recp_33, is_ortho)
    squared = jnp.sum(delta * delta, axis=-1)
    rcut_sq = float(rcut) * float(rcut)
    active = (
        valid_rows[:, None]
        & (nbrs_b >= 0)
        & (nbrs_b < n_atoms)
        & (squared > 1e-28)
        & (squared < rcut_sq)
    )
    radius = jnp.sqrt(jnp.where(active, squared, 1.0))
    inv_radius = jnp.where(active, 1.0 / radius, 0.0)
    fraction = radius * (1.0 / float(rcut))
    radial = jnp.where(active, (1.0 - fraction) ** 2 * (1.0 + 2.0 * fraction) * inv_radius, 0.0)
    s_scaled = radial * float(inv_sr_std_z)
    u_val = (radial - float(sr_mean_z)) * float(inv_sr_std_z)

    direction = delta * inv_radius[..., None]
    env_x = environment_matrix(s_scaled, direction.swapaxes(1, 2), use_2nd)
    r3_vec = env_x[:, 1:4, :].swapaxes(1, 2)  # (B, cap_b, 3)

    srmin_val, srmax_val, delta_hi_val, _delta_lo_val = meta_zb
    bounded = jnp.where(u_val > srmax_val, srmax_val, u_val)
    bin_idx = jnp.clip(((bounded - srmin_val) / delta_hi_val).astype(jnp.int32), 0, ngrids - 1)
    if knot_lo_zb is not None:
        offset = (bounded - knot_hi_zb[bin_idx]) - knot_lo_zb[bin_idx]
    else:
        offset = bounded - knot_hi_zb[bin_idx]
    offset = jnp.where(active, offset, 0.0)[..., None]

    direct = poly_zb[bin_idx, 0]
    for degree in range(1, 6):
        direct = direct * offset + poly_zb[bin_idx, degree]
    excess = jnp.where(active, u_val - bounded, 0.0)
    endpoint = srmax_val - knot_hi_zb[-1]
    if knot_lo_zb is not None:
        endpoint -= knot_lo_zb[-1]
    direct += excess[..., None] * endpoint_slope(poly_zb[-1], endpoint)

    sv_nbr = sv_target_z[safe_nbrs]  # (B, cap_b, 4, E)
    sv_sum = sv_center_zb[:, None, :, :] + sv_nbr
    field = sv_sum[:, :, 0, :] + jnp.einsum("bmv,bmve->bme", r3_vec, sv_sum[:, :, 1:4, :]) + direct
    if scale_zb != 1.0:
        field = field * float(scale_zb)
    act0 = jnp.where(active[..., None], jnp.tanh(field + bias0_zb), 0.0)
    return act0, env_x


def _pack_fitting_block_weights(
    params: dict[str, Any],
    fit_indices: list[int],
    dtype: Any,
) -> dict[str, jax.Array]:
    """Stack ``fitting_net_*`` dictionaries onto the active device once."""
    target_dtype = jnp.dtype(dtype)
    modules = [jax.device_get(params[f"fitting_net_{idx}"]) for idx in fit_indices]
    return jax.tree.map(
        lambda *leaves: jax.device_put(jnp.asarray(np.stack(leaves, axis=0), dtype=target_dtype)),
        *modules,
    )


def _device_put_module(module_dict: dict[str, Any], dtype: Any) -> dict[str, Any]:
    """Place a single Flax parameter dictionary onto the active device with target dtype."""
    target_dtype = jnp.dtype(dtype)
    host_tree = jax.device_get(module_dict)
    return jax.tree.map(lambda leaf: jax.device_put(jnp.asarray(leaf, dtype=target_dtype)), host_tree)


def _apply_single_fitting_mlp(
    inputs: jax.Array,
    fit_module_params: dict[str, Any],
    widths: tuple[int, ...],
    use_final: bool,
) -> jax.Array:
    """Evaluate one species fitting network with pure 2D dense matrix multiplications."""
    x = inputs
    dtype = x.dtype
    for layer_idx, width in enumerate(widths):
        x_prev = x
        dense = fit_module_params[f"Dense_{layer_idx}"]
        k_val = dense["kernel"]
        b_val = dense["bias"]
        kernel = k_val.astype(dtype) if isinstance(k_val, jax.Array) else jnp.asarray(k_val, dtype=dtype)
        bias = b_val.astype(dtype) if isinstance(b_val, jax.Array) else jnp.asarray(b_val, dtype=dtype)
        x = jnp.tanh(jnp.matmul(x, kernel) + bias)
        if layer_idx > 0 and width == widths[layer_idx - 1]:
            raw_dt = fit_module_params[f"dt{layer_idx}"]
            dt = raw_dt.astype(dtype) if isinstance(raw_dt, jax.Array) else jnp.asarray(raw_dt, dtype=dtype)
            x = x * dt + x_prev
    if use_final:
        dense_out = fit_module_params[f"Dense_{len(widths)}"]
        k_out = dense_out["kernel"]
        b_out = dense_out["bias"]
        kernel_out = k_out.astype(dtype) if isinstance(k_out, jax.Array) else jnp.asarray(k_out, dtype=dtype)
        bias_out = b_out.astype(dtype) if isinstance(b_out, jax.Array) else jnp.asarray(b_out, dtype=dtype)
        x = jnp.matmul(x, kernel_out) + bias_out
    return x


def _apply_batched_fitting_blocks(
    flat_invariants: jax.Array,
    group_counts: list[int],
    stacked_fit_params: dict[str, jax.Array] | None,
    single_fit_params: list[dict[str, Any]],
    widths: tuple[int, ...],
    use_final: bool,
    *,
    direct_species_fitting: bool = True,
) -> list[jax.Array]:
    """Evaluate active species fitting networks.

    When ``direct_species_fitting`` is enabled (default for <=4 active species or
    >=1024 selected atoms), evaluates each active species directly via a zero-padding
    2D cuBLAS GEMM, avoiding 96-way weight replication and 3D Triton batched-GEMM
    autotuning overhead on Ada Lovelace GPUs.
    """
    if len(group_counts) == 1:
        return [_apply_single_fitting_mlp(flat_invariants, single_fit_params[0], widths, use_final)]

    splits = np.cumsum(group_counts)[:-1].tolist()
    per_group_inputs = jnp.split(flat_invariants, splits, axis=0)

    if direct_species_fitting or not stacked_fit_params:
        return [
            _apply_single_fitting_mlp(group_x, mod_params, widths, use_final)
            for group_x, mod_params in zip(per_group_inputs, single_fit_params)
        ]

    import functools
    import math

    gcd_count = functools.reduce(math.gcd, group_counts)
    if gcd_count >= 128:
        block_size = min(4096, gcd_count)
    else:
        block_size = min(2048, max(128, min(group_counts)))
    padded_blocks = []
    block_species = []
    block_ranges = []
    cursor = 0
    for group_idx, (group_x, count) in enumerate(zip(per_group_inputs, group_counts)):
        n_blocks = (count + block_size - 1) // block_size
        pad_rows = n_blocks * block_size - count
        if pad_rows > 0:
            group_x = jnp.pad(group_x, ((0, pad_rows), (0, 0)))
        reshaped = group_x.reshape(n_blocks, block_size, group_x.shape[-1])
        padded_blocks.append(reshaped)
        block_species.extend([group_idx] * n_blocks)
        block_ranges.append((cursor, cursor + n_blocks, count))
        cursor += n_blocks

    all_blocks = jnp.concatenate(padded_blocks, axis=0)
    species_idx = jnp.asarray(block_species, dtype=jnp.int32)
    cast_params = jax.tree.map(lambda arr: arr.astype(flat_invariants.dtype)[species_idx], stacked_fit_params)

    def _block_mlp(mod_p: dict[str, jax.Array], blk_x: jax.Array) -> jax.Array:
        return _apply_single_fitting_mlp(blk_x, mod_p, widths, use_final)

    all_outputs = jax.vmap(_block_mlp)(cast_params, all_blocks)
    out_dim = all_outputs.shape[-1]
    results = []
    for b_start, b_end, count in block_ranges:
        results.append(all_outputs[b_start:b_end].reshape(-1, out_dim)[:count])
    return results


def build_fast_dp_or_mp_predictor(
    model: Any,
    variables: dict[str, Any],
    types: np.ndarray,
    reference_box: np.ndarray | jax.Array,
    use_cuda_ffi: bool,
    use_cuda_mp: bool = True,
    *,
    plan: Any = None,
) -> Callable[[jax.Array, jax.Array, Any], jax.Array]:
    """Build an optimized energy or atomic predictor for any single-device DP/MP submodel.

    Pre-places model tables and network weights onto the active device once prior
    to JIT tracing so XLA captures device buffers rather than multi-MB HLO constants.
    """
    from .utils import assert_type_idx_in_valid_types, invariant_features, tensor_3to6

    config = model.params
    weights = variables["params"]
    ntypes = int(config["ntypes"])
    types_np = np.asarray(types, dtype=np.int32)
    valid_types_np = np.asarray(config["valid_types"], dtype=np.int32)
    assert_type_idx_in_valid_types(types_np, valid_types_np)
    default_dtype = jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32

    y_count = int(len(valid_types_np))
    valid_pos_lut = np.full(ntypes, -1, dtype=np.int32)
    valid_pos_lut[valid_types_np] = np.arange(y_count, dtype=np.int32)

    is_atomic = bool(config["atomic"])
    if is_atomic:
        nsel_raw_types = [int(t) for t in config["nsel"]]
        nsel_in_valid = [int(valid_pos_lut[t]) for t in nsel_raw_types]
    else:
        nsel_raw_types = [int(t) for t in valid_types_np]
        nsel_in_valid = list(range(y_count))
    z_count = int(len(nsel_in_valid))

    type_counts = tuple(int(c) for c in np.bincount(types_np, minlength=ntypes))
    type_offsets = np.cumsum((0,) + type_counts, dtype=np.int32)

    active_sel_groups: list[tuple[int, int, int, int, float, float]] = []
    center_rows_parts = []
    center_z_parts = []
    sr_mean_all = np.asarray(config["sr_mean"], dtype=np.float64)
    sr_std_all = np.asarray(config["sr_std"], dtype=np.float64)

    for z_idx, (raw_t, valid_a) in enumerate(zip(nsel_raw_types, nsel_in_valid)):
        count_t = type_counts[raw_t]
        if count_t > 0:
            start_t = int(type_offsets[raw_t])
            active_sel_groups.append(
                (z_idx, raw_t, start_t, count_t, float(sr_mean_all[valid_a]), float(1.0 / sr_std_all[valid_a]))
            )
            center_rows_parts.append(np.arange(start_t, start_t + count_t, dtype=np.int32))
            center_z_parts.append(np.full(count_t, z_idx, dtype=np.int32))

    if center_rows_parts:
        center_rows_np = np.concatenate(center_rows_parts)
        center_z_np = np.concatenate(center_z_parts)
    else:
        center_rows_np = np.zeros((0,), dtype=np.int32)
        center_z_np = np.zeros((0,), dtype=np.int32)
    n_sel_atoms = int(len(center_rows_np))
    center_rows_dev = jax.device_put(jnp.asarray(center_rows_np, dtype=jnp.int32))
    center_z_dev = jax.device_put(jnp.asarray(center_z_np, dtype=jnp.int32))
    all_rows_dev = jax.device_put(jnp.arange(len(types_np), dtype=jnp.int32))

    if is_atomic:
        nsel_mask_np = np.isin(types_np, np.asarray(nsel_raw_types, dtype=np.int32))
        nsel_raw_rank_np = np.full(len(types_np), -1, dtype=np.int32)
        nsel_raw_rank_np[np.flatnonzero(nsel_mask_np)] = np.arange(n_sel_atoms, dtype=np.int32)
        nsel_raw_rank_dev = jax.device_put(jnp.asarray(nsel_raw_rank_np, dtype=jnp.int32))
    else:
        nsel_raw_rank_dev = None

    all_center_groups_info: list[tuple[int, int, int, float, float]] = []
    sorted_valid_pos_parts = []
    for raw_t in range(ntypes):
        count_t = type_counts[raw_t]
        if count_t > 0:
            valid_a = int(valid_pos_lut[raw_t])
            start_t = int(type_offsets[raw_t])
            all_center_groups_info.append(
                (valid_a, start_t, count_t, float(sr_mean_all[valid_a]), float(1.0 / sr_std_all[valid_a]))
            )
            sorted_valid_pos_parts.append(np.full(count_t, valid_a, dtype=np.int32))
    sorted_valid_pos_np = (
        np.concatenate(sorted_valid_pos_parts) if sorted_valid_pos_parts else np.zeros((0,), dtype=np.int32)
    )
    sorted_valid_pos_dev = jax.device_put(jnp.asarray(sorted_valid_pos_np, dtype=jnp.int32))

    is_compressed = bool(config.get("is_compressed", False))
    use_mp = bool(config.get("use_mp", False))
    use_2nd = bool(config.get("use_2nd", True))
    rcut = float(config["rcut"])
    nnbrs = float(config["Nnbrs"])
    axis_dim = int(config["axis"])
    fit_widths = tuple(int(w) for w in config["fit_widths"])
    embed_widths = tuple(int(w) for w in config["embed_widths"])
    is_ortho = is_orthorhombic_box(reference_box)

    effective_cuda_ffi = bool(plan.use_cuda_ffi) if plan is not None else bool(use_cuda_ffi)
    effective_cuda_mp = bool(plan.use_cuda_mp) if plan is not None else bool(use_cuda_ffi and use_cuda_mp)
    direct_fit = bool(plan.direct_species_fitting) if plan is not None else (len(active_sel_groups) <= 4 or n_sel_atoms >= 1024)
    desc_batch_override = int(plan.descriptor_batch) if plan is not None else None
    operators = resolve_operators(effective_cuda_ffi)

    active_fit_net_indices = [item[0] for item in active_sel_groups]
    active_group_counts = [item[3] for item in active_sel_groups]
    use_final_fit = (not is_atomic) or (config["type"] == "atomic_scalar")
    if active_fit_net_indices:
        single_fit_params_dev = [
            _device_put_module(weights[f"fitting_net_{idx}"], default_dtype)
            for idx in active_fit_net_indices
        ]
        stacked_fit_params_dev = (
            None
            if direct_fit or len(active_fit_net_indices) == 1
            else _pack_fitting_block_weights(weights, active_fit_net_indices, default_dtype)
        )
    else:
        single_fit_params_dev = []
        stacked_fit_params_dev = None

    tbias_dev = jax.device_put(jnp.asarray(jax.device_get(weights["Tbias"]), dtype=default_dtype))
    out_norm_arr = np.broadcast_to(np.asarray(config["out_norm"], dtype=np.float64), (ntypes,))

    if not use_mp:
        if is_compressed:
            sel_sr_mean = [float(sr_mean_all[a]) for a in nsel_in_valid]
            sel_sr_std = [float(sr_std_all[a]) for a in nsel_in_valid]
            packed_radial_host = pack_compressed_table_range(
                compress_var_dict=variables["compress_var"],
                start_index=0,
                n_center_groups=z_count,
                n_nbr_types=y_count,
                center_sr_mean=sel_sr_mean,
                center_sr_std=sel_sr_std,
            )
            packed_radial_dev = materialize_tables_on_device(packed_radial_host, default_dtype)
        else:
            packed_radial_dev = None
            uncomp_weights_dev = _device_put_module(weights, default_dtype)
    else:
        mp_widths = tuple(int(w) for w in config["embedMP_widths"])
        c_dim = int(embed_widths[-1])
        e_dim = int(mp_widths[0])
        if is_compressed:
            tables_moments_host = pack_compressed_table_range(
                compress_var_dict=variables["compress_var"],
                start_index=z_count * y_count,
                n_center_groups=y_count,
                n_nbr_types=y_count,
                center_sr_mean=sr_mean_all,
                center_sr_std=sr_std_all,
                concat_second_start=z_count * y_count + y_count * y_count,
            )
            tables_moments_dev = materialize_tables_on_device(tables_moments_host, default_dtype)
            sel_sr_mean = [float(sr_mean_all[a]) for a in nsel_in_valid]
            sel_sr_std = [float(sr_std_all[a]) for a in nsel_in_valid]
            tables_direct_host = pack_compressed_table_range(
                compress_var_dict=variables["compress_var"],
                start_index=0,
                n_center_groups=z_count,
                n_nbr_types=y_count,
                center_sr_mean=sel_sr_mean,
                center_sr_std=sel_sr_std,
            )
            tables_direct_dev = materialize_tables_on_device(tables_direct_host, default_dtype)
        else:
            tables_moments_dev = None
            tables_direct_dev = None
            uncomp_weights_dev = _device_put_module(weights, default_dtype)

        w_sc_np = np.zeros((z_count, y_count, 4 * c_dim, e_dim), dtype=np.float64)
        w_st_np = np.zeros((z_count, y_count, 4 * c_dim, e_dim), dtype=np.float64)
        w_vc_np = np.zeros((z_count, y_count, c_dim, e_dim), dtype=np.float64)
        w_vt_np = np.zeros((z_count, y_count, c_dim, e_dim), dtype=np.float64)
        scale_zb_np = np.ones((z_count, y_count), dtype=np.float64)

        for z_idx, valid_i in enumerate(nsel_in_valid):
            for b_idx in range(y_count):
                pair_idx = z_idx * y_count + b_idx
                ln0 = jax.device_get(weights[f"linear_norm_{4 * pair_idx + 0}"])
                ln1 = jax.device_get(weights[f"linear_norm_{4 * pair_idx + 1}"])
                ln2 = jax.device_get(weights[f"linear_norm_{4 * pair_idx + 2}"])
                ln3 = jax.device_get(weights[f"linear_norm_{4 * pair_idx + 3}"])
                w_sc_np[z_idx, b_idx] = np.asarray(ln0["Dense_0"]["kernel"]) * float(np.asarray(ln0["norm"]).reshape(()))
                w_st_np[z_idx, b_idx] = np.asarray(ln1["Dense_0"]["kernel"]) * float(np.asarray(ln1["norm"]).reshape(()))
                w_vc_np[z_idx, b_idx] = np.asarray(ln2["Dense_0"]["kernel"]) * float(np.asarray(ln2["norm"]).reshape(()))
                w_vt_np[z_idx, b_idx] = np.asarray(ln3["Dense_0"]["kernel"]) * float(np.asarray(ln3["norm"]).reshape(()))
                if is_atomic:
                    ln_scale = float(np.asarray(jax.device_get(weights[f"layer_norm_{valid_i}_{b_idx}"])).reshape(()))
                    scale_zb_np[z_idx, b_idx] = ln_scale * ln_scale

        w_sc_dev_init = jax.device_put(jnp.asarray(w_sc_np, dtype=default_dtype))
        w_st_dev_init = jax.device_put(jnp.asarray(w_st_np, dtype=default_dtype))
        w_vc_dev_init = jax.device_put(jnp.asarray(w_vc_np, dtype=default_dtype))
        w_vt_dev_init = jax.device_put(jnp.asarray(w_vt_np, dtype=default_dtype))

        mp_net_start = z_count * y_count + 2 * y_count * y_count
        mp_dt_layers = tuple(range(2, len(mp_widths)))
        mp_nets_dev = [
            [
                _device_put_module(weights[f"embedding_net_{mp_net_start + z_idx * y_count + b_idx}"], default_dtype)
                for b_idx in range(y_count)
            ]
            for z_idx in range(z_count)
        ]

        mp_uniform_width = len(set(mp_widths)) == 1 and e_dim in (32, 64, 128) and 1 <= len(mp_widths) <= 4
        mp_stage3_packed: list[list[tuple[jax.Array, jax.Array, jax.Array] | None]] = [
            [None for _ in range(y_count)] for _ in range(z_count)
        ]
        if mp_uniform_width:
            num_hidden = len(mp_widths) - 1
            for z_idx in range(z_count):
                for b_idx in range(y_count):
                    net_host = jax.device_get(weights[f"embedding_net_{mp_net_start + z_idx * y_count + b_idx}"])
                    k_stack = np.zeros((max(1, num_hidden), e_dim, e_dim), dtype=np.float32)
                    b_stack = np.zeros((1 + num_hidden, e_dim), dtype=np.float32)
                    dt_stack = np.ones((max(1, num_hidden), e_dim), dtype=np.float32)
                    b_stack[0] = np.asarray(net_host["bias"], dtype=np.float32)
                    for h_idx in range(num_hidden):
                        dense_h = net_host[f"Dense_{h_idx}"]
                        k_stack[h_idx] = np.asarray(dense_h["kernel"], dtype=np.float32)
                        b_stack[1 + h_idx] = np.asarray(dense_h["bias"], dtype=np.float32)
                        layer_idx = h_idx + 1
                        if layer_idx in mp_dt_layers:
                            dt_stack[h_idx] = np.asarray(net_host[f"dt{layer_idx}"], dtype=np.float32)
                    k_t_stack = np.ascontiguousarray(np.swapaxes(k_stack, 1, 2))
                    k_both = np.concatenate([k_stack, k_t_stack], axis=0)
                    mp_stage3_packed[z_idx][b_idx] = (
                        jax.device_put(jnp.asarray(k_both, dtype=jnp.float32)),
                        jax.device_put(jnp.asarray(b_stack, dtype=jnp.float32)),
                        jax.device_put(jnp.asarray(dt_stack, dtype=jnp.float32)),
                    )

    slot_valid_cache: dict[tuple[int, ...], np.ndarray] = {}

    def _get_slot_valid_dev(meta: StaticNeighborMetadata) -> np.ndarray:
        key = meta.capacities
        cached = slot_valid_cache.get(key)
        if cached is None:
            cached = np.asarray(valid_pos_lut[meta.slot_types_np], dtype=np.int32)
            slot_valid_cache[key] = cached
        return cached

    def _evaluate_descriptor(
        coord: jax.Array,
        box: jax.Array,
        spatial_nbrs: SpatialFlatNeighbors,
        meta: StaticNeighborMetadata,
    ) -> jax.Array:
        dtype = coord.dtype
        x_dim = 10 if use_2nd else 4
        slot_valid_dev = _get_slot_valid_dev(meta)
        nbr_groups_info = [
            (int(valid_pos_lut[raw_t]), int(meta.cap_offsets_np[raw_t]), int(meta.capacities[raw_t]))
            for raw_t in range(ntypes)
            if meta.capacities[raw_t] > 0
        ]

        if not use_mp:
            w_out = int(embed_widths[-1])
            if n_sel_atoms == 0 or meta.m_total == 0:
                return jnp.zeros((n_sel_atoms, x_dim, w_out), dtype=dtype)
            if is_compressed:
                use_ffi = (
                    operators is not sys.modules[__name__]
                    and dtype == jnp.float32
                    and packed_radial_dev.w_dim <= 256
                )
                target_ops = operators if use_ffi else sys.modules[__name__]
                return target_ops.fused_compressed_descriptor(
                    coord,
                    None,
                    box,
                    spatial_nbrs,
                    meta,
                    packed_radial_dev,
                    rcut,
                    nnbrs,
                    use_2nd=use_2nd,
                    strict_bounds=False,
                    is_ortho=is_ortho,
                    center_rows_np=center_rows_dev,
                    center_group_np=center_z_dev,
                    slot_nbr_types_np=slot_valid_dev,
                    batch_size=desc_batch_override,
                )
            sel_center_info = [(item[0], item[2], item[3], item[4], item[5]) for item in active_sel_groups]
            return uncompressed_radial_descriptor(
                coord=coord,
                box=box,
                spatial_nbrs=spatial_nbrs,
                meta=meta,
                params=uncomp_weights_dev,
                embed_start=0,
                embed_widths=embed_widths,
                center_groups_info=sel_center_info,
                nbr_groups_info=nbr_groups_info,
                n_nbr_types=y_count,
                rcut=rcut,
                nnbrs=nnbrs,
                use_2nd=use_2nd,
                is_ortho=is_ortho,
            )

        w_out = int(mp_widths[-1])
        if n_sel_atoms == 0 or meta.m_total == 0:
            return jnp.zeros((n_sel_atoms, x_dim, w_out), dtype=dtype)

        if is_compressed:
            use_ffi_stage1 = (
                operators is not sys.modules[__name__]
                and dtype == jnp.float32
            )
            stage1_ops = operators if use_ffi_stage1 else sys.modules[__name__]

            def evaluate_moments(tables):
                return stage1_ops.fused_compressed_descriptor(
                    coord,
                    None,
                    box,
                    spatial_nbrs,
                    meta,
                    tables,
                    rcut,
                    nnbrs,
                    use_2nd=False,
                    strict_bounds=False,
                    is_ortho=is_ortho,
                    center_rows_np=all_rows_dev,
                    center_group_np=sorted_valid_pos_dev,
                    slot_nbr_types_np=slot_valid_dev,
                    batch_size=desc_batch_override,
                )

            if use_ffi_stage1 and tables_moments_dev.w_dim > 256:
                # Each polynomial channel is independent before the moment projection.
                parts = []
                for start in range(0, tables_moments_dev.w_dim, 256):
                    poly = tables_moments_dev.poly_table[..., start:start + 256]
                    tables = tables_moments_dev._replace(poly_table=poly, w_dim=poly.shape[-1])
                    parts.append(evaluate_moments(tables))
                moments_n4b = jnp.concatenate(parts, axis=-1)
            else:
                moments_n4b = evaluate_moments(tables_moments_dev)
        else:
            moments_n4b = uncompressed_radial_descriptor(
                coord=coord,
                box=box,
                spatial_nbrs=spatial_nbrs,
                meta=meta,
                params=uncomp_weights_dev,
                embed_start=z_count * y_count,
                embed_widths=embed_widths,
                center_groups_info=all_center_groups_info,
                nbr_groups_info=nbr_groups_info,
                n_nbr_types=y_count,
                rcut=rcut,
                nnbrs=nnbrs,
                use_2nd=False,
                is_ortho=is_ortho,
                concat_second_start=z_count * y_count + y_count * y_count,
            )

        t_first_all = moments_n4b[:, :, :c_dim]
        t_second_all = moments_n4b[:, :, c_dim:]

        w_sc_dev = w_sc_dev_init.astype(dtype)
        w_st_dev = w_st_dev_init.astype(dtype)
        w_vc_dev = w_vc_dev_init.astype(dtype)
        w_vt_dev = w_vt_dev_init.astype(dtype)

        sv_target_parts = []
        for valid_b, start_b, count_b, _mean_b, _inv_std_b in all_center_groups_info:
            t_sec_b = t_second_all[start_b : start_b + count_b]
            inv_sec_b = jnp.matmul(t_sec_b[:, :, :4].swapaxes(1, 2), t_sec_b).reshape(count_b, 4 * c_dim)
            s_tgt_b = jnp.einsum("nd,zde->nze", inv_sec_b, w_st_dev[:, valid_b])
            v_tgt_b = jnp.einsum("nvc,zce->nzve", t_sec_b[:, 1:, :], w_vt_dev[:, valid_b])
            sv_target_parts.append(jnp.concatenate([s_tgt_b[:, :, None, :], v_tgt_b], axis=2))
        sv_target_all = jnp.concatenate(sv_target_parts, axis=0)

        box_33, recp_33 = compute_box_and_reciprocal(box.astype(dtype))
        inv_nnbrs = float(1.0 / nnbrs)
        want_cuda_stage3 = bool(plan.use_cuda_stage3) if plan is not None else True
        use_ffi_stage3 = (
            want_cuda_stage3
            and effective_cuda_mp
            and is_compressed
            and mp_uniform_width
            and operators is not sys.modules[__name__]
            and dtype == jnp.float32
            and hasattr(operators, "mp_stage3_fused")
        )
        use_ffi_frontend = (
            effective_cuda_mp
            and is_compressed
            and operators is not sys.modules[__name__]
            and dtype == jnp.float32
            and e_dim <= 256
            and hasattr(operators, "mp_pair_frontend")
        )

        from .utils import environment_matrix

        sel_outputs = []
        for z_idx, _raw_t, start_z, count_z, sr_mean_z, inv_sr_std_z in active_sel_groups:
            t_fir_z = t_first_all[start_z : start_z + count_z]
            inv_fir_z = jnp.matmul(t_fir_z[:, :, :4].swapaxes(1, 2), t_fir_z).reshape(count_z, 4 * c_dim)
            s_cen_z = jnp.einsum("nd,yde->nye", inv_fir_z, w_sc_dev[z_idx])
            v_cen_z = jnp.einsum("nvc,yce->nyve", t_fir_z[:, 1:, :], w_vc_dev[z_idx])
            sv_center_z = jnp.concatenate([s_cen_z[:, :, None, :], v_cen_z], axis=2)
            sv_target_z = sv_target_all[:, z_idx, :, :]

            if use_ffi_stage3:
                atom_rows_z = start_z + jnp.arange(count_z, dtype=jnp.int32)
                acc_z = jnp.zeros((count_z, x_dim, w_out), dtype=dtype)
                num_hidden = len(mp_widths) - 1
                for b_valid_idx, cap_start, cap_b in nbr_groups_info:
                    if cap_b == 0:
                        continue
                    nbrs_b = spatial_nbrs.nbrs_flat[atom_rows_z, cap_start : cap_start + cap_b]
                    sv_cen_zb = sv_center_z[:, b_valid_idx]
                    pair_zb = z_idx * y_count + b_valid_idx
                    poly_zb = tables_direct_dev.poly_table[pair_zb]
                    meta_row = tables_direct_host.table_meta[pair_zb]
                    meta_tuple = (
                        float(meta_row[0]),
                        float(meta_row[1]),
                        float(meta_row[2]),
                        float(meta_row[3]),
                    )
                    k_stack_zb, b_stack_zb, dt_stack_zb = mp_stage3_packed[z_idx][b_valid_idx]
                    scale_val = float(scale_zb_np[z_idx, b_valid_idx])
                    part_zb = operators.mp_stage3_fused(
                        coord=coord,
                        box_33=box_33,
                        spatial_perm=spatial_nbrs.spatial_perm,
                        atom_rows=atom_rows_z,
                        nbrs_b=nbrs_b,
                        sv_center_zb=sv_cen_zb,
                        sv_target_z=sv_target_z,
                        poly_zb=poly_zb,
                        kernels_zb=k_stack_zb,
                        biases_zb=b_stack_zb,
                        dts_zb=dt_stack_zb,
                        meta_zb=meta_tuple,
                        sr_mean_z=sr_mean_z,
                        inv_sr_std_z=inv_sr_std_z,
                        scale_zb=scale_val,
                        rcut=rcut,
                        n_atoms=meta.n_atoms,
                        ngrids=tables_direct_dev.ngrids,
                        num_hidden=num_hidden,
                        use_2nd=use_2nd,
                        is_ortho=is_ortho,
                    )
                    acc_z = acc_z + part_zb
                sel_outputs.append(acc_z * inv_nnbrs)
                continue

            if plan is not None:
                tile_size = min(count_z, max(32, int(plan.mp_tile_size)))
                chk_mode = str(plan.mp_checkpoint)
            elif meta.ntypes <= 2 and dtype == jnp.float32:
                tile_size = count_z
                chk_mode = "none"
            else:
                elements_per_center = max(1, meta.m_total * max(mp_widths))
                tile_size = min(count_z, max(128, 64000000 // elements_per_center))
                chk_mode = "none" if tile_size >= count_z else "full"

            # Direct predictors can bypass the planner or supply a custom plan.
            if use_ffi_frontend:
                tile_size = min(tile_size, CUDA_MP_FRONTEND_MAX_ROWS)

            def eval_mp_tile(
                local_offsets: jax.Array,
                z_idx=z_idx,
                start_z=start_z,
                count_z=count_z,
                sr_mean_z=sr_mean_z,
                inv_sr_std_z=inv_sr_std_z,
                sv_center_z=sv_center_z,
                sv_target_z=sv_target_z,
                chk_mode=chk_mode,
            ) -> jax.Array:
                valid_rows = local_offsets < count_z
                safe_local = jnp.minimum(local_offsets, count_z - 1)
                atom_rows = start_z + safe_local
                acc = jnp.zeros((local_offsets.shape[0], x_dim, w_out), dtype=dtype)

                for b_valid_idx, cap_start, cap_b in nbr_groups_info:
                    if cap_b == 0:
                        continue
                    nbrs_b = spatial_nbrs.nbrs_flat[atom_rows, cap_start : cap_start + cap_b]
                    sv_cen_zb = sv_center_z[safe_local, b_valid_idx]
                    mp_net_zb = mp_nets_dev[z_idx][b_valid_idx]
                    bias0_zb = mp_net_zb["bias"].astype(dtype)
                    scale_val = float(scale_zb_np[z_idx, b_valid_idx])
                    pair_zb = z_idx * y_count + b_valid_idx

                    if is_compressed:
                        poly_zb = tables_direct_dev.poly_table[pair_zb].astype(dtype)
                        meta_row = tables_direct_host.table_meta[pair_zb]
                        meta_tuple = (
                            float(meta_row[0]),
                            float(meta_row[1]),
                            float(meta_row[2]),
                            float(meta_row[3]),
                        )
                        if dtype == jnp.float32 and tables_direct_dev.knot_lo is not None:
                            khi_zb = tables_direct_dev.knot_hi[pair_zb]
                            klo_zb = tables_direct_dev.knot_lo[pair_zb]
                        else:
                            khi_zb = jnp.asarray(tables_direct_dev.knots_f64[pair_zb], dtype=dtype)
                            klo_zb = None

                        if use_ffi_frontend:
                            act, env_x = operators.mp_pair_frontend(
                                coord,
                                box_33,
                                recp_33,
                                spatial_nbrs.spatial_perm,
                                atom_rows,
                                valid_rows,
                                nbrs_b,
                                sv_cen_zb,
                                sv_target_z,
                                poly_zb,
                                khi_zb,
                                klo_zb,
                                meta_tuple,
                                bias0_zb,
                                sr_mean_z,
                                inv_sr_std_z,
                                scale_val,
                                rcut,
                                meta.n_atoms,
                                tables_direct_dev.ngrids,
                                use_2nd,
                                is_ortho,
                            )
                        else:
                            def _jax_frontend(c_in, b33_in, r33_in, svc_in, svt_in):
                                return mp_pair_frontend(
                                    c_in,
                                    b33_in,
                                    r33_in,
                                    spatial_nbrs.spatial_perm,
                                    atom_rows,
                                    valid_rows,
                                    nbrs_b,
                                    svc_in,
                                    svt_in,
                                    poly_zb,
                                    khi_zb,
                                    klo_zb,
                                    meta_tuple,
                                    bias0_zb,
                                    sr_mean_z,
                                    inv_sr_std_z,
                                    scale_val,
                                    rcut,
                                    meta.n_atoms,
                                    tables_direct_dev.ngrids,
                                    use_2nd,
                                    is_ortho,
                                )

                            fe_call = jax.checkpoint(_jax_frontend) if chk_mode == "selective" else _jax_frontend
                            act, env_x = fe_call(coord, box_33, recp_33, sv_cen_zb, sv_target_z)
                    else:
                        high = coord[spatial_nbrs.spatial_perm]
                        safe_nbrs = jnp.minimum(jnp.maximum(nbrs_b, 0), meta.n_atoms - 1)
                        delta = high[safe_nbrs] - high[atom_rows, None, :]
                        delta = minimum_image_shift(delta, box_33, recp_33, is_ortho)
                        squared = jnp.sum(delta * delta, axis=-1)
                        active = (
                            valid_rows[:, None]
                            & (nbrs_b >= 0)
                            & (nbrs_b < meta.n_atoms)
                            & (squared > 1e-28)
                            & (squared < rcut * rcut)
                        )
                        radius = jnp.sqrt(jnp.where(active, squared, 1.0))
                        inv_radius = jnp.where(active, 1.0 / radius, 0.0)
                        fraction = radius * (1.0 / rcut)
                        radial = jnp.where(
                            active,
                            (1.0 - fraction) ** 2 * (1.0 + 2.0 * fraction) * inv_radius,
                            0.0,
                        )
                        s_scaled = radial * inv_sr_std_z
                        u_val = ((radial - sr_mean_z) * inv_sr_std_z)[..., None]
                        direction = delta * inv_radius[..., None]
                        env_x = environment_matrix(s_scaled, direction.swapaxes(1, 2), use_2nd)
                        r3_vec = env_x[:, 1:4, :].swapaxes(1, 2)
                        direct = _eval_embedding_mlp_single_pair(
                            u_val,
                            uncomp_weights_dev[f"embedding_net_{pair_zb}"],
                            embed_widths + (e_dim,),
                            out_linear_only=True,
                        )
                        sv_sum = sv_cen_zb[:, None, :, :] + sv_target_z[safe_nbrs]
                        field = (
                            sv_sum[:, :, 0, :]
                            + jnp.einsum("bmv,bmve->bme", r3_vec, sv_sum[:, :, 1:4, :])
                            + direct
                        )
                        if scale_val != 1.0:
                            field = field * scale_val
                        act = jnp.where(active[..., None], jnp.tanh(field + bias0_zb), 0.0)

                    for layer_idx in range(1, len(mp_widths)):
                        prev_w = mp_widths[layer_idx - 1]
                        curr_w = mp_widths[layer_idx]
                        ratio = curr_w / prev_w
                        if ratio >= 1.0 and float(ratio).is_integer():
                            rep = int(ratio)
                            act_prev = jnp.repeat(act, rep, axis=-1) if rep > 1 else act
                        else:
                            shrink = int(round(1.0 / ratio))
                            act_prev = act.reshape(act.shape[:-1] + (shrink, curr_w)).mean(axis=-2)
                        dense = mp_net_zb[f"Dense_{layer_idx - 1}"]
                        kernel = dense["kernel"].astype(dtype)
                        bias = dense["bias"].astype(dtype)
                        y = jnp.tanh(jnp.matmul(act, kernel) + bias)
                        if layer_idx in mp_dt_layers:
                            dt = mp_net_zb[f"dt{layer_idx}"].astype(dtype)
                            act = y * dt + act_prev
                        else:
                            act = y + act_prev

                    acc = acc + jnp.matmul(env_x, act)
                return acc * inv_nnbrs

            iota_z = jnp.arange(count_z, dtype=jnp.int32)
            if count_z <= tile_size:
                sel_outputs.append(eval_mp_tile(iota_z))
            else:
                n_blocks = (count_z + tile_size - 1) // tile_size
                tile_size = (count_z + n_blocks - 1) // n_blocks
                padded = jnp.pad(iota_z, (0, n_blocks * tile_size - count_z), constant_values=count_z)
                tile_fn = jax.checkpoint(eval_mp_tile) if chk_mode == "full" else eval_mp_tile
                mapped = jax.lax.map(tile_fn, padded.reshape(n_blocks, tile_size))
                sel_outputs.append(mapped.reshape(-1, x_dim, w_out)[:count_z])

        return jnp.concatenate(sel_outputs, axis=0)

    def predict(coord: jax.Array, box: jax.Array, neighbors: Any) -> jax.Array:
        dtype = coord.dtype
        if isinstance(neighbors, SpatialFlatNeighbors):
            raise TypeError("Pass Neighbors or (SpatialFlatNeighbors, StaticNeighborMetadata) tuple.")
        if (
            isinstance(neighbors, tuple)
            and len(neighbors) == 2
            and isinstance(neighbors[0], SpatialFlatNeighbors)
            and isinstance(neighbors[1], StaticNeighborMetadata)
        ):
            spatial_nbrs, meta = neighbors
        else:
            spatial_nbrs, meta = extract_spatial_neighbors(neighbors, types_np, ntypes)

        if n_sel_atoms == 0:
            if not is_atomic:
                return jnp.zeros((), dtype=dtype)
            if config["type"] == "atomic_scalar":
                return jnp.zeros((0,), dtype=dtype)
            if config["type"] == "atomic_t2":
                return jnp.zeros((0, 9), dtype=dtype)
            return jnp.zeros((0, 3), dtype=dtype)

        features = _evaluate_descriptor(coord, box, spatial_nbrs, meta)
        tbias = tbias_dev.astype(dtype)
        t_0 = features[:, 0] + tbias
        t_3 = features[:, 1:4]
        t_6 = features[:, 4:]
        invariants = invariant_features(t_0, t_3, t_6, axis_dim, use_2nd)
        flat_invariants = invariants.reshape(n_sel_atoms, -1)

        fit_outputs = _apply_batched_fitting_blocks(
            flat_invariants=flat_invariants,
            group_counts=active_group_counts,
            stacked_fit_params=stacked_fit_params_dev,
            single_fit_params=single_fit_params_dev,
            widths=fit_widths,
            use_final=use_final_fit,
            direct_species_fitting=direct_fit,
        )

        if not is_atomic:
            ebias_arr = config["Ebias"]
            per_atom_energies = [
                out[:, 0] + float(ebias_arr[item[0]])
                for out, item in zip(fit_outputs, active_sel_groups)
            ]
            return jnp.sum(jnp.concatenate(per_atom_energies, axis=0)) * float(config["out_norm"])

        if config["type"] == "atomic_scalar":
            ebias_arr = config["Ebias"]
            pieces = [
                out[:, 0] * float(out_norm_arr[item[1]]) + float(ebias_arr[item[1]])
                for out, item in zip(fit_outputs, active_sel_groups)
            ]
        else:
            if config["type"] == "atomic_t2":
                diag_mask = jnp.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=dtype)[:, None]
                t_tensor = t_6 + tensor_3to6(t_3, axis=1) + t_0[:, None, :] * diag_mask
            else:
                t_tensor = t_3
            splits = np.cumsum(active_group_counts)[:-1].tolist()
            t_splits = jnp.split(t_tensor, splits, axis=0)
            pieces = [
                jnp.sum(out[:, None, :] * t_part, axis=-1) * float(out_norm_arr[item[1]])
                for out, t_part, item in zip(fit_outputs, t_splits, active_sel_groups)
            ]

        pred_sorted = jnp.concatenate(pieces, axis=0)
        orig_sel_atoms = spatial_nbrs.spatial_perm[center_rows_dev]
        dst_rank = nsel_raw_rank_dev[orig_sel_atoms]
        pred_raw = jnp.zeros_like(pred_sorted).at[dst_rank].set(pred_sorted)

        if config["type"] == "atomic_t2":
            inv_sqrt2 = float(2.0 ** -0.5)
            scale_9 = jnp.array(
                [1.0, inv_sqrt2, inv_sqrt2, inv_sqrt2, 1.0, inv_sqrt2, inv_sqrt2, inv_sqrt2, 1.0],
                dtype=dtype,
            )
            pred_raw = pred_raw[:, [0, 4, 3, 4, 1, 5, 3, 5, 2]] * scale_9
        return pred_raw

    return predict


def build_fast_potential_fn(
    model: Any,
    variables: dict[str, Any],
    types: np.ndarray,
    reference_box: np.ndarray | jax.Array,
    use_cuda_ffi: bool,
    use_cuda_mp: bool = True,
    use_cuda_mesh: bool = True,
    *,
    sr_plan: Any = None,
    wc_plan: Any = None,
) -> Callable[[jax.Array, jax.Array, Any], jax.Array]:
    """Build unified accelerated potential energy function for DP, DP+MP, DPLR, and DPLR+MP."""
    from .utils import dplr_charges, get_p3mlr_fn

    config = model.params
    types_np = np.asarray(types, dtype=np.int32)
    ntypes = int(config["ntypes"])
    default_dtype = jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32
    sr_energy_fn = build_fast_dp_or_mp_predictor(
        model=model,
        variables=variables,
        types=types_np,
        reference_box=reference_box,
        use_cuda_ffi=use_cuda_ffi,
        use_cuda_mp=use_cuda_mp,
        plan=sr_plan,
    )

    if config["type"] != "dplr":
        return sr_energy_fn

    wc_model, wc_variables = config["dplr_wannier_model_and_variables"]
    wc_predict_rel_fn = build_fast_dp_or_mp_predictor(
        model=wc_model,
        variables=wc_variables,
        types=types_np,
        reference_box=reference_box,
        use_cuda_ffi=use_cuda_ffi,
        use_cuda_mp=use_cuda_mp,
        plan=wc_plan,
    )
    p3mlr_fn = get_p3mlr_fn(
        reference_box,
        config["dplr_beta"],
        resolution=config["dplr_resolution"],
        use_cuda_ffi=use_cuda_ffi and use_cuda_mesh,
    )
    qatoms_np, qwc_np = dplr_charges(
        types_np,
        config["dplr_q_atoms"],
        config["dplr_q_wc"],
        wc_model.params["nsel"],
        ntypes,
    )
    q_all_dev = jax.device_put(jnp.asarray(np.concatenate([qatoms_np, qwc_np], axis=0), dtype=default_dtype))
    nsel_indices_np = np.flatnonzero(np.isin(types_np, np.asarray(wc_model.params["nsel"], dtype=np.int32))).astype(
        np.int32
    )
    nsel_idx_dev = jax.device_put(jnp.asarray(nsel_indices_np, dtype=jnp.int32))

    def dplr_potential(coord: jax.Array, box: jax.Array, neighbors: Any) -> jax.Array:
        shared_nbrs = extract_spatial_neighbors(neighbors, types_np, ntypes)
        e_sr = sr_energy_fn(coord, box, shared_nbrs)
        wc_rel = wc_predict_rel_fn(coord, box, shared_nbrs)
        wc_pos = coord[nsel_idx_dev] + wc_rel
        all_pos = jnp.concatenate([coord, wc_pos], axis=0)
        e_lr = p3mlr_fn(all_pos, q_all_dev.astype(coord.dtype), box)
        return e_sr + e_lr

    return dplr_potential


def compressed_energy(
    model: Any,
    variables: dict[str, Any],
    types: np.ndarray,
    use_cuda_ffi: bool,
) -> Callable[[jax.Array, jax.Array, Any], jax.Array]:
    """Backwards-compatible entry point delegating to ``build_fast_dp_or_mp_predictor``."""
    return build_fast_dp_or_mp_predictor(
        model=model,
        variables=variables,
        types=types,
        reference_box=np.ones(3, dtype=np.float32),
        use_cuda_ffi=use_cuda_ffi,
    )

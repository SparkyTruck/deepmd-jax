"""Optional CUDA FFI bindings for native DP, DP+MP, DPLR, and DPLR+MP simulation."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp

import numpy as np

from .simulation_ops import (
    PackedCompressedTables,
    SpatialFlatNeighbors,
    StaticNeighborMetadata,
)


_PACKAGE = Path(__file__).resolve().parent
_LIBRARY_NAME = "libcupo_dpjax_portable.so"
_BUILD_INPUTS = ("build_ffi.sh", "cupo_kernels.cu", "cupo_ffi.py")

_FFI_REGISTERED = False
_FFI_AVAILABLE = False
_FFI_LIB = None

_FFI_SYMBOLS = (
    "cupo_compressed_embed_fwd_f32",
    "cupo_compressed_embed_bwd_f32",
    "cupo_mp_frontend_fwd_f32",
    "cupo_mp_frontend_bwd_f32",
    "cupo_mp_stage3_fwd_f32",
    "cupo_mp_stage3_bwd_f32",
    "cupo_p3m_tsc_spread_fwd_f32",
    "cupo_p3m_tsc_spread_bwd_f32",
)


def _cuda_compiler() -> str:
    """Resolve the compiler in the same order as the standalone build script."""
    compiler = os.getenv("NVCC")
    if not compiler:
        for variable in ("CUDA_HOME", "CUDA_PATH"):
            root = os.getenv(variable)
            if root and os.access(Path(root) / "bin/nvcc", os.X_OK):
                compiler = str(Path(root) / "bin/nvcc")
                break
    executable = shutil.which(compiler or "nvcc")
    if not executable:
        raise FileNotFoundError("Set NVCC or CUDA_HOME, or add nvcc to PATH.")
    return str(Path(executable).resolve(strict=True))


@lru_cache(maxsize=8)
def _source_digest(compiler, mtime_ns, size, archs, source_stats):
    """Cache source reads until the compiler, targets or any build input changes."""
    digest = hashlib.sha256(f"{mtime_ns}:{size}".encode())
    for name in _BUILD_INPUTS:
        digest.update((_PACKAGE / name).read_bytes())
    for value in (compiler, sys.prefix, jax.__version__, platform.machine(), archs):
        digest.update(value.encode() + b"\0")
    return digest.hexdigest()


def _build_directory(compiler: str | None = None) -> Path:
    """Separate builds by source, environment and optional target override."""
    compiler = compiler or _cuda_compiler()
    compiler = os.path.realpath(compiler)
    info = os.stat(compiler)
    inputs = _BUILD_INPUTS
    source_stats = tuple((_PACKAGE / name).stat().st_mtime_ns for name in inputs)
    digest = _source_digest(compiler, info.st_mtime_ns, info.st_size, os.getenv("CUDA_ARCHS", ""), source_stats)
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(cache) / "deepmd_jax" / digest


@lru_cache(maxsize=1)
def _warn_build_unavailable(message: str) -> None:
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _find_or_build_library(*, include_installed: bool = True) -> Path | None:
    """Prefer a manual build, then share one portable build across GPU jobs."""
    installed = _PACKAGE / _LIBRARY_NAME
    if include_installed and installed.is_file():
        # Check the Python ABI as well as the CUDA and build sources.
        # A binary-only distribution can omit the compilation units.
        built_at = installed.stat().st_mtime_ns
        inputs = (_PACKAGE / name for name in _BUILD_INPUTS)
        if all(not path.exists() or path.stat().st_mtime_ns <= built_at for path in inputs):
            return installed
        if not sys.platform.startswith("linux"):
            _warn_build_unavailable("Packaged CUDA library is stale. Using JAX.")
    if not sys.platform.startswith("linux"):
        return None

    import fcntl

    try:
        compiler = _cuda_compiler()
        directory = _build_directory(compiler)
        library = directory / _LIBRARY_NAME
        if library.is_file():
            return library

        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (directory / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if library.is_file():
                return library
            subprocess.run(
                ["bash", str(_PACKAGE / "build_ffi.sh"), str(directory)],
                env={**os.environ, "PYTHON": sys.executable, "NVCC": compiler},
                check=True,
            )
            return library if library.is_file() else None
    except (OSError, subprocess.CalledProcessError, RuntimeError) as error:
        _warn_build_unavailable(f"Optional CUDA build unavailable ({error}). Using JAX.")
        return None


def _supports_local_devices(library: ctypes.CDLL, devices: list) -> bool:
    """Ask CUDA to resolve the compiled kernel for each local device before registration."""
    probe = getattr(library, "cupo_probe_device", None)
    if probe is None:
        warnings.warn("Rebuild the legacy CUDA extension with build_ffi.sh. Using JAX.", stacklevel=2)
        return False
    probe.argtypes = [ctypes.c_int]
    probe.restype = ctypes.c_int
    for device in devices:
        ordinal = getattr(device, "local_hardware_id", None)
        if ordinal is None:
            if len(devices) != 1 or jax.process_count() != 1:
                return False
            ordinal = 0
        result = probe(ordinal)
        if result < 0:
            raise RuntimeError("CUDA could not restore the previous device after the kernel probe.")
        if result == 0:
            return False
    return True


def ensure_cupo_ffi_registered() -> bool:
    """Load and register CUDA FFI handlers once per process when running on CUDA.

    On Linux, try a cached build when there is no packaged library.
    A missing compiler, unavailable runtime or incompatible binary falls
    back to JAX. Broken FFI symbols and registration failures raise RuntimeError.
    """
    global _FFI_REGISTERED, _FFI_AVAILABLE, _FFI_LIB
    if _FFI_REGISTERED:
        return _FFI_AVAILABLE

    devices = jax.local_devices()
    if not devices or any(device.platform not in ("gpu", "cuda") for device in devices):
        _FFI_REGISTERED = True
        _FFI_AVAILABLE = False
        return False

    so_path = _find_or_build_library()
    if so_path is None:
        _FFI_REGISTERED = True
        _FFI_AVAILABLE = False
        return False

    try:
        runtime = Path(sys.prefix) / "lib" / "libstdc++.so.6"
        if runtime.is_file():
            ctypes.CDLL(str(runtime))
        try:
            _FFI_LIB = ctypes.cdll.LoadLibrary(str(so_path))
        except OSError as error:
            warnings.warn(f"CUDA extension unavailable ({error}). Using JAX.", stacklevel=2)
            _FFI_REGISTERED = True
            _FFI_AVAILABLE = False
            return False
        if not _supports_local_devices(_FFI_LIB, devices):
            rebuilt = None
            if so_path == _PACKAGE / _LIBRARY_NAME:
                rebuilt = _find_or_build_library(include_installed=False)
            if rebuilt is not None:
                try:
                    candidate_lib = ctypes.cdll.LoadLibrary(str(rebuilt))
                except OSError:
                    candidate_lib = None
                if candidate_lib is not None and _supports_local_devices(candidate_lib, devices):
                    _FFI_LIB = candidate_lib
                    so_path = rebuilt
                else:
                    rebuilt = None
            if rebuilt is None:
                warnings.warn(
                    "CUDA extension has no kernel image for the active GPU; using JAX.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                _FFI_REGISTERED = True
                _FFI_AVAILABLE = False
                return False
        for symbol_name in _FFI_SYMBOLS:
            symbol_ptr = getattr(_FFI_LIB, symbol_name)
            jax.ffi.register_ffi_target(
                symbol_name,
                jax.ffi.pycapsule(symbol_ptr),
                platform="CUDA",
            )
        _FFI_REGISTERED = True
        _FFI_AVAILABLE = True
    except Exception as error:
        raise RuntimeError(f"CUDA FFI registration failed for {so_path}: {error}") from error
    return _FFI_AVAILABLE


def _normalize_box_to_33(box: jax.Array) -> jax.Array:
    """Convert scalar, (3,), or (3, 3) box to a float32 (3, 3) cell matrix."""
    box_f32 = jnp.asarray(box, dtype=jnp.float32)
    if box_f32.size == 1:
        return box_f32.reshape(()) * jnp.eye(3, dtype=jnp.float32)
    if box_f32.ndim == 1:
        return jnp.diag(box_f32)
    return box_f32


def fused_compressed_descriptor(
    coord_hi: jax.Array,
    coord_lo: jax.Array | None,
    box: jax.Array,
    spatial_nbrs: SpatialFlatNeighbors,
    meta: StaticNeighborMetadata,
    packed_tables: PackedCompressedTables,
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
    """Evaluate fused compressed DP/MP radial descriptor via CUDA FFI."""
    del batch_size
    x_dim = 10 if use_2nd else 4
    w_dim = int(packed_tables.w_dim)
    n_centers = meta.n_atoms if center_rows_np is None else int(center_rows_np.shape[0])
    if n_centers == 0 or meta.m_total == 0:
        return jnp.zeros((n_centers, x_dim, w_dim), dtype=jnp.float32)

    coord_lo_arr = (
        jnp.zeros_like(coord_hi, dtype=jnp.float32)
        if coord_lo is None
        else jax.lax.stop_gradient(jnp.asarray(coord_lo, dtype=jnp.float32))
    )
    box_33 = _normalize_box_to_33(box)
    inv_nnbrs = float(1.0 / float(nnbrs))

    center_rows = (
        jnp.arange(meta.n_atoms, dtype=jnp.int32)
        if center_rows_np is None
        else jnp.asarray(center_rows_np, dtype=jnp.int32)
    )
    center_groups = (
        jnp.asarray(meta.sorted_types_np, dtype=jnp.int32)
        if center_group_np is None
        else jnp.asarray(center_group_np, dtype=jnp.int32)
    )
    slot_types = (
        jnp.asarray(meta.slot_types_np, dtype=jnp.int32)
        if slot_nbr_types_np is None
        else jnp.asarray(slot_nbr_types_np, dtype=jnp.int32)
    )
    poly_table = jnp.asarray(packed_tables.poly_table, dtype=jnp.float32)
    table_meta = jnp.asarray(packed_tables.table_meta, dtype=jnp.float32)
    sr_stats = jnp.asarray(packed_tables.sr_stats, dtype=jnp.float32)
    n_nbr_types = int(packed_tables.n_nbr_types)

    @jax.custom_vjp
    def _eval(c_hi: jax.Array, b_33: jax.Array, operands: tuple) -> jax.Array:
        fwd_call = jax.ffi.ffi_call(
            "cupo_compressed_embed_fwd_f32",
            jax.ShapeDtypeStruct((n_centers, x_dim, w_dim), jnp.float32),
        )
        return fwd_call(
            jnp.asarray(c_hi, dtype=jnp.float32),
            operands[0],
            jnp.asarray(b_33, dtype=jnp.float32),
            *operands[1:],
            rcut=np.float32(rcut),
            inv_nnbrs=np.float32(inv_nnbrs),
            n_nbr_types=np.int32(n_nbr_types),
            ngrids=np.int32(packed_tables.ngrids),
            x_dim=np.int32(x_dim),
            w_dim=np.int32(w_dim),
            strict_bounds=np.int32(1 if strict_bounds else 0),
            is_ortho=np.int32(1 if is_ortho else 0),
        )

    def _eval_fwd(c_hi: jax.Array, b_33: jax.Array, operands: tuple):
        return _eval(c_hi, b_33, operands), (c_hi, b_33, operands)

    def _eval_bwd(residuals, grad_out: jax.Array):
        c_hi, b_33, operands = residuals
        bwd_call = jax.ffi.ffi_call(
            "cupo_compressed_embed_bwd_f32",
            (
                jax.ShapeDtypeStruct((meta.n_atoms, 3), jnp.float32),
                jax.ShapeDtypeStruct((3, 3), jnp.float32),
                jax.ShapeDtypeStruct((meta.n_atoms, 3, 2), jnp.int32),
                jax.ShapeDtypeStruct((3, 3, 2), jnp.int32),
            ),
        )
        grad_coord, grad_box_33, _gc_i64, _gb_i64 = bwd_call(
            jnp.asarray(c_hi, dtype=jnp.float32),
            operands[0],
            jnp.asarray(b_33, dtype=jnp.float32),
            *operands[1:],
            jnp.asarray(grad_out, dtype=jnp.float32),
            rcut=np.float32(rcut),
            inv_nnbrs=np.float32(inv_nnbrs),
            n_nbr_types=np.int32(n_nbr_types),
            ngrids=np.int32(packed_tables.ngrids),
            x_dim=np.int32(x_dim),
            w_dim=np.int32(w_dim),
            strict_bounds=np.int32(1 if strict_bounds else 0),
            is_ortho=np.int32(1 if is_ortho else 0),
        )
        return grad_coord, grad_box_33, None

    _eval.defvjp(_eval_fwd, _eval_bwd)
    # Keep traced arrays explicit when differentiating a separately jitted WC predictor.
    operands = (
        coord_lo_arr, spatial_nbrs.spatial_perm, spatial_nbrs.nbrs_flat,
        center_rows, center_groups, slot_types, poly_table, table_meta, sr_stats,
    )
    return _eval(coord_hi, box_33, operands)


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
    """Evaluate MP Stage-3 pair frontend via CUDA FFI."""
    del recp_33, knot_hi_zb, knot_lo_zb
    x_dim = 10 if use_2nd else 4
    b_rows = int(nbrs_b.shape[0])
    m_cap = int(nbrs_b.shape[1])
    e_dim = int(sv_center_zb.shape[-1])
    srmin_val, srmax_val, delta_hi_val, delta_lo_val = meta_zb
    valid_rows_i32 = jnp.asarray(valid_rows, dtype=jnp.int32)
    atom_rows_i32 = jnp.asarray(atom_rows, dtype=jnp.int32)
    nbrs_b_i32 = jnp.asarray(nbrs_b, dtype=jnp.int32)
    poly_f32 = jnp.asarray(poly_zb, dtype=jnp.float32)
    bias0_f32 = jnp.asarray(bias0_zb, dtype=jnp.float32)

    @jax.custom_vjp
    def _frontend(
        c_arr: jax.Array,
        b_mat: jax.Array,
        svc: jax.Array,
        svt: jax.Array,
        operands: tuple,
    ) -> tuple[jax.Array, jax.Array]:
        spatial_perm, atom_rows_i32, valid_rows_i32, nbrs_b_i32, poly_f32, bias0_f32 = operands
        fwd_call = jax.ffi.ffi_call(
            "cupo_mp_frontend_fwd_f32",
            (
                jax.ShapeDtypeStruct((b_rows, m_cap, e_dim), jnp.float32),
                jax.ShapeDtypeStruct((b_rows, x_dim, m_cap), jnp.float32),
            ),
        )
        return fwd_call(
            jnp.asarray(c_arr, dtype=jnp.float32),
            jnp.asarray(b_mat, dtype=jnp.float32),
            spatial_perm,
            atom_rows_i32,
            valid_rows_i32,
            nbrs_b_i32,
            jnp.asarray(svc, dtype=jnp.float32),
            jnp.asarray(svt, dtype=jnp.float32),
            poly_f32,
            bias0_f32,
            sr_mean=np.float32(sr_mean_z),
            inv_sr_std=np.float32(inv_sr_std_z),
            srmin=np.float32(srmin_val),
            srmax=np.float32(srmax_val),
            delta_hi=np.float32(delta_hi_val),
            delta_lo=np.float32(delta_lo_val),
            scale_zb=np.float32(scale_zb),
            rcut=np.float32(rcut),
            ngrids=np.int32(ngrids),
            x_dim=np.int32(x_dim),
            e_dim=np.int32(e_dim),
            is_ortho=np.int32(1 if is_ortho else 0),
        )

    def _frontend_fwd(c_arr: jax.Array, b_mat: jax.Array, svc: jax.Array, svt: jax.Array, operands: tuple):
        act0, env_x = _frontend(c_arr, b_mat, svc, svt, operands)
        return (act0, env_x), (c_arr, b_mat, svc, svt, act0, operands)

    def _frontend_bwd(residuals, cotangents):
        c_arr, b_mat, svc, svt, act0, operands = residuals
        spatial_perm, atom_rows_i32, valid_rows_i32, nbrs_b_i32, poly_f32, _ = operands
        grad_act0, grad_env_x = cotangents
        bwd_call = jax.ffi.ffi_call(
            "cupo_mp_frontend_bwd_f32",
            (
                jax.ShapeDtypeStruct((n_atoms, 3), jnp.float32),
                jax.ShapeDtypeStruct((3, 3), jnp.float32),
                jax.ShapeDtypeStruct((b_rows, 4, e_dim), jnp.float32),
                jax.ShapeDtypeStruct((n_atoms, 4, e_dim), jnp.float32),
                jax.ShapeDtypeStruct((n_atoms, 3, 2), jnp.int32),
                jax.ShapeDtypeStruct((3, 3, 2), jnp.int32),
            ),
        )
        grad_coord, grad_box_33, grad_svc, grad_svt, _gc_i64, _gb_i64 = bwd_call(
            jnp.asarray(c_arr, dtype=jnp.float32),
            jnp.asarray(b_mat, dtype=jnp.float32),
            spatial_perm,
            atom_rows_i32,
            valid_rows_i32,
            nbrs_b_i32,
            jnp.asarray(svc, dtype=jnp.float32),
            jnp.asarray(svt, dtype=jnp.float32),
            poly_f32,
            jnp.asarray(act0, dtype=jnp.float32),
            jnp.asarray(grad_act0, dtype=jnp.float32),
            jnp.asarray(grad_env_x, dtype=jnp.float32),
            sr_mean=np.float32(sr_mean_z),
            inv_sr_std=np.float32(inv_sr_std_z),
            srmin=np.float32(srmin_val),
            srmax=np.float32(srmax_val),
            delta_hi=np.float32(delta_hi_val),
            delta_lo=np.float32(delta_lo_val),
            scale_zb=np.float32(scale_zb),
            rcut=np.float32(rcut),
            ngrids=np.int32(ngrids),
            x_dim=np.int32(x_dim),
            e_dim=np.int32(e_dim),
            is_ortho=np.int32(1 if is_ortho else 0),
        )
        return grad_coord, grad_box_33, grad_svc, grad_svt, None

    _frontend.defvjp(_frontend_fwd, _frontend_bwd)
    # Pass traced tile data through the VJP boundary so rematerialization can replay it.
    operands = (spatial_perm, atom_rows_i32, valid_rows_i32, nbrs_b_i32, poly_f32, bias0_f32)
    return _frontend(coord, box_33, sv_center_zb, sv_target_z, operands)


def p3m_tsc_spread(
    frac_coord: jax.Array,
    charges: jax.Array,
    grid_shape: tuple[int, int, int],
) -> jax.Array:
    """Spread fractional-coordinate charges onto a 3D mesh via CUDA FFI."""
    mx, my, mz = (int(g) for g in grid_shape)
    n_charges = int(charges.shape[0])

    @jax.custom_vjp
    def _spread(f_coord: jax.Array, q_vec: jax.Array) -> jax.Array:
        fwd_call = jax.ffi.ffi_call(
            "cupo_p3m_tsc_spread_fwd_f32",
            (
                jax.ShapeDtypeStruct((mx, my, mz), jnp.float32),
                jax.ShapeDtypeStruct((mx, my, mz, 2), jnp.int32),
            ),
            vmap_method="sequential",
        )
        grid, _grid_i64 = fwd_call(
            jnp.asarray(f_coord, dtype=jnp.float32),
            jnp.asarray(q_vec, dtype=jnp.float32),
            mx=np.int32(mx),
            my=np.int32(my),
            mz=np.int32(mz),
        )
        return grid

    def _spread_fwd(f_coord: jax.Array, q_vec: jax.Array):
        return _spread(f_coord, q_vec), (f_coord, q_vec)

    def _spread_bwd(residuals, grad_grid: jax.Array):
        f_coord, q_vec = residuals
        bwd_call = jax.ffi.ffi_call(
            "cupo_p3m_tsc_spread_bwd_f32",
            (
                jax.ShapeDtypeStruct((n_charges, 3), jnp.float32),
                jax.ShapeDtypeStruct((n_charges,), jnp.float32),
            ),
            vmap_method="sequential",
        )
        grad_frac, grad_q = bwd_call(
            jnp.asarray(f_coord, dtype=jnp.float32),
            jnp.asarray(q_vec, dtype=jnp.float32),
            jnp.asarray(grad_grid, dtype=jnp.float32),
            mx=np.int32(mx),
            my=np.int32(my),
            mz=np.int32(mz),
        )
        return grad_frac, grad_q

    _spread.defvjp(_spread_fwd, _spread_bwd)
    return _spread(frac_coord, charges)


def mp_stage3_fused(
    coord: jax.Array,
    box_33: jax.Array,
    spatial_perm: jax.Array,
    atom_rows: jax.Array,
    nbrs_b: jax.Array,
    sv_center_zb: jax.Array,
    sv_target_z: jax.Array,
    poly_zb: jax.Array,
    kernels_zb: jax.Array,
    biases_zb: jax.Array,
    dts_zb: jax.Array,
    meta_zb: tuple[float, float, float, float],
    sr_mean_z: float,
    inv_sr_std_z: float,
    scale_zb: float,
    rcut: float,
    n_atoms: int,
    ngrids: int,
    num_hidden: int,
    use_2nd: bool,
    is_ortho: bool,
) -> jax.Array:
    """Evaluate complete MP Stage-3 pair MLP + environment contraction via CUDA FFI.

    Eliminates all intermediate ``(count_z, cap_b, E)`` global memory allocations
    and skips inactive ``r >= rcut`` neighbor slots prior to hidden GEMM layers.
    """
    x_dim = 10 if use_2nd else 4
    b_rows = int(nbrs_b.shape[0])
    e_dim = int(sv_center_zb.shape[-1])
    if b_rows == 0 or int(nbrs_b.shape[1]) == 0:
        return jnp.zeros((b_rows, x_dim, e_dim), dtype=jnp.float32)

    srmin_val, srmax_val, delta_hi_val, delta_lo_val = meta_zb
    atom_rows_i32 = jnp.asarray(atom_rows, dtype=jnp.int32)
    nbrs_b_i32 = jnp.asarray(nbrs_b, dtype=jnp.int32)
    poly_f32 = jnp.asarray(poly_zb, dtype=jnp.float32)
    kernels_f32 = jnp.asarray(kernels_zb, dtype=jnp.float32)
    biases_f32 = jnp.asarray(biases_zb, dtype=jnp.float32)
    dts_f32 = jnp.asarray(dts_zb, dtype=jnp.float32)

    @jax.custom_vjp
    def _stage3(c_arr: jax.Array, b_mat: jax.Array, svc: jax.Array, svt: jax.Array, operands: tuple) -> jax.Array:
        s_perm, a_rows, n_b, p_zb, k_zb, b_zb, dt_zb = operands
        fwd_call = jax.ffi.ffi_call(
            "cupo_mp_stage3_fwd_f32",
            jax.ShapeDtypeStruct((b_rows, x_dim, e_dim), jnp.float32),
        )
        return fwd_call(
            jnp.asarray(c_arr, dtype=jnp.float32),
            jnp.asarray(b_mat, dtype=jnp.float32),
            s_perm,
            a_rows,
            n_b,
            jnp.asarray(svc, dtype=jnp.float32),
            jnp.asarray(svt, dtype=jnp.float32),
            p_zb,
            k_zb,
            b_zb,
            dt_zb,
            sr_mean=np.float32(sr_mean_z),
            inv_sr_std=np.float32(inv_sr_std_z),
            srmin=np.float32(srmin_val),
            srmax=np.float32(srmax_val),
            delta_hi=np.float32(delta_hi_val),
            delta_lo=np.float32(delta_lo_val),
            scale_zb=np.float32(scale_zb),
            rcut=np.float32(rcut),
            ngrids=np.int32(ngrids),
            num_hidden=np.int32(num_hidden),
            x_dim=np.int32(x_dim),
            e_dim=np.int32(e_dim),
            is_ortho=np.int32(1 if is_ortho else 0),
        )

    def _stage3_fwd(c_arr: jax.Array, b_mat: jax.Array, svc: jax.Array, svt: jax.Array, operands: tuple):
        out = _stage3(c_arr, b_mat, svc, svt, operands)
        return out, (c_arr, b_mat, svc, svt, operands)

    def _stage3_bwd(residuals, grad_acc: jax.Array):
        c_arr, b_mat, svc, svt, operands = residuals
        s_perm, a_rows, n_b, p_zb, k_zb, b_zb, dt_zb = operands
        bwd_call = jax.ffi.ffi_call(
            "cupo_mp_stage3_bwd_f32",
            (
                jax.ShapeDtypeStruct((n_atoms, 3), jnp.float32),
                jax.ShapeDtypeStruct((3, 3), jnp.float32),
                jax.ShapeDtypeStruct((b_rows, 4, e_dim), jnp.float32),
                jax.ShapeDtypeStruct((n_atoms, 4, e_dim), jnp.float32),
                jax.ShapeDtypeStruct((n_atoms, 3, 2), jnp.int32),
                jax.ShapeDtypeStruct((3, 3, 2), jnp.int32),
            ),
        )
        grad_coord, grad_box_33, grad_svc, grad_svt, _gc_i64, _gb_i64 = bwd_call(
            jnp.asarray(c_arr, dtype=jnp.float32),
            jnp.asarray(b_mat, dtype=jnp.float32),
            s_perm,
            a_rows,
            n_b,
            jnp.asarray(svc, dtype=jnp.float32),
            jnp.asarray(svt, dtype=jnp.float32),
            p_zb,
            k_zb,
            b_zb,
            dt_zb,
            jnp.asarray(grad_acc, dtype=jnp.float32),
            sr_mean=np.float32(sr_mean_z),
            inv_sr_std=np.float32(inv_sr_std_z),
            srmin=np.float32(srmin_val),
            srmax=np.float32(srmax_val),
            delta_hi=np.float32(delta_hi_val),
            delta_lo=np.float32(delta_lo_val),
            scale_zb=np.float32(scale_zb),
            rcut=np.float32(rcut),
            ngrids=np.int32(ngrids),
            num_hidden=np.int32(num_hidden),
            x_dim=np.int32(x_dim),
            e_dim=np.int32(e_dim),
            is_ortho=np.int32(1 if is_ortho else 0),
        )
        return grad_coord, grad_box_33, grad_svc, grad_svt, None

    _stage3.defvjp(_stage3_fwd, _stage3_bwd)
    operands = (spatial_perm, atom_rows_i32, nbrs_b_i32, poly_f32, kernels_f32, biases_f32, dts_f32)
    return _stage3(coord, box_33, sv_center_zb, sv_target_z, operands)

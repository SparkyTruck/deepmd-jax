"""Hardware- and capacity-aware execution planning for training and simulation.

Selects tested parameter and operator layouts using actual post-allocation
neighbor capacities, species counts, network dimensions, precision, and GPU
compute capability / available memory without altering model definitions or
numerical precision.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
import os
from pathlib import Path
import re
from types import ModuleType
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np


# The MP pair frontend maps one center to each CUDA grid.y index.
CUDA_MP_FRONTEND_MAX_ROWS = 65535


def _resolve_cuda_operators(portable: ModuleType, binding: str) -> ModuleType:
    """Return the registered sibling CUDA module or the supplied JAX operators.

    Check the binding against the operator file, since editable installs can
    resolve a submodule from a different checkout. The caller decides how to
    handle a broken installation, as distinct from an absent optional module.
    """
    if jax.default_backend() not in ("gpu", "cuda"):
        return portable

    module_name = f"{portable.__package__}.{binding}"
    expected = Path(portable.__file__).resolve().with_name(f"{binding}.py")
    spec = find_spec(module_name)
    if spec is None or not spec.origin or Path(spec.origin).resolve() != expected:
        return portable

    extension = import_module(module_name)
    if extension.ensure_cupo_ffi_registered():
        return extension
    return portable


@dataclass(frozen=True)
class DeviceProfile:
    """Hardware properties of the active execution device."""

    platform: str
    device_kind: str
    compute_capability: tuple[int, int]
    total_vram_bytes: int
    available_vram_bytes: int


@dataclass(frozen=True)
class SubmodelExecutionPlan:
    """Resolved execution plan for one local energy or atomic submodel."""

    layout: str
    use_cuda_ffi: bool
    use_cuda_mp: bool
    use_cuda_stage3: bool
    mp_tile_size: int
    mp_checkpoint: str
    descriptor_batch: int
    direct_species_fitting: bool
    m_total: int
    padding_ratio: float
    estimated_peak_bytes: int
    reason: str


def _parse_compute_capability(raw_cc: Any, device_kind: str) -> tuple[int, int]:
    """Parse CUDA compute capability from JAX device metadata or device name."""
    if raw_cc is not None:
        if isinstance(raw_cc, (tuple, list)) and len(raw_cc) >= 2:
            return int(raw_cc[0]), int(raw_cc[1])
        text = str(raw_cc).strip()
        if "." in text:
            parts = text.split(".")
            if parts[0].isdigit() and parts[1].isdigit():
                return int(parts[0]), int(parts[1])
        if text.isdigit():
            val = int(text)
            if val >= 10:
                return val // 10, val % 10

    upper = device_kind.upper()
    if "B100" in upper or "B200" in upper or "GB200" in upper:
        return (10, 0)
    if any(tag in upper for tag in ("5090", "5080", "5070", "BLACKWELL")):
        return (12, 0)
    if any(tag in upper for tag in ("4090", "4080", "4070", "4060", "L40", "L20", "L4", "ADA")):
        return (8, 9)
    if any(tag in upper for tag in ("H100", "H200", "H800", "GH200")):
        return (9, 0)
    if "A100" in upper or "A800" in upper or re.search(r"\bA30\b", upper):
        return (8, 0)
    if any(tag in upper for tag in ("A10", "A16", "A40", "A6000", "A5000", "A4000", "A3000", "3090", "3080", "3070", "3060")):
        return (8, 6)
    if "V100" in upper or "TITAN V" in upper or "GV100" in upper:
        return (7, 0)
    if any(tag in upper for tag in ("T4", "2080", "2070", "2060", "1660", "QUADRO RTX")):
        return (7, 5)
    if any(tag in upper for tag in ("1080", "1070", "1060", "P40", "P4", "TITAN X")):
        return (6, 1)
    if "P100" in upper:
        return (6, 0)
    match = re.search(r"SM_?(\d+)_?(\d)", upper)
    if match:
        return int(match.group(1)), int(match.group(2))
    return (0, 0)


def _fallback_vram_bytes(device_kind: str, platform: str) -> int:
    """Return a conservative device memory estimate when allocator stats are unavailable."""
    if platform != "gpu":
        return 8 * 2**30
    upper = device_kind.upper()
    if "B200" in upper or "GB200" in upper:
        return 180 * 2**30
    if "H200" in upper:
        return 140 * 2**30
    if any(tag in upper for tag in ("A6000", "L40", "6000 ADA")) or re.search(r"\bA40\b", upper):
        return 48 * 2**30
    if any(tag in upper for tag in ("A100", "H100", "A800", "H800")):
        return 40 * 2**30
    if any(tag in upper for tag in ("5090",)):
        return 32 * 2**30
    if any(tag in upper for tag in ("4090", "3090", "A10", "L4", "P40")) or re.search(r"\bA30\b", upper):
        return 24 * 2**30
    if "P100" in upper:
        return (16 if re.search(r"16\s*G", upper) else 12) * 2**30
    if any(tag in upper for tag in ("V100", "4080", "A4000", "T4")):
        return 16 * 2**30
    if any(tag in upper for tag in ("4070", "3080", "3060")):
        return 12 * 2**30
    return 16 * 2**30


def inspect_device(device: Any = None) -> DeviceProfile:
    """Query compute capability and available memory for a JAX device safely."""
    if device is None:
        device = jax.devices()[0]
    if isinstance(device, str):
        kind = device
        platform = "gpu" if any(tag in kind.upper() for tag in ("NVIDIA", "TESLA", "RTX", "GTX", "V100", "P100", "A100", "H100")) else "cpu"
        cc = _parse_compute_capability(None, kind)
        total = _fallback_vram_bytes(kind, platform)
        return DeviceProfile(platform, kind, cc, total, int(total * 0.85))

    platform = getattr(device, "platform", "cpu")
    kind = getattr(device, "device_kind", str(device))
    cc = _parse_compute_capability(getattr(device, "compute_capability", None), kind)
    total = _fallback_vram_bytes(kind, platform)
    available = int(total * 0.85)
    memory_stats_fn = getattr(device, "memory_stats", None)
    if callable(memory_stats_fn):
        try:
            stats = memory_stats_fn()
            if stats:
                limit = int(stats.get("bytes_limit", 0))
                in_use = int(stats.get("bytes_in_use", 0))
                if limit > 0:
                    total = limit
                    available = max(0, limit - in_use)
        except Exception:
            pass
    return DeviceProfile(
        platform=platform,
        device_kind=kind,
        compute_capability=cc,
        total_vram_bytes=total,
        available_vram_bytes=available,
    )


_DEFAULT_RUN_MODE = "long"


def normalize_run_mode(run_mode: str | None = None) -> str:
    """Resolve 'long' (default sustained throughput) or 'short' (fast compile startup)."""
    raw = os.environ.get("DEEPMD_JAX_RUN_MODE", _DEFAULT_RUN_MODE) if run_mode is None else str(run_mode)
    mode = raw.strip().lower()
    if mode not in ("short", "long"):
        raise ValueError("run_mode / DEEPMD_JAX_RUN_MODE must be 'short' or 'long'.")
    return mode


def set_run_mode(run_mode: str = "long") -> str:
    """Set process-wide default run mode ('long' or 'short')."""
    mode = normalize_run_mode(run_mode)
    os.environ["DEEPMD_JAX_RUN_MODE"] = mode
    return mode


def long_run(run_mode: str | None = None) -> bool:
    """Prefer sustained throughput ('long', default) unless 'short' requests fast startup."""
    return normalize_run_mode(run_mode) == "long"


def training_layout(
    requested: str,
    model_type: str,
    *,
    mp: bool,
    hybrid: bool,
    single_device: bool,
    device: Any,
    complete_types: bool,
    steps: int | None = None,
    type_counts: Sequence[int] | None = None,
    nsel: Sequence[int] | None = None,
    n_compositions: int = 1,
    run_mode: str | None = None,
) -> str:
    """Choose the parameter layout before model initialization.

    Uses an empirically calibrated cost model accounting for GPU compute capability,
    per-composition XLA compilation overhead vs steady-state step time, and species/selected-center padding efficiency.
    """
    if requested not in ("auto", "native", "blocked", "vectorized"):
        raise ValueError("training_layout must be auto, native, blocked or vectorized")
    is_atomic = model_type in ("atomic", "atomic_t2", "atomic_scalar")
    can_block_energy = single_device and complete_types and not hybrid and model_type in ("energy", "dplr")
    can_block_atomic = single_device and complete_types and not hybrid and is_atomic
    can_block = can_block_energy or can_block_atomic
    if requested == "blocked" and not can_block:
        raise ValueError(
            "Blocked training requires a single-device, non-hybrid energy/dplr model "
            "or atomic model with complete active types."
        )
    if requested != "auto":
        return requested
    if can_block_energy or (can_block_atomic and mp):
        return "blocked"
    if can_block_atomic:
        profile = inspect_device(device)
        if profile.platform != "gpu" or profile.compute_capability < (8, 0) or not long_run(run_mode):
            return "blocked"
        if type_counts is not None:
            counts_arr = [int(c) for c in type_counts]
            active_counts = [c for c in counts_arr if c > 0]
            if len(active_counts) >= 3:
                max_c = max(active_counts)
                vec_centers = len(counts_arr) * max_c
                if nsel is not None:
                    sel_centers = sum(counts_arr[int(t)] for t in nsel if 0 <= int(t) < len(counts_arr))
                else:
                    sel_centers = sum(active_counts)
                if vec_centers > 0 and sel_centers <= int(0.45 * vec_centers):
                    return "blocked"
        return "vectorized"
    if single_device and is_atomic and not mp and inspect_device(device).compute_capability < (8, 0):
        return "native"
    return "vectorized"


def select_submodel_plan(
    requested: str,
    model_params: dict[str, Any],
    *,
    type_counts: Sequence[int],
    capacities: Sequence[int] | None,
    dtype: Any = jnp.float32,
    device: Any = None,
    use_cuda_ffi: bool = True,
    use_cuda_mp: bool = True,
    ffi_available: bool | None = None,
    can_fuse: bool = True,
    mp_checkpoint_override: str | None = None,
    mp_tile_override: int | None = None,
    allow_cuda_stage3: bool = True,
    atomic_layout_override: str | None = None,
    sr_layout_override: str | None = None,
    native_copies: int = 1,
) -> SubmodelExecutionPlan:
    """Select optimal layout, tiling, and checkpointing for a single submodel.

    Evaluated after neighbor-list allocation so ``capacities`` reflects the true
    per-species Verlet buffer widths rather than training-set ``Nnbrs`` averages.
    ``native_copies`` reserves equal shares for simultaneous PIMD bead graphs
    and DPLR submodels. Only the unchunked native fallback needs this limit.
    """
    if bool(model_params.get("atomic", False)) and atomic_layout_override is not None:
        requested = atomic_layout_override
    elif not bool(model_params.get("atomic", False)) and sr_layout_override is not None:
        requested = sr_layout_override
    if requested not in ("auto", "native", "fused"):
        raise ValueError("potential_layout must be auto, native or fused")

    profile = inspect_device(device)
    np_dtype = np.dtype(jnp.dtype(dtype))
    itemsize = int(np_dtype.itemsize)
    counts = [int(c) for c in type_counts]
    caps = [int(c) for c in capacities] if capacities is not None else [0] * len(counts)
    m_total = int(sum(caps))
    nnbrs_stat = max(float(model_params.get("Nnbrs", 1.0)), 1.0)
    padding_ratio = float(m_total) / nnbrs_stat if m_total > 0 else 1.0

    is_atomic = bool(model_params.get("atomic", False))
    if is_atomic:
        sel_types = [int(t) for t in model_params["nsel"]]
    else:
        sel_types = [int(t) for t in model_params["valid_types"]]
    active_sel_counts = [counts[t] for t in sel_types if t < len(counts) and counts[t] > 0]
    n_sel_centers = int(sum(active_sel_counts))
    max_sel_count = int(max(active_sel_counts, default=0))
    n_active_sel_species = len(active_sel_counts)
    direct_species_fitting = (n_active_sel_species <= 1) or (profile.compute_capability < (8, 0))

    model_kind = str(model_params.get("type", "energy"))
    supported_type = model_kind in ("energy", "dplr", "atomic", "atomic_t2", "atomic_scalar")
    if not can_fuse or not supported_type or requested == "native":
        reason = "requested_native" if requested == "native" else "unsupported_for_fused"
        return SubmodelExecutionPlan(
            layout="native",
            use_cuda_ffi=False,
            use_cuda_mp=False,
            use_cuda_stage3=False,
            mp_tile_size=max(1, max_sel_count),
            mp_checkpoint="none",
            descriptor_batch=max(1, n_sel_centers),
            direct_species_fitting=direct_species_fitting,
            m_total=m_total,
            padding_ratio=padding_ratio,
            estimated_peak_bytes=0,
            reason=reason,
        )

    if ffi_available is None:
        if use_cuda_ffi and profile.platform == "gpu":
            from . import simulation_ops

            ffi_available = simulation_ops.resolve_operators(True) is not simulation_ops
        else:
            ffi_available = False

    ffi_ready = bool(use_cuda_ffi and ffi_available and profile.platform == "gpu" and np_dtype == np.dtype(np.float32))
    is_compressed = bool(model_params.get("is_compressed", False))
    use_mp = bool(model_params.get("use_mp", False))
    use_2nd = bool(model_params.get("use_2nd", True))
    x_dim = 10 if use_2nd else 4
    embed_widths = tuple(int(w) for w in model_params["embed_widths"])
    c_dim = int(embed_widths[-1])

    # Reserve at most ~38% of currently available VRAM for local descriptor pair activations.
    vram_budget = int(profile.available_vram_bytes * 0.38)
    native_safe_limit = int(profile.available_vram_bytes * 0.62)

    if not use_mp:
        if ffi_ready and is_compressed and c_dim <= 256:
            peak_bytes = n_sel_centers * x_dim * c_dim * itemsize
            peak_bytes = calibrated_peak_vram_bytes(
                n_total=sum(counts), m_total=m_total, reason="cuda_compressed_radial",
                raw_activation_bytes=peak_bytes, itemsize=itemsize, device=device,
            )
            # Fused kernels already avoid pair buffers. A dense fallback would cost more.
            if peak_bytes > 0.9 * profile.available_vram_bytes:
                raise MemoryError(
                    f"Estimated CUDA peak {peak_bytes} bytes exceeds 90% of "
                    f"{profile.available_vram_bytes} available bytes. Reduce system size or free GPU memory."
                )
            return SubmodelExecutionPlan(
                layout="fused",
                use_cuda_ffi=True,
                use_cuda_mp=False,
                use_cuda_stage3=False,
                mp_tile_size=max(1, max_sel_count),
                mp_checkpoint="none",
                descriptor_batch=max(1, n_sel_centers),
                direct_species_fitting=direct_species_fitting,
                m_total=m_total,
                padding_ratio=padding_ratio,
                estimated_peak_bytes=peak_bytes,
                reason="cuda_compressed_radial",
            )

        bytes_per_center = max(1, m_total * (4 * c_dim + 2 * x_dim + 12) * itemsize)
        native_radial_bytes = n_sel_centers * bytes_per_center
        if (
            requested == "auto"
            and is_compressed
            and n_sel_centers * max(1, m_total) >= 120000
            and native_copies * native_radial_bytes <= native_safe_limit
        ):
            return SubmodelExecutionPlan(
                layout="native",
                use_cuda_ffi=False,
                use_cuda_mp=False,
                use_cuda_stage3=False,
                mp_tile_size=max(1, max_sel_count),
                mp_checkpoint="none",
                descriptor_batch=max(1, n_sel_centers),
                direct_species_fitting=direct_species_fitting,
                m_total=m_total,
                padding_ratio=padding_ratio,
                estimated_peak_bytes=native_radial_bytes,
                reason="auto_pure_jax_compressed_native",
            )

        # Bound radial batches by the available activation memory.
        desc_batch = min(max(1, n_sel_centers), max(256, min(8192, vram_budget // bytes_per_center)))
        peak_bytes = min(max(1, n_sel_centers), desc_batch) * bytes_per_center
        return SubmodelExecutionPlan(
            layout="fused",
            use_cuda_ffi=False,
            use_cuda_mp=False,
            use_cuda_stage3=False,
            mp_tile_size=max(1, max_sel_count),
            mp_checkpoint="none",
            descriptor_batch=desc_batch,
            direct_species_fitting=direct_species_fitting,
            m_total=m_total,
            padding_ratio=padding_ratio,
            estimated_peak_bytes=peak_bytes,
            reason="jax_radial_descriptor",
        )

    # Message-passing submodel planning.
    mp_widths = tuple(int(w) for w in model_params["embedMP_widths"])
    mp_layers = len(mp_widths)
    mp_max_w = max(mp_widths)
    e_dim = int(mp_widths[0])

    # Fused Stage 3 avoids storing the full pair tensor.
    cuda_stage3_ok = (
        allow_cuda_stage3
        and ffi_ready
        and use_cuda_mp
        and is_compressed
        and len(set(mp_widths)) == 1
        and e_dim in (32, 64, 128)
        and 1 <= mp_layers <= 4
    )
    if cuda_stage3_ok and mp_checkpoint_override is None and mp_tile_override is None:
        n_total = int(sum(counts))
        peak_bytes = (
            n_total * 4 * (2 * c_dim) * itemsize
            + n_total * max(1, len(sel_types)) * 4 * e_dim * itemsize
            + n_sel_centers * x_dim * e_dim * itemsize
        )
        peak_bytes = calibrated_peak_vram_bytes(
            n_total=sum(counts), m_total=m_total, reason="cuda_fused_mp_stage3",
            raw_activation_bytes=peak_bytes, itemsize=itemsize, device=device,
        )
        # Fused kernels already avoid pair buffers. A dense fallback would cost more.
        if peak_bytes > 0.9 * profile.available_vram_bytes:
            raise MemoryError(
                f"Estimated CUDA peak {peak_bytes} bytes exceeds 90% of "
                f"{profile.available_vram_bytes} available bytes. Reduce system size or free GPU memory."
            )
        return SubmodelExecutionPlan(
            layout="fused",
            use_cuda_ffi=True,
            use_cuda_mp=True,
            use_cuda_stage3=True,
            mp_tile_size=max(1, max_sel_count),
            mp_checkpoint="none",
            descriptor_batch=max(1, n_total),
            direct_species_fitting=direct_species_fitting,
            m_total=m_total,
            padding_ratio=padding_ratio,
            estimated_peak_bytes=peak_bytes,
            reason="cuda_fused_mp_stage3",
        )

    # Unfused Stage-3 dense GEMM path (CUDA pair frontend or Pure-JAX frontend).
    cuda_frontend_ok = bool(ffi_ready and use_cuda_mp and is_compressed and e_dim <= 256)
    if cuda_frontend_ok:
        saved_channels = (2 * mp_layers - 1) * mp_max_w + x_dim
    else:
        saved_channels = (2 * mp_layers + 6) * mp_max_w + x_dim + 12

    unchk_stage3_bytes = n_sel_centers * max(1, m_total) * saved_channels * itemsize
    selective_channels = max(1, (2 * mp_layers - 1) * mp_max_w + x_dim)
    selective_bytes = n_sel_centers * max(1, m_total) * selective_channels * itemsize
    native_mp_channels = (2 * mp_layers + 4) * mp_max_w + 2 * e_dim + x_dim
    native_mp_bytes = n_sel_centers * max(1, m_total) * native_mp_channels * itemsize

    if mp_checkpoint_override is not None:
        chk_mode = mp_checkpoint_override
    elif unchk_stage3_bytes <= vram_budget:
        chk_mode = "none"
    elif not cuda_frontend_ok and selective_bytes <= vram_budget:
        chk_mode = "selective"
    else:
        chk_mode = "full"

    if mp_tile_override is not None:
        tile_size = max(32, min(max(1, max_sel_count), int(mp_tile_override)))
    elif chk_mode in ("none", "selective"):
        tile_size = max(1, max_sel_count)
    else:
        max_cap_single = max(caps, default=1)
        per_center_tile_bytes = max(1, max_cap_single * saved_channels * itemsize)
        raw_tile = max(1, vram_budget // 2) // per_center_tile_bytes
        tile_floor = 128 if vram_budget >= 256 * 2**20 else 32
        tile_size = max(tile_floor, min(max(1, max_sel_count), raw_tile))

    if cuda_frontend_ok:
        tile_size = min(tile_size, CUDA_MP_FRONTEND_MAX_ROWS)

    bytes_per_center_s1 = max(1, m_total * (8 * c_dim + 24) * itemsize)
    desc_batch = max(256, min(max(1, sum(counts)), min(8192, max(256, vram_budget // bytes_per_center_s1))))

    # Pure-JAX MP without CUDA frontend must gather degree-5 polynomial tables (B, M, 6, E).
    # Keep the tiled path when the native descriptor exceeds the memory budget.
    if requested == "auto" and not cuda_frontend_ok:
        total_pair_slots = n_sel_centers * max(1, m_total)
        # Stage 1 processes all atoms, including unselected Wannier sources.
        activation_bytes = native_mp_bytes
        if native_copies > 1:
            activation_bytes += sum(counts) * bytes_per_center_s1
        if (is_compressed or total_pair_slots >= 120000) and native_copies * activation_bytes <= native_safe_limit:
            return SubmodelExecutionPlan(
                layout="native",
                use_cuda_ffi=False,
                use_cuda_mp=False,
                use_cuda_stage3=False,
                mp_tile_size=tile_size,
                mp_checkpoint=chk_mode,
                descriptor_batch=desc_batch,
                direct_species_fitting=direct_species_fitting,
                m_total=m_total,
                padding_ratio=padding_ratio,
                estimated_peak_bytes=activation_bytes,
                reason="auto_native_large_pure_jax_mp",
            )
    # On older GPUs, prefer native execution only when its activations fit.
    if (
        requested == "auto"
        and cuda_frontend_ok
        and unchk_stage3_bytes > vram_budget
        and profile.compute_capability < (8, 0)
        and native_mp_bytes <= native_safe_limit
    ):
        return SubmodelExecutionPlan(
            layout="native",
            use_cuda_ffi=False,
            use_cuda_mp=False,
            use_cuda_stage3=False,
            mp_tile_size=tile_size,
            mp_checkpoint=chk_mode,
            descriptor_batch=desc_batch,
            direct_species_fitting=direct_species_fitting,
            m_total=m_total,
            padding_ratio=padding_ratio,
            estimated_peak_bytes=native_mp_bytes,
            reason="auto_native_sm70_mp",
        )

    peak_est = unchk_stage3_bytes if chk_mode == "none" else (
        selective_bytes if chk_mode == "selective" else tile_size * max(1, m_total) * saved_channels * itemsize
    )
    return SubmodelExecutionPlan(
        layout="fused",
        use_cuda_ffi=ffi_ready,
        use_cuda_mp=cuda_frontend_ok,
        use_cuda_stage3=False,
        mp_tile_size=tile_size,
        mp_checkpoint=chk_mode,
        descriptor_batch=desc_batch,
        direct_species_fitting=direct_species_fitting,
        m_total=m_total,
        padding_ratio=padding_ratio,
        estimated_peak_bytes=peak_est,
        reason=f"mp_gemm_chk_{chk_mode}",
    )


def pimd_batch_size(n_bead, models, plans, n_atoms, dtype, box, device):
    """Bound simultaneous bead activations using allocated neighbor capacities.

    Account for both DPLR submodels, the mesh and the persistent per-bead
    spatial cache. The remaining device memory covers autodiff workspaces,
    the integrator, and the allocator. Re-evaluate on neighbor reallocation.
    """
    from .utils import get_p3mlr_grid_size

    if any(plan.layout == "native" for plan in plans.values()):
        return 1
    cuda = any(plan.use_cuda_ffi for plan in plans.values())
    # Local DP and Wannier descriptors can share a graph. Meshes remain separate.
    if cuda and any(model.params["type"] not in ("energy", "dplr", "atomic") for model in models):
        return 1

    itemsize = np.dtype(dtype).itemsize
    profile = inspect_device(device)
    available = profile.available_vram_bytes
    calibrated_base = (320 if profile.compute_capability >= (8, 0) else 125) * (1024 ** 2)
    calibrated_reasons = (
        "cuda_compressed_radial",
        "cuda_fused_mp_stage3",
        "cuda_les_radial",
        "cuda_les_mp",
    )
    width = max(plan.m_total for plan in plans.values())
    spatial_bytes = n_bead * n_atoms * (width + 2) * np.dtype(np.int32).itemsize
    budget = max(0, int(available * 0.38) - spatial_bytes)
    per_bead = 0
    for model in models:
        plan = plans[id(model)]
        params = model.params
        plan_bytes = plan.estimated_peak_bytes
        if plan.reason in calibrated_reasons:
            # Strip the one-time process workspace base so only per-bead activations scale with P.
            plan_bytes = max(1, plan_bytes - calibrated_base)
        per_bead += plan_bytes
        per_bead += 2 * itemsize * n_atoms * sum(params["fit_widths"])
        if params["type"] == "dplr":
            grid = get_p3mlr_grid_size(box, params["dplr_beta"], params["dplr_resolution"])
            per_bead += 16 * itemsize * int(np.prod(grid))

    limit = min(n_bead, max(1, budget // max(1, per_bead)))
    if cuda:
        # Keep chunk shapes identical and avoid compiling a second tail graph.
        limit = min(limit, max(1, 8192 // n_atoms))
        while n_bead % limit:
            limit -= 1
    return limit


def potential_layout(
    requested: str,
    *,
    models: Sequence[Any],
    counts: Sequence[int],
    device: Any,
    cuda: bool,
    capacities: Sequence[int] | None = None,
) -> str:
    """Backwards-compatible aggregate layout query across a collection of models."""
    if requested not in ("auto", "native", "fused"):
        raise ValueError("potential_layout must be auto, native or fused")
    if requested != "auto":
        return requested
    for model in models:
        params = model.params
        est_caps = capacities
        if est_caps is None:
            nnbrs = max(float(params.get("Nnbrs", 1.0)), 1.0)
            n_active = max(1, sum(1 for c in counts if int(c) > 0))
            per_type = max(1, int(round(nnbrs * 1.35 / n_active)))
            est_caps = [per_type if int(c) > 0 else 0 for c in counts]
        plan = select_submodel_plan(
            requested,
            params,
            type_counts=counts,
            capacities=est_caps,
            device=device,
            use_cuda_ffi=cuda,
            use_cuda_mp=cuda,
        )
        if plan.layout != "fused":
            return "native"
    return "fused"


def enable_compilation_cache(directory: str | Path) -> None:
    """Enable persistent JAX compilation reuse before building a model.

    Use a private, trusted directory shared by runs of the same installation.
    An existing readable directory gets a private child. Never change existing permissions.
    """
    cache = Path(directory).expanduser().absolute()
    for candidate in (cache, cache / "private"):
        if candidate.is_symlink():
            raise PermissionError("Compilation cache must not be a symlink")
        candidate.mkdir(mode=0o700, parents=True, exist_ok=True)
        metadata = candidate.stat()
        if metadata.st_uid != os.getuid() or metadata.st_mode & 0o022:
            raise PermissionError("Compilation cache requires exclusive write access by its owner")
        if not metadata.st_mode & 0o077:
            cache = candidate
            break
    else:
        raise PermissionError("Compilation cache must be private")
    current = jax.config.jax_compilation_cache_dir
    if current != str(cache):
        jax.config.update("jax_compilation_cache_dir", str(cache))
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)


def calibrated_peak_vram_bytes(
    *,
    n_total: int,
    m_total: int,
    reason: str,
    raw_activation_bytes: int,
    itemsize: int,
    device: Any = None,
    mesh_grid_points: int = 0,
    n_submodels: int = 1,
) -> int:
    """Estimate total GPU peak VRAM including workspace, neighbor lists, fitting, and mesh.

    Empirically calibrated against 39 RTX 4090 / P100 GPU probes (median est/obs ~1.18x)
    to guard against silent OOM at extreme atom counts or fragmented memory limits.
    """
    profile = inspect_device(device)
    base_bytes = (320 if profile.compute_capability >= (8, 0) else 125) * (1024 ** 2)
    extra_submodel_bytes = max(0, int(n_submodels) - 1) * 40 * (1024 ** 2)
    nl_fit_bytes = int(n_total * (m_total * 32 + 16384))
    mesh_bytes = int(16 * mesh_grid_points * itemsize) if mesh_grid_points > 0 else 0
    if reason in ("cuda_compressed_radial", "cuda_fused_mp_stage3"):
        act_term = int(1.5 * raw_activation_bytes)
    elif reason == "mp_gemm_chk_none":
        act_term = int(0.85 * raw_activation_bytes)
    elif reason in ("mp_gemm_chk_full", "mp_gemm_chk_selective"):
        act_term = int(0.72 * raw_activation_bytes)
    elif reason == "jax_radial_descriptor":
        act_term = int(0.55 * raw_activation_bytes)
    elif reason == "auto_native_large_pure_jax_mp":
        act_term = int(0.50 * raw_activation_bytes)
    else:
        act_term = int(0.25 * raw_activation_bytes)
    return base_bytes + extra_submodel_bytes + nl_fit_bytes + act_term + mesh_bytes


def md_compiler_options(
    *,
    one_shot: bool = False,
    any_cuda_fused: bool = False,
    any_native: bool = True,
    expected_steps: int | None = None,
    n_atoms: int = 0,
    cuda_workload: str | None = None,
    run_mode: str | None = None,
) -> dict[str, int] | None:
    """Select XLA GPU compiler options for 'short' (fast startup) or 'long' (default throughput)."""
    if jax.default_backend() not in ("gpu", "cuda"):
        return None
    disabled = {"xla_gpu_autotune_level": 0}
    if one_shot:
        return disabled
    override = os.environ.get("DEEPMD_JAX_MD_AUTOTUNE_LEVEL", "").strip().lower()
    if override in ("default", "none", "auto_xla"):
        return None
    if override:
        if override not in ("0", "1", "2", "3", "4"):
            raise ValueError("DEEPMD_JAX_MD_AUTOTUNE_LEVEL must be default or 0 through 4")
        return {"xla_gpu_autotune_level": int(override)}

    # Unstarted initialization placeholders and explicit short runs skip XLA autotuning.
    if not long_run(run_mode) or expected_steps is None:
        return disabled

    device = inspect_device()
    if device.compute_capability < (6, 0):
        return None
    if device.compute_capability < (8, 0):
        return disabled

    fused_only = any_cuda_fused and not any_native
    if fused_only and cuda_workload in ("radial", "dplr", "mp"):
        if device.compute_capability == (8, 9) or (cuda_workload == "radial" and n_atoms >= 4000):
            return None
        if cuda_workload == "radial":
            return {"xla_gpu_autotune_level": 2}
        return {"xla_gpu_autotune_level": 1}
    return None


def maybe_enable_env_compilation_cache() -> None:
    """Enable persistent XLA cache automatically when DEEPMD_JAX_CACHE_DIR is set."""
    env_dir = os.environ.get("DEEPMD_JAX_CACHE_DIR", "").strip()
    if env_dir:
        enable_compilation_cache(env_dir)

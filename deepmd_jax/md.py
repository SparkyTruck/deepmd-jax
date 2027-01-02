import hashlib
from typing import List, Optional

from ase.data import chemical_symbols
import jax_md
import jax
import jax.numpy as jnp
import numpy as np
import flax.linen as nn
import gc, os
from time import time
from jax.sharding import PartitionSpec as PSpec

from . import acceleration
from . import _print as print
from .data import compute_lattice_candidate
from .utils import validate_species
from .utils import (load_model, norm_ortho_box, get_p3mlr_fn, reorder_by_device, dplr_charges, neighbor_spec)
from .md_utils import (typed_neighbor_list, box_heights, box_scale, neighbor_position, print_run_profile,
            prepare_dumps, write_dump_frame, iso_pressure, TrajectoryWriter, positive_count)
# Keep the original calculator import path.
from .ase_calc import DPJaxCalculator  # noqa: F401
from .routine import *
from .routine import _parse_couple_axes
from . import pimd as _pimd
from concurrent.futures import ThreadPoolExecutor

MASS_UNIT_CONVERSION = 1.036427e2 # from Dalton to eV * fs^2 / Å^2
TEMP_UNIT_CONVERSION = 8.617333e-5 # from Kelvin to eV
PRESS_UNIT_CONVERSION = 6.241509e-7 # from bar to eV / Å^3


def _load_deviation_models(primary_path, paths):
    """Load each distinct companion once. The primary force is supplied separately."""
    if not paths:
        return []

    def digest(path):
        checksum = hashlib.sha256()
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
        return checksum.digest()

    seen = {digest(primary_path)}
    companions = []
    for path in paths:
        fingerprint = digest(path)
        if fingerprint not in seen:
            companions.append(load_model(path))
            seen.add(fingerprint)
    if not companions:
        raise ValueError("Model deviation requires at least one checkpoint distinct from the primary model.")
    return companions


def _validate_md_inputs(position, type_idx, mass, box, n_bead):
    """Check geometry and species inputs before casting labels or loading a checkpoint."""
    dimensions = (2, 3) if n_bead > 1 else (2,)
    if position.ndim not in dimensions or position.shape[-1] != 3 or not position.shape[-2]:
        raise ValueError("Expected a nonempty (N, 3) position array or (P, N, 3) for PIMD.")
    labels = np.asarray(type_idx)
    if labels.shape != (position.shape[-2],) or labels.dtype.kind not in "iuf":
        raise ValueError("type_idx must supply one numeric type per atom.")
    if not np.isfinite(labels).all() or np.any(labels < 0) or np.any(labels != np.floor(labels)):
        raise ValueError("Atom types must be finite nonnegative integers.")
    masses = np.asarray(mass)
    if masses.ndim != 1 or not masses.size or masses.dtype.kind not in "iuf":
        raise ValueError("Expected a one-dimensional numeric mass table.")
    if not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("Atomic masses must be finite and positive.")
    cell = np.asarray(box, dtype=np.float64)
    if not np.isfinite(cell).all():
        raise ValueError("Cell entries must be finite.")
    if cell.size == 1 or cell.shape == (3,):
        if np.any(cell <= 0):
            raise ValueError("Box lengths must be positive.")
    elif cell.shape != (3, 3) or np.linalg.matrix_rank(cell) != 3:
        raise ValueError("Expected a scalar, three box lengths, or a nonsingular (3, 3) cell.")
    return labels.astype(int), masses


def _routine_run_label(routine, is_pimd):
    key = (routine, bool(is_pimd))
    labels = {
        ('NVE', False): ('NVE run', 'velocity-Verlet integrator'),
        ('NVT', False): ('NVT run', 'Nose-Hoover thermostat'),
        ('NVT_langevin', False): ('NVT Langevin run', 'BAOAB Langevin thermostat'),
        ('NPT', False): ('NPT run', 'Nose-Hoover thermostat/barostat'),
        ('NVT', True): ('NVT PIMD run', 'PILE-L Langevin thermostat'),
        ('NPT', True): ('NPT PIMD run', 'PILE-L Langevin thermostat and Langevin barostat'),
    }
    return labels.get(key, (f'{routine} run', 'custom integrator'))


def _dump_target_label(dumps, dump_prefix):
    if dump_prefix is not None:
        return f'{dump_prefix}_*'
    return ', '.join(entry[1] for entry in dumps)


class Simulation:
    '''
        A deepmd-based simulation class that wraps jax_md.simulate routines.
        Two-step usage: instantiate and run(steps).
    '''

    step: int = 0
    _step_chunk_size: int = 200
    _dr_buffer_lattice: float = 1.
    _neighbor_update_profile: jax.Array = jnp.array([0.])
    _error_code: int = 0
    _is_initial_state: bool = True

    def __init__(self,
                 model_path,
                 box,
                 type_idx,
                 mass,
                 routine,
                 dt,
                 initial_position,
                 initial_velocity=None,
                 report_interval=200,
                 temperature=None,
                 pressure=None,
                 debug=False,
                 seed=0,
                 model_deviation_paths=[],
                 use_neighbor_list_when_possible=True,
                 neighbor_skin: float = None,
                 neighbor_buffer_ratio: float = 1.2,
                 remove_com_motion=False,
                 tau_t=100.,
                 tau_p=1000.,
                 chain_length_t=3,
                 chain_length_p=3,
                 chain_steps_t=1,
                 chain_steps_p=1,
                 sy_steps_t=1,
                 sy_steps_p=1,
                 fixed_indices: Optional[List[int]] = None,
                 couple_axes: tuple = ((0, 1, 2),),
                 n_bead=1,
                 type_symbols: Optional[List[str]] = None,
                 pimd_lambda=1.0,
                 pimd_print_invariant=False,
                 *, use_cuda_ffi: bool = True,
                 potential_layout: str = "auto",
                 use_cuda_mp: bool = True,
                 use_cuda_mesh: bool = True,
                 trim_mp_padding: bool = False,
                 sr_layout: Optional[str] = None,
                 atomic_layout: Optional[str] = None,
                 use_cuda_stage3: bool = True,
                ):
        '''
            Initialize a Simulation instance.
            model_path: path to the deepmd model
            box: box size, scalar or (3,) or (3,3)
            type_idx: list of atom types, length = n_atoms. If the loaded model stores
                model.params['chemical_types'] (i.e. was trained from extxyz or with chemical_types
                supplied), type_idx is interpreted as atomic numbers (Z); otherwise as integer
                type indices in the range [0, ntypes).
            mass: atomic mass for each type, length = number of atom types
            routine: 'NVE', 'NVT', 'NVT_langevin', or 'NPT'. 'NVT'/'NPT' use Nose-Hoover; 'NVT_langevin' wraps jax_md's BAOAB Langevin thermostat (friction = 1/tau_t). When n_bead > 1 and routine='NVT', the integrator switches to path-integral MD (ring-polymer BAOAB with PILE-L thermostat).
            dt: time step size (fs)
            initial_position: shape = (n_atoms, 3)
            initial_velocity: shape = (n_atoms, 3); if None, use temperature to generate; if temperature is also None, use 0.
            report_interval: print log every report_interval steps
            temperature: temperature in NVT/NPT simulations, or NVE initial_velocity generation if initial_velocity is None.
            pressure: pressure in NPT simulations
            debug: print additional debug information
            seed: random seed for jax random number generator, e.g. in velocity initialization
            model_deviation_paths: companions for force deviation. The primary model is included once.
            use_neighbor_list_when_possible: if False, neighbor list will be disabled (for debug use)
            neighbor_skin: buffer radius for neighbor list
            neighbor_buffer_ratio: capacity of neighbor list = neighbor_buffer_ratio * max_neighbors
            remove_com_motion: explicitly remove center-of-mass velocity at each step; usually unnecessary for DP models; may be useful for DPLR models
            tau: Nose-Hoover thermostat/barostat relaxation time (fs)
            chain_length: Nose-Hoover thermostat/barostat chain length
            chain_steps: Nose-Hoover thermostat/barostat chain steps
            sy_steps: Nose-Hoover thermostat/barostat number of Suzuki-Yoshida steps (must be 1,3,5,7)
            type_symbols: chemical symbols per atom type (e.g. ['O','H']); required to dump XYZ files unless the loaded model stores chemical_types, in which case symbols are inferred.
            fixed_indices: zero-based indices of atoms that should remain fixed (constrained position) in the simulation.
            couple_axes: NPT-only partition of a subset of {0,1,2} into coupled groups. Each inner tuple lists axes sharing one scale factor; axes not listed are held fixed. Examples: ((0,1,2),) iso (default); ((0,1),) semi-iso (xy couple, z fixed); ((0,),) uniaxial (only x moves); ((0,),(1,),(2,)) fully anisotropic ortho; ((0,1),(2,)) xy couple + z independent.
            n_bead: number of ring-polymer beads. 1 (default) = classical MD. n_bead > 1 switches routine='NVT' to path-integral MD using PILE-L thermostat (internal modes critically damped, centroid friction = 1/tau_t). initial_position may be (N,3) (replicated across beads) or (P,N,3).
            pimd_lambda: PILE internal-mode damping scale for PIMD, where gamma_k = 2 * pimd_lambda * omega_k for non-centroid modes. The centroid friction remains 1/tau_t. Default 1.0 preserves standard PILE behavior.
            sr_layout: Override potential_layout for the short-range energy network.
            atomic_layout: Override potential_layout for the atomic (Wannier) network.
            use_cuda_stage3: Allow the fused message-passing network when compatible.
            potential_layout: auto, native or fused. Native uses the model graph for local energies.
            use_cuda_mp: Allow the CUDA message frontend within the fused graph.
            use_cuda_mesh: Allow CUDA electric charge assignment for DPLR.
            trim_mp_padding: Retained for compatibility. Full Verlet capacity is preserved.
            use_cuda_ffi: Allow optional CUDA compressed descriptors. False keeps all operations in JAX.
            pimd_print_invariant: if True, include the PIMD invariant reporter. Disabled by default because the finite-step diagnostic can drift more visibly as n_bead increases.
            ############################
            Usage:
                sim = Simulation(...)
                trajectory = sim.run(steps)
        '''
        initial_position = jnp.array(initial_position) * jnp.ones(1) # Ensure default precision
        if not jnp.isfinite(initial_position).all():
            raise ValueError("Initial positions must be finite.")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive.")
        self.report_interval = positive_count(report_interval, "report_interval")
        self.log = []
        self._n_bead = positive_count(n_bead, "n_bead")
        type_idx_np, masses = _validate_md_inputs(initial_position, type_idx, mass, box, self._n_bead)
        if neighbor_skin is not None and (not np.isfinite(neighbor_skin) or neighbor_skin < 0):
            raise ValueError("neighbor_skin must be finite and nonnegative.")
        if not np.isfinite(neighbor_buffer_ratio) or neighbor_buffer_ratio <= 0:
            raise ValueError("neighbor_buffer_ratio must be finite and positive.")
        if temperature is not None and (not np.isfinite(temperature) or temperature < 0):
            raise ValueError("Temperature must be finite and nonnegative.")
        if routine in ("NVT", "NVT_langevin", "NPT"):
            if temperature is None or not np.isfinite(tau_t) or tau_t <= 0:
                raise ValueError("Thermostatted MD requires a temperature and a finite positive tau_t.")
        if routine == "NPT" and (pressure is None or not np.isfinite(pressure) or not np.isfinite(tau_p) or tau_p <= 0):
            raise ValueError("NPT requires a finite pressure and a finite positive tau_p.")
        self._is_pimd = self._n_bead > 1
        # Nose-Hoover chain masses and NPT piston masses are proportional to kT.
        if temperature == 0 and (routine == "NPT" or (routine == "NVT" and not self._is_pimd)):
            raise ValueError("Nose-Hoover NVT and NPT require a strictly positive temperature.")
        self._pimd_lambda = float(pimd_lambda)
        self._pimd_print_invariant = bool(pimd_print_invariant)
        if not np.isfinite(self._pimd_lambda) or self._pimd_lambda < 0:
            raise ValueError("pimd_lambda must be finite and nonnegative.")
        if self._is_pimd:
            if routine not in ('NVT', 'NPT'):
                raise NotImplementedError(
                    "Path-integral MD (n_bead > 1) currently supports routine='NVT' or 'NPT'.")
            if fixed_indices is not None:
                raise NotImplementedError("fixed_indices is not supported with n_bead > 1.")
            # Accept (N,3) -> replicate to (P,N,3); or (P,N,3) used verbatim.
            if initial_position.ndim == 2:
                initial_position = jnp.broadcast_to(
                    initial_position, (self._n_bead,) + initial_position.shape
                ).astype(initial_position.dtype)
            elif initial_position.ndim == 3:
                if initial_position.shape[0] != self._n_bead:
                    raise ValueError(
                        f"initial_position leading axis {initial_position.shape[0]} "
                        f"does not match n_bead={self._n_bead}.")
            else:
                raise ValueError(
                    "initial_position must have shape (N,3) or (P,N,3).")
            self._natoms = initial_position.shape[1]
            self._temperature = temperature
            self._nm_freqs, self._nm_trans = _pimd.normal_mode_transform(
                self._n_bead, temperature * TEMP_UNIT_CONVERSION)
        else:
            self._natoms = initial_position.shape[0]
            self._temperature = temperature
        acceleration.maybe_enable_env_compilation_cache()
        self._dt = dt
        self._use_cuda_ffi = use_cuda_ffi
        self._use_cuda_mp = use_cuda_ffi and use_cuda_mp
        self._use_cuda_mesh = use_cuda_ffi and use_cuda_mesh
        self._routine = routine
        self._model, self._variables = load_model(model_path)
        ct = self._model.params.get('chemical_types')
        if ct is not None:
            unknown = set(type_idx_np.tolist()) - set(ct)
            if unknown:
                raise ValueError('Atomic numbers %s in type_idx are not in model.params["chemical_types"]=%s'
                                 % (sorted(unknown), ct))
            z_to_idx = {z: i for i, z in enumerate(ct)}
            type_idx_np = np.array([z_to_idx[z] for z in type_idx_np], dtype=int)
        self._type_idx = type_idx_np
        if type_idx_np.max() >= min(len(masses), self._model.params["ntypes"]):
            raise ValueError("Every active type needs a model entry and an atomic mass.")
        self._mass = jnp.asarray(masses[type_idx_np])  # AMU
        if type_symbols is None and ct is not None:
            type_symbols = [chemical_symbols[int(z)] for z in ct]
        if type_symbols is not None:
            n_types_needed = int(self._type_idx.max()) + 1
            if len(type_symbols) < n_types_needed:
                raise ValueError(
                    f"type_symbols has length {len(type_symbols)} but type_idx "
                    f"references types up to {n_types_needed - 1}.")
        self._type_symbols = list(type_symbols) if type_symbols is not None else None
        type_count = np.bincount(self._type_idx)
        self._type_count = np.pad(type_count, (0, self._model.params['ntypes'] - len(type_count)))
        self._debug = debug
        # Chunk memory budget ~ chunk_size * n_bead * natoms (allow full 100-step chunks up to 5000 atoms).
        chunk_budget = 100000 if self._is_pimd else 500000
        self._step_chunk_size = max(10, min(100, chunk_budget // max(1, self._natoms * self._n_bead)))
        self._step_chunk_size = max(n for n in (10, 20, 50, 100) if n <= self._step_chunk_size)
        self._position_dtype = initial_position.dtype
        for name, layout in (("sr_layout", sr_layout), ("atomic_layout", atomic_layout)):
            if layout not in (None, "auto", "native", "fused"):
                raise ValueError(f"{name} must be auto, native, fused, or None")
        self._sr_layout = sr_layout
        self._atomic_layout = atomic_layout
        self._use_cuda_stage3 = use_cuda_stage3
        self._requested_potential_layout = potential_layout
        if potential_layout not in ("auto", "native", "fused"):
            raise ValueError("potential_layout must be auto, native or fused")
        self._deviation_models = _load_deviation_models(model_path, model_deviation_paths)
        top_models = [self._model] + [m for m, _ in self._deviation_models]
        self._all_submodels = []
        for m in top_models:
            self._all_submodels.append(m)
            if m.params['type'] == 'dplr':
                self._all_submodels.append(m.params['dplr_wannier_model_and_variables'][0])
        # The shared neighbor cache and embedded WC heads use primary model IDs.
        for submodel in self._all_submodels:
            validate_species(
                submodel.params, self._type_idx, ct, self._model.params["ntypes"],
                deepmd_type_map=self._model.params.get("deepmd_type_map"),
                require_matching_metadata=submodel is not self._model,
            )
        self._rcut = max(m.params['rcut'] for m in self._all_submodels)
        self._sort_neighbors = any(m.params.get('use_mp', False) for m in self._all_submodels)
        self._remove_com_motion = remove_com_motion
        self._ffi_available = False
        if use_cuda_ffi and any(d.platform == "gpu" for d in jax.devices()):
            from . import simulation_ops

            self._ffi_available = simulation_ops.resolve_operators(True) is not simulation_ops
        if not use_cuda_ffi:
            ffi_status = "disabled"
        elif self._ffi_available:
            ffi_status = "available for compatible operators"
        else:
            ffi_status = "unavailable, using JAX"
        print(f"# CUDA FFI: {ffi_status}")
        self._submodel_plans = {}
        self._any_fused = False
        self._any_native = True
        self._need_mp_order = self._sort_neighbors
        self._potential_layout = "native"
        if neighbor_skin is None:
            self._neighbor_skin = 0.5 if "NPT" in self._routine else 0.3
        else:
            self._neighbor_skin = neighbor_skin
        self._neighbor_buffer_ratio = neighbor_buffer_ratio
        # If orthorhombic, keep box as (3,); else keep (3,3)
        box = jnp.array(box)
        if box.size == 1:
            self._initial_box = box.item() * jnp.ones(3)
        elif box.shape == (3, 3) and (box == jnp.diag(jnp.diag(box))).all():
            self._initial_box = jnp.abs(jnp.diag(box))
        else:
            self._initial_box = box
        if routine == 'NPT' and self._initial_box.shape == (3, 3):
            raise NotImplementedError('NPT requires an orthorhombic box.')
        self._state = None
        self._static_args = self._get_static_args(initial_position, use_neighbor_list_when_possible)
        shift = jax_md.space.free()[1]

        # Create mask for constraining atoms
        mobile = np.ones(self._natoms)
        if fixed_indices is not None:
            mobile[fixed_indices] = 0
            if not mobile.any():
                raise ValueError("At least one atom must remain mobile.")
            self._mobile = jnp.array(mobile, dtype=bool)
        else: 
            self._mobile = None

        # A single mobile atom has no internal translational degrees of freedom.
        self._can_remove_com = np.count_nonzero(mobile) > 1
        if self._remove_com_motion and not self._can_remove_com:
            raise ValueError("remove_com_motion=True requires at least two mobile atoms.")

        if self._mobile is not None and self._routine not in ('NVT', 'NVE', 'NVT_langevin'):
            raise NotImplementedError("Fixing atoms currently limited to NVE, NVT, and NVT_langevin routines.")

        def _shift_fn_wrapper(x, dx, **kwargs):
            if self._mobile is not None:
                return jnp.where(mobile[:, None], shift(x, dx, **kwargs), x)
            return shift(x, dx, **kwargs)
        self._shift_fn = _shift_fn_wrapper

        # Defaults; overridden in the NPT branch below.
        self._couple_axes = ((0, 1, 2),)
        self._moving_mask_np = np.array([1, 1, 1], dtype=bool)
        self._group_ids_np = np.array([0, 0, 0], dtype=np.int32)
        _is_default_couple = (isinstance(couple_axes, tuple)
                              and couple_axes == ((0, 1, 2),))
        if not _is_default_couple and "NPT" not in self._routine:
            raise ValueError("couple_axes is only meaningful for routine='NPT'")

        self._routine_fn, self._routine_args = self._build_routine(
            pressure=pressure, couple_axes=couple_axes,
            tau_t=tau_t, tau_p=tau_p,
            chain_length_t=chain_length_t, chain_length_p=chain_length_p,
            chain_steps_t=chain_steps_t, chain_steps_p=chain_steps_p,
            sy_steps_t=sy_steps_t, sy_steps_p=sy_steps_p,
        )
        init_info = []
        if self._temperature is not None and self._routine != "NVE":
            init_info.append(f"temperature={self._temperature:g} K")
        if "NPT" in self._routine:
            init_info.append(f"pressure={pressure:g} bar")
        if self._is_pimd:
            init_info.append(f"n_beads={self._n_bead}")
            init_info.append(f"pimd_lambda={self._pimd_lambda:g}")
        suffix = f" ({', '.join(init_info)})" if init_info else ""
        run_label, method_label = _routine_run_label(self._routine, self._is_pimd)
        print(f"# Initialized {run_label} ({method_label}) with {self._natoms} atoms{suffix}")
        if self._is_pimd and self._pimd_print_invariant:
            print("# Warning: PIMD invariant is a finite-step diagnostic and may drift more visibly as n_beads increases.")

        # Initialize neighbor list (and capacity-aware submodel plans) if needed.
        self._construct_nbr_and_nbr_fn(initial_position)
        self._gen_fn()

        kT_init = ((self._temperature if self._temperature is not None else 0) * TEMP_UNIT_CONVERSION)
        mass_init = self._mass * MASS_UNIT_CONVERSION
        rng_key = jax.random.PRNGKey(seed)

        # Initialize only the integrator state. The reusable evaluator below supplies
        # the first physical force (and NPT virial) without compiling a throwaway potential.
        is_npt = "NPT" in self._routine
        if is_npt or self._is_pimd:
            # PIMD and barostats differentiate scalar energies, even at initialization.
            def zero_potential(position, **kwargs):
                return jnp.zeros((), dtype=position.dtype)
        else:
            def zero_potential(position, **kwargs):
                return jnp.zeros_like(position)

        zero_init_fn, self._trial_fn = self._routine_fn(zero_potential, self._shift_fn, self._dt, **self._routine_args)
        base_state = jax.jit(zero_init_fn, compiler_options=self._oneshot_compile_options)(
            rng_key, initial_position, mass=mass_init, kT=kT_init,
            nbrs_nm=self._nbrs_nm, box=self._initial_box,
        )
        # Canonicalize Nose-Hoover thermostat/barostat chain leaves to float64 under x64.
        if self._position_dtype == jnp.float64:
            for attr in ("chain", "thermostat", "barostat"):
                if hasattr(base_state, attr):
                    chain_obj = getattr(base_state, attr)
                    if chain_obj is not None:
                        cast_chain = jax.tree.map(
                            lambda leaf: leaf.astype(jnp.float64)
                            if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.floating)
                            else leaf,
                            chain_obj,
                        )
                        base_state = base_state.set(**{attr: cast_chain})
        if is_npt:
            pe, force, dudv = self._jitted_energy_force_stress(initial_position, self._initial_box, self._nbrs_nm)
            self._state = base_state.set(force=force, dUdV=dudv)
        else:
            pe, force = self._jitted_energy_and_force(initial_position, self._initial_box, self._nbrs_nm)
            self._state = base_state.set(force=force)
        self._cached_potential = pe
        self._nbr_sync_pending = False

        if initial_velocity is not None:
            self.setVelocity(initial_velocity)

    def _can_fuse_environment(self) -> bool:
        return (
            bool(self._static_args["use_neighbor_list"])
            and len(self._static_args["lattice"]["lattice_cand"]) == 1
            and jax.device_count() == 1
        )

    def _update_submodel_plans(self, capacities):
        '''Select execution plans independently for every local energy/atomic submodel.'''
        can_fuse = self._can_fuse_environment() and capacities is not None
        device = jax.devices()[0]
        plans = {}
        primary_submodels = [self._model]
        if self._model.params["type"] == "dplr":
            primary_submodels.append(self._model.params["dplr_wannier_model_and_variables"][0])
        primary_ids = {id(model) for model in primary_submodels}
        for submodel in self._all_submodels:
            # Uncompressed PIMD ensemble members can lack the fused parameter layout.
            # In particular, the primary SR/WC overrides must not force them into it.
            native_deviation = (self._is_pimd and id(submodel) not in primary_ids
                                and not submodel.params.get("is_compressed", False))
            plans[id(submodel)] = acceleration.select_submodel_plan(
                self._requested_potential_layout,
                submodel.params,
                type_counts=self._type_count,
                capacities=capacities,
                dtype=self._position_dtype,
                device=device,
                use_cuda_ffi=self._use_cuda_ffi,
                use_cuda_mp=self._use_cuda_mp,
                ffi_available=self._ffi_available,
                can_fuse=can_fuse and not native_deviation,
                sr_layout_override=self._sr_layout,
                atomic_layout_override=self._atomic_layout,
                allow_cuda_stage3=self._use_cuda_stage3,
                native_copies=self._n_bead * max(1, len(self._all_submodels)),
            )
        self._submodel_plans = plans
        self._any_fused = any(p.layout == "fused" for p in plans.values())
        self._any_native = any(p.layout == "native" for p in plans.values())
        self._bead_batch_size = 1
        primary_plans = {id(m): plans[id(m)] for m in primary_submodels}
        if self._is_pimd and any(p.layout == "fused" for p in primary_plans.values()):
            self._bead_batch_size = acceleration.pimd_batch_size(
                self._n_bead, primary_submodels, primary_plans, self._natoms,
                self._position_dtype, self._current_box, device,
            )
        self._need_mp_order = any(
            plans[id(m)].layout == "native" and bool(m.params.get("use_mp", False))
            for m in self._all_submodels
        )
        primary_layouts = {plans[key].layout for key in primary_ids}
        if primary_layouts == {"fused"}:
            self._potential_layout = "fused"
        elif primary_layouts == {"native"}:
            self._potential_layout = "native"
        else:
            self._potential_layout = "mixed"

    def _get_submodel_plan(self, submodel):
        plan = self._submodel_plans.get(id(submodel))
        if plan is not None:
            return plan
        return acceleration.select_submodel_plan(
            "native",
            submodel.params,
            type_counts=self._type_count,
            capacities=None,
            dtype=self._position_dtype,
            use_cuda_ffi=False,
            use_cuda_mp=False,
            ffi_available=False,
            can_fuse=False,
        )

    def _gen_fn(self):
        '''
            Generate the energy function and relevant functions.
            Need to regenerate when static_args changes.
            Beware of the order of functions here, as some functions depend on previous generated functions.
            Neighbor list functions are generated in _construct_nbr_and_nbr_fn separately.
        '''
        sr_plan = self._get_submodel_plan(self._model)
        if self._model.params['type'] == 'dplr':
            wc_m = self._model.params['dplr_wannier_model_and_variables'][0]
            wc_plan = self._get_submodel_plan(wc_m)
            print(
                f"# Local potential layout: {self._potential_layout} "
                f"(SR={sr_plan.layout}:{sr_plan.reason}, WC={wc_plan.layout}:{wc_plan.reason})"
            )
        else:
            print(
                f"# Local potential layout: {sr_plan.layout} ({sr_plan.reason})"
            )

        self._energy_fn = self._get_energy_fn()

        def _energy_and_force(coord, box, nbrs_nm):
            if self._is_pimd:
                val, grad = jax.value_and_grad(
                    lambda r: self._n_bead * self._energy_fn(r, box=box, nbrs_nm=nbrs_nm)
                )(coord)
                return val / self._n_bead, -grad
            val, grad = jax.value_and_grad(
                lambda r: self._energy_fn(r, box=box, nbrs_nm=nbrs_nm)
            )(coord)
            return val, -grad

        # One-shot evaluators and neighbor syncs always use autotune level 0 to keep
        # startup fast. The step loop selects autotune dynamically per run horizon/cache.
        self._oneshot_compile_options = acceleration.md_compiler_options(one_shot=True)
        # Overflow recovery recreates the JITs. Reevaluate the new layout
        # against the active run horizon instead of reverting to startup policy.
        self._md_compile_options = self._step_options(getattr(self, "_active_run_steps", None))

        self._jitted_energy_and_force = jax.jit(
            _energy_and_force, out_shardings=(PSpec(), PSpec()), compiler_options=self._oneshot_compile_options,
        )

        if "NPT" in self._routine:
            membership_dev = jnp.asarray(_parse_couple_axes(self._couple_axes)[3])

            def _energy_force_stress(coord, box, nbrs_nm):
                if self._is_pimd:
                    return _pimd.energy_force_stress(
                        self._energy_fn, coord, box, membership=membership_dev, nbrs_nm=nbrs_nm
                    )

                def u_fn(pos_in, eps_in):
                    return self._energy_fn(
                        pos_in,
                        box=box,
                        perturbation=1.0 + membership_dev @ eps_in,
                        nbrs_nm=nbrs_nm,
                    )

                eps0 = jnp.zeros(membership_dev.shape[1], dtype=coord.dtype)
                pe, (g_pos, g_eps) = jax.value_and_grad(u_fn, argnums=(0, 1))(coord, eps0)
                return pe, -g_pos, g_eps

            self._jitted_energy_force_stress = jax.jit(
                _energy_force_stress, out_shardings=(PSpec(), PSpec(), PSpec()),
                compiler_options=self._oneshot_compile_options,
            )
        else:
            self._jitted_energy_force_stress = None

        def pressure_fn(state, box, nbrs_nm):
            if self._temperature is None:
                kT = (
                    2.0 * jax_md.quantity.kinetic_energy(velocity=state.velocity, mass=state.mass)
                    / (3.0 * self._natoms * self._n_bead)
                )
            else:
                kT = self._temperature * TEMP_UNIT_CONVERSION
            return iso_pressure(self._energy_fn, state.position, box, self._natoms, kT,
                                nbrs_nm=nbrs_nm) / PRESS_UNIT_CONVERSION
        self._pressure_fn = pressure_fn
        self._jitted_pressure_fn = jax.jit(pressure_fn, compiler_options=self._oneshot_compile_options)
        self._deviation_energy_fns = [self._get_energy_fn(m) for m in self._deviation_models]
        self._init_fn, self._apply_fn = self._routine_fn(
            self._energy_fn, self._shift_fn, self._dt, **self._routine_args,
        )

        self._cached_potential = None
        self._cache_energy = self._routine in ("NVE", "NVT") and not self._is_pimd and self._mobile is None
        self._report_fn = self._generate_report_fn()
        self._soft_update_nbrs = self._get_soft_update_nbrs_fn()
        self._check_hard_overflow = self._get_check_hard_overflow_fn()
        self._jitted_soft_update_nbrs = (
            jax.jit(self._soft_update_nbrs, compiler_options=self._oneshot_compile_options)
            if self._static_args['use_neighbor_list']
            else None
        )
        self._jitted_check_hard_overflow = jax.jit(
            self._check_hard_overflow, compiler_options=self._oneshot_compile_options
        )
        self._step_fn_cache = {}
        self._jitted_nosample_steps, self._multiple_inner_step_fn = self._get_inner_step(self._md_compile_options)

    def _build_routine(self, *, pressure, couple_axes, tau_t, tau_p,
                       chain_length_t, chain_length_p,
                       chain_steps_t, chain_steps_p,
                       sy_steps_t, sy_steps_p):
        '''Pick integrator function and its kwargs for self._routine. NPT
        branches additionally set _couple_axes / _moving_mask_np /
        _group_ids_np / _pressure on self.'''
        kT = (self._temperature * TEMP_UNIT_CONVERSION
              if self._temperature is not None else None)
        if "NPT" in self._routine:
            if pressure is None:
                raise ValueError("Missing argument 'pressure' (in bar) for routine 'NPT'")
            groups, n_per_group_np, self._group_ids_np, membership_np = _parse_couple_axes(couple_axes)
            self._couple_axes = groups
            self._moving_mask_np = (self._group_ids_np >= 0)
            self._pressure = pressure

        key = (self._routine, self._is_pimd)
        if key == ("NVE", False):
            return nve, {'mobile_mask': self._mobile}
        if key == ("NVT", False):
            return nvt_nose_hoover, {
                'kT': kT, 'tau': tau_t,
                'chain_length': chain_length_t,
                'chain_steps': chain_steps_t,
                'sy_steps': sy_steps_t,
                'mobile_mask': self._mobile,
            }
        if key == ("NVT", True):
            # PILE-L: internal modes gamma_k = 2 * pimd_lambda * omega_k; centroid friction = 1/tau_t.
            gamma = 2.0 * self._pimd_lambda * self._nm_freqs
            gamma[0] = 1.0 / tau_t
            return _pimd.nvt_langevin_pimd, {
                'kT': kT,
                'box': self._current_box,
                'gamma_P': jnp.asarray(gamma),
                'nm_trans': jnp.asarray(self._nm_trans),
                'nm_freqs': jnp.asarray(self._nm_freqs),
            }
        if key == ("NVT_langevin", False):
            return nvt_langevin, {
                'kT': kT, 'gamma': 1.0 / tau_t,
                'mobile_mask': self._mobile,
            }
        if key == ("NPT", False):
            return npt_nose_hoover, {
                'pressure': pressure * PRESS_UNIT_CONVERSION,
                'kT': kT,
                'barostat_kwargs': {'tau': tau_p, 'chain_length': chain_length_p,
                                    'chain_steps': chain_steps_p, 'sy_steps': sy_steps_p},
                'thermostat_kwargs': {'tau': tau_t, 'chain_length': chain_length_t,
                                      'chain_steps': chain_steps_t, 'sy_steps': sy_steps_t},
                'couple_axes': self._couple_axes,
            }
        if key == ("NPT", True):
            gamma_P = 2.0 * self._pimd_lambda * self._nm_freqs
            gamma_P[0] = 1.0 / tau_t
            return _pimd.npt_langevin_pimd, {
                'pressure': pressure * PRESS_UNIT_CONVERSION,
                'kT': kT,
                'gamma_P': jnp.asarray(gamma_P),
                'gamma_box': 1.0 / tau_p,
                'nm_trans': jnp.asarray(self._nm_trans),
                'nm_freqs': jnp.asarray(self._nm_freqs),
                'membership': membership_np,
                'n_per_group': n_per_group_np,
                'group_ids': self._group_ids_np,
                'tau_p': tau_p,
            }
        raise NotImplementedError(
            "routine currently limited to 'NVE', 'NVT', 'NVT_langevin', 'NPT'")

    def _get_energy_fn(self, model_and_variables=None):

        if model_and_variables is None:
            model_and_variables = (self._model, self._variables)
        model, variables = model_and_variables
        ntypes = int(model.params['ntypes'])
        sr_plan = self._get_submodel_plan(model)

        sr_fast_fn = None
        if sr_plan.layout == "fused":
            from .simulation_ops import build_fast_dp_or_mp_predictor

            sr_fast_fn = build_fast_dp_or_mp_predictor(
                model=model,
                variables=variables,
                types=self._type_idx,
                reference_box=self._current_box,
                use_cuda_ffi=sr_plan.use_cuda_ffi,
                use_cuda_mp=sr_plan.use_cuda_mp,
                plan=sr_plan,
            )

        is_dplr = model.params['type'] == 'dplr'
        wc_model = None
        wc_variables = None
        wc_fast_fn = None
        p3mlr_fn = None
        q_all_dev = None
        nsel_idx_dev = None
        has_wannier_sites = False

        if is_dplr:
            wc_model, wc_variables = model.params['dplr_wannier_model_and_variables']
            wc_plan = self._get_submodel_plan(wc_model)
            if wc_plan.layout == "fused":
                from .simulation_ops import build_fast_dp_or_mp_predictor

                wc_fast_fn = build_fast_dp_or_mp_predictor(
                    model=wc_model,
                    variables=wc_variables,
                    types=self._type_idx,
                    reference_box=self._current_box,
                    use_cuda_ffi=wc_plan.use_cuda_ffi,
                    use_cuda_mp=wc_plan.use_cuda_mp,
                    plan=wc_plan,
                )
            p3mlr_fn = get_p3mlr_fn(
                self._current_box,
                model.params['dplr_beta'],
                resolution=model.params['dplr_resolution'],
                use_cuda_ffi=self._use_cuda_mesh,
            )
            qatoms_np, qwc_np = dplr_charges(
                self._type_idx,
                model.params['dplr_q_atoms'],
                model.params['dplr_q_wc'],
                wc_model.params['nsel'],
                ntypes,
            )
            has_wannier_sites = bool(len(qwc_np))
            q_all_dev = jax.device_put(
                jnp.asarray(np.concatenate([qatoms_np, qwc_np], axis=0), dtype=self._position_dtype)
            )
            nsel_indices_np = np.flatnonzero(
                np.isin(self._type_idx, np.asarray(wc_model.params['nsel'], dtype=np.int32))
            ).astype(np.int32)
            nsel_idx_dev = jax.device_put(jnp.asarray(nsel_indices_np, dtype=jnp.int32))

        # Bind this generation of plans to its matching neighbor cache. Companion
        # deviation models run only at report steps and size their own bead batches.
        if model is self._model:
            bead_batch_size = self._bead_batch_size
        elif self._is_pimd:
            local_submodels = [model] + ([wc_model] if is_dplr else [])
            local_plans = {id(m): self._get_submodel_plan(m) for m in local_submodels}
            if any(p.layout == "fused" for p in local_plans.values()):
                bead_batch_size = acceleration.pimd_batch_size(
                    self._n_bead, local_submodels, local_plans, self._natoms,
                    self._position_dtype, self._current_box, jax.devices()[0],
                )
            else:
                bead_batch_size = 1
        else:
            bead_batch_size = 1
        needs_spatial = sr_fast_fn is not None or wc_fast_fn is not None

        cuda_local = sr_plan.use_cuda_ffi or (is_dplr and wc_plan.use_cuda_ffi)
        batch_cuda = self._is_pimd and bead_batch_size > 1 and cuda_local
        if batch_cuda:
            from .simulation_ops import merge_bead_neighbors

            def batched_predictor(submodel, weights, plan):
                return build_fast_dp_or_mp_predictor(
                    model=submodel, variables=weights, types=np.tile(self._type_idx, bead_batch_size),
                    reference_box=self._current_box, use_cuda_ffi=plan.use_cuda_ffi,
                    use_cuda_mp=plan.use_cuda_mp, plan=plan,
                )

            batch_predict = batched_predictor(model, variables, sr_plan)
            if has_wannier_sites:
                batch_wannier = batched_predictor(wc_model, wc_variables, wc_plan)

        def bead_energy(coord, box, neighbors):
            capacities = tuple(group.shape[-1] for group in next(row for row in neighbors.idx_nm if row))

            def evaluate_chunk(inputs):
                positions, flat, permutation = inputs
                spatial = merge_bead_neighbors(flat, permutation, self._type_idx, ntypes, capacities)
                flat_positions = positions.reshape(-1, 3)
                energy = batch_predict(flat_positions, box, spatial)
                if is_dplr:
                    sites = positions
                    if has_wannier_sites:
                        # The atomic predictor restores original (bead, selected atom) order.
                        relative = batch_wannier(flat_positions, box, spatial)
                        centers = positions[:, nsel_idx_dev] + relative.reshape(bead_batch_size, -1, 3)
                        sites = jnp.concatenate((positions, centers), axis=1)
                    charges = q_all_dev.astype(positions.dtype)

                    # Evaluate reciprocal k-factors once on the shared cell and run one batched 3D FFT.
                    energy += p3mlr_fn(sites, charges, box).sum()
                return energy

            def chunks(array):
                return array.reshape(-1, bead_batch_size, *array.shape[1:])

            inputs = tuple(map(chunks, (coord, neighbors.flat_idx, neighbors.spatial_perm)))
            if bead_batch_size == self._n_bead:
                total = evaluate_chunk(tuple(array[0] for array in inputs))
            else:
                total = jax.lax.map(jax.checkpoint(evaluate_chunk), inputs).sum()
            return total / self._n_bead

        def potential(coord, box, nbrs_nm):
            use_sr_fast = sr_fast_fn is not None and nbrs_nm is not None
            use_wc_fast = is_dplr and wc_fast_fn is not None and nbrs_nm is not None

            shared_spatial = None
            if use_sr_fast or use_wc_fast:
                from .simulation_ops import extract_spatial_neighbors

                shared_spatial = extract_spatial_neighbors(nbrs_nm, self._type_idx, ntypes)

            if use_sr_fast:
                E = sr_fast_fn(coord[0], box, shared_spatial)
            else:
                E = _pimd.apply_graphs(model, variables, coord, box, self._static_args, nbrs_nm)

            if is_dplr:
                pos = coord
                if has_wannier_sites:
                    if use_wc_fast:
                        wc_rel = wc_fast_fn(coord[0], box, shared_spatial)[None]
                    else:
                        wc_rel = _pimd.apply_graphs(wc_model, wc_variables, coord, box, self._static_args, nbrs_nm)
                    centers = coord[:, nsel_idx_dev, :] + wc_rel
                    pos = jnp.concatenate([coord, centers], axis=1)
                q = q_all_dev.astype(coord.dtype)
                if jax.device_count() == 1 and pos.shape[0] == 1:
                    E = E + p3mlr_fn(pos[0], q, box)
                else:
                    if jax.device_count() > 1:
                        pad = -q.shape[0] % jax.device_count()
                        pos = jnp.pad(pos, ((0, 0), (0, pad), (0, 0)))
                        q = jnp.concatenate([q, jnp.zeros((pad,), q.dtype)])
                        pos = jax.lax.with_sharding_constraint(pos, PSpec(None, 'atom', None))
                        q = jax.lax.with_sharding_constraint(q, PSpec('atom'))
                    E = E + jax.vmap(p3mlr_fn, in_axes=(0, None, None))(pos, q, box).mean()
            return E

        def energy_fn(coord, nbrs_nm, perturbation=1., **kwargs):
            '''
                ML (and optional DPLR) potential energy.
                coord is (N, 3) normally, or (P, N, 3) under PIMD in which case
                the result is the bead-averaged potential <V>_beads.
            '''
            # if box in kwargs, use it else self._current_box, and convert to (3,3)
            box = kwargs['box'] if 'box' in kwargs else self._current_box
            if box.size == 1:
                box = box * jnp.eye(3)
            elif box.shape == (3,):
                box = jnp.diag(box)
            if self._mobile is not None:
                coord = jnp.where(self._mobile[:, None], coord,
                                  jax.lax.stop_gradient(coord))
            # perturbation = 1, required by jax-md pressure calculation
            coord = coord * perturbation
            box = box * perturbation
            if jax.device_count() > 1:
                coord = jax.lax.with_sharding_constraint(coord, PSpec())
                box = jax.lax.with_sharding_constraint(box, PSpec())

            if self._is_pimd and nbrs_nm is not None and nbrs_nm.flat_idx is not None:
                # A spatial cache has local indices per bead, even for a native-only
                # deviation member. A native-only cache instead indexes the full ring.
                if not needs_spatial:
                    nbrs_nm = _pimd.Neighbors(nbrs_nm.idx_nm, nbrs_nm.order_nm)
                if batch_cuda:
                    return bead_energy(coord, box, nbrs_nm)
                return _pimd.mean_bead_potential(potential, coord, box, nbrs_nm, bead_batch_size)
            return potential(coord if coord.ndim == 3 else coord[None], box, nbrs_nm)

        return energy_fn

    @property
    def _current_box(self):
        return self._state.box if "NPT" in self._routine and self._state is not None else self._initial_box

    @property
    def _nbrs_nm(self):
        return self._typed_nbrs.nbrs_nm if self._static_args['use_neighbor_list'] else None

    def _check_if_use_neighbor_list(self):
        '''Check whether geometry permits pruning before measuring list capacity.'''
        return bool((box_heights(self._current_box) > 2 * (self._rcut + self._neighbor_skin)).any())

    def _get_static_args(self, position, use_neighbor_list=True):
        '''
            Returns a FrozenDict of the complete set of static arguments for jit compilation.
        '''
        use_neighbor_list *= self._check_if_use_neighbor_list()
        self._lattice_box = self._current_box
        box = jnp.diag(self._lattice_box) if self._lattice_box.ndim == 1 else self._lattice_box
        radius = self._rcut + (self._neighbor_skin if "NPT" in self._routine else 0.)
        lattice_args = compute_lattice_candidate(box[None], radius)
        return nn.FrozenDict(
            type_idx=tuple(self._type_idx), lattice=lattice_args, use_neighbor_list=bool(use_neighbor_list),
        )

    def _primary_deviation_energy(self):
        """Use the stored physical force unless a subclass adds bias forces."""
        return None

    def _generate_report_fn(self):
        '''
            Returns a set of functions that reports the current state.
            You can customize report functions with the same signature.
        '''
        _temp_dof_scale = self._natoms / int(np.sum(self._mobile)) if self._mobile is not None else 1
        self._reporters = {
            "Temperature": lambda state, _: jax_md.quantity.temperature(
                                                            velocity=state.velocity,
                                                            mass=state.mass,
                                                        ) / TEMP_UNIT_CONVERSION * _temp_dof_scale / self._n_bead,
            "KE": lambda state, _: jax_md.quantity.kinetic_energy(
                                                    velocity=state.velocity,
                                                    mass=state.mass,
                                                ) / self._n_bead**2,
            "PE": lambda state, nbrs_nm: self._energy_fn(
                                    state.position,
                                    box=state.box if "NPT" in self._routine else self._initial_box,
                                    nbrs_nm=nbrs_nm,
                                ),
            }

        if self._routine == "NVE":
            self._reporters["Invariant"] = lambda state, nbrs_nm: \
                                            self._reporters["KE"](state, nbrs_nm) + \
                                            self._reporters["PE"](state, nbrs_nm)
        elif self._routine == "NVT" and not self._is_pimd:
            self._reporters["Invariant"] = lambda state, nbrs_nm: nvt_nose_hoover_invariant(
                                            self._energy_fn,
                                            state,
                                            self._temperature * TEMP_UNIT_CONVERSION,
                                            nbrs_nm=nbrs_nm,
                                        )
        elif self._routine == "NVT_langevin":
            self._reporters["Invariant"] = lambda state, nbrs_nm: (
                jax_md.simulate.kinetic_energy(state)
                + self._energy_fn(state.position, box=self._initial_box, nbrs_nm=nbrs_nm)
                - state.thermostat_work
            )
        elif self._routine == "NVT" and self._is_pimd:
            if self._pimd_print_invariant:
                omega_P = self._n_bead * self._temperature * TEMP_UNIT_CONVERSION / _pimd.HBAR
                def _pimd_nvt_invariant(state, nbrs_nm):
                    H_rp = (jax_md.simulate.kinetic_energy(state)
                            + self._n_bead * self._energy_fn(
                                state.position, box=self._initial_box, nbrs_nm=nbrs_nm)
                            + _pimd.spring_energy(
                                state.position, state.mass, self._initial_box, omega_P))
                    return (H_rp - state.thermostat_work) / self._n_bead
                self._reporters["Invariant"] = _pimd_nvt_invariant
        elif self._routine == "NPT":
            if len({axis for group in self._couple_axes for axis in group}) == 3:
                def _cached_npt_pressure(state, _):
                    box = state.box
                    vol = jnp.abs(jnp.linalg.det(box)) if box.ndim == 2 else jnp.prod(box)
                    kT = self._temperature * TEMP_UNIT_CONVERSION
                    return ((self._natoms * kT - jnp.sum(state.dUdV) / 3.0) / vol) / PRESS_UNIT_CONVERSION

                self._reporters["Pressure"] = _cached_npt_pressure
            else:
                self._reporters["Pressure"] = lambda state, nbrs_nm: self._pressure_fn(state, state.box, nbrs_nm)
            # Report cell-vector lengths for the moving axes.
            axis_letters = ['x', 'y', 'z']
            for a in sorted(a for g in self._couple_axes for a in g):
                self._reporters[f'box_{axis_letters[a]}'] = (lambda state, _, a=a: jnp.linalg.norm(state.box[a]) if state.box.ndim == 2 else state.box[a])
            if not self._is_pimd:
                self._reporters["Invariant"] = lambda state, nbrs_nm: npt_nose_hoover_invariant(
                                                self._energy_fn,
                                                state,
                                                self._pressure * PRESS_UNIT_CONVERSION,
                                                self._temperature * TEMP_UNIT_CONVERSION,
                                                nbrs_nm=nbrs_nm,
                                            )
            else:
                if self._pimd_print_invariant:
                    omega_P = self._n_bead * self._temperature * TEMP_UNIT_CONVERSION / _pimd.HBAR
                    P_target = self._pressure * PRESS_UNIT_CONVERSION
                    def _pimd_npt_invariant(state, nbrs_nm):
                        box = state.box
                        V = jnp.prod(box) if box.ndim == 1 else jnp.linalg.det(box)
                        KE_box = 0.5 * jnp.sum(state.box_momentum ** 2 / state.box_mass)
                        # The implemented PIMD piston acts on the physical centroid
                        # variables, so the conserved system enthalpy is the
                        # bead-averaged ring-polymer Hamiltonian.
                        H_rp = (jax_md.simulate.kinetic_energy(state)
                                + self._n_bead * self._energy_fn(
                                    state.position, box=box, nbrs_nm=nbrs_nm)
                                + _pimd.spring_energy(
                                    state.position, state.mass, box, omega_P))
                        return ((H_rp - state.thermostat_work) / self._n_bead
                                + KE_box + P_target * V
                                - state.box_thermostat_work)
                    self._reporters["Invariant"] = _pimd_npt_invariant
        if self._deviation_energy_fns:
            primary_energy = self._primary_deviation_energy()

            def model_deviation(state, nbrs_nm):
                box = state.box if "NPT" in self._routine else self._initial_box

                def physical_force(fn):
                    # PIMD stores physical bead forces, while energy functions return a bead mean.
                    return -self._n_bead * jax.grad(fn)(state.position, box=box, nbrs_nm=nbrs_nm)

                primary = state.force if primary_energy is None else physical_force(primary_energy)
                forces = [primary] + [physical_force(fn) for fn in self._deviation_energy_fns]
                return jnp.stack(forces).std(axis=0).max()

            self._reporters["Model_Devi"] = model_deviation

        def _invariant_from_pe(state, nbrs_nm, pe_val):
            const_energy = lambda *args, **kwargs: pe_val
            if self._routine == "NVE":
                return self._reporters["KE"](state, nbrs_nm) + pe_val
            if self._routine == "NVT" and not self._is_pimd:
                return nvt_nose_hoover_invariant(
                    const_energy, state, self._temperature * TEMP_UNIT_CONVERSION,
                )
            if self._routine == "NVT_langevin":
                return jax_md.simulate.kinetic_energy(state) + pe_val - state.thermostat_work
            if self._routine == "NVT" and self._is_pimd:
                omega_p = self._n_bead * self._temperature * TEMP_UNIT_CONVERSION / _pimd.HBAR
                h_rp = (
                    jax_md.simulate.kinetic_energy(state)
                    + self._n_bead * pe_val
                    + _pimd.spring_energy(state.position, state.mass, self._initial_box, omega_p)
                )
                return (h_rp - state.thermostat_work) / self._n_bead
            if self._routine == "NPT" and not self._is_pimd:
                return npt_nose_hoover_invariant(
                    const_energy,
                    state,
                    self._pressure * PRESS_UNIT_CONVERSION,
                    self._temperature * TEMP_UNIT_CONVERSION,
                )
            if self._routine == "NPT" and self._is_pimd:
                box_now = state.box
                vol = jnp.prod(box_now) if box_now.ndim == 1 else jnp.linalg.det(box_now)
                ke_box = 0.5 * jnp.sum(state.box_momentum ** 2 / state.box_mass)
                omega_p = self._n_bead * self._temperature * TEMP_UNIT_CONVERSION / _pimd.HBAR
                p_target = self._pressure * PRESS_UNIT_CONVERSION
                h_rp = (
                    jax_md.simulate.kinetic_energy(state)
                    + self._n_bead * pe_val
                    + _pimd.spring_energy(state.position, state.mass, box_now, omega_p)
                )
                return ((h_rp - state.thermostat_work) / self._n_bead
                        + ke_box + p_target * vol - state.box_thermostat_work)
            return self._reporters["Invariant"](state, nbrs_nm)

        def report_fn(state, nbrs_nm, potential):
            pe_val = self._reporters["PE"](state, nbrs_nm) if potential is None else potential
            values = []
            for name, function in self._reporters.items():
                if name == "PE":
                    value = pe_val
                elif name == "Invariant":
                    value = _invariant_from_pe(state, nbrs_nm, pe_val)
                else:
                    value = function(state, nbrs_nm)
                values.append(value)
            return values
        return jax.jit(report_fn, compiler_options=self._oneshot_compile_options)

    def _print_report(self):
        '''
            Print a report of the current state.
            All reports are accumulated in self.log.
        '''
        # Box-length columns only need ~6 chars ("12.487"); give them less width.
        char_space = ["8"] + ["7" if k.startswith('box_') else "12" for k in self._reporters] + ["6"]
        if self._is_initial_state:
            headers = ["Step"] + list(self._reporters.keys()) + ["Time"]
            if self._debug and self._static_args['use_neighbor_list']:
                headers += ["NbrUpdateRate"]
                char_space += ["6"]
            print(" ".join([f"{header:{char_space[i]}}" for i, header in enumerate(headers)]), flush=True)
        cached_pe = self._cached_potential if self._cache_energy else None
        report = [self.step] + self._report_fn(
                                    self._state,
                                    self._nbrs_nm, cached_pe
                                ) + [time() - self._tic_between_report]
        if self._debug and self._static_args['use_neighbor_list']:
            char_space += ["6"]
            report += [self._neighbor_update_profile.item()]
        self.log.append(report)
        columns = [f"{value:<{char_space[i + 1]}.3f}" for i, value in enumerate(report[1:])]
        print(f"{report[0]:<8d} " + " ".join(columns), flush=True)
        self._tic_between_report = time()

    def _construct_nbr_and_nbr_fn(self, position=None):
        '''
            Initial construction, or reconstruction when dr_buffer_neighbor or
            neighbor_buffer_ratio changes. Under PIMD, replicas are stacked
            along a leading P axis (see pimd.stack_typed_nbrs_per_bead).
        '''
        # A shrinking NPT cell can invalidate the fused neighbor plan.
        if not self._static_args['use_neighbor_list']:
            self._typed_nbr_fn = None
            self._typed_nbrs = None
            self._update_submodel_plans(None)
            return

        self._typed_nbr_fn = typed_neighbor_list(
            self._current_box, self._type_idx, self._type_count, self._rcut + self._neighbor_skin,
            self._neighbor_buffer_ratio, mask_self=len(self._static_args['lattice']['lattice_cand']) == 1,
        )
        pos = self._state.position if position is None else position
        minimum_knbr = None
        if self._error_code & 2 and self._typed_nbrs is not None:
            # Allow growth even if the last safe frame still fits the old capacity.
            previous = np.asarray(self._typed_nbrs.knbr)
            minimum_knbr = np.minimum(previous + np.maximum(1, previous // 5), self._type_count + 1)
        self._typed_nbrs = _pimd.stack_typed_nbrs_per_bead(
            self._typed_nbr_fn, pos if pos.ndim == 3 else pos[None], self._current_box, self._n_bead,
            minimum_knbr=minimum_knbr,
        )
        # Use a list only if padded neighbors per atom are below half the atoms.
        max_neighbors = max(sum(n.shape[-1] for n in row) for row in self._typed_nbrs.nbrs_nm.idx_nm)
        if max_neighbors >= self._natoms / 2 or bool(jnp.any(self._typed_nbrs.did_buffer_overflow)):
            # Never evaluate the first force with a truncated list.
            self._static_args = self._static_args.copy({'use_neighbor_list':False})
            self._typed_nbrs = None
            self._update_submodel_plans(None)
        else:
            Y = self._static_args['lattice']['lattice_max']
            first_row = next((row for row in self._typed_nbrs.nbrs_nm.idx_nm if row), [])
            capacities = [int(entry.shape[-1]) * Y for entry in first_row]
            self._update_submodel_plans(capacities)
            allocated = self._typed_nbrs
            self._typed_nbrs = jax.jit(
                self._cache_neighbors, compiler_options=acceleration.md_compiler_options(one_shot=True),
            )(allocated, pos, self._current_box)

    def _cache_neighbors(self, nbrs, position=None, box=None):
        if self._is_pimd and self._any_fused:
            # Preserve local type indices and build each Morton order from its own bead.
            # pack_neighbors expects a frame axis even for a single graph.
            indices = jax.tree.map(lambda group: group[:, None], nbrs.nbrs_nm)
            pack_beads = jax.vmap(self._cache_local_neighbors, in_axes=(0, 0, None))
            return pack_beads(nbrs.set(nbrs_nm=indices), position, box)
        return self._cache_local_neighbors(nbrs, position, box)

    def _cache_local_neighbors(self, nbrs, position, box):
        Y = self._static_args['lattice']['lattice_max']
        indices = jax.tree.map(lambda n: jnp.repeat(n, Y, axis=-1), nbrs.nbrs_nm)
        packed = _pimd.pack_neighbors(indices, self._type_count, self._need_mp_order)
        if self._any_fused:
            from .simulation_ops import pack_spatial_neighbors_from_typed

            pos_n3 = position[0] if (position is not None and position.ndim == 3) else position
            use_morton = pos_n3 is not None
            if pos_n3 is None:
                pos_n3 = jnp.zeros((self._natoms, 3), dtype=jnp.float32)
            box_now = self._current_box if box is None else box
            flat_idx, sp_perm, sp_inv = pack_spatial_neighbors_from_typed(
                packed.idx_nm,
                pos_n3,
                box_now,
                self._type_idx,
                self._model.params['ntypes'],
                enable_morton=use_morton,
            )
            packed = packed._replace(
                flat_idx=flat_idx,
                spatial_perm=sp_perm,
                spatial_inv_perm=sp_inv,
            )
        return nbrs.set(nbrs_nm=packed)

    def _get_check_hard_overflow_fn(self):

        def check_hard_overflow(state, typed_nbrs):
            '''
                Check if there is any overflow that requires recompilation. Jit-compatible.
                Error code is a binary combination:
                    1: Box shrunk too much with nbrs: Increase self._neighbor_skin or disable neighbor list
                    2: Neighbor list buffer overflow: Reallocate neighbor list
                    4: Neighbor list buffer overflow the previous step/chunk
                    8: Lattice overflow: Increase lattice candidate/neighbor count
                    16: Nan or Inf encountered in coordinates or velocities
                Under PIMD the overflow flag reduces across beads via .any().
            '''
            error_code = 0
            if "NPT" in self._routine:
                shrink = 1 - 1 / box_scale(state.box, self._lattice_box)
                error_code += (1 if self._static_args['use_neighbor_list'] else 8) * (
                    shrink > 0.8 * self._neighbor_skin / (self._rcut + self._neighbor_skin))
            if self._static_args['use_neighbor_list']:
                error_code += 2 * (jnp.asarray(typed_nbrs.did_buffer_overflow).any() > 0)
            finite = jnp.isfinite(state.position).all() & jnp.isfinite(state.velocity).all()
            error_code += 16 * (~finite)
            return error_code
        return check_hard_overflow

    def _resolve_error_code(self):
        '''
            If error code is not 0 or 4, resolve the overflow and return 0 or 4.
            In this case it is not jit compatible, and regenerates arguments/functions with static information.
            If error code is 0 or 4, return 0.
        '''
        FLAG_4 = False
        if self._error_code & (1|8): # Search/image envelope exhausted: retry with a wider one.
            self._neighbor_skin += 0.2
            self._static_args = self._get_static_args(self._state.position, self._static_args['use_neighbor_list'])
            self._construct_nbr_and_nbr_fn()
        elif self._error_code & 2: # Need to reallocate neighbor list
            if self._error_code & 4: # Neighbor list buffer overflow twice
                self._neighbor_buffer_ratio += 0.05
            self._static_args = self._get_static_args(self._state.position, self._static_args['use_neighbor_list'])
            self._construct_nbr_and_nbr_fn()
            FLAG_4 = True

        if not (self._error_code == 0 or self._error_code == 4):
            print("# Successfully resolved overflow code", self._error_code)
            self._gen_fn()
        self._error_code = 4 if FLAG_4 else 0

    def _keep_nbr_or_lattice_up_to_date(self):
        '''
            Synchronize geometry after a position reset or an external request.
        '''
        if self._static_args['use_neighbor_list']:
            self._typed_nbrs, _ = self._jitted_soft_update_nbrs(
                self._typed_nbrs, self._state.position, self._current_box,
                self._neighbor_update_profile,
            )
            self._error_code = int(self._jitted_check_hard_overflow(self._state, self._typed_nbrs))
        else:
            self._error_code = int(self._jitted_check_hard_overflow(self._state, None))
        refresh_stress = self._routine == "NPT" and self._nbr_sync_pending and self._error_code & (1 | 2 | 8)
        self._resolve_error_code()
        if refresh_stress:
            # A rebuilt neighbor list can invalidate the force and virial from the last kick.
            potential, force, strain = self._jitted_energy_force_stress(
                self._state.position, self._current_box, self._nbrs_nm
            )
            self._state = self._state.set(force=force, dUdV=strain)
            self._cached_potential = potential
        self._nbr_sync_pending = False

    def _get_soft_update_nbrs_fn(self):
        '''
            Lazy jit-compatible neighbor list update: refresh only when atoms
            have moved more than dr_buffer_neighbor/2. Under PIMD the drift
            test reduces across beads and the stacked pytree is updated jointly.
        '''
        def _drift_per_bead(typed_nbrs_single, position_N3, box):
            scaled_position = neighbor_position(position_N3, box, typed_nbrs_single.reference_box)
            scaled_position = reorder_by_device(scaled_position, self._type_idx)
            return norm_ortho_box(
                scaled_position - typed_nbrs_single.reference_position,
                box_heights(typed_nbrs_single.reference_box),
            ).max()

        drift_fn = lambda nbrs, pos, box: jax.vmap(_drift_per_bead, in_axes=(0, 0, None))(nbrs, pos, box).max()
        def update_fn(nbrs, pos, box):
            nbrs = jax.vmap(lambda n, p:self._typed_nbr_fn.update(p, n, box=box))(nbrs.set(nbrs_nm=None), pos)
            return self._cache_neighbors(nbrs, position=pos, box=box)

        def needs_update(typed_nbrs, position, box):
            position = position if position.ndim==3 else position[None]
            ref_box = typed_nbrs.reference_box[0]
            safe_scale = box_scale(box, ref_box) * 1.02 if "NPT" in self._routine else 1.
            allowed_movement = ((self._rcut + self._neighbor_skin) - self._rcut * safe_scale) / 2
            max_movement = drift_fn(typed_nbrs.set(nbrs_nm=None), position, box)
            return max_movement > allowed_movement - box_heights(ref_box).min() * 1e-6

        def soft_update_nbrs(typed_nbrs, position, box, profile):
            position = position if position.ndim == 3 else position[None]
            update_required = needs_update(typed_nbrs, position, box)
            profile = profile * (1 - 1/100) + 1/100 * update_required
            typed_nbrs = jax.lax.cond(
                update_required,
                lambda: update_fn(typed_nbrs, position, box),
                lambda: typed_nbrs,
            )
            if jax.device_count() > 1:
                typed_nbrs = typed_nbrs.set(
                    nbrs=typed_nbrs.nbrs.set(idx=jax.lax.with_sharding_constraint(typed_nbrs.idx, PSpec(None, 'atom'))),
                    nbrs_nm=jax.lax.with_sharding_constraint(typed_nbrs.nbrs_nm, neighbor_spec(typed_nbrs.nbrs_nm)),
                )
            return typed_nbrs, profile

        return soft_update_nbrs

    def _centered_velocity(self, state):
        """Subtract a single mass-weighted velocity across all mobile atoms and beads."""
        mobile_mass = state.mass if self._mobile is None else state.mass * self._mobile[:, None]
        axes = (0, 1) if self._is_pimd else 0
        momentum = (state.velocity * mobile_mass).sum(axis=axes)
        velocity = state.velocity - momentum / (mobile_mass.sum() * self._n_bead)
        if self._mobile is not None:
            velocity = jnp.where(self._mobile[:, None], velocity, 0.0)
        return velocity

    def remove_com_motion(self):
        """Remove the center-of-mass velocity from the current state."""
        if not self._can_remove_com:
            raise ValueError("Center-of-mass removal requires at least two mobile atoms.")
        self.setVelocity(self._centered_velocity(self._state))

    def _trajectory_frame(self, state, box, frame_keys=None):
        if frame_keys is None:
            frame = dict(position=state.position, velocity=state.velocity, box=box)
            if self._is_pimd:
                frame['centroid'] = _pimd.centroid(state.position, box)
            return frame
        frame = {}
        if 'position' in frame_keys:
            frame['position'] = state.position
        if 'velocity' in frame_keys:
            frame['velocity'] = state.velocity
        if 'box' in frame_keys:
            frame['box'] = box
        if self._is_pimd and 'centroid' in frame_keys:
            frame['centroid'] = _pimd.centroid(state.position, box)
        return frame

    def _step_options(self, steps):
        """Classify active FP32 CUDA workloads across ensembles and bead batches."""
        workload = None
        if self._position_dtype == jnp.float32 and not self._any_native:
            reasons = tuple(plan.reason for plan in self._submodel_plans.values())
            if all(r in ("cuda_compressed_radial", "cuda_les_radial") for r in reasons):
                workload = "dplr" if len(reasons) >= 2 and self._use_cuda_mesh else "radial"
            elif any(r in ("cuda_fused_mp_stage3", "cuda_les_mp") or r.startswith("mp_gemm_chk_") for r in reasons):
                workload = "mp"
        effective_atoms = self._natoms * (self._bead_batch_size if self._is_pimd else 1)
        return acceleration.md_compiler_options(
            any_cuda_fused=self._any_fused, any_native=self._any_native,
            expected_steps=steps, n_atoms=effective_atoms, cuda_workload=workload,
        )

    def _get_inner_step(self, compile_options):
        """Cache step functions by explicit compiler options, including XLA defaults."""
        cache_key = tuple(sorted(compile_options.items())) if compile_options else ()
        cached = self._step_fn_cache.get(cache_key)
        if cached is not None:
            return cached
        scalar_np = np.float64 if self._position_dtype == jnp.float64 else np.float32
        thermostat = None
        if self._cache_energy and self._routine == "NVT":
            options = self._routine_args
            thermostat = jax_md.simulate.nose_hoover_chain(
                scalar_np(self._dt), options["chain_length"], options["chain_steps"],
                options["sy_steps"], scalar_np(options["tau"]),
            )
            thermal_energy = scalar_np(options["kT"])

        def step_carry_only(states):
            '''
                Performs a single simulation step without allocating trajectory outputs.
            '''
            state, typed_nbrs, error_code, profile, potential = states
            if self._static_args["use_neighbor_list"] and not self._cache_energy:
                # The final force kick cannot affect the trial position or box.
                # Predict them with the same input state, cached force and RNG key;
                # discard the trial momentum and RNG, and evaluate the potential only once.
                trial = self._trial_fn(state)
                trial_box = trial.box if "NPT" in self._routine else self._initial_box
                typed_nbrs, profile = self._soft_update_nbrs(
                    typed_nbrs, trial.position, trial_box, profile,
                )
            indices = typed_nbrs.nbrs_nm if typed_nbrs else None
            if self._cache_energy:
                engine = jax_md.simulate
                if thermostat is not None:
                    chain = thermostat.update_mass(state.chain, thermal_energy)
                    momentum, chain = thermostat.half_step(state.momentum, chain, thermal_energy)
                    state = state.set(momentum=momentum)
                half = scalar_np(self._dt / 2)
                full_dt = scalar_np(self._dt)
                state = engine.momentum_step(state, half)
                state = engine.position_step(state, self._shift_fn, full_dt, nbrs_nm=indices)
                if self._static_args["use_neighbor_list"]:
                    typed_nbrs, profile = self._soft_update_nbrs(
                        typed_nbrs, state.position, self._initial_box, profile,
                    )
                    indices = typed_nbrs.nbrs_nm
                potential, gradient = jax.value_and_grad(self._energy_fn)(state.position, nbrs_nm=indices)
                state = engine.momentum_step(state.set(force=-gradient), half)
                if thermostat is not None:
                    chain = chain.set(kinetic_energy=engine.kinetic_energy(state))
                    momentum, chain = thermostat.half_step(state.momentum, chain, thermal_energy)
                    state = state.set(momentum=momentum, chain=chain)
            else:
                state = self._apply_fn(state, nbrs_nm=indices)
            error_code = error_code | self._check_hard_overflow(state, typed_nbrs)
            if self._remove_com_motion:
                state = state.set(momentum=state.mass * self._centered_velocity(state))
            return state, typed_nbrs, error_code, profile, potential

        def nosample_inner_steps(states, length):
            '''Dynamic-trip-count carrier loop: compiles once for all chunk lengths.'''
            initial_energy = jnp.zeros((), dtype=states[0].position.dtype) if self._cache_energy else None
            carry = (*states, initial_energy)
            carry = jax.lax.fori_loop(0, jnp.int32(length), lambda _, c: step_carry_only(c), carry)
            state, typed_nbrs, error_code, profile, potential = carry
            return state, typed_nbrs, error_code | self._check_hard_overflow(state, typed_nbrs), profile, potential

        def sampled_inner_steps(states, length, sample=True, frame_keys=None, stride=1):
            '''Sampled chunk loop using static length/stride for scan output buffers.'''
            if not sample:
                return nosample_inner_steps(states, length), None
            initial_energy = jnp.zeros((), dtype=states[0].position.dtype) if self._cache_energy else None
            carry = (*states, initial_energy)
            if stride > 1 and length % stride == 0:
                n_samples = length // stride

                def strided_body(c_in, _):
                    c_mid = jax.lax.fori_loop(0, stride - 1, lambda _, c: step_carry_only(c), c_in)
                    c_out = step_carry_only(c_mid)
                    box_now = c_out[0].box if "NPT" in self._routine else self._initial_box
                    return c_out, self._trajectory_frame(c_out[0], box_now, frame_keys)

                carry, traj = jax.lax.scan(strided_body, carry, length=n_samples)
            else:
                def dense_body(c_in, _):
                    c_out = step_carry_only(c_in)
                    box_now = c_out[0].box if "NPT" in self._routine else self._initial_box
                    return c_out, self._trajectory_frame(c_out[0], box_now, frame_keys)

                carry, traj = jax.lax.scan(dense_body, carry, length=length)
            state, typed_nbrs, error_code, profile, potential = carry
            return (state, typed_nbrs, error_code | self._check_hard_overflow(state, typed_nbrs), profile, potential), traj

        compiled_pair = (
            jax.jit(nosample_inner_steps, compiler_options=compile_options),
            jax.jit(sampled_inner_steps, static_argnums=(1, 2, 3, 4), compiler_options=compile_options),
        )
        self._step_fn_cache[cache_key] = compiled_pair
        return compiled_pair

    def _initialize_run(self, steps,
                        dump_interval=None,
                        dump_prefix=None, dump_content='positions',
                        dump_mode='overwrite'):
        '''
            Reset trajectory for each new run; if the simulation has not been
            run before, include the initial state. When dump_prefix is given,
            set up streaming to disk instead of preallocating in-memory
            trajectory buffers, and write the initial state to file.
        '''
        self._dumps, self._write_interval = prepare_dumps(
            self._type_idx, self._type_symbols, self._n_bead,
            default_interval=self.report_interval, dump_interval=dump_interval,
            dump_prefix=dump_prefix, dump_content=dump_content,
            dump_mode=dump_mode)
        self._has_dumps = len(self._dumps) > 0
        self._dump_kinds = {entry[0] for entry in self._dumps} | {'box'}

        run_message = f'# Running {steps} steps'
        if self._has_dumps:
            run_message += f' and dumping to {_dump_target_label(self._dumps, dump_prefix)}'
        print(run_message + '...')
        traj_length = steps + int(self._is_initial_state)
        self._offset = self.step - int(self._is_initial_state)
        frame = self._trajectory_frame(self._state, self._current_box)
        # Release the previous trajectory before allocating the next one.
        self._trajectory = None
        if not self._has_dumps:
            traj_dtype = np.float64 if jax.config.x64_enabled else np.float32
            for attempt in range(2):
                try:
                    self._trajectory = {
                        key: np.zeros((traj_length,) + value.shape, dtype=traj_dtype)
                        for key, value in frame.items()
                    }
                    break
                except MemoryError as error:
                    if attempt:
                        raise MemoryError(
                            "Trajectory allocation failed. Use dump_prefix to stream frames to disk."
                        ) from error
                    gc.collect()
            if self._is_initial_state:
                for key, value in frame.items():
                    self._trajectory[key][0] = value
        elif self._is_initial_state and self.step % self._write_interval == 0:
            write_dump_frame(self._dumps, frame, step=self.step)
        self._tic_of_this_run = time()
        self._tic_between_report = time()
        self._error_code = 0
        self._print_report()
        self._is_initial_state = False

    def _copy_trajectory(self, target, source):
        source = np.asarray(source)
        cpus = (len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)) if source.nbytes >= 64*2**20 else 1
        workers = min(8, cpus, max(1, len(source)), max(1, source.nbytes//(32*2**20)))
        if workers == 1 or source.shape != target.shape:
            target[...] = source
            return
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for future in [pool.submit(np.copyto, d, s, casting='unsafe') for d, s in
                           zip(np.array_split(target, workers), np.array_split(source, workers))]: future.result()

    def _record_pending(self):
        """Complete in-memory trajectory copies after dispatching the next chunk."""
        if self._pending_trajectory is not None:
            start, stop, frames = self._pending_trajectory
            self._pending_trajectory = None
            for kind, values in frames.items():
                self._copy_trajectory(self._trajectory[kind][start:stop], values)

    def _queue_trajectory(self, traj, next_chunk, pre_strided=False):
        '''Select and prefetch accepted frames before dispatching the next chunk.'''
        if self._has_dumps:
            first = (-self.step-1) % self._write_interval
            if first >= next_chunk:
                return
            if pre_strided:
                frames = {k: f for k, f in traj.items() if k in self._dump_kinds}
            else:
                frames = {k: f[first::self._write_interval] for k, f in traj.items() if k in self._dump_kinds}
            idx_l, idx_r = self.step + first, self.step + next_chunk
        else:
            idx_l, idx_r = self.step - self._offset, self.step - self._offset + next_chunk
            frames = traj
        has_pinned = 'pinned_host' in {m.kind for m in jax.local_devices()[0].addressable_memories()}
        for k, f in frames.items():
            if has_pinned and f.nbytes >= 65536 and f.is_fully_replicated:
                f = f.addressable_data(0)
                frames[k] = jax.device_put(f, f.sharding.with_memory_kind('pinned_host'))
        if self._has_dumps:
            steps = range(idx_l + 1, idx_r + 1, self._write_interval)
            self._writer.submit(steps, frames)
        else:
            self._pending_trajectory = (idx_l, idx_r, frames)

    def run(self, steps,
            dump_interval: Optional[int] = None,
            dump_prefix: Optional[str] = None,
            dump_content='positions',
            dump_mode='overwrite'):
        '''
            Run for ``steps`` steps. Returns a trajectory dict, or ``None`` if
            trajectory frames stream to XYZ files. Preferred dump usage is
            ``dump_prefix='traj'`` with the default ``dump_content='positions'``.
            Use ``dump_content='all'`` or a subset of
            ``['position', 'velocity', 'centroid']`` to include velocities.
            Existing dump files are overwritten unless ``dump_mode='append'``
            is passed.
        '''
        steps = positive_count(steps, "steps")
        self.report_interval = positive_count(self.report_interval, "report_interval")
        self._initialize_run(
            steps, dump_interval=dump_interval, dump_prefix=dump_prefix, dump_content=dump_content,
            dump_mode=dump_mode,
        )
        run_compile_options = self._step_options(steps)
        self._jitted_nosample_steps, self._multiple_inner_step_fn = self._get_inner_step(run_compile_options)

        self._pending_trajectory = None
        self._writer = TrajectoryWriter(self._dumps if self._has_dumps else ())
        remaining_steps = steps
        self._active_run_steps = steps
        try:
            while remaining_steps > 0:

                # Reuse the dynamic integrator when only the chunk endpoint is needed.
                steps_to_report = self.report_interval - self.step % self.report_interval
                first_sample = (-self.step - 1) % self._write_interval if self._has_dumps else 0
                wide_chunk = min(steps_to_report, 100, remaining_steps)
                if self._has_dumps and not self._is_pimd and first_sample >= wide_chunk - 1:
                    next_chunk = wide_chunk
                else:
                    next_chunk = min(steps_to_report, self._step_chunk_size, remaining_steps)

                states = (self._state,
                          self._typed_nbrs if self._static_args['use_neighbor_list'] else None,
                          self._error_code,
                          self._neighbor_update_profile)
                sample = not self._has_dumps or first_sample < next_chunk
                frame_keys = tuple(sorted(self._dump_kinds)) if self._has_dumps else None
                pre_strided = (
                    self._has_dumps
                    and sample
                    and self._write_interval > 1
                    and first_sample == self._write_interval - 1
                    and next_chunk % self._write_interval == 0
                )
                boundary_only = self._has_dumps and first_sample == next_chunk - 1
                need_interior_samples = sample and not boundary_only
                if not need_interior_samples:
                    states_new = self._jitted_nosample_steps(states, np.int32(next_chunk))
                    traj = None
                else:
                    step_stride = self._write_interval if pre_strided else 1
                    states_new, traj = self._multiple_inner_step_fn(
                        states, next_chunk, True, frame_keys, step_stride
                    )
                self._record_pending() # Record the preceding accepted chunk while this one computes.
                state_new, typed_nbrs_new, error_code, profile, potential = states_new
                self._error_code |= int(error_code)

                if self._error_code & 16:
                    # The device returns a trial chunk. Never publish its frames or state on failure.
                    raise FloatingPointError(
                        f"Nonfinite positions or velocities in steps {self.step + 1}–{self.step + next_chunk}. "
                        f"Simulation retained the last accepted state at step {self.step}."
                    )

                if self._error_code not in (0, 4):
                    self._resolve_error_code()
                    continue

                self._cached_potential = potential
                self._state = state_new
                self._typed_nbrs = typed_nbrs_new
                self._neighbor_update_profile = profile
                self._error_code = 0 # A successful chunk clears the previous retry flag.
                self._nbr_sync_pending = True
                if boundary_only:
                    frame = self._trajectory_frame(state_new, self._current_box, frame_keys)
                    traj = jax.tree.map(lambda values: values[None], frame)
                if sample:
                    self._queue_trajectory(traj, next_chunk, pre_strided=pre_strided or boundary_only)
                del traj
                self.step += next_chunk
                remaining_steps -= next_chunk

                if self.step % self.report_interval == 0 or remaining_steps == 0:
                    need_nbr_sync = (
                        self._cached_potential is None
                        or bool(self._deviation_energy_fns)
                    )
                    if need_nbr_sync:
                        self._keep_nbr_or_lattice_up_to_date()
                    self._print_report()
        finally:
            self._active_run_steps = None
            try:
                self._record_pending()
            finally:
                self._pending_trajectory = None
                self._writer.close()
                self._writer = None

        self._print_run_profile(steps, time() - self._tic_of_this_run)
        if self._has_dumps:
            return None
        return self._trajectory

    def _print_run_profile(self, steps, elapsed_time):
        print_run_profile(steps, elapsed_time, self._natoms * self._n_bead, self._dt)

    def getPosition(self):
        '''
            Returns the current position (Å). Shape (N, 3); (P, N, 3) under PIMD.
        '''
        return np.array(self._state.position)

    def getCentroidPosition(self):
        '''
            Ring-polymer centroid position (Å), shape (N, 3); identical to
            getPosition() in classical MD. Beads are minimum-image-shifted
            onto a common periodic image before averaging.
        '''
        if self._is_pimd:
            return np.array(_pimd.centroid(self._state.position, self._current_box))
        return np.array(self._state.position)

    def setPosition(self, position, box=None):
        '''
            Set the position (Å). Shape (N, 3); optionally (P, N, 3) for PIMD.
            Box change is only allowed under NPT, via the 'box' argument.
        '''
        position = jnp.asarray(position, dtype=self._state.position.dtype)
        if not jnp.isfinite(position).all():
            raise ValueError("Position must be finite.")
        if self._is_pimd and position.ndim == 2:
            position = jnp.broadcast_to(position, self._state.position.shape)
        if position.shape != self._state.position.shape:
            raise ValueError("Position must have the same shape as the initial position, or you have to create a new Simulation instance.")
        if box is not None:
            if not "NPT" in self._routine:
                raise ValueError("Box can only be changed in NPT simulations.")
            box = jnp.array(box)
            if box.size == 1:
                box = box.item() * jnp.ones(3)
            if box.shape != self._current_box.shape:
                raise ValueError("Box must have the same shape as the initial box.")
            ref = self._state.reference_box.reshape(-1, 3)
            scale = (box.reshape(-1, 3)*ref).sum(0) / (ref**2).sum(0)
            box_position = jnp.stack([jnp.log(scale[g[0]]) for g in self._couple_axes])
            state = self._state.set(box_position=box_position)
            if not jnp.all(scale > 0) or not jnp.isfinite(box).all() or not jnp.allclose(state.box, box, rtol=1e-4, atol=1e-6):
                raise ValueError("Box must be finite and respect couple_axes with positive scales.")
            self._state = state
        self._cached_potential = None
        self._state = self._state.set(position=position)
        if box is not None:
            self._static_args = self._get_static_args(
                position, use_neighbor_list=self._static_args['use_neighbor_list'],
            )
            self._construct_nbr_and_nbr_fn()
            self._gen_fn()
        self._keep_nbr_or_lattice_up_to_date()
        if "NPT" in self._routine:
            pe, F, dUdV = self._jitted_energy_force_stress(
                self._state.position, self._current_box, self._nbrs_nm
            )
            self._state = self._state.set(force=F, dUdV=dUdV)
            self._cached_potential = pe
        elif self._is_pimd:
            pe, f_pimd = self._jitted_energy_and_force(
                self._state.position, self._current_box, self._nbrs_nm
            )
            self._state = self._state.set(force=f_pimd)
            self._cached_potential = pe
        else:
            pe, force = self._jitted_energy_and_force(
                self._state.position, self._current_box, self._nbrs_nm
            )
            self._state = self._state.set(force=force)
            self._cached_potential = pe

    def getVelocity(self):
        '''
            Returns the current velocity (Å/fs) of the atoms.
        '''
        return np.array(self._state.velocity)

    def setVelocity(self, velocity):
        '''
            Set the velocity (Å/fs). Shape (N, 3); optionally (P, N, 3) for PIMD.
        '''
        velocity = jnp.asarray(velocity, dtype=self._state.velocity.dtype)
        if self._is_pimd and velocity.ndim == 2:
            velocity = jnp.broadcast_to(velocity, self._state.velocity.shape)
        if velocity.shape != self._state.velocity.shape or not jnp.isfinite(velocity).all():
            raise ValueError("Velocity must be finite and match the simulation shape.")
        if self._mobile is not None:
            velocity = velocity * self._mobile[:, None]
        self._state = self._state.set(momentum=self._state.mass * velocity)

    def setRandomVelocity(self, temperature, remove_com_motion=True, seed=None):
        """
            Set velocities from a Maxwell-Boltzmann distribution at a given temperature (K).
        """
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("Temperature must be finite and nonnegative.")
        if seed is None:
            seed = np.random.randint(1, 1000000)
            if jax.process_count() > 1:
                from jax.experimental.multihost_utils import broadcast_one_to_all
                seed = int(broadcast_one_to_all(np.asarray(seed)))
        key = jax.random.PRNGKey(seed)
        kT = temperature * TEMP_UNIT_CONVERSION
        velocity = jax.random.normal(
            key, shape=self._state.velocity.shape, dtype=self._state.velocity.dtype,
        )
        velocity *= jnp.sqrt(kT * self._n_bead / self._state.mass)
        self.setVelocity(velocity)
        if remove_com_motion and self._can_remove_com:
            self.remove_com_motion()

    def getBox(self):
        '''
            Returns the current box size (Å).
        '''
        return np.array(self._current_box)

    def getEnergy(self):
        '''
            Returns the energy (eV) of the current state.
            Spring term excluded under PIMD.
        '''
        if self._cached_potential is not None:
            return float(self._cached_potential.item())
        if getattr(self, "_nbr_sync_pending", False):
            self._keep_nbr_or_lattice_up_to_date()
        pe, _ = self._jitted_energy_and_force(
            self._state.position,
            self._current_box,
            self._nbrs_nm,
        )
        self._cached_potential = pe
        return float(pe.item())

    def getForce(self):
        '''
            Returns the force (eV/Å) of the current state, shape (N, 3) or
            (P, N, 3) under PIMD. Spring term excluded under PIMD.
        '''
        # The accepted integrator state already stores physical bead forces.
        return np.asarray(self._state.force).copy()

    def getPressure(self):
        '''
            Returns the pressure (bar) of the current state.
        '''
        if getattr(self, "_nbr_sync_pending", False):
            self._keep_nbr_or_lattice_up_to_date()
        return float(self._jitted_pressure_fn(
            self._state,
            self._current_box,
            self._nbrs_nm,
        ).item())

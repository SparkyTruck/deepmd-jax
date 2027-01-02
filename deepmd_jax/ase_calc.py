"""ASE calculator for periodic DP, DP+MP and DPLR models."""

import jax
import jax.numpy as jnp
from functools import partial
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from flax.core import FrozenDict
from scipy.spatial import cKDTree

from . import acceleration, simulation_ops
from .data import compute_lattice_candidate
from .dpmodel import DPModel
from .utils import validate_species
from .utils import Neighbors, dplr_charges, get_p3mlr_fn, get_p3mlr_grid_size, load_model


def _cast_weights(variables, dtype):
    """Cast floating checkpoint leaves, leaving indices and logical flags unchanged."""
    def cast(value):
        if isinstance(value, float) or (hasattr(value, "dtype") and jnp.issubdtype(value.dtype, jnp.floating)):
            return jnp.asarray(value, dtype=dtype)
        return value

    return jax.tree.map(cast, variables)


def _typed_neighbors(positions, cell, type_count, radius, lattice, capacities):
    """Build a Verlet list from type-sorted Cartesian positions, in angstroms.

    A periodic infinity-norm search in scaled fractional coordinates bounds
    every image of a triclinic cell.
    """
    inverse = np.linalg.inv(cell)
    heights = 1.0 / np.linalg.norm(inverse, axis=0)
    fractional = positions @ inverse
    wrapped = np.mod((fractional % 1.0) * heights, heights)
    tree = cKDTree(wrapped, boxsize=heights)
    pairs = tree.query_pairs(radius, p=np.inf, output_type="ndarray")
    # The skin can reach across a tilted face even when the force cutoff cannot.
    if lattice["ortho"] or np.all(heights >= 2 * radius):
        delta = fractional[pairs[:, 0]] - fractional[pairs[:, 1]]
        distance = np.linalg.norm((delta - np.rint(delta)) @ cell, axis=1)
        pairs = pairs[distance <= radius]
    centers = np.concatenate((pairs[:, 0], pairs[:, 1]))
    targets = np.concatenate((pairs[:, 1], pairs[:, 0]))
    if len(lattice["lattice_cand"]) > 1:
        # The native graph handles periodic images of the central atom.
        centers = np.append(centers, np.arange(len(positions)))
        targets = np.append(targets, np.arange(len(positions)))

    offsets = np.cumsum([0, *type_count])
    rows = [[] for _ in type_count]
    widths = []
    for start, stop, capacity in zip(offsets, offsets[1:], capacities):
        valid = (targets >= start) & (targets < stop)
        center = centers[valid]
        relative = targets[valid] - start
        order = np.lexsort((relative, center))
        counts = np.bincount(center, minlength=len(positions))
        needed = int(counts.max())
        if needed > capacity:
            capacity = min(stop - start, int(np.ceil(needed * 1.2)))
        widths.append(capacity)
        column = np.full((len(positions), capacity), len(positions), dtype=np.int32)
        slots = np.arange(len(center)) - np.repeat(counts.cumsum() - counts, counts)
        column[center[order], slots] = relative[order]
        if lattice["lattice_max"] > 1:
            column = np.repeat(column, lattice["lattice_max"], axis=1)
        for row, block in zip(rows, np.split(column, offsets[1:-1])):
            row.append(jnp.asarray(block))
    return Neighbors(rows), tuple(widths)


class DPJaxCalculator(Calculator):
    """Evaluate periodic structures with a cached, skin-buffered neighbor list."""

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, model_path, type_idx=None, dtype=jnp.float32, **kwargs):
        """Load a checkpoint; ``neighbor_skin`` is the Verlet margin in angstroms.

        With element metadata, ``type_idx`` supplies atomic numbers (default:
        infer them from ASE atoms). Otherwise it supplies zero-based model type IDs.
        """
        self._use_cuda_ffi = bool(kwargs.pop("use_cuda_ffi", True))
        self._skin = float(kwargs.pop("neighbor_skin", 0.3))
        if not np.isfinite(self._skin) or self._skin < 0:
            raise ValueError("neighbor_skin must be finite and nonnegative")
        super().__init__(**kwargs)
        self.use_cache = False
        self._dtype = jnp.dtype(dtype)
        # Read with X64 enabled even for FP32 calculations: integer metadata must
        # survive deserialization, and only floating model leaves should be cast.
        with jax.enable_x64():
            self._model, variables = load_model(model_path)
            self._variables = _cast_weights(variables, self._dtype)
            config = self._model.params
            self._wc = None
            if config["type"] == "dplr":
                wc_model, wc_variables = config["dplr_wannier_model_and_variables"]
                self._wc = wc_model, _cast_weights(wc_variables, self._dtype)
                # The fused builder reads the nested pair from the model itself.
                self._model = self._model.clone(params=dict(config, dplr_wannier_model_and_variables=self._wc))
        self._models = [self._model]
        if self._wc is not None:
            self._models.append(self._wc[0])
        self._cutoff = max(model.params["rcut"] for model in self._models)
        self._chemical_types = config.get("chemical_types")
        self._fixed_types = None if type_idx is None else np.array(type_idx)
        self._type_idx = None
        self._reference_cell = None
        self._reference_positions = None
        self._neighbors = None
        self._graph_key = None
        self._pack_spatial_fn = None
        if self._fixed_types is not None:
            self._set_types(self._fixed_types)

    def _set_types(self, types):
        if types.ndim != 1 or not types.size or types.dtype.kind not in "iuf":
            raise ValueError("type_idx must supply one numeric type per atom")
        if not np.isfinite(types).all() or np.any(types < 0) or np.any(types != np.floor(types)):
            raise ValueError("Atom types must be finite nonnegative integers")
        if self._chemical_types is not None:
            lookup = {number: i for i, number in enumerate(self._chemical_types)}
            unknown = set(types) - lookup.keys()
            if unknown:
                raise ValueError(f"Atomic numbers {sorted(unknown)} not in chemical_types={self._chemical_types}")
            types = np.array([lookup[number] for number in types], dtype=int)
        ntypes = self._model.params["ntypes"]
        if np.any(types >= ntypes):
            raise ValueError("Expected one valid model type per atom")
        types = types.astype(np.intp, copy=False)
        for model in self._models:
            validate_species(model.params, types, self._chemical_types, ntypes)
        if not np.array_equal(self._type_idx, types):
            self._type_idx = types.copy()
            self._order = np.argsort(types, kind="stable")
            self._type_count = np.bincount(types, minlength=ntypes)
            # A padded column for an absent species is treated as a unit-distance
            # edge by the native descriptor, so its neighbor width must be zero.
            self._capacities = tuple(int(count > 0) for count in self._type_count)
            self._reference_cell = None
            self._pack_spatial_fn = None

    def _prepare(self, positions, cell):
        """Rebuild on skin expiry or cell changes; retrace only on layout changes."""
        changed = not np.array_equal(cell, self._reference_cell)
        if changed:
            lattice = compute_lattice_candidate(cell[None], self._cutoff, print_info=False)
            heights = 1.0 / np.linalg.norm(np.linalg.inv(cell), axis=0)
            use_list = jax.device_count() == 1 and np.any(heights > 2 * (self._cutoff + self._skin))
            # Legacy lattice providers can return arrays. Normalize before freezing
            # so both the graph key and JAX static metadata compare by value.
            candidates = tuple(tuple(map(int, vector)) for vector in lattice["lattice_cand"])
            layout = dict(lattice, lattice_cand=candidates, lattice_max=int(lattice["lattice_max"]),
                          ortho=bool(lattice["ortho"]), use_neighborlist=bool(use_list))
            self._static_args = FrozenDict(
                type_idx=tuple(map(int, self._type_idx)), lattice=layout, use_neighborlist=bool(use_list),
            )
        if self._static_args["use_neighborlist"]:
            if not changed:
                delta = positions - self._reference_positions
                if np.max(np.sum(delta * delta, axis=1)) <= (self._skin / 2) ** 2:
                    return
            self._neighbors, self._capacities = _typed_neighbors(
                positions[self._order], cell, self._type_count, self._cutoff + self._skin,
                self._static_args["lattice"], self._capacities,
            )
        else:
            if not changed:
                return
            self._neighbors = None

        config = self._model.params
        grid = None
        if self._wc is not None:
            grid = get_p3mlr_grid_size(cell, config["dplr_beta"], config["dplr_resolution"])
        lattice = self._static_args["lattice"]
        key = (
            self._static_args["type_idx"], lattice["lattice_cand"], lattice["lattice_max"], lattice["ortho"],
            self._static_args["use_neighborlist"], self._capacities, simulation_ops.is_orthorhombic_box(cell),
            None if grid is None else tuple(map(int, grid)),
        )
        if key != self._graph_key:
            self._energy_and_forces_fn = self._build_graph(cell, grid)
            self._graph_key = key
        if self._fused and self._neighbors is not None and self._neighbors.flat_idx is None:
            if self._pack_spatial_fn is None:
                ntypes = int(self._model.params["ntypes"])
                types_arr = self._type_idx
                self._pack_spatial_fn = jax.jit(
                    lambda idx_nm, pos, box_mat: simulation_ops.pack_spatial_neighbors_from_typed(
                        idx_nm, pos, box_mat, types_arr, ntypes,
                    ),
                    compiler_options=acceleration.md_compiler_options(one_shot=True),
                )
            flat_idx, spatial_perm, spatial_inv_perm = self._pack_spatial_fn(
                self._neighbors.idx_nm,
                jnp.asarray(positions, dtype=jnp.float32),
                jnp.asarray(cell, dtype=jnp.float32),
            )
            self._neighbors = self._neighbors._replace(
                flat_idx=flat_idx,
                spatial_perm=spatial_perm,
                spatial_inv_perm=spatial_inv_perm,
            )
        if self._neighbors is not None:
            self._neighbors = jax.device_put(self._neighbors)
        self._reference_cell = cell.copy()
        self._reference_positions = positions.copy()

    def _build_graph(self, cell, grid):
        """Differentiate the complete energy at fixed neighbor indices and mesh."""
        can_fuse = (
            self._neighbors is not None
            and len(self._static_args["lattice"]["lattice_cand"]) == 1
            and all(isinstance(model, DPModel) and not model.params.get("strict_bounds", False)
                    for model in self._models)
            and (self._wc is None or "fitting_net_0" in self._wc[1]["params"])
        )
        use_cuda_ffi = self._use_cuda_ffi and self._dtype == jnp.float32
        plans = [
            acceleration.select_submodel_plan(
                "auto", model.params, type_counts=self._type_count, capacities=self._capacities,
                dtype=self._dtype, can_fuse=can_fuse, use_cuda_ffi=use_cuda_ffi,
            )
            for model in self._models
        ]
        self._fused = all(plan.layout == "fused" for plan in plans)
        if self._fused:
            energy_fn = simulation_ops.build_fast_potential_fn(
                self._model, self._variables, self._type_idx, cell,
                use_cuda_ffi=any(plan.use_cuda_ffi for plan in plans),
                sr_plan=plans[0], wc_plan=plans[-1] if self._wc is not None else None,
            )
        else:
            energy_fn = self._native_energy(cell, grid)

        @partial(jax.jit, compiler_options=acceleration.md_compiler_options(one_shot=True))
        def evaluate(coords, box, neighbors):
            energy, (grad, cell_grad) = jax.value_and_grad(energy_fn, argnums=(0, 1))(coords, box, neighbors)
            # Row-vector convention: strain acts on positions and lattice vectors.
            derivative = coords.T @ grad + box.T @ cell_grad
            stress = (derivative + derivative.T) / (2 * jnp.abs(jnp.linalg.det(box)))
            voigt = stress.reshape(-1)[jnp.array([0, 4, 8, 5, 2, 1])]
            return energy, -grad, voigt.astype(coords.dtype)

        return evaluate

    def _native_energy(self, cell, grid):
        """Compose short-range and long-range terms for non-fused environments."""
        static = self._static_args
        if self._wc is not None:
            config = self._model.params
            wc_model, wc_variables = self._wc
            selected = wc_model.params["nsel"]
            atomic_charges, center_charges = dplr_charges(
                self._type_idx, config["dplr_q_atoms"], config["dplr_q_wc"], selected, config["ntypes"],
            )
            charges = np.concatenate((atomic_charges, center_charges))
            has_centers = bool(center_charges.size)
            mesh_energy = get_p3mlr_fn(cell, config["dplr_beta"], M=grid)

        def energy(coords, box, neighbors):
            short = self._model.energy(self._variables, coords, box, static, neighbors)
            if self._wc is None:
                return short
            # A valid structure can contain no atoms of the Wannier-selected species.
            sites = coords
            if has_centers:
                centers = wc_model.wc_predict(wc_variables, coords, box, static, neighbors)
                sites = jnp.concatenate((coords, centers))
            return short + mesh_energy(sites, jnp.asarray(charges, dtype=coords.dtype), box)

        return energy

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        """Evaluate energy (eV), forces (eV/angstrom) and ASE Voigt stress (eV/angstrom³)."""
        super().calculate(atoms, properties, system_changes)
        if self._fixed_types is None:
            if self._chemical_types is None:
                raise ValueError("type_idx is required for a checkpoint without chemical_types")
            self._set_types(self.atoms.numbers)
        positions = self.atoms.get_positions()
        if len(positions) != len(self._type_idx):
            raise ValueError("type_idx length does not match atom count")
        cell = np.asarray(self.atoms.get_cell())
        volume = abs(np.linalg.det(cell))
        if not np.all(self.atoms.pbc) or not np.isfinite(volume) or volume <= 0:
            raise ValueError("DPJaxCalculator requires three periodic axes and a nonsingular cell.")
        # The fused table builder and native scalar constants follow JAX's
        # precision context. Scope it to this calculator, not the caller.
        with jax.enable_x64(self._dtype == jnp.float64):
            self._prepare(positions, cell)
            energy, forces, stress = self._energy_and_forces_fn(
                jnp.asarray(positions, self._dtype), jnp.asarray(cell, self._dtype), self._neighbors,
            )
        # ASE requests free_energy for force-consistent finite differences. A
        # static Deep Potential has no separate electronic free-energy term.
        energy = float(energy)
        self.results = {"energy": energy, "free_energy": energy,
                        "forces": np.asarray(forces), "stress": np.asarray(stress)}

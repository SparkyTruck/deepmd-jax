"""ASE Calculator interface to deepmd-jax models.

Split out of md.py. Importing this module pulls in ASE; keep it out
of the training path.
"""
import jax
import jax.numpy as jnp
import numpy as np
import flax.linen as nn
from jax.sharding import PartitionSpec as PSpec
from ase.calculators.calculator import Calculator, all_changes

from .data import compute_lattice_candidate
from .utils import load_model


class DPJaxCalculator(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self,
            model_path,
            type_idx = None,
            dtype=jnp.float32,
            **kwargs):

        super().__init__(**kwargs)
        self.use_cache = False
        self._dtype = dtype

        self._model, self._variables = load_model(model_path)
        self._static_args = None

        type_idx_np = np.array(type_idx).astype(int)
        ct = self._model.params.get('chemical_types')
        if ct is not None:
            unknown = set(type_idx_np.tolist()) - set(ct)
            if unknown:
                raise ValueError('Atomic numbers %s in type_idx are not in model.params["chemical_types"]=%s'
                                 % (sorted(unknown), ct))
            z_to_idx = {z: i for i, z in enumerate(ct)}
            type_idx_np = np.array([z_to_idx[z] for z in type_idx_np], dtype=int)
        self._type_idx = type_idx_np
        type_count = np.bincount(self._type_idx)
        self._type_count = np.pad(type_count, (0, self._model.params['ntypes'] - len(type_count)))

        self._energy_and_forces_fn = self._get_energy_and_forces_fn()
        print("# Initializing the DPJaxCalculator")

    def _get_energy_and_forces_fn(self, model_and_variables=None):
        if model_and_variables is None:
            model_and_variables = (self._model, self._variables)
        model, variables = model_and_variables
        if model.params['type'] == 'dplr':
            raise NotImplementedError("DPLR model not implemented in the ASE calculator yet.")

        def e_and_f_and_s(coords, box, static_args):
            # Ensure coord and box is replicated on all devices
            if len(jax.devices()) > 1:
                coords = jax.lax.with_sharding_constraint(coords, PSpec())
                box = jax.lax.with_sharding_constraint(box, PSpec())
            e, f, v_33 = model.energy_force_virial(variables, coords, box, static_args)
            stress = -v_33.reshape(9)[jnp.array([0,4,8,5,2,1])] / jnp.abs(jnp.linalg.det(box))
            return e, f, stress.astype(self._dtype)

        return jax.jit(e_and_f_and_s, static_argnames=('static_args',))


    def _get_static_args(self, position):
        '''
            Returns a FrozenDict of the complete set of static arguments for jit compilation.
        '''
        box = self._current_box
        lattice_args = compute_lattice_candidate(box[None], self._model.params['rcut'], print_info=False)
        static_args = nn.FrozenDict({'type_idx':tuple(self._type_idx), 'lattice':lattice_args, 'use_neighbor_list':False})
        return static_args

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):

        if atoms is not None:
            self.atoms = atoms.copy()

        cell = np.asarray(self.atoms.get_cell(complete=True))  # Use complete=True for (3,3)
        box = jnp.array(cell, dtype=self._dtype)
        self._current_box = box

        # Get positions and cell from ASE
        pos = self.atoms.get_positions()  # (N,3), in Å
        self._natoms = pos.shape[0]
        coords = jnp.array(pos, dtype=self._dtype)

        static_args = self._get_static_args(coords)
        if self._static_args != static_args:
            print('# Lattice vectors for neighbor images: Max %d out of %d candidates.' % (static_args['lattice']['lattice_max'], len(static_args['lattice']['lattice_cand'])))
        self._static_args = static_args

        E, F, S = self._energy_and_forces_fn(
            coords,
            box,
            static_args,
            )

        # Convert JAX arrays to numpy
        self.results["energy"] = float(E)
        self.results["forces"] = np.asarray(F)
        self.results["stress"] = np.asarray(S)

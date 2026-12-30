"""Path-integral (ring-polymer) molecular dynamics support.

Provides a BAOAB Langevin integrator that mirrors ``jax_md.simulate.nvt_langevin``
but operates on ring-polymer states shaped ``(P, N, 3)`` and replaces the O step
with the PILE-L thermostat (Langevin on normal-mode momenta).

The NVT integrator propagates the free ring-polymer Hamiltonian exactly in
normal modes and applies physical-force kicks around it. The NPT integrator
applies the same exact propagation to the internal ring-polymer modes while the
centroid follows the Parrinello-Rahman barostat flow.
"""

import jax
from jax import vmap
from jax.sharding import PartitionSpec as PSpec
import jax.numpy as jnp
import numpy as np
import jax_md
import flax.linen as nn
from jax_md import simulate
from functools import partial
from .routine import force_stress as _force_stress
from .utils import Neighbors, MPOrder, neighbor_data, neighbor_order, _map_atoms

HBAR = 6.582119569e-16 * 1e15  # reduced Planck's constant, eV*fs

def pack_neighbors(nbrs_nm, counts, use_mp):
    '''Pack independent frames by type, padding once per type, on neighbor rebuilds.'''
    K = jax.device_count()
    indices = neighbor_data(nbrs_nm).idx_nm
    P = indices[0][0].shape[0]
    padded = [-(-P*n//K)*K for n in counts]
    packed = []
    for i,ni in enumerate(counts):
        row = []
        for j,nj in enumerate(counts):
            n = indices[i][j][:,:ni]
            n = jnp.where(n<0,n+indices[j][j].shape[1],n)
            M = padded[j]
            n = jnp.where((n>=0)&(n<nj),n+jnp.arange(P)[:,None,None]*nj,M).reshape(P*ni,n.shape[-1])
            row.append(jnp.pad(n,((0,-len(n)%K),(0,0)),constant_values=M))
        packed.append(row)
    def order(n,M):
        return _map_atoms(lambda n:neighbor_order(n,M,K),K,PSpec('atom'),MPOrder(PSpec('atom'),PSpec()))(n)
    return Neighbors(packed,[[order(n,padded[j]) for j,n in enumerate(row)] for row in packed] if use_mp else None)

def mean_bead_potential(potential, positions, box, neighbors, batch_size):
    """Average independent single-bead energies with bounded reverse-mode memory.

    Each neighbor leaf has a leading bead axis. The single-bead potential
    expects a singleton coordinate axis. Keep the common box differentiable
    for the centroid-virial estimator.
    """
    def evaluate(inputs):
        position, bead_neighbors = inputs
        return potential(position[None], box, bead_neighbors)

    inputs = positions, neighbors
    if batch_size > 1 and batch_size >= len(positions):
        energies = jax.vmap(evaluate)(inputs)
    else:
        # Rematerialize bead activations during the reverse pass. A scalar
        # map must use None: even batch_size=1 introduces a vmap over FFI.
        chunk = None if batch_size == 1 else batch_size
        energies = jax.lax.map(jax.checkpoint(evaluate), inputs, batch_size=chunk)
    return energies.mean()


def apply_graphs(model, variables, coord_PN3, box_33, static_args, nbrs_nm):
    '''Evaluate independent graphs; average energies or restore atomic outputs.'''
    P = len(coord_PN3)
    if nbrs_nm is None:
        pred = vmap(lambda q:model.apply(variables,q,box_33,static_args)[0])(coord_PN3)
    else:
        static = nn.FrozenDict(dict(static_args,type_idx=tuple(np.tile(static_args['type_idx'],P)),use_neighborlist=jax.device_count()==1))
        pred = model.apply(variables,coord_PN3.reshape(-1,3),box_33,static,nbrs_nm)[0]
        if model.params['atomic']:pred = pred.reshape((P,-1)+pred.shape[1:])
    return pred if model.params['atomic'] else pred.sum()/P

def stack_typed_nbrs_per_bead(typed_nbr_fn, real_pos_PN3, box, n_bead, *, minimum_knbr=None):
    '''Build one stacked TypedNeighborList covering all P beads.

    Allocates each bead with a shared knbr (the per-bead max), then uses
    `update` for replicas 1..P-1 so all replicas share `allocate`'s closures
    and the resulting pytrees can be stacked along a leading P axis.
    '''
    # Suppress per-bead "Neighborlist allocated" log lines; print one summary
    # below once the shared capacity is fixed.
    import builtins
    _orig_print = builtins.print
    builtins.print = lambda *a, **k: None
    try:
        knbr_shared = typed_nbr_fn.allocate(real_pos_PN3[0], box=box).knbr
        for k in range(1,n_bead):
            knbr_shared = np.maximum(knbr_shared,typed_nbr_fn.allocate(real_pos_PN3[k],box=box).knbr).astype(int).tolist()
    finally:
        builtins.print = _orig_print
    if minimum_knbr is not None:
        knbr_shared = np.maximum(knbr_shared, minimum_knbr).astype(int).tolist()
    nbrs_0 = typed_nbr_fn.allocate(real_pos_PN3[0], box=box,
                                   knbr_override=knbr_shared)
    per_bead = [nbrs_0] + [
        typed_nbr_fn.update(real_pos_PN3[k], nbrs_0, box=box)
        for k in range(1, n_bead)
    ]
    return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *per_bead)


def energy_force_stress(energy_fn, R, box, membership, **kwargs):
    """Return mean potential, physical bead forces and centroid strain in one reverse pass."""
    n_bead = R.shape[0]

    def physical_energy(position, strain):
        scale = 1.0 + membership @ strain
        mean_energy = energy_fn(position, box=box, perturbation=scale, **kwargs)
        # Differentiate the sum over beads; return the unscaled mean to the energy cache.
        return n_bead * mean_energy, mean_energy

    zero = jnp.zeros(membership.shape[1], dtype=R.dtype)
    (_, potential), (gradient, virial) = jax.value_and_grad(
        physical_energy, argnums=(0, 1), has_aux=True,
    )(R, zero)
    force = -gradient
    return potential, force, _centroid_strain(R, box, membership, force, virial)


def _centroid_strain(position, box, membership, force, virial):
    """Remove internal bead motion from the total strain derivative."""
    unwrapped = unwrap_across_beads(position, box)
    internal = unwrapped - unwrapped.mean(axis=0, keepdims=True)
    internal_virial = jnp.sum(internal * force, axis=(0, 1))
    return (virial + membership.T @ internal_virial) / position.shape[0]


def force_stress(energy_fn, R, box, membership, **kwargs):
    """Use the original gradient-only graph for integrator kicks."""
    force, virial = _force_stress(
        lambda pos, **kw: R.shape[0] * energy_fn(pos, **kw), R, box, membership, **kwargs,
    )
    return force, _centroid_strain(R, box, membership, force, virial)


def normal_mode_transform(n_bead, kT):
    """Normal-mode frequencies and orthogonal transform for a ring polymer.

    Returns
    -------
    freqs : np.ndarray, shape ``(P,)``
        Normal-mode angular frequencies in fs^-1. ``freqs[0]`` is 0 (centroid).
    C : np.ndarray, shape ``(P, P)``
        Real orthogonal matrix mapping normal-mode to primitive coordinates:
        ``R_primitive = C @ R_nm``; inversely ``R_nm = C.T @ R_primitive``.
    """
    ring_poly_freq = n_bead * kT / HBAR
    A = (2 * np.eye(n_bead)
         - np.roll(np.eye(n_bead), 1, axis=0)
         - np.roll(np.eye(n_bead), -1, axis=0))
    eva, eve = np.linalg.eigh(A)
    order = np.argsort(eva)
    eva = eva[order]
    eve = eve[:, order]
    if n_bead >= 2:
        eva[0] = 0.0  # clean numerical noise on the centroid eigenvalue
    freqs = ring_poly_freq * np.sqrt(np.maximum(eva, 0.0))
    return freqs, eve


@jax_md.dataclasses.dataclass
class PIMDLangevinState:
    """State for BAOAB Langevin PIMD with PILE-L thermostat.

    Attributes
    ----------
    position, momentum, force : ``(P, N, 3)`` arrays.
    mass : ``(N, 1)`` array (canonicalized from a ``(N,)`` input).
    rng : PRNG key.
    thermostat_work : scalar; cumulative work done by the PILE-L thermostat
        (sum of ``KE_after_O - KE_before_O`` across O steps). Subtracting this
        from the ring-polymer Hamiltonian yields a quantity conserved up to
        BA-step discretization error — the Langevin analogue of the NVE
        invariant.
    """
    position: jnp.ndarray
    momentum: jnp.ndarray
    force: jnp.ndarray
    mass: jnp.ndarray
    rng: jnp.ndarray
    thermostat_work: jnp.ndarray

    @property
    def velocity(self):
        return self.momentum / self.mass


def initial_pimd_momentum(R, mass, kT, key):
    """Maxwell-Boltzmann sample at the ring-polymer temperature P·kT.
       R: (P, N, 3); mass: (N, 1)."""
    n_bead = R.shape[0]
    return jnp.sqrt(mass * kT * n_bead) * jax.random.normal(
        key, R.shape, dtype=R.dtype)


def spring_energy(R, mass, box, omega_P):
    """Ring-polymer spring energy in real coords:
        E = 0.5 * m * omega_P^2 * sum_α (R_α - R_{α-1})^2.
    R    : (P, N, 3); mass: (N, 1); box: (3,) or (3, 3); omega_P: scalar (fs^-1).
    """
    R_uw = unwrap_across_beads(R, box)
    dR = R_uw - jnp.roll(R_uw, 1, axis=0)
    return 0.5 * omega_P ** 2 * jnp.sum(mass * (dR ** 2))


def _pile_l_stochastic_step(state, dt, kT, gamma_P, nm_trans):
    """O step in the normal-mode basis.

    gamma_P : ``(P,)`` per-mode friction.
    nm_trans : ``(P, P)`` orthogonal transform ``C``.
    """
    n_bead = state.position.shape[0]
    P_old = state.momentum
    P_nm = jnp.tensordot(nm_trans.T, P_old, axes=(1, 0))             # (P, N, 3)
    c1 = jnp.exp(-gamma_P * dt)[:, None, None]                       # (P, 1, 1)
    c2 = jnp.sqrt(jnp.maximum(kT * n_bead * (1.0 - c1**2), 0.0))     # (P, 1, 1)
    key, split = jax.random.split(state.rng)
    noise = jax.random.normal(split, shape=P_nm.shape, dtype=P_nm.dtype)
    P_nm = c1 * P_nm + c2 * jnp.sqrt(state.mass) * noise
    momentum = jnp.tensordot(nm_trans, P_nm, axes=(1, 0))
    delta_KE = 0.5 * jnp.sum((momentum ** 2 - P_old ** 2) / state.mass)
    return state.set(
        momentum=momentum, rng=key,
        thermostat_work=state.thermostat_work + delta_KE,
    )


def nvt_langevin_pimd(
    energy_fn,
    shift_fn,
    dt,
    kT,
    box,
    gamma_P,
    nm_trans,
    nm_freqs,
    **sim_kwargs,
):
    """BAOAB Langevin integrator for PIMD with a PILE-L thermostat.

    Uses physical-force BAOAB kicks with exact normal-mode propagation of the
    free ring-polymer Hamiltonian. The caller passes the bead-averaged physical
    potential only.

    Args
    ----
    energy_fn : callable
        ``energy_fn(R, **kwargs) -> scalar`` with ``R`` of shape ``(P, N, 3)``;
        the bead-averaged physical potential; the spring is handled
        analytically in normal modes.
    shift_fn : callable
        Accepted for the common routine-constructor interface; NVT exact
        propagation does not call it.
    dt : float, time step in fs.
    kT : float, temperature (eV).
    box : jnp.ndarray, the fixed simulation cell, used to unwrap beads consistently.
    gamma_P : jnp.ndarray, shape ``(P,)``
        Per-normal-mode friction coefficient in fs^-1.
    nm_trans : jnp.ndarray, shape ``(P, P)``
        Orthogonal transform ``C`` (primitive <- normal-mode).
    nm_freqs : jnp.ndarray, shape ``(P,)``
        Ring-polymer normal-mode angular frequencies in fs^-1.
    """
    n_bead = nm_trans.shape[0]
    nm_freqs = jnp.asarray(nm_freqs)

    def physical_energy_fn(R, **kwargs):
        kwargs.pop('box', None)
        return n_bead * energy_fn(R, box=box, **kwargs)

    def physical_force_fn(R, **kwargs):
        return -jax.grad(physical_energy_fn)(R, **kwargs)

    def exact_free_ring_step(state, step_dt):
        R = unwrap_across_beads(state.position, box)
        P = state.momentum
        Q_nm = jnp.tensordot(nm_trans.T, R, axes=(1, 0))
        P_nm = jnp.tensordot(nm_trans.T, P, axes=(1, 0))
        w = nm_freqs.astype(R.dtype)[:, None, None]
        angle = w * step_dt
        cos = jnp.cos(angle)
        sin = jnp.sin(angle)
        safe_w = jnp.where(w == 0, 1.0, w)
        Q_cent = Q_nm[0:1] + step_dt * P_nm[0:1] / state.mass
        P_cent = P_nm[0:1]
        Q_int = Q_nm[1:] * cos[1:] + P_nm[1:] * sin[1:] / (state.mass * safe_w[1:])
        P_int = P_nm[1:] * cos[1:] - state.mass * safe_w[1:] * Q_nm[1:] * sin[1:]
        Q_new = jnp.concatenate([Q_cent, Q_int], axis=0)
        P_new = jnp.concatenate([P_cent, P_int], axis=0)
        return state.set(
            position=jnp.tensordot(nm_trans, Q_new, axes=(1, 0)),
            momentum=jnp.tensordot(nm_trans, P_new, axes=(1, 0)),
        )

    @jax.jit
    def init_fn(key, R, mass=jnp.float32(1.0), **kwargs):
        _kT = kwargs.pop('kT', kT)
        key, split = jax.random.split(key)
        state = PIMDLangevinState(
            position=R, momentum=None, force=None, mass=mass, rng=key,
            thermostat_work=jnp.zeros((), dtype=R.dtype),
        )
        state = simulate.canonicalize_mass(state)
        state = state.set(force=physical_force_fn(R, **kwargs))
        return state.set(momentum=initial_pimd_momentum(R, state.mass, _kT, split))

    @jax.jit
    def step_fn(state, **kwargs):
        _dt = kwargs.pop('dt', dt)
        _kT = kwargs.pop('kT', kT)
        dt_2 = _dt / 2

        state = simulate.momentum_step(state, dt_2)
        state = exact_free_ring_step(state, dt_2)
        state = _pile_l_stochastic_step(state, _dt, _kT, gamma_P, nm_trans)
        state = exact_free_ring_step(state, dt_2)
        state = state.set(force=physical_force_fn(state.position, **kwargs))
        state = simulate.momentum_step(state, dt_2)
        return state

    return init_fn, step_fn


def unwrap_across_beads(coord, box):
    """Minimum-image-shift every bead onto the same periodic image as bead 0.
        coord : jnp.ndarray, shape ``(P, N, 3)``
        box : jnp.ndarray, shape ``(3,)`` or ``(3, 3)``
    Returns
        coord_consistent : jnp.ndarray, shape ``(P, N, 3)``
    """
    ref = coord[0:1]                          # (1, N, 3)
    delta = coord - ref
    if box.size == 3:                         # orthorhombic (3,)
        box_vec = box.reshape(3)
        delta = delta - box_vec * jnp.round(delta / box_vec)
    else:                                     # general (3, 3)
        inv_box = jnp.linalg.inv(box)
        frac = delta @ inv_box
        frac = frac - jnp.round(frac)
        delta = frac @ box
    return ref + delta


def unwrap_step_position(previous_position, current_position, box):
    """Put ``current_position`` on the nearest periodic image to ``previous_position``."""
    if box.size == 3:
        return (previous_position
                + (current_position - previous_position + box / 2) % box
                - box / 2)
    delta_frac = (current_position - previous_position) @ jnp.linalg.inv(box)
    return previous_position + (delta_frac - jnp.round(delta_frac)) @ box


def centroid(coord, box):
    """Ring-polymer centroid with correct handling of periodic wrapping.

    Equivalent to ``unwrap_across_beads(coord, box).mean(axis=0)`` — included as
    a top-level helper so users can lift a trajectory back to centroid space
    without reimplementing the unwrap.
    """
    return unwrap_across_beads(coord, box).mean(axis=0)


# -----------------------------------------------------------------------------
# NPT-PIMD: Parrinello-Rahman on the centroid mode + Langevin barostat.
# -----------------------------------------------------------------------------


@jax_md.dataclasses.dataclass
class PIMDNPTLangevinState:
    """State for BAOAB Langevin PIMD with PILE-L thermostat and a Langevin barostat.

    Position/momentum/force are ``(P, N, 3)``; box DOF is ``(G,)`` per couple-axes
    group. ``dUdV`` here is the bead-averaged ``dU/d_eps`` centroid-virial
    strain derivative of the user-supplied potential only; the spring term is
    independent of the cell in real coords and never enters the barostat.
    """
    position: jnp.ndarray
    momentum: jnp.ndarray
    force: jnp.ndarray
    mass: jnp.ndarray

    reference_box: jnp.ndarray

    box_position: jnp.ndarray
    box_momentum: jnp.ndarray
    box_mass: jnp.ndarray

    dUdV: jnp.ndarray
    group_ids: jnp.ndarray
    rng: jnp.ndarray

    thermostat_work: jnp.ndarray
    box_thermostat_work: jnp.ndarray

    @property
    def velocity(self):
        return self.momentum / self.mass

    @property
    def box(self):
        scales_g = jnp.exp(self.box_position)
        safe = jnp.maximum(self.group_ids, 0)
        per_axis = jnp.where(self.group_ids >= 0, scales_g[safe], 1.)
        return self.reference_box * per_axis


def _sinhx_x(x):
    return (1 + x ** 2 / 6 + x ** 4 / 120 + x ** 6 / 5040
            + x ** 8 / 362_880 + x ** 10 / 39_916_800)


def npt_langevin_pimd(
    energy_fn,
    shift_fn,
    dt,
    *,
    pressure,
    kT,
    gamma_P,
    gamma_box,
    nm_trans,
    nm_freqs,
    membership,
    n_per_group,
    group_ids,
    tau_p,
):
    """BAOAB Langevin integrator for NPT path-integral MD.

    Centroid mode follows Parrinello-Rahman; internal modes are propagated
    exactly in normal modes. The Langevin barostat couples only to the centroid.
    The caller passes the bead-averaged physical potential only.

    In real coords the spring depends only on bead positions (not the cell),
    so it never enters dU/dV. The potential virial is the centroid-virial
    derivative: the centroid and box are strained together, while bead
    displacements from the centroid are held fixed.
    """
    f32 = jnp.float32
    dt = f32(dt)
    dt_2 = f32(dt / 2)
    n_bead = nm_trans.shape[0]
    nm_freqs = jnp.asarray(nm_freqs)
    G = n_per_group.shape[0]
    membership = jnp.asarray(membership)
    n_per_group = jnp.asarray(n_per_group, dtype=f32)
    group_ids = jnp.asarray(group_ids)

    force_stress_fn = partial(force_stress, energy_fn, membership=membership)

    def _box_and_vol(R_b, ref_box):
        scales_g = jnp.exp(R_b)
        per_axis = membership @ scales_g + (1.0 - membership.sum(axis=1))
        box = ref_box * per_axis
        V = jnp.linalg.det(box) if box.ndim == 2 else jnp.prod(box)
        return box, V

    def _per_axis_rate(vel_b, N_f):
        vel_b_per_axis = membership @ vel_b
        tr_vel_b = jnp.sum(n_per_group * vel_b)
        return vel_b_per_axis + tr_vel_b / N_f

    def box_force_cv(V, dUdV, P_centroid, mass, P_target, N_f):
        """Box-momentum driver."""
        KE2_axis = jnp.sum(P_centroid ** 2 / mass, axis=0)            # (3,)
        KE2_group = membership.T @ KE2_axis                            # (G,)
        KE2_total = jnp.sum(KE2_axis)
        return (KE2_group + (n_per_group / N_f) * KE2_total
                - dUdV - P_target * V * n_per_group)

    def exp_iL2_pimd(P, F, vel_b, N_f):
        """Half-step momentum update with PR rescale on centroid mode only."""
        rate = _per_axis_rate(vel_b, N_f)
        x = rate * dt_2
        x_2 = x / 2
        sinh_factor = _sinhx_x(x_2)
        P_c = P.mean(axis=0)
        F_c = F.mean(axis=0)
        # Centroid: classical exp_iL2.
        P_c_new = P_c * jnp.exp(-x) + dt_2 * F_c * sinh_factor * jnp.exp(-x_2)
        # Internal modes: simple B kick.
        P_int_new = (P - P_c[None]) + dt_2 * (F - F_c[None])
        return P_c_new[None] + P_int_new

    def exp_iL1_centroid_pimd(box, R, vel, vel_b, dt_step, **kwargs):
        """Centroid PR drift only; internal modes are handled separately."""
        vel_b_per_axis = membership @ vel_b
        x = vel_b_per_axis * dt_step
        x_2 = x / 2
        sinh_factor = _sinhx_x(x_2)
        R_c = unwrap_across_beads(R, box).mean(axis=0)
        vel_c = vel.mean(axis=0)
        dR_c = (R_c * (jnp.exp(x) - 1)
                + dt_step * vel_c * jnp.exp(x_2) * sinh_factor)
        return shift_fn(R, dR_c[None], box=box, **kwargs)

    def exact_internal_ring_step(R, P, mass, box, step_dt):
        """Exact free propagation of non-centroid ring-polymer modes."""
        R_uw = unwrap_across_beads(R, box)
        Q_nm = jnp.tensordot(nm_trans.T, R_uw, axes=(1, 0))
        P_nm = jnp.tensordot(nm_trans.T, P, axes=(1, 0))
        w = nm_freqs.astype(R.dtype)[:, None, None]
        angle = w * step_dt
        cos = jnp.cos(angle)
        sin = jnp.sin(angle)
        safe_w = jnp.where(w == 0, 1.0, w)
        Q_int = Q_nm[1:] * cos[1:] + P_nm[1:] * sin[1:] / (mass * safe_w[1:])
        P_int = P_nm[1:] * cos[1:] - mass * safe_w[1:] * Q_nm[1:] * sin[1:]
        Q_new = jnp.concatenate([Q_nm[0:1], Q_int], axis=0)
        P_new = jnp.concatenate([P_nm[0:1], P_int], axis=0)
        return (jnp.tensordot(nm_trans, Q_new, axes=(1, 0)),
                jnp.tensordot(nm_trans, P_new, axes=(1, 0)))

    def init_fn(key, R, box, mass=f32(1.0), **kwargs):
        N = R.shape[1]
        dim = R.shape[2]
        _kT = kwargs.get('kT', kT)

        if jnp.isscalar(box) or box.ndim == 0:
            box = jnp.eye(dim) * box

        box_position = jnp.zeros(G, dtype=R.dtype)
        box_momentum = jnp.zeros(G, dtype=R.dtype)
        box_mass = jnp.asarray(n_per_group * (N + 1) * _kT * tau_p ** 2,
                               dtype=R.dtype)

        key, split = jax.random.split(key)
        state = PIMDNPTLangevinState(
            position=R, momentum=None, force=None, mass=mass,
            reference_box=box,
            box_position=box_position, box_momentum=box_momentum, box_mass=box_mass,
            dUdV=None, group_ids=group_ids, rng=key,
            thermostat_work=jnp.zeros((), dtype=R.dtype),
            box_thermostat_work=jnp.zeros((), dtype=R.dtype),
        )
        state = simulate.canonicalize_mass(state)
        F, dUdV = force_stress_fn(
            R, box, **{k: v for k, v in kwargs.items() if k != 'kT'})
        state = state.set(force=F, dUdV=dUdV)
        return state.set(momentum=initial_pimd_momentum(R, state.mass, _kT, split))

    @jax.jit
    def step_fn(state, **kwargs):
        _kT = kwargs.pop('kT', kT)
        _P_target = kwargs.pop('pressure', pressure)

        R, P, M, F = state.position, state.momentum, state.mass, state.force
        R_b, P_b, M_b = state.box_position, state.box_momentum, state.box_mass
        ref_box = state.reference_box
        dUdV = state.dUdV

        N = R.shape[1]
        dim = R.shape[2]
        N_f = f32(dim * N)

        # 1. Half barostat kick.
        _, vol = _box_and_vol(R_b, ref_box)
        G_e = box_force_cv(vol, dUdV, P.mean(axis=0), M, _P_target, N_f)
        P_b = P_b + dt_2 * G_e

        # 2. Half momentum kick (B with PR on centroid).
        P = exp_iL2_pimd(P, F, P_b / M_b, N_f)

        # 3. Half box-position + half position drift (A).
        R_b = R_b + dt_2 * P_b / M_b
        box, _ = _box_and_vol(R_b, ref_box)
        R = exp_iL1_centroid_pimd(box, R, P / M, P_b / M_b, dt_2, **kwargs)
        R, P = exact_internal_ring_step(R, P, M, box, dt_2)

        # 4. O step: PILE-L on bead momenta + Langevin on box momentum.
        rng = state.rng
        rng, sub1, sub2 = jax.random.split(rng, 3)
        # PILE-L:
        P_old = P
        P_nm = jnp.tensordot(nm_trans.T, P, axes=(1, 0))
        c1 = jnp.exp(-gamma_P * dt)[:, None, None]
        c2 = jnp.sqrt(jnp.maximum(_kT * n_bead * (1.0 - c1**2), 0.0))
        noise = jax.random.normal(sub1, shape=P_nm.shape, dtype=P_nm.dtype)
        P_nm = c1 * P_nm + c2 * jnp.sqrt(M) * noise
        P = jnp.tensordot(nm_trans, P_nm, axes=(1, 0))
        delta_KE = 0.5 * jnp.sum((P ** 2 - P_old ** 2) / M)
        # Langevin barostat:
        P_b_old = P_b
        c1_b = jnp.exp(-gamma_box * dt)
        c2_b = jnp.sqrt(jnp.maximum(_kT * (1.0 - c1_b**2), 0.0))
        noise_b = jax.random.normal(sub2, shape=P_b.shape, dtype=P_b.dtype)
        P_b = c1_b * P_b + c2_b * jnp.sqrt(M_b) * noise_b
        delta_KE_box = 0.5 * jnp.sum((P_b ** 2 - P_b_old ** 2) / M_b)

        # 5. Half box-position + half position drift (A).
        R_b = R_b + dt_2 * P_b / M_b
        box, vol = _box_and_vol(R_b, ref_box)
        R = exp_iL1_centroid_pimd(box, R, P / M, P_b / M_b, dt_2, **kwargs)
        R, P = exact_internal_ring_step(R, P, M, box, dt_2)

        # 6. Force evaluation at new (R, box).
        F, dUdV = force_stress_fn(R, box, **kwargs)

        # 7. Half momentum kick (B with PR on centroid).
        P = exp_iL2_pimd(P, F, P_b / M_b, N_f)

        # 8. Half barostat kick.
        G_e = box_force_cv(vol, dUdV, P.mean(axis=0), M, _P_target, N_f)
        P_b = P_b + dt_2 * G_e

        return state.set(
            position=R, momentum=P, force=F,
            box_position=R_b, box_momentum=P_b,
            dUdV=dUdV, rng=rng,
            thermostat_work=state.thermostat_work + delta_KE,
            box_thermostat_work=state.box_thermostat_work + delta_KE_box,
        )

    return init_fn, step_fn

import os
import pickle
import re
from contextlib import contextmanager
from functools import partial
from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import jacfwd, lax, vmap
from jax.sharding import PartitionSpec as PSpec
from scipy.interpolate import BPoly, PPoly

from . import _print as print, mesh


@contextmanager
def validation_sampling(stream: np.random.RandomState):
    """Isolate Dataset.get_batch shuffles from the training random stream."""
    training_state = np.random.get_state()
    np.random.set_state(stream.get_state())
    try:
        yield
    finally:
        stream.set_state(np.random.get_state())
        np.random.set_state(training_state)


def _all_finite(tree) -> jax.Array:
    """Return whether all numerical leaves of a JAX tree are finite."""
    checks = [jnp.all(jnp.isfinite(value)) for value in jax.tree.leaves(tree)]
    return jnp.all(jnp.stack(checks)) if checks else jnp.bool_(True)


def mean_root_error(squared: jax.Array) -> jax.Array:
    """Average per-item RMS errors with zero slope at exact matches and visible NaNs."""
    zero = squared == 0
    root = jnp.sqrt(jnp.where(zero, 1, squared))
    return jnp.where(zero, 0, root).mean()


def checked_update(optimizer, variables, opt_state, loss, gradients, healthy: jax.Array) -> tuple:
    """Freeze parameters and optimizer state after a failed step until the next host check."""
    updates, next_state = optimizer.update(gradients, opt_state, variables)
    next_variables = optax.apply_updates(variables, updates)
    healthy = healthy & _all_finite((loss, gradients, next_variables, next_state))
    variables, opt_state = jax.tree.map(
        lambda previous, candidate: jax.lax.select(healthy, candidate, previous),
        (variables, opt_state), (next_variables, next_state),
    )
    return variables, opt_state, healthy


def check_training_health(healthy: jax.Array, step: int) -> None:
    """Synchronize only at report boundaries and before saving."""
    if not bool(healthy):
        raise FloatingPointError(f"Nonfinite training loss or gradient detected by step {step}. Model not saved.")


@jax.jit
def norm_ortho_box(coord, box):
    '''
        Compute the closest distance to a lattice in a orthorhombic system.
    '''
    if box.shape == (3, 3):
        box = jnp.diag(box)
    shifted_coord = (coord - box/2) % box - box/2
    return jnp.linalg.norm(shifted_coord, axis=-1)


def shift(coord, box, ortho=False):
    """Wrap displacements, retaining the full cell derivative for mechanical observables."""
    if ortho:
        # Preserve the original multiply/divide order even at a half-box boundary.
        lengths = jnp.diag(box)
        areas = jnp.roll(lengths, -1) * jnp.roll(lengths, -2)
        image = jnp.floor(coord * areas / (lengths[0] * areas[0]) + .5)
    else:
        recp_33 = jnp.cross(jnp.roll(box, -1, axis=0), jnp.roll(box, -2, axis=0))
        image = jnp.floor((coord[..., None, :] * recp_33).sum(-1) / (box[0] * recp_33[0]).sum() + .5)
    return coord - (image[..., :, None] * box).sum(-2)


def sr(r, rcut): # 1/r with smooth cutoff at rcut
    t = r / rcut
    return (r>1e-14) * (t<1) / (r+1e-15) * (1-3*t**2+2*t**3)


def split(array, type_count, axis=0, K=1): # split array by idx into list of subarrays with device count K
    type_idx = np.cumsum(list(type_count))
    if K == 1:
        return jnp.split(array, type_idx[:-1], axis)
    if axis < 0:
        axis += len(array.shape)
    array = array.reshape(array.shape[:axis] + (K, -1) + array.shape[axis+1:])
    return [x.reshape(x.shape[:axis]+(-1,)+x.shape[axis+2:]) for x in jnp.split(array, type_idx[:-1], axis=axis+1)]


def concat(array_list, axis=0, K=1): # concatenate subarray into list of arrays with device count K
    if K == 1:
        return jnp.concatenate(array_list, axis=axis)
    if axis < 0:
        axis += len(array_list[0].shape)
    return jnp.concatenate([array.reshape(array.shape[:axis]+(K, -1)+array.shape[axis+1:]) for array in array_list],
                           axis=axis+1).reshape(array_list[0].shape[:axis]+(-1,)+array_list[0].shape[axis+1:])


def tensor_3to6(x, axis, bias=0):
    return jnp.concatenate([x**2-bias, 2**0.5 * x * jnp.roll(x, shift=1, axis=axis)], axis=axis)


def _map_atoms(fn, K, in_specs, out_specs):
    return jax.shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs) if K>1 else fn


def environment_matrix(sr_nm, x_n3m, use_2nd):
    x_nm, y_nm, z_nm = x_n3m[:, 0], x_n3m[:, 1], x_n3m[:, 2]
    R = [sr_nm] + [3**.5*sr_nm*v for v in (x_nm, y_nm, z_nm)]
    if use_2nd:
        R += [3*sr_nm*(v**2-1/3) for v in (x_nm,y_nm,z_nm)] + [3*sr_nm*(2**.5*v*w) for v,w in ((x_nm,z_nm),(y_nm,x_nm),(z_nm,y_nm))]
    return jnp.stack(R, axis=1)


def invariant_features(T_nW, T_n3W, T_n6W, A, use_2nd):
    T_nYW = concat([T_nW[:, None], T_n3W], axis=1)
    T_axis_nYA = T_nYW[:, :, :A]
    if use_2nd:
        T_axis_nYA = concat([T_axis_nYA, tensor_3to6(T_n3W[:, :, A:2*A], axis=1)+T_n6W[:, :, A:2*A]], axis=1)
        T_nYW = concat([T_nYW, T_n6W], axis=1)
    return jnp.matmul(T_axis_nYA.swapaxes(1, 2), T_nYW)


def get_relative_coord(coord_N3, box_33, type_count, lattice_args, nbrs_nm=None, K=None):
    K = 1 if nbrs_nm is None else (jax.device_count() if K is None else K)
    specs = [[PSpec('atom')]*len(type_count) for _ in type_count]
    return _map_atoms(lambda q, b, n:_relative_coord(q, b, type_count, lattice_args, n, K), K,
        (PSpec(), PSpec(), specs), (specs, specs))(coord_N3, box_33, nbrs_nm)


def _relative_coord(coord_N3, box_33, type_count, lattice_args, nbrs_nm, K):
    if K>1:
        coord_N3, box_33 = [lax.pcast(x, 'atom', to='varying') for x in (coord_N3, box_33)]
    x_n3m, r_nm = [], []
    coord_n3 = split(coord_N3, type_count, K=K)
    lattice_cand = jnp.array(lattice_args['lattice_cand']) if lattice_args is not None else jnp.zeros((1, 3))
    X, Y = len(lattice_cand), lattice_args['lattice_max'] if lattice_args is not None else 1
    for i in range(len(type_count)):
        x, r = [], []
        for j in range(len(type_count)):
            N, M = type_count[i], len(coord_n3[j])
            if N * M == 0:
                M = M*Y if nbrs_nm is None else nbrs_nm[i][j].shape[1]
                x_N3M = jnp.ones((N, 3, M), dtype=coord_N3.dtype)
                r_NM = jnp.ones((N, M), dtype=coord_N3.dtype)
            else:
                if nbrs_nm is None:
                    x_N3M = shift(coord_n3[j] - coord_n3[i][:, None], box_33).transpose(0, 2, 1)
                else:
                    center_n3 = coord_n3[i] if K == 1 else lax.dynamic_slice_in_dim(coord_n3[i],lax.axis_index('atom')*N,N)
                    x_N3M = shift(coord_n3[j][nbrs_nm[i][j][:, ::Y]] - center_n3[:, None], box_33).transpose(0, 2, 1)
                if X > 1:
                    x_N3MX = x_N3M[..., None] - (lattice_cand @ box_33).T[:, None]
                    if X != Y:
                        r_NMX = jnp.linalg.norm(jnp.where(jnp.abs(x_N3MX) > 1e-15, x_N3MX, 1e-15), axis=1)
                        idx_NMY = jnp.argpartition(r_NMX, Y, axis=-1)[:, :, :Y]
                        x_N3MX = jnp.take_along_axis(x_N3MX, idx_NMY[:, None], axis=-1)
                    x_N3M = x_N3MX.reshape(N, 3, -1)
                r_NM = jnp.linalg.norm(jnp.where(jnp.abs(x_N3M) > 1e-15, x_N3M, 1e-15), axis=1)
                if nbrs_nm is not None:
                    r_NM = r_NM * (nbrs_nm[i][j] < len(coord_n3[j]))
                    x_N3M = x_N3M * (nbrs_nm[i][j] < len(coord_n3[j]))[:, None]
            x.append(x_N3M)
            r.append(r_NM)
        x_n3m.append(x)
        r_nm.append(r)
    return x_n3m, r_nm

he_init = nn.initializers.he_normal()
original_init = nn.initializers.variance_scaling(0.5, "fan_avg", "truncated_normal")
std_init = jax.nn.initializers.truncated_normal(1)
embed_dt_init = lambda k, s: 0.5 + nn.initializers.normal(0.01)(k, s)
fit_dt_init = lambda k, s: 0.1 + nn.initializers.normal(0.001)(k, s)
linear_init = nn.initializers.variance_scaling(0.05, "fan_in", "truncated_normal")
ones_init = nn.initializers.ones_init()
zeros_init = nn.initializers.zeros_init()


def fast_tf32(devices):
    return bool(devices) and all(d.platform == 'gpu' and not re.search(r'\bH20\b', d.device_kind)
        and (str(getattr(d,'compute_capability','')) == '8.0' or str(getattr(d,'compute_capability','')).startswith(('9.','10.'))) for d in devices)

_FAST_TF32 = fast_tf32(jax.devices())


def _dense_dot(a, b, dnums, precision=None, **kwargs):
    def exact(a, b): return lax.dot_general(a, b, dnums, precision=precision, **kwargs)
    if (_FAST_TF32 and not jax.config.x64_enabled and a.dtype == b.dtype == jnp.float32
            and a.ndim > 0 and b.ndim == 2 and a.shape[-1] == b.shape[0]
            and tuple(dnums[0][1]) == (0,) and tuple(dnums[0][0]) == (a.ndim-1,) and not any(dnums[1])
            and kwargs.get('preferred_element_type') in (None, jnp.float32)
            and precision is None and jax.config.jax_default_matmul_precision == 'float32'):
        def fast(a, b):
            C = max(4, -(-a.shape[-1]//2)*2)
            a = jnp.pad(a, ((0, 0),)*(a.ndim-1)+((0, C-a.shape[-1]),)).reshape(a.shape[:-1]+(C//2, 2))
            b = jnp.pad(b, ((0, C-b.shape[0]), (0, 0))).reshape(C//2, 2, b.shape[-1])
            # Avoid Shardy dropping algorithms on canonical matrix dots.
            return lax.dot_general(a,b,(((a.ndim-2,a.ndim-1),(0,1)),((),())),precision='TF32_TF32_F32_X3',**kwargs)
        return lax.platform_dependent(a, b, default=exact, cuda=fast)
    return exact(a, b)

Dense = partial(nn.Dense, dot_general=_dense_dot)


def endpoint_slope(coefficients, width):
    """Return the first derivative at the upper edge of each final quintic interval."""
    offset = jnp.asarray(width)[..., None]
    slope = 5 * coefficients[..., 0, :]
    for degree in range(1, 5):
        slope = slope * offset + (5 - degree) * coefficients[..., degree, :]
    return slope


def embedding_polynomial(x_nm, coeff_nm6W):
    x_nm = x_nm.astype(jnp.result_type(x_nm, coeff_nm6W))
    return lax.polynomial(x_nm[..., None], [coeff_nm6W[..., i, :] for i in range(5, -1, -1)])

_tf32_matmul = partial(jnp.matmul, precision='TF32_TF32_F32_X3')

@jax.custom_jvp
def _batched_accumulate(R_nXm, E_nmW):return lax.optimization_barrier(_tf32_matmul(R_nXm, E_nmW))

@_batched_accumulate.defjvp
def _batched_accumulate_jvp(primals, tangents):
    R, E = primals; dR, dE = tangents
    return _batched_accumulate(R, E), _batched_accumulate(dR, E) + _batched_accumulate(R, dE)

_batched_accumulate = jax.checkpoint(_batched_accumulate)

@jax.checkpoint
def embedding_accumulate(R_nXm, E_nmW):
    if (_FAST_TF32 and R_nXm.size and E_nmW.size and not jax.config.x64_enabled and R_nXm.dtype == E_nmW.dtype == jnp.float32
            and jax.config.jax_default_matmul_precision == 'float32'):
        return lax.platform_dependent(R_nXm, E_nmW, default=jnp.matmul, cuda=_batched_accumulate)
    return R_nXm @ E_nmW

MEM_CAP = None
    
class embedding_net(nn.Module):
    widths: list
    in_bias_only: bool = False
    out_linear_only: bool = False
    dt_layers: tuple = ()
    @nn.compact
    def __call__(self, x, compress=False, reducer=None):
        if not compress:
            for i in range(len(self.widths)):
                if i: x = lax.optimization_barrier(x)
                if i == 0 and self.in_bias_only:
                    x = nn.tanh(x + self.param('bias', zeros_init, (self.widths[0],)))
                elif i == 0:
                    x = nn.tanh(Dense(self.widths[i], kernel_init=he_init, bias_init=std_init)(x))
                else:
                    Z = self.widths[i] / self.widths[i-1]
                    assert Z.is_integer() or (1/Z).is_integer()
                    x_prev = jnp.repeat(x, int(Z), axis=-1) if Z.is_integer() else x.reshape(x.shape[:-1]+(int(1/Z),int(x.shape[-1]*Z))).mean(-2)
                    if self.out_linear_only and i == len(self.widths) - 1:
                        x = jnp.repeat(
                            Dense(self.widths[i-1], kernel_init=linear_init, use_bias=False)(x), int(Z),
                            axis=-1,
                        )
                    else:
                        x = nn.tanh(Dense(self.widths[i], kernel_init=he_init, bias_init=std_init)(x))
                        if i in self.dt_layers:
                            x = x * self.param('dt'+str(i), embed_dt_init, (self.widths[i],)) + x_prev
                        else:
                            x += x_prev
            return x if reducer is None else embedding_accumulate(reducer, x)
        else:
            srmin = self.variable('compress_var', 'srmin').value
            srmax = self.variable('compress_var', 'srmax').value
            poly_coeff = self.variable('compress_var', 'poly_coeff').value
            Ngrids = poly_coeff.shape[0]
            delta = (srmax - srmin) / Ngrids
            values = x[..., 0]
            # Beyond the last knot, continue its tangent rather than its quintic.
            bounded = jnp.where(values > srmax, srmax, values)
            excess = values - bounded
            x = bounded - srmin
            idx = jnp.clip((x / delta).astype(int), 0, Ngrids - 1)
            x0 = x - idx * delta
            endpoint = (srmax - srmin) - (Ngrids - 1) * delta
            slope = endpoint_slope(poly_coeff[-1], endpoint)
            if MEM_CAP is not None and reducer is not None:
                Nchunks = int(poly_coeff.shape[-1] * x.nbytes / (jax.device_count() * MEM_CAP) + 1)
                print('# Low memory mode enabled with Nchunks =', Nchunks)
                pad = -len(idx) % Nchunks
                idx = jnp.pad(idx, ((0, pad), (0, 0))).reshape(Nchunks, -1, idx.shape[1])
                x0 = jnp.pad(x0, ((0, pad), (0, 0))).reshape(Nchunks, -1, x0.shape[1])
                reducer = jnp.pad(reducer,((0,pad),(0,0),(0,0))).reshape(
                    Nchunks, -1, reducer.shape[1], reducer.shape[2],
                )
                excess = jnp.pad(excess, ((0, pad), (0, 0))).reshape(x0.shape)

                def body(inputs):
                    idx, x0, reducer, excess = inputs
                    coeff = poly_coeff[idx]
                    embed = embedding_polynomial(x0, coeff) + excess[..., None] * slope
                    return embedding_accumulate(reducer, embed)
                return lax.map(body, [idx, x0, reducer, excess]).reshape(-1,reducer.shape[-2],poly_coeff.shape[-1])[:x.shape[0]]
            else:
                coeff = poly_coeff[idx]
                embed = embedding_polynomial(x0, coeff) + excess[..., None] * slope
                return embedding_accumulate(reducer, embed) if reducer is not None else embed

class fitting_net(nn.Module):
    widths: list
    use_final: bool = True
    @nn.compact
    def __call__(self, x):
        for i in range(len(self.widths)):
            x_prev = x
            x = nn.tanh(Dense(self.widths[i], kernel_init=original_init, bias_init=std_init)(x))
            if i > 0 and self.widths[i] == self.widths[i-1]:
                dt = self.param('dt'+str(i), fit_dt_init, (self.widths[i],))
                x = x * dt + x_prev 
        if self.use_final:
            x = nn.Dense(1, bias_init=zeros_init)(x)
        return x

class linear_norm(nn.Module):
    width: int
    @nn.compact
    def __call__(self, x, params_only=False):
        dense = Dense(self.width, kernel_init=linear_init, use_bias=False)
        y, norm = dense(x), self.param('norm', ones_init, (1,))
        return (dense.get_variable('params', 'kernel'), norm) if params_only else y * norm

@jax.tree_util.register_pytree_node_class
class Neighbors:
    """Typed neighbor lists with optional pre-packed spatial flat indices for MD."""

    def __init__(
        self,
        idx_nm,
        order_nm=None,
        flat_idx=None,
        spatial_perm=None,
        spatial_inv_perm=None,
    ):
        self.idx_nm = idx_nm
        self.order_nm = order_nm
        self.flat_idx = flat_idx
        self.spatial_perm = spatial_perm
        self.spatial_inv_perm = spatial_inv_perm

    def __iter__(self):
        yield self.idx_nm
        yield self.order_nm

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return (self.idx_nm, self.order_nm)[index]

    def _replace(self, **kwargs):
        fields = {
            "idx_nm": self.idx_nm,
            "order_nm": self.order_nm,
            "flat_idx": self.flat_idx,
            "spatial_perm": self.spatial_perm,
            "spatial_inv_perm": self.spatial_inv_perm,
        }
        fields.update(kwargs)
        return Neighbors(**fields)

    def tree_flatten(self):
        children = (
            self.idx_nm,
            self.order_nm,
            self.flat_idx,
            self.spatial_perm,
            self.spatial_inv_perm,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


MPNeighbors = Neighbors  # Compatibility with existing neighbor-state snapshots.


class MPOrder(NamedTuple):
    perm_nm: object
    peer_mask: object


def neighbor_spec(nbrs):
    if isinstance(nbrs, Neighbors):
        leaf_fn = lambda x: MPOrder(PSpec('atom'), PSpec()) if isinstance(x, MPOrder) else PSpec('atom')
        is_mp_leaf = lambda x: isinstance(x, MPOrder)
        flat_spec = PSpec() if nbrs.flat_idx is not None else None
        perm_spec = PSpec() if nbrs.spatial_perm is not None else None
        inv_spec = PSpec() if nbrs.spatial_inv_perm is not None else None
        return Neighbors(
            idx_nm=jax.tree.map(leaf_fn, nbrs.idx_nm, is_leaf=is_mp_leaf),
            order_nm=jax.tree.map(leaf_fn, nbrs.order_nm, is_leaf=is_mp_leaf),
            flat_idx=flat_spec,
            spatial_perm=perm_spec,
            spatial_inv_perm=inv_spec,
        )
    return jax.tree.map(
        lambda x: MPOrder(PSpec('atom'), PSpec()) if isinstance(x, MPOrder) else PSpec('atom'),
        nbrs,
        is_leaf=lambda x: isinstance(x, MPOrder),
    )


def neighbor_data(nbrs_nm):
    return nbrs_nm if isinstance(nbrs_nm, Neighbors) else Neighbors(nbrs_nm)


def _neighbor_indices(idx_nm, M):
    idx_l = jnp.where(idx_nm<0, idx_nm+M, idx_nm).reshape(-1)
    return jnp.where((idx_l>=0)&(idx_l<M), idx_l, M)


def neighbor_order(idx_nm, M, K=1):
    idx_l, order_l = lax.sort_key_val(_neighbor_indices(idx_nm, M), jnp.arange(idx_nm.size), is_stable=False)
    peers = jnp.zeros(K-1, bool)
    if K>1:
        cuts_K1 = jnp.searchsorted(idx_l, jnp.arange(K+1, dtype=idx_l.dtype)*(M//K), method='scan_unrolled')
        peers = (cuts_K1[1:]>cuts_K1[:-1])[(lax.axis_index('atom')-jnp.arange(1, K))%K]
        # Agree globally so every rank executes the same collectives.
        peers = lax.pmax(peers.astype(jnp.int32), 'atom')!=0
    return MPOrder(order_l.reshape(idx_nm.shape), peers)


def gather_features(x_mX, idx_nm, order_nm=None):
    # Solve [I,0;-G,I] so JAX uses sorted G.T without a manual AD rule.
    M, shape = len(x_mX), x_mX.shape[1:]
    if M == 0: return jnp.zeros(idx_nm.shape+shape, x_mX.dtype)
    def gather(x):return x.at[idx_nm].get(mode='fill', fill_value=0).reshape((idx_nm.size,)+shape)
    def matvec(v):return jnp.concatenate([v[:M], v[M:]-gather(v[:M])])
    def solve(_, v):return jnp.concatenate([v[:M], v[M:]+gather(v[:M])])
    def transpose_solve(_, v):
        idx_l = _neighbor_indices(idx_nm, M)
        if order_nm is None:
            idx_l, order_l = lax.sort_key_val(idx_l, jnp.arange(idx_l.size), is_stable=False)
        else:
            order_l = getattr(order_nm, 'perm_nm', order_nm).reshape(-1)
            idx_l = idx_l[order_l]
        g_mX = jax.ops.segment_sum(v[M:][order_l], idx_l, num_segments=M, indices_are_sorted=True)
        return jnp.concatenate([v[:M]+g_mX, v[M:]])
    b_lX = jnp.concatenate([x_mX, jnp.zeros((idx_nm.size,)+shape, x_mX.dtype)])
    return lax.custom_linear_solve(matvec, b_lX, solve, transpose_solve)[M:].reshape(idx_nm.shape+shape)


def exchange_offsets(x_nX, required_K, axis_name='atom'):
    '''Gather peer blocks using a globally agreed relative-offset mask.'''
    n, K, shape = len(x_nX), len(required_K), x_nX.shape[1:]
    if K == 1:return jnp.where(required_K[0], x_nX, 0)
    if n == 0:return jnp.zeros((0,)+shape, x_nX.dtype)
    def exchange(x_nX):
        blocks_KnX = [jnp.where(required_K[0], x_nX, 0)]
        for offset in range(1, K):
            perm = tuple((i, (i+offset)%K) for i in range(K))
            blocks_KnX.append(lax.cond(required_K[offset],lambda x,perm=perm:lax.ppermute(x,axis_name,perm),jnp.zeros_like,x_nX))
        bank_KnX = jnp.stack(blocks_KnX)
        return bank_KnX.at[(lax.axis_index(axis_name)-jnp.arange(K))%K].get(unique_indices=True).reshape((K*n,)+shape)
    return lax.cond(required_K.all(), lambda x:lax.all_gather(x, axis_name, axis=0, tiled=True), exchange, x_nX)


def message_fields(T_n4C, fields, K):
    if not fields:return []
    if any(f[6].size==0 for f in fields):
        values = iter(message_fields(T_n4C, [f for f in fields if f[6].size], K))
        return [next(values) if f[6].size else jnp.empty((f[6].shape[0], f[6].shape[-1], f[7].shape[-1]),
            jnp.result_type(T_n4C, *f[:4], *f[6:])) for f in fields]
    def project(T_N4C, fields):
        T_ND = (T_N4C[:, :, :4].swapaxes(1, 2)@T_N4C).reshape(-1, 4*T_N4C.shape[-1])
        out = []
        for W_DE, norm_s_1, W_CE, norm_v_1, nbr_nm, order_nm, R_n3m, S_n1E, V_n31E in fields:
            S_NE = (T_ND@W_DE)*norm_s_1
            SV_N4E = jnp.concatenate([S_NE[:, None], (T_N4C[:, 1:]@W_CE)*norm_v_1], axis=1)
            SV_nm4E = gather_features(SV_N4E,nbr_nm,order_nm) if nbr_nm is not None else jnp.repeat(SV_N4E,R_n3m.shape[-1]//max(1,len(T_N4C)),axis=0)[None]
            out.append(S_n1E+SV_nm4E[:,:,0]+(R_n3m[...,None]*(V_n31E+SV_nm4E[:,:,1:].transpose(0,2,1,3))).sum(1))
        return out
    needed = jnp.array([getattr(f[5], 'peer_mask', (True,)*(K-1)) for f in fields]).any(0)
    specs = [(PSpec(),)*4+(PSpec('atom'), neighbor_spec(f[5]))+(PSpec('atom'),)*3 for f in fields]
    def local(T_n4C, fields, needed):
        return project(exchange_offsets(T_n4C, jnp.concatenate([jnp.ones(1, bool), needed])), fields)
    return _map_atoms(local, K, (PSpec('atom'), specs, PSpec()), [PSpec('atom')]*len(fields))(T_n4C, fields, needed)


def get_p3mlr_grid_size(box3, beta, resolution=5): # resolution=10 for better accuracy
    box3 = np.asarray(box3)
    lengths = np.linalg.norm(box3, axis=1) if box3.ndim == 2 else box3
    return tuple((lengths*beta*resolution).astype(int))


def get_p3mlr_fn(box3_ref, beta, M=None, resolution=5, *, use_cuda_ffi=False):
    """Build PPPM long-range electrostatic energy function with TSC charge assignment.

    Precomputes box-independent TSC influence factors (sinc^6 / S_k) and folded
    rfftn conjugate-partner k-vectors once on the host. When running on a single
    device in float32 with use_cuda_ffi=True, dispatches TSC particle-mesh
    spreading and analytic force gathering to CUDA FFI if available; otherwise
    uses an optimized 1D custom-VJP pure JAX implementation.
    """
    from . import simulation_ops

    if M is None:
        M = get_p3mlr_grid_size(box3_ref, beta, resolution)
    grid_shape = tuple(int(m) for m in M)
    mx, my, mz = grid_shape
    depth = mz // 2 + 1
    interior_count = max(0, (mz + 1) // 2 - 1)

    mm_np = np.asarray(grid_shape, dtype=np.float64).reshape(3, 1, 1, 1)
    kint_np = np.stack(np.meshgrid(*(np.arange(m, dtype=np.float64) for m in grid_shape), indexing="ij"))
    kint_np = (kint_np - mm_np / 2.0) % mm_np - mm_np / 2.0
    z_np = kint_np / mm_np
    sinz_np = np.sin(np.pi * z_np)
    w3k_np = np.prod(np.sinc(z_np) ** 3, axis=0)
    sk_np = np.prod(1.0 - sinz_np ** 2 + (2.0 / 15.0) * (sinz_np ** 4), axis=0) ** 2
    influence_np = (w3k_np ** 2) / sk_np

    kint_half_np = np.ascontiguousarray(kint_np[..., :depth])
    influence_half_np = np.ascontiguousarray(influence_np[..., :depth])

    if interior_count > 0:
        neg_x = (-np.arange(mx)) % mx
        neg_y = (-np.arange(my)) % my
        neg_z = (-np.arange(1, 1 + interior_count)) % mz
        kint_partner_np = np.ascontiguousarray(kint_np[np.ix_(np.arange(3), neg_x, neg_y, neg_z)])
        influence_partner_np = np.ascontiguousarray(influence_np[np.ix_(neg_x, neg_y, neg_z)])
    else:
        kint_partner_np = None
        influence_partner_np = None

    operators = simulation_ops.resolve_operators(use_cuda_ffi) if jax.process_count() == 1 else simulation_ops
    inv_four_beta_sq = 1.0 / (4.0 * float(beta) ** 2)
    coulomb_prefactor = 14.399645 * 2.0 * np.pi

    def _compute_half_kfactor(recp_33, volume, kint_arr, influence_arr):
        kgrid = (2.0 * jnp.pi) * jnp.einsum("ij,jxyz->ixyz", recp_33, kint_arr)
        ksquare = jnp.sum(kgrid * kgrid, axis=0)
        nonzero = ksquare != 0
        ksquare_safe = jnp.where(nonzero, ksquare, 1.0)
        pref = jnp.asarray(coulomb_prefactor, dtype=recp_33.dtype) / jnp.abs(volume)
        factor = pref * jnp.exp(-ksquare * jnp.asarray(inv_four_beta_sq, dtype=recp_33.dtype))
        factor = factor * (influence_arr / ksquare_safe)
        return jnp.where(nonzero, factor, 0.0)

    def p3mlr_fn(coord_N3, q_N, box3):
        dtype = jnp.result_type(coord_N3, box3)
        box_33 = jnp.diag(box3) if box3.ndim == 1 else box3
        box_33 = box_33.astype(dtype)
        recp_cross = jnp.cross(jnp.roll(box_33, -1, axis=0), jnp.roll(box_33, -2, axis=0))
        volume = jnp.sum(box_33[0] * recp_cross[0])
        recp_33 = recp_cross.T / volume

        # Cast the original tables at trace time. Never retain tracers between transformations.
        kint_half = jnp.asarray(kint_half_np, dtype=dtype)
        influence_half = jnp.asarray(influence_half_np, dtype=dtype)
        kfactor = _compute_half_kfactor(recp_33, volume, kint_half, influence_half)
        if interior_count > 0:
            kint_partner = jnp.asarray(kint_partner_np, dtype=dtype)
            influence_partner = jnp.asarray(influence_partner_np, dtype=dtype)
            partner = _compute_half_kfactor(recp_33, volume, kint_partner, influence_partner)
            kfactor = kfactor.at[..., 1 : 1 + interior_count].add(partner)

        frac_coord = jnp.matmul(coord_N3.astype(dtype), recp_33)
        charges = q_N.astype(dtype)
        use_ffi_spread = (
            operators is not simulation_ops
            and dtype == jnp.float32
            and jax.device_count() == 1
            and hasattr(operators, "p3m_tsc_spread")
        )
        spread_op = operators.p3m_tsc_spread if use_ffi_spread else simulation_ops.p3m_tsc_spread
        if frac_coord.ndim == 3:
            if charges.ndim == 1:
                grid = jax.vmap(lambda fc: spread_op(fc, charges, grid_shape))(frac_coord)
            else:
                grid = jax.vmap(lambda fc, qc: spread_op(fc, qc, grid_shape))(frac_coord, charges)
            skfactor = jnp.fft.rfftn(grid, axes=(1, 2, 3))
            power_spectrum = skfactor.real * skfactor.real + skfactor.imag * skfactor.imag
            return jnp.sum(kfactor[None, ...] * power_spectrum, axis=(1, 2, 3))

        grid = spread_op(frac_coord, charges, grid_shape)
        skfactor = jnp.fft.rfftn(grid)
        power_spectrum = skfactor.real * skfactor.real + skfactor.imag * skfactor.imag
        return jnp.sum(kfactor * power_spectrum)

    if jax.process_count() > 1:
        # Keep the mesh local; reconcile roundoff in both energy and gradients.
        def replicated(coord_N3, q_N, box3):
            return lax.pmean(
                p3mlr_fn(*[lax.pcast(a, 'atom', to='varying') for a in (coord_N3, q_N, box3)]),
                'atom',
            )

        replicated_fn = jax.shard_map(replicated, mesh=mesh, in_specs=PSpec(), out_specs=PSpec())
        return lambda coord_N3, q_N, box3: replicated_fn(coord_N3, q_N, box3)
    return p3mlr_fn


def save_model(path, model, variables):
    with open(path, 'wb') as file:
        pickle.dump({'model':model, 'variables':variables}, file)
    print('# Model saved to \'%s\'.' % path)


def load_model(path, replicate=True):
    with open(path, 'rb') as file:
        m = pickle.load(file)
    print('# Model loaded from \'%s\'.' % path)
    model, variables = _native_model(m['model'], m['variables'])
    config = getattr(model, "params", None)
    if config is not None and config.get("type") == "dplr":
        wc, _ = config["dplr_wannier_model_and_variables"]
        validate_species(
            wc.params, (), config.get("chemical_types"), config["ntypes"],
            deepmd_type_map=config.get("deepmd_type_map"),
            require_matching_metadata=True,
        )
    if replicate:
        variables = jax.device_put(variables, PSpec())
    return model, variables


def _native_model(model, variables):
    """Restore native parameter names for export and older fast checkpoints."""
    from .dpmodel import DPModel

    if not isinstance(model, DPModel):
        return model, variables
    weights = variables['params']
    blocked = 'embeddings' in weights
    stacked = 'stacked_embedding_net_0' in weights
    if blocked or stacked:
        weights = jax.device_get(weights)
        valid = [int(t) for t in model.params.get('valid_types', range(model.params['ntypes']))]
        nsel_raw = model.params.get('nsel')
        nsel_pos = [valid.index(int(t)) for t in nsel_raw] if (blocked and nsel_raw is not None) else nsel_raw
        params = unpack_type_params(weights, nsel=nsel_pos, ntypes=len(valid)) if blocked else unstack_networks(weights, model.params)
        variables = dict(variables, params=params)
        if model.params.get('is_compressed'):
            count = len(valid) if blocked else model.params['ntypes']
            packed = jax.device_get(variables['compress_var']['packed'])
            tables = {}
            for group, table in enumerate(packed if blocked else (packed,)):
                for pair in range(count ** 2):
                    index = pair if blocked else divmod(pair, count)
                    name = f'embedding_net_{group * count ** 2 + pair}'
                    tables[name] = jax.tree.map(lambda values: values[index], table)
            variables['compress_var'] = tables
    if 'batch_types' in model.params or 'packed_table' in model.params:
        config = dict(model.params)
        config.pop('batch_types', None)
        config.pop('packed_table', None)
        model = model.clone(params=config)
    return model, variables


def save_dataset(target_path, labeled_data):
    os.makedirs(target_path, exist_ok=True)
    os.makedirs(target_path + '/set.000', exist_ok=True)
    N = labeled_data['coord'].shape[0]
    np.savetxt(target_path + '/type.raw', labeled_data['type'], fmt='%d')
    for l in labeled_data:
        if l == 'type': continue
        labeled_data[l] = labeled_data[l].reshape(N,) if labeled_data[l].size == N else labeled_data[l].reshape(N, -1)
        np.save(target_path + '/set.000/' + l + '.npy', labeled_data[l])
    print('Saved dataset with %d frames to' % N, target_path)


def _compression_validator(widths, linear_output):
    """Compile value and derivative checks once per radial network shape."""
    network = embedding_net(widths, out_linear_only=linear_output)

    def difference(radius, weights, table):
        inputs = radius[..., None]
        return network.apply(weights, inputs) - network.apply(table, inputs, True)

    first = jacfwd(difference)
    second = jacfwd(first)

    @jax.jit
    def validate(grid, weights, table):
        summaries = []
        for function in (difference, first, second):
            errors = jnp.abs(vmap(function, in_axes=(0, None, None))(grid, weights, table))
            summaries.append((errors.sum(), errors.max()))
        return tuple(summaries)

    return validate


def compress_model(model, variables, Ngrids, rmin):
    """Build radial tables in double precision and commit only complete tables."""
    if not isinstance(Ngrids, (int, np.integer)) or Ngrids < 1 or not 0 < rmin < model.params['rcut']:
        raise ValueError("Compression requires positive Ngrids and 0 < rmin < rcut.")
    config = model.params
    types = len(config['sr_mean'])
    selected = range(types)
    if config['atomic']:
        trained = list(config['valid_types'])
        selected = [trained.index(t) for t in config['nsel']]

    endpoints = np.array([0., sr(rmin, config['rcut'])])
    ranges = (endpoints - np.asarray(config['sr_mean'])[:, None]) / np.asarray(config['sr_std'])[:, None]
    direct = np.repeat(ranges[list(selected)], types, axis=0)
    widths = config['embed_widths']
    if config['use_mp']:
        # The direct network has a linear output. Both moment networks use all species pairs.
        moments = np.repeat(ranges, types, axis=0)
        groups = [(direct, widths + config['embedMP_widths'][:1], True), (moments, widths, False),
                  (moments, widths, False)]
    else:
        groups = [(direct, widths, False)]

    tables = {}
    err0, err1, err2 = [], [], []
    validators = {}
    for group, width, out_linear_only in groups:
        for sr_range in group:
            name = f'embedding_net_{len(tables)}'
            net = embedding_net(width, out_linear_only=out_linear_only, name=name)
            var = {'params': variables['params'][name]}
            with jax.enable_x64():
                knots = np.linspace(sr_range[0], sr_range[1], Ngrids + 1)
                values = net.apply(var, knots[:, None])
                derivative = jacfwd(lambda x: net.apply(var, x[None]))
                first = vmap(derivative)(knots)
                second = vmap(jacfwd(derivative))(knots)
                samples = np.stack([values, first, second], axis=1)
                poly = PPoly.from_bernstein_basis(BPoly.from_derivatives(knots, samples))
            tables[name] = {
                'srmin': jnp.asarray(sr_range[0]),
                'srmax': jnp.asarray(sr_range[1]),
                'poly_coeff': jnp.asarray(poly.c.transpose(1, 0, 2)),
            }
            newvar = {'compress_var': tables[name]}
            r = np.linspace(sr_range[0], sr_range[1] * (1 - 1e-6), Ngrids * 10 + 1)
            key = (tuple(width), out_linear_only)
            if key not in validators:
                validators[key] = _compression_validator(*key)
            summaries = validators[key](r, var, newvar)
            sample_count = len(r) * poly.c.shape[-1]
            for errors, (total, maximum) in zip((err0, err1, err2), summaries):
                errors.append((total, maximum, sample_count))

    def summarize(errors):
        totals, maxima, sizes = zip(*errors)
        return float(jnp.sum(jnp.stack(totals)) / sum(sizes)), float(jnp.max(jnp.stack(maxima)))
    means, maxima = zip(*(summarize(errors) for errors in (err0, err1, err2)))
    print('# Model Compressed: %d embedding nets, %d intervals' % (len(tables), Ngrids))
    print('# Compression (0,1,2)-order absolute error: Mean = (%.1e,%.1e,%.1e), Max = (%.1e,%.1e,%.1e)'
            % (means + maxima))
    variables['compress_var'] = tables
    model.params['is_compressed'] = True
    return model, variables


def periodic_replicate(n_copy, coord, box, type_idx=None, force=None, velocity=None):
    '''
        Replicate a periodic system in all 3 directions specified by copy.
        Input: n_copy: (1,) or (3,), number of copies (in all/each direction)
               coord: (N,3)
               box: (1,) or (3,) or (3,3)
               Optional: type_idx (N,) force (N,3) velocity (N,3)
        Returns the replicated coord, box, and if provided, type_idx, force, velocity.
    '''
    n_copy = (n_copy * np.ones(3)).astype(int)
    box = np.array(box)
    if box.size <= 3:
        return_box = n_copy * box
        box = np.diag(np.array(box) * np.ones(3))
    else:
        return_box = np.diag(n_copy) @ box
    for d in range(3):
        coord = np.concatenate([(coord + i*box[d])[None]
                                for i in range(n_copy[d])]
                               ).reshape(-1, 3)
    ret = [coord, return_box]
    if type_idx is not None:
        ret.append(np.tile(type_idx, n_copy.prod()))
    if force is not None:
        ret.append(np.concatenate([force]*n_copy.prod()))
    if velocity is not None:
        ret.append(np.concatenate([velocity]*n_copy.prod()))
    return ret


def reorder_by_device(coord, type_idx, K=None):
    '''
        Sort coord (raw atom order) by type, then for K>1 pad each type to a
        multiple of K and interleave per-device along the atom axis. type_idx
        is the (N,) atom-type vector. When K is None it defaults to
        jax.device_count(); pass K=1 to skip the pad/interleave (sort only).
    '''
    if K is None:
        K = jax.device_count()
    type_idx = np.asarray(type_idx)
    perm = np.argsort(type_idx, kind='stable')
    if not np.array_equal(perm, np.arange(len(perm))):coord = jnp.take(coord, perm, axis=0, unique_indices=True)
    if K == 1:
        return coord
    type_count = (np.bincount(type_idx, minlength=int(type_idx.max()) + 1)
                  if type_idx.size > 0 else np.array([], dtype=int))
    coord = jnp.concatenate(
                [
                    jnp.pad(c,
                            ((0, -c.shape[0]%K),)+((0, 0),)*(c.ndim-1)
                        ).reshape(K, -1, *c.shape[1:])
                    for c in split(coord, type_count)
                ], axis=1).reshape(-1, *coord.shape[1:])
    return jax.lax.with_sharding_constraint(coord, PSpec())


def _neighbor_mask(coord, box, type_idx, rcut, ortho=False):
    coord = reorder_by_device(coord, type_idx, K=1)
    x_NM3 = shift(coord[None] - coord[:, None], box, ortho)
    return ((x_NM3**2).sum(-1) < rcut**2) & ~jnp.eye(len(coord), dtype=bool)


def get_neighbor_list(coord, box, type_idx, type_count, rcut, max_nbrs):
    mask_NM = _neighbor_mask(coord, box, type_idx, rcut)
    type_split = np.cumsum((0,) + tuple(type_count))
    nbrs_mn = []
    for j, max_nbr in enumerate(max_nbrs):
        if max_nbr:
            n_j = type_count[j]
            idx_NM = jnp.where(mask_NM[:, type_split[j]:type_split[j+1]], jnp.arange(n_j), n_j)
            idx_NM = jnp.concatenate([idx_NM, jnp.full((len(coord), max_nbr), n_j, dtype=idx_NM.dtype)], axis=1)
            idx_NM = -lax.top_k(-idx_NM, max_nbr)[0]
        else:
            idx_NM = jnp.empty((len(coord), 0), dtype=jnp.int32)
        nbrs_mn.append(split(idx_NM, type_count))
    return [list(nbrs_m) for nbrs_m in zip(*nbrs_mn)]


# Small cells benefit from the dense XLA path. The spatial path requires a
# single minimum image and an axis-aligned cell.
CELL_LIST_THRESHOLD = 1024


def _cell_neighbors(centers, targets, center_ids, target_ids, kinds, box, cutoff, species_count,
                    capacities=None, *, check_capacity=True):
    """Count or pack periodic neighbors without a full center-by-target matrix.

    Negative IDs mark padding. Each sweep visits at most 16 slots in each
    adjacent bin. Occupancy is measured at runtime, never clipped. Sorting the
    retained global slots restores the native order within each species.
    """
    centers, targets, box = jax.tree.map(lax.stop_gradient, (centers, targets, box))
    lengths = jnp.diag(box)
    # Leave roundoff margin at bin boundaries and bound the flattened int32 key.
    bins = jnp.clip(jnp.floor(lengths / (cutoff * 1.001)), 1, 1024).astype(jnp.int32)

    def bin_index(points):
        return jnp.floor((points / lengths % 1) * bins).astype(jnp.int32) % bins

    def key(indices):
        return (indices[..., 0] * bins[1] + indices[..., 1]) * bins[2] + indices[..., 2]

    keys = jnp.where(target_ids >= 0, key(bin_index(targets)), 2 ** 30)
    order = jnp.argsort(keys)
    sorted_keys = keys[order]
    offsets = jnp.asarray(np.indices((3, 3, 3)).reshape(3, -1).T - 1, dtype=jnp.int32)
    # A one- or two-bin axis aliases periodic offsets. Visit each bin once.
    unique = jnp.all((offsets >= -(bins > 2).astype(int)) & (offsets <= (bins > 1)), axis=1)
    adjacent = key((bin_index(centers)[:, None] + offsets) % bins)
    first = jnp.searchsorted(sorted_keys, adjacent)
    last = jnp.searchsorted(sorted_keys, adjacent, side="right")
    lengths_per_bin = jnp.where(unique, last - first, 0)
    rows = jnp.arange(len(centers))[:, None]
    counts = jnp.zeros((len(centers), species_count), dtype=jnp.int32)
    output = None
    if capacities is not None:
        starts = jnp.asarray(np.cumsum((0,) + tuple(capacities[:-1])), dtype=jnp.int32)
        output = jnp.full((len(centers), sum(capacities)), len(targets), dtype=jnp.int32)

    def visit(step, state):
        totals, packed = state
        offset = step * 16 + jnp.arange(16)
        slots = order[first[..., None] + offset].reshape(len(centers), -1)
        valid = (offset < lengths_per_bin[..., None]).reshape(slots.shape)
        valid &= (center_ids[:, None] >= 0) & (target_ids[slots] != center_ids[:, None])
        delta = shift(targets[slots] - centers[:, None], box, True)
        valid &= (delta ** 2).sum(-1) < cutoff ** 2
        species = kinds[slots]
        for kind in range(species_count):
            hits = valid & (species == kind)
            previous = totals[:, kind, None]
            if capacities is not None:
                rank = previous + jnp.cumsum(hits, axis=1, dtype=jnp.int32) - 1
                destination = jnp.where(hits & (rank < capacities[kind]), starts[kind] + rank, packed.shape[1])
                packed = packed.at[rows, destination].set(slots.astype(jnp.int32), mode="drop")
            totals = totals.at[:, kind].add(hits.sum(axis=1, dtype=jnp.int32))
        return totals, packed

    steps = (jnp.max(lengths_per_bin) + 15) // 16
    counts, output = lax.fori_loop(0, steps, visit, (counts, output))
    maxima = counts.max(axis=0)
    if capacities is None:
        return maxima
    # Capacity comes from a scan over all frames. Surface a violated bound on
    # unchecked callers without inserting a per-step D2H sync on verified datasets.
    if check_capacity:
        def overflow(flag):
            def fail(exceeded):
                if exceeded:
                    raise ValueError("Neighbor capacity exceeded. Recompute the dataset neighbor bounds.")
            jax.debug.callback(fail, flag)
            return jnp.bool_(False)

        # Under vmap a conditional would invoke host callbacks even on success.
        lax.while_loop(lambda flag: flag, overflow, jnp.any(maxima > jnp.asarray(capacities)))
    groups = jnp.split(output, np.cumsum(capacities)[:-1], axis=1)
    return jnp.concatenate([jnp.sort(group, axis=1) for group in groups], axis=1)


def _cell_blocks(coord, box, cutoff, center_indices, center_mask, target_indices, target_mask,
                 target_type, width, tile_counts, species_count, *, check_capacity=True):
    """Return global slots in (block, target tile, center, column) order."""
    counts = tile_counts or (1,) * species_count
    tile_size = width // max(counts)
    capacities = tuple(int(n * tile_size) for n in counts)
    slots = _cell_neighbors(
        coord[center_indices.ravel()], coord[target_indices.ravel()],
        jnp.where(center_mask, center_indices, -1).ravel(), jnp.where(target_mask, target_indices, -1).ravel(),
        target_type, box, cutoff, species_count, capacities, check_capacity=check_capacity,
    )
    return slots.reshape(*center_indices.shape, sum(counts), tile_size).transpose(0, 2, 1, 3)


@partial(jax.jit, static_argnums=(2, 3, 4, 5, 6))
def get_max_nbrs(coord, box, type_idx, type_count, rcut, ortho=False, images=()):
    """Bound per-species neighbor counts, optionally counting periodic copies."""
    coord, box = jnp.asarray(coord), jnp.asarray(box)
    type_split = np.cumsum((0,) + tuple(type_count))
    def body(i, max_nbrs):
        if ortho and not images and len(type_idx) >= CELL_LIST_THRESHOLD:
            ids = jnp.arange(len(type_idx))
            maxima = _cell_neighbors(
                coord[i], coord[i], ids, ids, jnp.asarray(type_idx), box[i], rcut, len(type_count),
            )
            return jnp.maximum(max_nbrs, maxima)
        if images:
            # Visit one image at a time to keep the working array quadratic in atoms.
            positions = reorder_by_device(coord[i], type_idx, K=1)
            delta = shift(positions[None] - positions[:, None], box[i], ortho)
            offsets = jnp.asarray(images) @ box[i]

            def add_image(index, counts):
                distance_squared = ((delta - offsets[index]) ** 2).sum(-1)
                return counts + (distance_squared < rcut ** 2)

            initial = jnp.zeros(delta.shape[:2], dtype=jnp.int32)
            mask_NM = lax.fori_loop(0, len(images), add_image, initial)
        else:
            mask_NM = _neighbor_mask(coord[i], box[i], type_idx, rcut, ortho)
        n = jnp.array([mask_NM[:, type_split[j]:type_split[j+1]].sum(1).max()
                       for j in range(len(type_count))])
        return jnp.maximum(max_nbrs, n)
    return lax.fori_loop(0, len(coord), body, jnp.zeros(len(type_count), dtype=int))


def neighborlist_is_efficient(max_nbrs, natoms, mp):
    return (3 if mp else 2) * sum(max_nbrs) <= natoms


def dplr_charges(type_idx, q_atoms, q_wc, nsel, ntypes):
    '''Per-atom and per-wc charges in raw atom order.
    qatoms: (N,), one entry per real atom; qwc: (M,) in raw order over atoms
    whose type is in nsel (matching wc_predict's output ordering).'''
    type_idx = np.asarray(type_idx)
    nsel_arr = np.asarray(list(nsel))
    pos_in_nsel = np.full(ntypes, -1, dtype=int)
    pos_in_nsel[nsel_arr] = np.arange(len(nsel_arr))
    nsel_mask = np.isin(type_idx, nsel_arr)
    qatoms = np.asarray(q_atoms)[type_idx]
    qwc = np.asarray(q_wc)[pos_in_nsel[type_idx[nsel_mask]]]
    return qatoms, qwc


def validate_type_names(names, elements):
    """Check shared DeepMD labels against ordered ExtXYZ atomic numbers."""
    if names is None or elements is None:
        return
    # A native set may omit trailing species, but cannot renumber a shared ID.
    from ase.data import atomic_numbers

    for index, (name, number) in enumerate(zip(names, elements)):
        if name not in atomic_numbers or atomic_numbers[name] != number:
            raise ValueError(
                f"Inconsistent species at type {index}: type_map.raw label {name!r} does not match "
                f"chemical_types atomic number {number}. Supply matching element names and type order."
            )


def resolve_species_names(
    deepmd_type_map=None,
    chemical_types=None,
) -> tuple[str, ...] | None:
    """Resolve ordered species names from DeepMD type_map.raw and/or ExtXYZ atomic numbers."""
    names = None if deepmd_type_map is None else tuple(str(name) for name in deepmd_type_map)
    if chemical_types is None:
        return names
    from ase.data import chemical_symbols

    converted = []
    for number in chemical_types:
        z_int = int(number)
        if z_int <= 0 or z_int >= len(chemical_symbols):
            raise ValueError(f"Invalid atomic number in chemical_types: {number}.")
        converted.append(chemical_symbols[z_int])
    element_names = tuple(converted)
    if names is not None:
        validate_type_names(names, chemical_types)
        return names if len(names) >= len(element_names) else element_names
    return element_names


def validate_species(
    config,
    types,
    chemical_types=None,
    ntypes=None,
    *,
    deepmd_type_map=None,
    require_matching_metadata: bool = False,
):
    """Validate shared type IDs. Reject partial metadata when cross-model identity is required."""
    if ntypes is not None and config["ntypes"] != ntypes:
        raise ValueError("Models sharing neighbor tables must have the same type count.")
    assert_type_idx_in_valid_types(types, config.get("valid_types", range(config["ntypes"])))
    elements = config.get("chemical_types")
    if elements is not None and chemical_types is not None and not np.array_equal(elements, chemical_types):
        raise ValueError("Inconsistent chemical_types between data and model or between models.")
    names = config.get("deepmd_type_map")
    if names is not None and deepmd_type_map is not None:
        for index, (model_name, data_name) in enumerate(zip(names, deepmd_type_map)):
            if model_name != data_name:
                raise ValueError(f"Inconsistent type_map.raw at type {index}: {model_name!r} vs {data_name!r}.")
    if require_matching_metadata:
        model_has_meta = elements is not None or names is not None
        data_has_meta = chemical_types is not None or deepmd_type_map is not None
        if model_has_meta != data_has_meta:
            raise ValueError(
                "Cannot verify species order when only one side provides element metadata "
                "(type_map.raw or chemical_types). Supply matching element metadata on both sides."
            )
    validate_type_names(names, chemical_types)
    validate_type_names(deepmd_type_map, elements)
    selected = config.get("nsel")
    if config.get("atomic") and selected is not None:
        assert_type_idx_in_valid_types(selected, config["valid_types"])
        if len(set(selected)) != len(selected):
            raise ValueError("Repeated species in atomic selection.")


def assert_type_idx_in_valid_types(type_idx, valid_types):
    '''Reject atom types the model was not trained on.'''
    type_idx = np.asarray(type_idx)
    valid = np.isin(type_idx, np.asarray(valid_types))
    if not valid.all():
        bad = sorted(set(type_idx[~valid].tolist()))
        raise ValueError(
            f"type index {bad} out of trained scope of model "
            f"(valid_types={list(valid_types)}).")


def atomic_inverse_perm(type_idx, nsel):
    '''Permutation mapping the model's atomic output (atoms of nsel types,
    grouped by type in nsel order, stable-sorted within each type) back to
    raw atom order among nsel-typed atoms. Returns shape (M,) with
    M = sum(count[t] for t in nsel).'''
    type_idx = np.asarray(type_idx)
    if len(nsel) == 0:
        return np.zeros((0,), dtype=int)
    sorted_nsel = np.concatenate(
        [np.where(type_idx == t)[0] for t in nsel])
    return np.argsort(sorted_nsel, kind='stable')


def get_mask_by_device(type_count, sharded=True, K=None):
    '''
        For multiple-device partitioning, ghost atoms are padded.
        Returns a binary mask indicating the valid atoms, optionally sharded by device.
    '''
    K = jax.device_count() if K is None else K
    mask = np.concatenate([
                np.concatenate([np.ones(count, dtype=bool),
                        np.zeros((-count%K,), dtype=bool)
                        ]).reshape(K, -1)
                for count in type_count
                ],
            axis=1).reshape(-1)
    # Keep static closure constants on the host in multi-process JAX.
    return jax.lax.with_sharding_constraint(mask, PSpec('atom')) if sharded else mask


def _pad_to(array, axis, size):
    """Zero-pad `array` along `axis` up to `size`."""
    pad = [(0, 0)] * array.ndim
    pad[axis] = (0, size - array.shape[axis])
    return jnp.pad(array, pad)


class stacked_embedding_net(nn.Module):
    """All (center type i, neighbor type j) embedding nets evaluated as one batched network (non-compressed path).

    Inputs are padded to a common (N_max, M_max) so that the Y*Y small MLPs become one einsum per layer.
    Parameters carry two leading batch axes (A centers, B neighbor types).
    """
    widths: tuple
    @nn.compact
    def __call__(self, sr_abnm, R_abnxm):
        A, B = sr_abnm.shape[:2]
        init_k = nn.initializers.he_normal(in_axis=-2, out_axis=-1, batch_axis=(0, 1))
        x = sr_abnm[..., None]
        for i, width in enumerate(self.widths):
            if i:
                x = lax.optimization_barrier(x)
            fan_in = 1 if i == 0 else self.widths[i-1]
            kernel = self.param('kernel_%d' % i, init_k, (A, B, fan_in, width))
            bias = self.param('bias_%d' % i, std_init, (A, B, width))
            y = jnp.einsum('abnmc,abcd->abnmd', x, kernel) + bias[:, :, None, None, :]
            if i == 0:
                x = nn.tanh(y)
            else:
                Z = width / self.widths[i-1]
                assert Z.is_integer()
                x = nn.tanh(y) + jnp.repeat(x, int(Z), axis=-1)
        # reduce over neighbor type b and neighbor index m
        return jnp.einsum('abnxm,abnmw->anxw', R_abnxm, x)


def batched_descriptor(module, sr_nm, R_nm, nsel, widths):
    """Pad per-pair arrays to dense stacks, run the stacked embedding net, and return T of shape (sum N_i, X, W).

    sr_nm[i][j]: (N_i, M_j); R_nm[a][j]: (N_i, X, M_j) for a-th selected center type.
    """
    n_sizes = [R_nm[a][0].shape[0] for a in range(len(R_nm))]
    m_sizes = [r.shape[-1] for r in R_nm[0]]
    n_max, m_max = max(n_sizes), max(m_sizes)
    sr_stack, R_stack = [], []
    for a, i in enumerate(nsel):
        sr_stack.append(jnp.stack([_pad_to(_pad_to(s, 1, m_max), 0, n_max) for s in sr_nm[i]]))
        R_stack.append(jnp.stack([_pad_to(_pad_to(r, 2, m_max), 0, n_max) for r in R_nm[a]]))
    sr_abnm, R_abnxm = jnp.stack(sr_stack), jnp.stack(R_stack)
    T_anxw = stacked_embedding_net(tuple(widths))(sr_abnm, R_abnxm)
    return jnp.concatenate([T_anxw[a, :n_sizes[a]] for a in range(len(n_sizes))], axis=0)


class stacked_fitting_net(nn.Module):
    """One fitting net per atom type evaluated as a single batched network; returns a list of (N_t, 1)."""
    widths: tuple
    @nn.compact
    def __call__(self, G_list):
        sizes = [g.shape[0] for g in G_list]
        n_max, A = max(sizes), len(G_list)
        x = jnp.stack([_pad_to(g, 0, n_max) for g in G_list])
        init_k = nn.initializers.variance_scaling(
            0.5, "fan_avg", "truncated_normal", in_axis=-2, out_axis=-1, batch_axis=(0,),
        )
        for i, width in enumerate(self.widths):
            x_prev = x
            kernel = self.param('kernel_%d' % i, init_k, (A, x.shape[-1], width))
            bias = self.param('bias_%d' % i, std_init, (A, width))
            x = nn.tanh(jnp.einsum('anc,acd->and', x, kernel) + bias[:, None, :])
            if i > 0 and width == self.widths[i-1]:
                dt = self.param('dt%d' % i, fit_dt_init, (A, width))
                x = x * dt[:, None, :] + x_prev
        initializer = nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,))
        kernel = self.param('kernel_out', initializer, (A, x.shape[-1], 1))
        bias = self.param('bias_out', zeros_init, (A, 1))
        y = jnp.einsum('anc,acd->and', x, kernel) + bias[:, None, :]
        return [y[a, :sizes[a]] for a in range(A)]


def packed_pairs(coord, box, counts, cutoff, capacities, neighbors=None, return_slots=False, atom_mask=None):
    """Return displacements and radii with axes (center type, neighbor type, center, slot).

    Coordinates in angstrom must be type sorted. Only single-image cells are supported.
    Invalid local neighbor indices and padded centers contribute zero.
    """
    counts = np.asarray(counts)
    offsets = np.cumsum(counts) - counts
    local = np.arange(max(counts))
    valid = local < counts[:, None]
    indices = np.where(valid, offsets[:, None] + local, 0)
    if atom_mask is not None:
        valid = jnp.asarray(valid) & atom_mask[indices]
    centers = coord[indices]
    if neighbors is None and capacities is None:
        targets = centers[None, :, None]
        active = valid[None, :, None, :]
    else:
        width = max(capacities)
        if neighbors is None:
            delta = shift(coord[None] - coord[:, None], box)
            mask = ((delta ** 2).sum(-1) < cutoff ** 2) & ~jnp.eye(len(coord), dtype=bool)
            slots = jnp.arange(len(local), dtype=jnp.int32)
            sentinel = jnp.asarray(counts, dtype=jnp.int32)[:, None]
            choices = jnp.where(mask[:, indices] & valid, slots, sentinel)
            if width > len(local):
                choices = jnp.pad(choices, ((0, 0), (0, 0), (0, width - len(local))), constant_values=len(local))
            nearest = -lax.top_k(-choices, width)[0]
            neighbors = nearest[indices].transpose(0, 2, 1, 3)
        active = neighbors < counts[None, :, None, None]
        active &= np.arange(width) < np.asarray(capacities)[None, :, None, None]
        targets = coord[jnp.where(active, neighbors + offsets[None, :, None, None], 0)]
    active = active & valid[:, None, :, None]
    delta = shift(targets - centers[:, None, :, None], box)
    delta = jnp.where(active[..., None], delta, 0)
    radius = jnp.linalg.norm(jnp.where(jnp.abs(delta) > 1e-15, delta, 1e-15), axis=-1)
    radius = jnp.where(active, radius, 0)
    if return_slots:
        return delta, radius, neighbors
    return delta, radius


def packed_descriptor(coord, box, counts, params, capacities, neighbors):
    """Evaluate single-image geometry and embedding without tracing a separate graph per pair."""
    if neighbors is not None:
        capacities = tuple(entry.shape[1] for entry in neighbors[0])
        neighbors = jnp.stack([
            jnp.stack([jnp.pad(entry, ((0, max(counts) - len(entry)), (0, max(capacities) - entry.shape[1])),
                               constant_values=int(counts[j])) for j, entry in enumerate(row)])
            for row in neighbors
        ])
    delta, radius = packed_pairs(coord, box, counts, params['rcut'], capacities, neighbors)
    radial = sr(radius, params['rcut'])
    mean = jnp.asarray(params['sr_mean'])[:, None, None, None]
    scale = jnp.asarray(params['sr_std'])[:, None, None, None]
    directions = delta / (radius[..., None] + 1e-16)
    directions = directions.swapaxes(-1, -2)
    environment = jax.vmap(jax.vmap(environment_matrix, in_axes=(0, 0, None)), in_axes=(0, 0, None))
    matrix = environment(radial / scale, directions, params['use_2nd'])
    features = stacked_embedding_net(tuple(params['embed_widths']))((radial - mean) / scale, matrix)
    return jnp.concatenate([features[i, :size] for i, size in enumerate(counts)])


def unstack_networks(parameters, params):
    """Restore the original module layout for the native polynomial compressor."""
    result = {name: value for name, value in parameters.items() if not name.startswith('stacked_')}
    count = len(params['sr_mean'])
    for kind in ('embedding', 'fitting'):
        source = parameters['stacked_' + kind + '_net_0']
        embedding = kind == 'embedding'
        layers = len(params['embed_widths' if embedding else 'fit_widths'])
        for index in range(count ** 2 if embedding else count):
            position = divmod(index, count) if embedding else index
            module = {}
            for layer in range(layers if embedding else layers + 1):
                suffix = str(layer) if layer < layers else 'out'
                module[f'Dense_{layer}'] = {
                    key: source[f'{key}_{suffix}'][position] for key in ('kernel', 'bias')
                }
                if f'dt{layer}' in source:
                    module[f'dt{layer}'] = source[f'dt{layer}'][position]
            result[f'{kind}_net_{index}'] = module
    return result


def stack_modules(params, prefix, start, count, stride=1):
    """Stack independently initialized Flax modules in center-major pair order."""
    modules = [params[f"{prefix}_{start + stride * index}"] for index in range(count)]
    return jax.tree.map(lambda *items: jnp.stack(items), *modules)


def pack_type_params(native, count, mp, *, atomic=False, nsel=None):
    """Preserve native module numbering for energy, dplr, and selected-center atomic models."""
    if not atomic:
        pairs = count ** 2
        result = {
            "Tbias": native["Tbias"],
            "fitting_net_blocks": stack_modules(native, "fitting_net", 0, count),
            "embeddings": tuple(
                stack_modules(native, "embedding_net", group * pairs, pairs)
                for group in range(4 if mp else 1)
            ),
        }
        if mp:
            result["projections"] = tuple(
                stack_modules(native, "linear_norm", offset, pairs, 4)
                for offset in range(4)
            )
        return result

    sel_list = [int(t) for t in (nsel if nsel is not None else range(count))]
    n_sel = len(sel_list)
    sel_pairs = n_sel * count
    all_pairs = count ** 2
    if not mp:
        return {
            "Tbias": native["Tbias"],
            "fitting_net_blocks": stack_modules(native, "fitting_net", 0, n_sel),
            "embeddings": (stack_modules(native, "embedding_net", 0, sel_pairs),),
        }

    group_specs = (
        (0, sel_pairs),
        (sel_pairs, all_pairs),
        (sel_pairs + all_pairs, all_pairs),
        (sel_pairs + 2 * all_pairs, sel_pairs),
    )
    result = {
        "Tbias": native["Tbias"],
        "fitting_net_blocks": stack_modules(native, "fitting_net", 0, n_sel),
        "embeddings": tuple(
            stack_modules(native, "embedding_net", start, length)
            for start, length in group_specs
        ),
        "projections": tuple(
            stack_modules(native, "linear_norm", offset, sel_pairs, 4)
            for offset in range(4)
        ),
    }
    # Match projection order and the checkpoint unpacker, including unsorted nsel.
    layer_norm_keys = [f"layer_norm_{i}_{j}" for i in sel_list for j in range(count)]
    if not all(key in native for key in layer_norm_keys):
        # Partial vocabularies store trained-species positions instead of raw IDs.
        layer_norm_keys = sorted(
            (key for key in native if key.startswith("layer_norm_")),
            key=lambda key: tuple(int(part) for part in key.split("_")[2:]),
        )
    if layer_norm_keys:
        result["atomic_layer_norms"] = jnp.stack([native[k] for k in layer_norm_keys])
    return result


def unpack_type_params(weights, *, nsel=None, ntypes=None):
    """Restore native Flax keys for compression and independent reference checks."""
    native = {"Tbias": weights["Tbias"]}

    def restore(group, prefix, start=0, stride=1):
        for index in range(len(jax.tree.leaves(group)[0])):
            native[f"{prefix}_{start + stride * index}"] = jax.tree.map(lambda values: values[index], group)

    restore(weights["fitting_net_blocks"], "fitting_net")
    for group in weights["embeddings"]:
        restore(group, "embedding_net", sum(key.startswith("embedding_net_") for key in native))
    for offset, group in enumerate(weights.get("projections", ())):
        restore(group, "linear_norm", offset, 4)
    if "atomic_layer_norms" in weights and nsel is not None and ntypes is not None:
        norms = weights["atomic_layer_norms"]
        cursor = 0
        for sel_i in nsel:
            for nbr_j in range(int(ntypes)):
                native[f"layer_norm_{int(sel_i)}_{nbr_j}"] = norms[cursor]
                cursor += 1
    return native


def selected_type_blocks(types, nsel, valid_types, block_size, sel_blocks=None, all_blocks=None, padded_sel_atoms=None):
    """Build selected-center blocks and full target-species blocks for atomic models.

    Only atoms whose species is in ``nsel`` populate center blocks, eliminating
    unselected center rows (e.g. 2/3 of atoms for Oxygen-only Deep Wannier in water),
    while all active species remain available in the target neighbor table with
    per-species capacities.
    """
    types_np = np.asarray(types, dtype=np.int32)
    valid_types_np = np.asarray(valid_types, dtype=np.int32)
    valid_pos_lut = np.full(int(valid_types_np.max()) + 1 if len(valid_types_np) else 1, -1, dtype=np.int32)
    valid_pos_lut[valid_types_np] = np.arange(len(valid_types_np), dtype=np.int32)

    # Full target pool across all active species present in types_np.
    target_indices, target_valid, active, target_species, target_starts, n_real_atoms = type_blocks(
        types_np, block_size, all_blocks
    )

    nsel_list = [int(t) for t in nsel]
    sel_active_entries = []
    for z_idx, raw_t in enumerate(nsel_list):
        atom_ids = np.flatnonzero(types_np == raw_t).astype(np.int32)
        if len(atom_ids) > 0:
            sel_active_entries.append((z_idx, raw_t, int(valid_pos_lut[raw_t]), atom_ids))

    sel_lengths = [(len(entry[3]) + block_size - 1) // block_size for entry in sel_active_entries]
    sel_starts = np.cumsum([0] + sel_lengths[:-1], dtype=np.int32) if sel_lengths else np.zeros((0,), dtype=np.int32)
    total_sel_blocks = int(sum(sel_lengths)) if sel_blocks is None else int(sel_blocks)
    total_sel_blocks = max(1, total_sel_blocks)

    sel_indices = np.zeros((total_sel_blocks, block_size), dtype=np.int32)
    sel_mask = np.zeros((total_sel_blocks, block_size), dtype=bool)
    sel_z_idx = np.zeros((total_sel_blocks,), dtype=np.int32)
    sel_raw_type = np.zeros((total_sel_blocks,), dtype=np.int32)
    sel_valid_pos = np.zeros((total_sel_blocks,), dtype=np.int32)

    # Map each raw nsel-typed atom to its slot inside (total_sel_blocks * block_size).
    atom_to_sel_slot = np.full(len(types_np), 0, dtype=np.int32)
    for (z_idx, raw_t, v_pos, atom_ids), start_blk, length_blk in zip(sel_active_entries, sel_starts, sel_lengths):
        sel_z_idx[start_blk : start_blk + length_blk] = z_idx
        sel_raw_type[start_blk : start_blk + length_blk] = raw_t
        sel_valid_pos[start_blk : start_blk + length_blk] = v_pos
        count_t = len(atom_ids)
        sel_indices[start_blk:].reshape(-1)[:count_t] = atom_ids
        sel_mask[start_blk:].reshape(-1)[:count_t] = True
        slot_base = int(start_blk) * block_size
        atom_to_sel_slot[atom_ids] = np.arange(slot_base, slot_base + count_t, dtype=np.int32)

    raw_nsel_atoms = np.flatnonzero(np.isin(types_np, np.asarray(nsel_list, dtype=np.int32))).astype(np.int32)
    real_sel_count = int(len(raw_nsel_atoms))
    out_len = real_sel_count if padded_sel_atoms is None else int(padded_sel_atoms)
    out_gather_idx = np.zeros((max(1, out_len),), dtype=np.int32)
    out_valid_mask = np.zeros((max(1, out_len),), dtype=bool)
    if real_sel_count > 0:
        out_gather_idx[:real_sel_count] = atom_to_sel_slot[raw_nsel_atoms]
        out_valid_mask[:real_sel_count] = True

    return (
        sel_indices,
        sel_mask,
        active,
        sel_z_idx,
        sel_raw_type,
        sel_valid_pos,
        target_indices,
        target_valid,
        target_species,
        target_starts,
        out_gather_idx,
        out_valid_mask,
        np.int32(max(1, real_sel_count)),
        n_real_atoms,
    )


def type_blocks(types, block_size, blocks=None):
    """Map type-sorted center blocks to the original atom order, keeping padding masked."""
    types = np.asarray(types)
    active, counts = np.unique(types, return_counts=True)
    lengths = (counts + block_size - 1) // block_size
    starts = np.cumsum(lengths) - lengths
    blocks = int(lengths.sum()) if blocks is None else blocks
    indices = np.zeros((blocks, block_size), np.int32)
    mask = np.zeros_like(indices, bool)
    species = np.zeros(blocks, np.int32)
    for index, (kind, start, length, count) in enumerate(zip(active, starts, lengths, counts)):
        species[start:start + length] = index
        indices[start:].reshape(-1)[:count] = np.flatnonzero(types == kind)
        mask[start:].reshape(-1)[:count] = True
    return (indices, mask, active.astype(np.int32), species, (starts * block_size).astype(np.int32),
            np.int32(len(types)))


def block_relative_coord(coord, box, runtime, lattice, width, external, cutoff, tile_counts=()):
    """Return blocked displacements and global target slots, retaining native image selection."""
    indices, valid, active, species, starts, _ = runtime
    centers = coord[indices]
    blocks, size = indices.shape
    flat = centers.reshape(-1, 3)
    if external is None:
        slots = jnp.arange(len(flat), dtype=jnp.int32)
        target_type = jnp.repeat(species, size)
        if (width and len(flat) >= CELL_LIST_THRESHOLD and lattice.get("ortho", False)
                and len(lattice.get("lattice_cand", ())) == 1):
            targets = _cell_blocks(
                coord, box, cutoff, indices, valid, indices, valid,
                target_type, width, tile_counts, len(active),
                check_capacity=not lattice.get("verified_capacity", False),
            )
        elif width:
            displacement = shift(flat[None] - flat[:, None], box, lattice.get("ortho", False))
            nearby = (displacement ** 2).sum(-1) < cutoff ** 2
            # A periodic copy of the center may be a real neighbor in very small cells.
            if len(lattice.get("lattice_cand", ())) <= 1:
                nearby &= ~jnp.eye(len(flat), dtype=bool)
            else:
                self_image = jnp.any((box ** 2).sum(-1) < cutoff ** 2)
                nearby &= self_image | ~jnp.eye(len(flat), dtype=bool)
            # The target array is already type sorted. Select neighbors once per center
            # and use prefix counts at the type boundaries to recover each local list.
            nearby &= valid.ravel()[None, :]
            tile_size = width // max(tile_counts) if tile_counts else width
            counts = tile_counts or (1,) * len(active)
            kinds = np.repeat(np.arange(len(active)), counts)
            offsets = np.concatenate([np.arange(count * tile_size) for count in counts])
            capacity = min(len(flat), len(offsets))
            choices = jnp.where(nearby, slots, len(flat))
            ordered = -lax.top_k(-choices, capacity)[0]
            prefix = jnp.cumsum(nearby, axis=1, dtype=jnp.int32) - nearby
            rank = prefix[:, starts[kinds]]
            rank = rank[:, :, None] + offsets.reshape(len(kinds), tile_size).astype(np.int32)
            targets = jnp.take_along_axis(
                ordered, rank.reshape(len(flat), -1), axis=1, mode='fill', fill_value=len(flat),
            )
            targets = targets.reshape(blocks, size, len(kinds), tile_size).transpose(0, 2, 1, 3)
            same_type = target_type[targets] == kinds[None, :, None, None]
            targets = jnp.where(same_type, targets, len(flat))
        else:
            # Static dense evaluation outside the pre-scanned training dataset.
            eligible = (target_type == jnp.arange(len(active))[:, None]) & valid.ravel()
            local = jnp.arange(lattice["dense_width"])
            targets = starts[:, None] + local
            targets = jnp.where(
                (targets < len(flat)) & eligible[jnp.arange(len(active))[:, None], targets], targets,
                len(flat),
            )
            targets = jnp.broadcast_to(targets[None, :, None], (blocks, len(active), size, len(local)))
    else:
        targets = external
    keep = (targets < len(flat)) & valid[:, None, :, None]
    targets = jnp.where(keep, targets, 0)
    delta = shift(flat[targets] - centers[:, None, :, None], box, lattice.get("ortho", False))
    candidates = lattice.get("lattice_cand", ())
    if len(candidates) > 1:
        images = delta[..., None, :] - jnp.asarray(candidates) @ box
        limit = lattice["lattice_max"]
        if limit < len(candidates):
            distance = block_distance(images)
            order = jnp.argpartition(distance, limit, axis=-1)[..., :limit]
            images = jnp.take_along_axis(images, order[..., None], axis=-2)
        delta = images.reshape(*targets.shape[:-1], -1, 3)
        keep = jnp.repeat(keep, limit, axis=-1)
        targets = jnp.repeat(targets, limit, axis=-1)
    delta = jnp.where(keep[..., None], delta, 0)
    return delta, jnp.where(keep, block_distance(delta), 0), targets


def block_distance(delta):
    """Use the native coordinate floor before taking the Euclidean norm."""
    return jnp.linalg.norm(jnp.where(jnp.abs(delta) > 1e-15, delta, 1e-15), axis=-1)


def block_neighbor_list(neighbors, runtime, counts, images, tile):
    """Pack only required MD columns, preserving per-type order and repeated image slots."""
    indices, _, active, _, starts, _ = runtime
    widths = [max(neighbors[i][j].shape[1] // images for i in active) for j in active]
    widths = [width + (-width % tile) for width in widths]
    if not sum(widths):
        widths[0] = tile
    rows = []
    for i in active:
        columns = []
        for column, j in enumerate(active):
            # MD already repeats each target once per retained image. Geometry expands them once.
            local = neighbors[i][j][:, ::images]
            converted = jnp.where(local < counts[j], local + starts[column], indices.size)
            padding = ((0, -counts[i] % indices.shape[1]), (0, widths[column] - local.shape[1]))
            columns.append(jnp.pad(converted, padding, constant_values=indices.size))
        rows.append(jnp.concatenate(columns, axis=1))
    kinds = np.repeat(np.arange(len(active)), widths)
    slots = jnp.concatenate(rows).reshape(*indices.shape, -1, tile).transpose(0, 2, 1, 3)
    return slots, kinds[::tile]


def compact_neighbor_columns(radius, cutoff, counts, limits, output_width=None):
    """Return stable per-type neighbor columns and whether every in-cutoff edge fits.

    Counts and limits are in input and output tiles, respectively. A training
    input tile can include multiple images. Prefix differences give local ranks
    without sorting each species or dropping edges when a type is over capacity.
    """
    blocks, tiles, size, width = radius.shape
    distances = radius.transpose(0, 2, 1, 3).reshape(blocks * size, tiles * width)
    valid = (distances > 1e-14) & (distances < cutoff)
    boundaries = np.cumsum(np.r_[0, counts]) * width
    output_width = output_width or width
    offsets = np.cumsum(np.r_[0, limits]) * output_width
    kinds = np.repeat(np.arange(len(counts)), counts * width)
    prefix = jnp.pad(jnp.cumsum(valid, axis=1, dtype=jnp.int32), ((0, 0), (1, 0)))
    totals = jnp.diff(prefix[:, boundaries], axis=1)
    fits = jnp.all(totals <= limits * output_width)
    rank = prefix[:, :-1] - prefix[:, boundaries[kinds]] + offsets[kinds]
    destination = jnp.where(valid, rank, offsets[-1])
    compact = jnp.full((blocks * size, offsets[-1]), tiles * width, dtype=jnp.int32)
    rows = jnp.arange(blocks * size)[:, None]
    compact = compact.at[rows, destination].set(jnp.arange(tiles * width, dtype=jnp.int32), mode="drop")
    return compact.reshape(blocks, size, -1, output_width).transpose(0, 2, 1, 3), fits


def selected_block_relative_coord(coord, box, runtime, lattice, width, external, cutoff, tile_counts=()):
    """Compute blocked displacements from selected center blocks (nsel) to all active target species."""
    (
        sel_indices,
        sel_valid,
        active,
        _sel_z_idx,
        _sel_raw_type,
        _sel_valid_pos,
        target_indices,
        target_valid,
        target_species,
        target_starts,
        _out_gather_idx,
        _out_valid_mask,
        _real_sel_count,
        _n_real_atoms,
    ) = runtime
    centers = coord[sel_indices]
    sel_blocks, size = sel_indices.shape
    flat_targets = coord[target_indices].reshape(-1, 3)
    n_flat = len(flat_targets)
    if external is None:
        slots = jnp.arange(n_flat, dtype=jnp.int32)
        target_type = jnp.repeat(target_species, size)
        if (width and len(flat_targets) >= CELL_LIST_THRESHOLD and lattice.get("ortho", False)
                and len(lattice.get("lattice_cand", ())) == 1):
            targets = _cell_blocks(
                coord, box, cutoff, sel_indices, sel_valid, target_indices, target_valid,
                target_type, width, tile_counts, len(active),
                check_capacity=not lattice.get("verified_capacity", False),
            )
        elif width:
            flat_centers = centers.reshape(-1, 3)
            displacement = shift(flat_targets[None] - flat_centers[:, None], box, lattice.get("ortho", False))
            nearby = (displacement ** 2).sum(-1) < cutoff ** 2
            same_atom = sel_indices.reshape(-1)[:, None] == target_indices.reshape(-1)[None, :]
            if len(lattice.get("lattice_cand", ())) <= 1:
                nearby &= ~same_atom
            else:
                self_image = jnp.any((box ** 2).sum(-1) < cutoff ** 2)
                nearby &= self_image | ~same_atom
            nearby &= target_valid.ravel()[None, :] & sel_valid.ravel()[:, None]
            tile_size = width // max(tile_counts) if tile_counts else width
            counts = tile_counts or (1,) * len(active)
            kinds = np.repeat(np.arange(len(active)), counts)
            offsets = np.concatenate([np.arange(count * tile_size) for count in counts])
            capacity = min(n_flat, len(offsets))
            choices = jnp.where(nearby, slots, n_flat)
            ordered = -lax.top_k(-choices, capacity)[0]
            prefix = jnp.cumsum(nearby, axis=1, dtype=jnp.int32) - nearby
            rank = prefix[:, target_starts[kinds]]
            rank = rank[:, :, None] + offsets.reshape(len(kinds), tile_size).astype(np.int32)
            targets = jnp.take_along_axis(
                ordered, rank.reshape(len(flat_centers), -1), axis=1, mode="fill", fill_value=n_flat
            )
            targets = targets.reshape(sel_blocks, size, len(kinds), tile_size).transpose(0, 2, 1, 3)
            same_type = target_type[targets] == kinds[None, :, None, None]
            targets = jnp.where(same_type, targets, n_flat)
        else:
            eligible = (target_type == jnp.arange(len(active))[:, None]) & target_valid.ravel()
            local = jnp.arange(lattice["dense_width"])
            targets = target_starts[:, None] + local
            targets = jnp.where(
                (targets < n_flat) & eligible[jnp.arange(len(active))[:, None], targets],
                targets,
                n_flat,
            )
            targets = jnp.broadcast_to(targets[None, :, None], (sel_blocks, len(active), size, len(local)))
    else:
        targets = external
    keep = (targets < n_flat) & sel_valid[:, None, :, None]
    targets = jnp.where(keep, targets, 0)
    delta = shift(flat_targets[targets] - centers[:, None, :, None], box, lattice.get("ortho", False))
    candidates = lattice.get("lattice_cand", ())
    if len(candidates) > 1:
        images = delta[..., None, :] - jnp.asarray(candidates) @ box
        limit = lattice["lattice_max"]
        if limit < len(candidates):
            distance = block_distance(images)
            order = jnp.argpartition(distance, limit, axis=-1)[..., :limit]
            images = jnp.take_along_axis(images, order[..., None], axis=-2)
        delta = images.reshape(*targets.shape[:-1], -1, 3)
        keep = jnp.repeat(keep, limit, axis=-1)
        targets = jnp.repeat(targets, limit, axis=-1)
    delta = jnp.where(keep[..., None], delta, 0)
    return delta, jnp.where(keep, block_distance(delta), 0), targets


def selected_block_neighbor_list(neighbors, runtime, counts, nsel, images, tile):
    """Pack external MD neighbor lists for selected center species only."""
    (
        sel_indices,
        _sel_valid,
        active,
        _sel_z_idx,
        _sel_raw_type,
        _sel_valid_pos,
        target_indices,
        _target_valid,
        _target_species,
        target_starts,
        *_rest,
    ) = runtime
    sel_active = [int(t) for t in nsel if int(t) in set(int(a) for a in active)]
    if not sel_active:
        widths = [tile] + [0] * (len(active) - 1)
        kinds = np.repeat(np.arange(len(active)), widths)
        empty = jnp.full(
            (sel_indices.shape[0], sum(widths) // tile, sel_indices.shape[1], tile), target_indices.size,
            dtype=jnp.int32,
        )
        return empty, kinds[::tile]

    widths = [max(neighbors[i][j].shape[1] // images for i in sel_active) for j in active]
    widths = [width + (-width % tile) for width in widths]
    if not sum(widths):
        widths[0] = tile
    rows = []
    block_size = sel_indices.shape[1]
    for i in sel_active:
        columns = []
        for column, j in enumerate(active):
            local = neighbors[i][j][:, ::images]
            converted = jnp.where(local < counts[j], local + target_starts[column], target_indices.size)
            padding = ((0, -counts[i] % block_size), (0, widths[column] - local.shape[1]))
            columns.append(jnp.pad(converted, padding, constant_values=target_indices.size))
        rows.append(jnp.concatenate(columns, axis=1))
    kinds = np.repeat(np.arange(len(active)), widths)
    slots = jnp.concatenate(rows).reshape(*sel_indices.shape, -1, tile).transpose(0, 2, 1, 3)
    return slots, kinds[::tile]

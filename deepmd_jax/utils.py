import jax.numpy as jnp
import jax
from jax import lax, vmap, jacfwd
from functools import partial
from typing import NamedTuple
import numpy as np
import flax.linen as nn
import pickle, os, re
from scipy.interpolate import PPoly, BPoly
from jax.sharding import PartitionSpec as PSpec
from jax.custom_batching import custom_vmap
from . import _print as print, mesh

@jax.jit
def norm_ortho_box(coord, box):
    '''
        Compute the closest distance to a lattice in a orthorhombic system.
    '''
    if box.shape == (3,3):
        box = jnp.diag(box)
    shifted_coord = (coord - box/2) % box - box/2
    return jnp.linalg.norm(shifted_coord, axis=-1)

def shift(coord, box, ortho=False): # shift coordinates to the parallelepiped around the origin
    if ortho:
        box = jnp.diag(box)
        return (coord - box/2) % box - box/2
    else:
        fractional_coord = coord @ jnp.linalg.inv(box)
        fractional_coord = (fractional_coord - 0.5) % 1 - 0.5
        return fractional_coord @ box

def sr(r, rcut): # 1/r with smooth cutoff at rcut
    t = r / rcut
    # jax.debug.print("🤯 {x} 🤯", x=t.tangent)
    return (r>1e-14) * (t<1) / (r+1e-15) * (1-3*t**2+2*t**3)

def split(array, type_count, axis=0, K=1): # split array by idx into list of subarrays with device count K
    type_idx = np.cumsum(list(type_count))
    if K == 1:
        return jnp.split(array, type_idx[:-1], axis)
    if axis < 0:
        axis += len(array.shape)
    array = array.reshape(array.shape[:axis] + (K,-1) + array.shape[axis+1:])
    return [x.reshape(x.shape[:axis]+(-1,)+x.shape[axis+2:]) for x in jnp.split(array, type_idx[:-1], axis=axis+1)]

def concat(array_list, axis=0, K=1): # concatenate subarray into list of arrays with device count K
    if K == 1:
        return jnp.concatenate(array_list, axis=axis)
    if axis < 0:
        axis += len(array_list[0].shape)
    return jnp.concatenate([array.reshape(array.shape[:axis]+(K,-1)+array.shape[axis+1:]) for array in array_list],
                           axis=axis+1).reshape(array_list[0].shape[:axis]+(-1,)+array_list[0].shape[axis+1:])

def tensor_3to6(x, axis, bias=0):
    return jnp.concatenate([x**2-bias, 2**0.5 * x * jnp.roll(x,shift=1,axis=axis)], axis=axis)

def _map_atoms(fn, K, in_specs, out_specs):
    return jax.shard_map(fn,mesh=mesh,in_specs=in_specs,out_specs=out_specs) if K>1 else fn

def environment_matrix(sr_nm, x_n3m, use_2nd):
    x_nm,y_nm,z_nm = x_n3m[:,0],x_n3m[:,1],x_n3m[:,2]
    R = [sr_nm] + [3**.5*sr_nm*v for v in (x_nm,y_nm,z_nm)]
    if use_2nd:
        R += [3*sr_nm*(v**2-1/3) for v in (x_nm,y_nm,z_nm)] + [3*sr_nm*(2**.5*v*w) for v,w in ((x_nm,z_nm),(y_nm,x_nm),(z_nm,y_nm))]
    return jnp.stack(R,axis=1)

def invariant_features(T_nW, T_n3W, T_n6W, A, use_2nd):
    T_nYW = concat([T_nW[:,None],T_n3W],axis=1)
    T_axis_nYA = T_nYW[:,:,:A]
    if use_2nd:
        T_axis_nYA = concat([T_axis_nYA,tensor_3to6(T_n3W[:,:,A:2*A],axis=1)+T_n6W[:,:,A:2*A]],axis=1)
        T_nYW = concat([T_nYW,T_n6W],axis=1)
    return jnp.matmul(T_axis_nYA.swapaxes(1,2),T_nYW)

def gather_neighbors(x_MX, nbr_Nm, groups=32):
    N, m = nbr_Nm.shape
    B = min(groups, max(1, N//groups))
    n = -(-N//B)
    nbr_Bnm = jnp.pad(nbr_Nm, ((0,B*n-N),(0,0)), constant_values=len(x_MX)).reshape(B,n,m)
    x_BMX = jnp.broadcast_to(x_MX, (B,) + x_MX.shape)
    return vmap(lambda x,i: x[i])(x_BMX, nbr_Bnm).reshape(B*n,m,*x_MX.shape[1:])[:N]

def get_relative_coord(coord_N3, box_33, type_count, lattice_args, nbrs_nm=None, K=None):
    K = 1 if nbrs_nm is None else (jax.device_count() if K is None else K)
    specs = [[PSpec('atom')]*len(type_count) for _ in type_count]
    return _map_atoms(lambda q,b,n:_relative_coord(q,b,type_count,lattice_args,n,K),K,
        (PSpec(),PSpec(),specs),(specs,specs))(coord_N3,box_33,nbrs_nm)

def _relative_coord(coord_N3, box_33, type_count, lattice_args, nbrs_nm, K):
    if K>1:
        coord_N3, box_33 = [lax.pcast(x,'atom',to='varying') for x in (coord_N3,box_33)]
    x_n3m, r_nm = [], []
    coord_n3 = split(coord_N3, type_count, K=K)
    for i in range(len(type_count)):
        x, r = [], []
        for j in range(len(type_count)):
            N, M = type_count[i], len(coord_n3[j])
            if N * M == 0:
                M = M*lattice_args['lattice_max'] if nbrs_nm is None else nbrs_nm[i][j].shape[1]
                x_N3M = jnp.ones((N, 3, M), dtype=coord_N3.dtype)
                r_NM = jnp.ones((N, M), dtype=coord_N3.dtype)
            else:
                if nbrs_nm is None:
                    lattice_cand = jnp.array(lattice_args['lattice_cand'])
                    X, Y = len(lattice_cand), lattice_args['lattice_max']
                    x_N3M = shift(coord_n3[j] - coord_n3[i][:,None], box_33, lattice_args['ortho']).transpose(0,2,1)
                    if X > 1:
                        x_N3MX = x_N3M[...,None] - (lattice_cand @ box_33).T[:,None]
                        if X == Y:
                            x_N3M = x_N3MX.reshape(N,3,-1)
                        else:
                            r_NMX = jnp.linalg.norm(jnp.where(jnp.abs(x_N3MX) > 1e-15, x_N3MX, 1e-15), axis=1)
                            idx_NMY = jnp.argpartition(r_NMX, lattice_args['lattice_max'], axis=-1)[:,:,:lattice_args['lattice_max']]
                            x_N3M = jnp.take_along_axis(x_N3MX, idx_NMY[:,None], axis=-1).reshape(N,3,-1)
                    r_NM = jnp.linalg.norm(jnp.where(jnp.abs(x_N3M) > 1e-15, x_N3M, 1e-15), axis=1)
                else:
                    ortho = True if lattice_args is None else lattice_args['ortho']
                    center_n3 = coord_n3[i] if K == 1 else lax.dynamic_slice_in_dim(coord_n3[i],lax.axis_index('atom')*N,N)
                    x_N3M = shift(gather_neighbors(coord_n3[j], nbrs_nm[i][j],groups=max(1,32//K)) - center_n3[:,None], box_33, ortho).transpose(0,2,1)
                    r_NM = jnp.linalg.norm(jnp.where(jnp.abs(x_N3M) > 1e-15, x_N3M, 1e-15), axis=1) * (nbrs_nm[i][j] < len(coord_n3[j]))
                    x_N3M = x_N3M * (nbrs_nm[i][j] < len(coord_n3[j]))[:,None]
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
    return bool(devices) and all(d.platform == 'gpu' and not re.search(r'\bH20\b',d.device_kind)
        and (str(getattr(d,'compute_capability','')) == '8.0' or str(getattr(d,'compute_capability','')).startswith(('9.','10.'))) for d in devices)

_FAST_TF32 = fast_tf32(jax.devices())

def _dense_dot(a, b, dnums, precision=None, **kwargs):
    def exact(a,b): return lax.dot_general(a,b,dnums,precision=precision,**kwargs)
    if (_FAST_TF32 and not jax.config.x64_enabled and a.dtype == b.dtype == jnp.float32
            and a.ndim > 0 and b.ndim == 2 and a.shape[-1] == b.shape[0]
            and tuple(dnums[0][1]) == (0,) and tuple(dnums[0][0]) == (a.ndim-1,) and not any(dnums[1])
            and kwargs.get('preferred_element_type') in (None,jnp.float32)
            and precision is None and jax.config.jax_default_matmul_precision == 'float32'):
        def fast(a,b):
            C = max(4,-(-a.shape[-1]//2)*2)
            a = jnp.pad(a,((0,0),)*(a.ndim-1)+((0,C-a.shape[-1]),)).reshape(a.shape[:-1]+(C//2,2))
            b = jnp.pad(b,((0,C-b.shape[0]),(0,0))).reshape(C//2,2,b.shape[-1])
            # Avoid Shardy dropping algorithms on canonical matrix dots.
            return lax.dot_general(a,b,(((a.ndim-2,a.ndim-1),(0,1)),((),())),precision='TF32_TF32_F32_X3',**kwargs)
        return lax.platform_dependent(a,b,default=exact,cuda=fast)
    return exact(a,b)

Dense = partial(nn.Dense, dot_general=_dense_dot)

def embedding_polynomial(x_nm, coeff_nm6W):
    x_nm = x_nm.astype(jnp.result_type(x_nm, coeff_nm6W))
    return lax.polynomial(x_nm[...,None], [coeff_nm6W[...,i,:] for i in range(5,-1,-1)])

@custom_vmap
def _extra_matmul_batch(R,E):return jnp.array(False)
@_extra_matmul_batch.def_vmap
def _extra_matmul_batch_rule(size,batched,R,E):return jnp.array(True),False

_tf32_matmul = partial(jnp.matmul,precision='TF32_TF32_F32_X3')

@jax.custom_jvp
def _batched_accumulate(R_nXm, E_nmW):return lax.optimization_barrier(_tf32_matmul(R_nXm,E_nmW))

@_batched_accumulate.defjvp
def _batched_accumulate_jvp(primals, tangents):
    R, E = primals; dR, dE = tangents
    return _batched_accumulate(R,E), _batched_accumulate(dR,E) + _batched_accumulate(R,dE)

_batched_accumulate = jax.checkpoint(_batched_accumulate)

@jax.checkpoint
def embedding_accumulate(R_nXm, E_nmW):
    if (_FAST_TF32 and R_nXm.size and E_nmW.size and not jax.config.x64_enabled and R_nXm.dtype == E_nmW.dtype == jnp.float32
            and jax.config.jax_default_matmul_precision == 'float32'):
        def fast(R,E):
            # Only fusion/checkpoint boundaries differ under vmap, not arithmetic.
            batched=_extra_matmul_batch(lax.stop_gradient(R),lax.stop_gradient(E))
            return lax.cond(batched,_batched_accumulate,_tf32_matmul,R,E)
        return lax.platform_dependent(R_nXm,E_nmW,default=jnp.matmul,cuda=fast)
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
                    x = nn.tanh(x + self.param('bias',zeros_init,(self.widths[0],)))
                elif i == 0:
                    x = nn.tanh(Dense(self.widths[i], kernel_init=he_init, bias_init=std_init)(x))
                else:
                    Z = self.widths[i] / self.widths[i-1]
                    assert Z.is_integer() or (1/Z).is_integer()
                    x_prev = jnp.repeat(x, int(Z), axis=-1) if Z.is_integer() else x.reshape(x.shape[:-1]+(int(1/Z),int(x.shape[-1]*Z))).mean(-2)
                    if self.out_linear_only and i == len(self.widths) - 1:
                        x = jnp.repeat(Dense(self.widths[i-1], kernel_init=linear_init, use_bias=False)(x), int(Z), axis=-1)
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
            x = x[...,0] - srmin
            idx = (x / delta).astype(int)
            x0 = x - idx * delta
            if MEM_CAP is not None:
                Nchunks = int(poly_coeff.shape[-1] * x.nbytes / (jax.device_count() * MEM_CAP) + 1)
                print('# Low memory mode enabled with Nchunks =', Nchunks)
                pad = -len(idx) % Nchunks
                idx = jnp.pad(idx,((0,pad),(0,0))).reshape(Nchunks, -1, idx.shape[1])
                x0 = jnp.pad(x0,((0,pad),(0,0))).reshape(Nchunks, -1, x0.shape[1])
                reducer = jnp.pad(reducer,((0,pad),(0,0),(0,0))).reshape(Nchunks, -1, reducer.shape[1], reducer.shape[2])
                def body(inputs):
                    idx, x0, reducer = inputs
                    coeff = poly_coeff[idx]
                    embed = embedding_polynomial(x0, coeff)
                    return embedding_accumulate(reducer, embed)
                return lax.map(body, [idx,x0,reducer]).reshape(-1,reducer.shape[-2],poly_coeff.shape[-1])[:x.shape[0]]
            else:
                coeff = poly_coeff[idx]
                embed = embedding_polynomial(x0, coeff)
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
        y, norm = dense(x), self.param('norm',ones_init,(1,))
        return (dense.get_variable('params','kernel'), norm) if params_only else y * norm

class Neighbors(NamedTuple):
    # Keep typed indices and cached MP connectivity together on rollback.
    idx_nm: list
    order_nm: list = None

MPNeighbors = Neighbors # Compatibility with existing neighbor-state snapshots.

class MPOrder(NamedTuple):
    perm_nm: object
    peer_mask: object

def neighbor_spec(nbrs):
    return jax.tree.map(lambda x:MPOrder(PSpec('atom'),PSpec()) if isinstance(x,MPOrder) else PSpec('atom'),
        nbrs,is_leaf=lambda x:isinstance(x,MPOrder))

def neighbor_data(nbrs_nm):
    return nbrs_nm if isinstance(nbrs_nm,Neighbors) else Neighbors(nbrs_nm)

def _neighbor_indices(idx_nm, M):
    idx_l = jnp.where(idx_nm<0,idx_nm+M,idx_nm).reshape(-1)
    return jnp.where((idx_l>=0)&(idx_l<M),idx_l,M)

def neighbor_order(idx_nm, M, K=1):
    idx_l, order_l = lax.sort_key_val(_neighbor_indices(idx_nm,M),jnp.arange(idx_nm.size),is_stable=False)
    peers = jnp.zeros(K-1,bool)
    if K>1:
        cuts_K1 = jnp.searchsorted(idx_l,jnp.arange(K+1,dtype=idx_l.dtype)*(M//K),method='scan_unrolled')
        peers = (cuts_K1[1:]>cuts_K1[:-1])[(lax.axis_index('atom')-jnp.arange(1,K))%K]
        # Agree globally so every rank executes the same collectives.
        peers = lax.pmax(peers.astype(jnp.int32),'atom')!=0
    return MPOrder(order_l.reshape(idx_nm.shape),peers)

def gather_features(x_mX, idx_nm, order_nm=None):
    # Solve [I,0;-G,I] so JAX uses sorted G.T without a manual AD rule.
    M, shape = len(x_mX), x_mX.shape[1:]
    if M == 0: return jnp.zeros(idx_nm.shape+shape,x_mX.dtype)
    def gather(x):return x.at[idx_nm].get(mode='fill',fill_value=0).reshape((idx_nm.size,)+shape)
    def matvec(v):return jnp.concatenate([v[:M],v[M:]-gather(v[:M])])
    def solve(_,v):return jnp.concatenate([v[:M],v[M:]+gather(v[:M])])
    def transpose_solve(_,v):
        idx_l = _neighbor_indices(idx_nm,M)
        if order_nm is None:
            idx_l, order_l = lax.sort_key_val(idx_l,jnp.arange(idx_l.size),is_stable=False)
        else:
            order_l = getattr(order_nm,'perm_nm',order_nm).reshape(-1)
            idx_l = idx_l[order_l]
        g_mX = jax.ops.segment_sum(v[M:][order_l],idx_l,num_segments=M,indices_are_sorted=True)
        return jnp.concatenate([v[:M]+g_mX,v[M:]])
    b_lX = jnp.concatenate([x_mX,jnp.zeros((idx_nm.size,)+shape,x_mX.dtype)])
    return lax.custom_linear_solve(matvec,b_lX,solve,transpose_solve)[M:].reshape(idx_nm.shape+shape)

def exchange_offsets(x_nX, required_K, axis_name='atom'):
    '''Gather peer blocks using a globally agreed relative-offset mask.'''
    n, K, shape = len(x_nX), len(required_K), x_nX.shape[1:]
    if K == 1:return jnp.where(required_K[0],x_nX,0)
    if n == 0:return jnp.zeros((0,)+shape,x_nX.dtype)
    def exchange(x_nX):
        blocks_KnX = [jnp.where(required_K[0],x_nX,0)]
        for offset in range(1,K):
            perm = tuple((i,(i+offset)%K) for i in range(K))
            blocks_KnX.append(lax.cond(required_K[offset],lambda x,perm=perm:lax.ppermute(x,axis_name,perm),jnp.zeros_like,x_nX))
        bank_KnX = jnp.stack(blocks_KnX)
        return bank_KnX.at[(lax.axis_index(axis_name)-jnp.arange(K))%K].get(unique_indices=True).reshape((K*n,)+shape)
    return lax.cond(required_K.all(),lambda x:lax.all_gather(x,axis_name,axis=0,tiled=True),exchange,x_nX)

def message_fields(T_n4C, fields, K):
    if not fields:return []
    if any(f[6].size==0 for f in fields):
        values = iter(message_fields(T_n4C,[f for f in fields if f[6].size],K))
        return [next(values) if f[6].size else jnp.empty((f[6].shape[0],f[6].shape[-1],f[7].shape[-1]),
            jnp.result_type(T_n4C,*f[:4],*f[6:])) for f in fields]
    def project(T_N4C, fields):
        T_ND = (T_N4C[:,:,:4].swapaxes(1,2)@T_N4C).reshape(-1,4*T_N4C.shape[-1])
        out = []
        for W_DE,norm_s_1,W_CE,norm_v_1,nbr_nm,order_nm,R_n3m,S_n1E,V_n31E in fields:
            S_NE = (T_ND@W_DE)*norm_s_1
            SV_N4E = jnp.concatenate([S_NE[:,None],(T_N4C[:,1:]@W_CE)*norm_v_1],axis=1)
            SV_nm4E = gather_features(SV_N4E,nbr_nm,order_nm) if nbr_nm is not None else jnp.repeat(SV_N4E,R_n3m.shape[-1]//max(1,len(T_N4C)),axis=0)[None]
            out.append(S_n1E+SV_nm4E[:,:,0]+(R_n3m[...,None]*(V_n31E+SV_nm4E[:,:,1:].transpose(0,2,1,3))).sum(1))
        return out
    needed = jnp.array([getattr(f[5],'peer_mask',(True,)*(K-1)) for f in fields]).any(0)
    specs = [(PSpec(),)*4+(PSpec('atom'),neighbor_spec(f[5]))+(PSpec('atom'),)*3 for f in fields]
    def local(T_n4C,fields,needed):
        return project(exchange_offsets(T_n4C,jnp.concatenate([jnp.ones(1,bool),needed])),fields)
    return _map_atoms(local,K,(PSpec('atom'),specs,PSpec()),[PSpec('atom')]*len(fields))(T_n4C,fields,needed)

def get_p3mlr_grid_size(box3, beta, resolution=5): # resolution=10 for better accuracy
    M = tuple((box3*beta*resolution).astype(int))
    return M

def get_p3mlr_fn(box3_ref, beta, M=None, resolution=5): # PPPM long range with TSC assignment
    '''
        Returns p3mlr_fn(coord_N3, q_N, box3). box3 is a runtime argument so that
        gradients w.r.t. an (isotropically scaled, orthorhombic) box flow
        through correctly — needed for NPT dynamics and stress. Grid size M is
        chosen from box3_ref and frozen; recreate the function if box drifts
        enough that M should change.
    '''
    if M is None:
        M = get_p3mlr_grid_size(box3_ref, beta, resolution)
    M3 = jnp.array(M)
    cube_idx = (jnp.stack(jnp.meshgrid(*([jnp.array([-1,0,1])]*3),indexing='ij'))).reshape(3,27)
    MM = M3.reshape(3,1,1,1)
    kint = jnp.stack(jnp.meshgrid(*[jnp.arange(m) for m in M], indexing='ij'))
    kint = (kint - MM/2) % MM - MM/2  # folded integer k-indices, box-independent
    def p3mlr_fn(coord_N3, q_N, box3): # coord in Angstrom, q in elementary charge, returns energy in eV
        kgrid = 2*jnp.pi/box3[:,None,None,None] * kint
        ksquare = (kgrid ** 2).sum(0)
        z = kint.astype(kgrid.dtype) / MM
        sinz = jnp.sin(jnp.pi*z)
        w3k = jnp.prod(jnp.sinc(z)**3, axis=0)
        Sk = (jnp.prod(1 - sinz**2 + 2/15*sinz**4, axis=0))**2
        k_nz = ksquare != 0
        ksquare_safe = jnp.where(k_nz, ksquare, 1.)
        kfactor = (14.399645*2*jnp.pi/jnp.prod(box3)) * jnp.exp(-ksquare/(4*beta**2)) * w3k**2/(Sk*ksquare_safe)
        kfactor = jnp.where(k_nz, kfactor, 0.)

        grid = jnp.zeros(M)
        coord_3N = ((coord_N3 % box3) / box3 * M3).T
        center_idx_3N = jnp.rint(coord_3N).astype(int) # in [0, M3]
        r_3N = coord_3N - center_idx_3N # lies in (-0.5, 0.5)
        fr_33N = jnp.stack([(r_3N-0.5)**2/2,
                            0.75 - r_3N**2,
                            (r_3N+0.5)**2/2]) # TSC assignment
        fr_27N = (fr_33N[:,None,None,0,:]*fr_33N[:,None,1,:]*fr_33N[:,2,:]).reshape(27,-1)
        # flatten charge-major so a device-partitioned charge axis stays contiguous
        all_idx = ((center_idx_3N[:,:,None] + cube_idx[:,None,:]) % M3[:,None,None]).reshape(3,-1)
        grid = grid.at[all_idx[0],all_idx[1],all_idx[2]].add((q_N[:,None]*fr_27N.T).reshape(-1))

        skfactor = jnp.fft.fftn(grid)
        # the following step may cause a bit speed loss under multi-gpu, but I haven't figured out why
        E = (kfactor * (skfactor*skfactor.conj()).real).sum()
        return E
    if jax.process_count() > 1:
        # Keep the mesh local; reconcile roundoff in both energy and gradients.
        def replicated(coord_N3, q_N, box3):
            return lax.pmean(p3mlr_fn(*[lax.pcast(a,'atom',to='varying') for a in (coord_N3,q_N,box3)]),'atom')
        replicated_fn = jax.shard_map(replicated, mesh=mesh, in_specs=PSpec(), out_specs=PSpec())
        return lambda coord_N3,q_N,box3: replicated_fn(coord_N3,q_N,box3)
    return p3mlr_fn

def save_model(path, model, variables):
    with open(path, 'wb') as file:
        pickle.dump({'model':model, 'variables':variables}, file)
    print('# Model saved to \'%s\'.' % path)

def load_model(path, replicate=True):
    with open(path, 'rb') as file:
        m = pickle.load(file)
    print('# Model loaded from \'%s\'.' % path)
    if replicate:
        return m['model'], jax.device_put(m['variables'], PSpec())
    else:
        return m['model'], m['variables']

def save_dataset(target_path, labeled_data):
    os.makedirs(target_path, exist_ok=True)
    os.makedirs(target_path + '/set.000', exist_ok=True)
    N = labeled_data['coord'].shape[0]
    np.savetxt(target_path + '/type.raw', labeled_data['type'], fmt='%d')
    for l in labeled_data:
        if l == 'type': continue
        labeled_data[l] = labeled_data[l].reshape(N,) if labeled_data[l].size == N else labeled_data[l].reshape(N,-1)
        np.save(target_path + '/set.000/' + l + '.npy', labeled_data[l])
    print('Saved dataset with %d frames to' % N, target_path)

def compress_model(model, variables, Ngrids, rmin):
    model.params['is_compressed'] = True
    nsel = [list(model.params['valid_types']).index(i) for i in model.params['nsel']] if model.params['atomic'] else None
    Y = len(model.params['sr_mean'])
    Z = len(nsel) if model.params['atomic'] else Y
    # prepare list of names, widths, sr_ranges (srmin and srmax) for all compressible embedding nets
    sr_range = (np.array([0.,sr(rmin,model.params['rcut'])])-np.array(model.params['sr_mean'])[:,None])/np.array(model.params['sr_std'])[:,None]
    if model.params['use_mp']:
        names = ['embedding_net_%d' % i for i in range(Y*Z + 2*Y**2)]
        widths = Y*Z*[model.params['embed_widths']+model.params['embedMP_widths'][:1]] + 2*Y**2*[model.params['embed_widths']]
        sr_ranges = np.concatenate([np.repeat(sr_range[nsel] if model.params['atomic'] else sr_range, Y, axis=0),
                                    np.tile(np.repeat(sr_range, Y, axis=0),(2,1))])
        out_linear_onlys = Y*Z*[True] + 2*Y**2*[False]
    else:
        names = ['embedding_net_%d' % i for i in range(Y*Z)]
        widths = Y*Z * [model.params['embed_widths']]
        sr_ranges = np.repeat(sr_range[nsel] if model.params['atomic'] else sr_range, Y, axis=0)
        out_linear_onlys = Y*Z * [False]
    # compute poly_coeff for each embedding net
    variables['compress_var'] = {}
    err0, err1, err2 = [], [], []
    x64_is_enabled = jax.config.read('jax_enable_x64')
    for name, width, sr_range, out_linear_only in zip(names, widths, sr_ranges, out_linear_onlys):
        net = embedding_net(width, out_linear_only=out_linear_only, name=name)
        var = {'params': variables['params'][name]}
        jax.config.update("jax_enable_x64", True)
        r = np.linspace(sr_range[0], sr_range[1], Ngrids+1)
        f0 = net.apply(var, r[:,None])
        f1 = vmap(jax.jacfwd(lambda x: net.apply(var, x[None])))(r)
        f2 = vmap(jax.jacfwd(jax.jacfwd(lambda x: net.apply(var, x[None]))))(r)
        poly = PPoly.from_bernstein_basis(BPoly.from_derivatives(r, np.stack([f0,f1,f2], axis=1), orders=None))
        if not x64_is_enabled:
            jax.config.update("jax_enable_x64", False)
        variables['compress_var'][name] = {}
        variables['compress_var'][name]['srmin'] = jnp.array(sr_range[0])
        variables['compress_var'][name]['srmax'] = jnp.array(sr_range[1])
        variables['compress_var'][name]['poly_coeff'] = jnp.array(poly.c.transpose(1,0,2))
        # validate the compression error
        newvar = {'compress_var': variables['compress_var'][name]}
        r = np.linspace(sr_range[0], sr_range[1]*(1-1e-6), (Ngrids*10+1))
        err0.append(net.apply(var,r[...,None]) - net.apply(newvar,r[...,None],True))
        err1.append(vmap(jacfwd(lambda r: net.apply(var,r[...,None]) - net.apply(newvar,r[...,None],True)))(r))
        err2.append(vmap(jacfwd(jacfwd(lambda r: net.apply(var,r[...,None]) - net.apply(newvar,r[...,None],True))))(r))
    err0, err1, err2 = jnp.concatenate(err0,axis=None), jnp.concatenate(err1,axis=None), jnp.concatenate(err2,axis=None)
    print('# Model Compressed: %d embedding nets, %d intervals' % (len(names), Ngrids))
    print('# Compression (0,1,2)-order error: Mean = (%.1e,%.1e,%.1e), Max = (%.1e,%.1e,%.1e)'
            % (err0.mean(), err1.mean(), err2.mean(), err0.max(), err1.max(), err2.max()))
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
                               ).reshape(-1,3)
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
    perm = np.argsort(type_idx,kind='stable')
    if not np.array_equal(perm,np.arange(len(perm))):coord = jnp.take(coord,perm,axis=0,unique_indices=True)
    if K == 1:
        return coord
    type_count = (np.bincount(type_idx, minlength=int(type_idx.max()) + 1)
                  if type_idx.size > 0 else np.array([], dtype=int))
    coord = jnp.concatenate(
                [
                    jnp.pad(c,
                            ((0,-c.shape[0]%K),)+((0,0),)*(c.ndim-1)
                        ).reshape(K,-1,*c.shape[1:])
                    for c in split(coord, type_count)
                ], axis=1).reshape(-1, *coord.shape[1:])
    return jax.lax.with_sharding_constraint(coord, PSpec())


def _neighbor_mask(coord, box, type_idx, rcut, ortho):
    coord = reorder_by_device(coord, type_idx, K=1)
    x_NM3 = shift(coord[None] - coord[:,None], box, ortho)
    return ((x_NM3**2).sum(-1) < rcut**2) & ~jnp.eye(len(coord), dtype=bool)


def get_neighbor_list(coord, box, type_idx, type_count, rcut, max_nbrs, ortho):
    mask_NM = _neighbor_mask(coord, box, type_idx, rcut, ortho)
    type_split = np.cumsum((0,) + tuple(type_count))
    nbrs_mn = []
    for j, max_nbr in enumerate(max_nbrs):
        if max_nbr:
            n_j = type_count[j]
            idx_NM = jnp.where(mask_NM[:,type_split[j]:type_split[j+1]], jnp.arange(n_j), n_j)
            idx_NM = jnp.concatenate([idx_NM, jnp.full((len(coord), max_nbr), n_j, dtype=idx_NM.dtype)], axis=1)
            idx_NM = -lax.top_k(-idx_NM, max_nbr)[0]
        else:
            idx_NM = jnp.empty((len(coord), 0), dtype=jnp.int32)
        nbrs_mn.append(split(idx_NM, type_count))
    return [list(nbrs_m) for nbrs_m in zip(*nbrs_mn)]


@partial(jax.jit, static_argnums=(2,3,4,5))
def get_max_nbrs(coord, box, type_idx, type_count, rcut, ortho):
    coord, box = jnp.asarray(coord), jnp.asarray(box)
    type_split = np.cumsum((0,) + tuple(type_count))
    def body(i, max_nbrs):
        mask_NM = _neighbor_mask(coord[i], box[i], type_idx, rcut, ortho)
        n = jnp.array([mask_NM[:,type_split[j]:type_split[j+1]].sum(1).max()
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
                        ]).reshape(K,-1)
                for count in type_count
                ],
            axis=1).reshape(-1)
    # Keep static closure constants on the host in multi-process JAX.
    return jax.lax.with_sharding_constraint(mask, PSpec('atom')) if sharded else mask

"""Tensor carrier and readout for the full MP variant."""
import jax.numpy as jnp
import numpy as np
import flax.linen as nn
from jax.sharding import PartitionSpec as PSpec
from .utils import Dense, linear_init, gather_features, exchange_offsets, neighbor_spec, _map_atoms


def stf_product(a_nm3H, b_nm3H):
    diagonal_nm3H = a_nm3H*b_nm3H
    diagonal_nm3H -= diagonal_nm3H.mean(-2,keepdims=True)
    off_nm3H = (a_nm3H*jnp.roll(b_nm3H,1,axis=-2)+b_nm3H*jnp.roll(a_nm3H,1,axis=-2))/2**.5
    return jnp.concatenate([diagonal_nm3H,off_nm3H],axis=-2)


def pair_messages(Z_nm3H, x_n3m, E_nmH, sr_nm):
    C_nm6H = stf_product(x_n3m.swapaxes(1,2)[...,None],Z_nm3H)
    return jnp.einsum('nmh,nmxh->nxh',sr_nm[...,None]*E_nmH,C_nm6H)


class first_message(nn.Module):
    width: int

    @nn.compact
    def __call__(self, T_n4C, E_nmW, sr_nm, x_n3m, nbrs_nm, order_nm, K):
        result = None
        for j,T_m4C in enumerate(T_n4C):
            banks,fields = [],[]
            for i in range(len(T_n4C)):
                banks.append(Dense(self.width,use_bias=False,kernel_init=linear_init,name=f'sender_v_{i}_{j}')(T_m4C[:,1:]))
                edge_nmH = Dense(self.width,use_bias=False,kernel_init=linear_init,name=f'edge_{i}_{j}')(E_nmW[i][j])
                fields.append((sr_nm[i][j],x_n3m[i][j],edge_nmH,
                               nbrs_nm[i][j] if nbrs_nm is not None else None,
                               order_nm[i][j] if order_nm is not None else None))
            Z_mY3H = jnp.stack(banks,axis=1)
            needed = jnp.array([getattr(f[4],'peer_mask',(True,)*(K-1)) for f in fields]).any(0)
            def local(Z_mY3H,fields,needed):
                Z_MY3H = exchange_offsets(Z_mY3H,jnp.concatenate([jnp.ones(1,bool),needed])) if K>1 else Z_mY3H
                values = []
                for i,(sr_nm,x_n3m,E_nmH,nbr_nm,order_nm) in enumerate(fields):
                    if not sr_nm.size or not len(Z_MY3H):
                        values.append(jnp.zeros((sr_nm.shape[0],6,self.width),Z_MY3H.dtype))
                        continue
                    Z_M3H = Z_MY3H[:,i]
                    Z_nm3H = (gather_features(Z_M3H,nbr_nm,order_nm) if nbr_nm is not None else
                              jnp.broadcast_to(jnp.repeat(Z_M3H,sr_nm.shape[1]//len(Z_M3H),axis=0)[None],sr_nm.shape+Z_M3H.shape[1:]))
                    values.append(pair_messages(Z_nm3H,x_n3m,E_nmH,sr_nm))
                return values
            specs = [(PSpec('atom'),)*4+(neighbor_spec(f[4]),) for f in fields]
            values = _map_atoms(local,K,(PSpec('atom'),specs,PSpec()),
                                [PSpec('atom') for _ in fields])(Z_mY3H,fields,needed)
            result = values if result is None else [a+b for a,b in zip(result,values)]
        return result


class message_invariants(nn.Module):
    width: int

    @nn.compact
    def __call__(self, U_n6H, T_nXW, nsel):
        result = []
        for i,T_nXW_i in zip(nsel,T_nXW,strict=True):
            U_n6H_i = U_n6H[i]
            G_nHH = U_n6H_i.swapaxes(1,2)@U_n6H_i
            rows,cols = np.triu_indices(U_n6H_i.shape[-1])
            blocks = [G_nHH[:,rows,cols]]
            if T_nXW_i.shape[1]>4:
                T_n6H = Dense(self.width,use_bias=False,kernel_init=linear_init,name=f'native_2e_{i}')(T_nXW_i[:,4:])
                blocks.append((T_n6H.swapaxes(1,2)@U_n6H_i).reshape(U_n6H_i.shape[0],self.width*U_n6H_i.shape[-1]))
            result.append(jnp.concatenate(blocks,axis=-1))
        return result

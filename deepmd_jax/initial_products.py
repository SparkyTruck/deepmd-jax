"""Same-channel local products before the first nonlinear neighbor exchange."""
import flax.linen as nn
import jax.numpy as jnp


def tensor_7to36(H_N7C):
    """Native tensor_3to7(u)/sqrt(7) to norm-preserving Cartesian STF slices."""
    h0,h1,h2,h3,h4,h5,h6 = jnp.moveaxis(H_N7C,1,0)
    a,b,c,d = (3/8)**.5,15**.5/2,15**.5,(5/8)**.5
    xxx,yyy,zzz = -a*h1+d*h5,-a*h2-d*h6,h0
    xxy,xxz,xyy = -a*h2/3+d*h6,-h0/2+b*h3/3,-a*h1/3-d*h5
    xyz,xzz,yyz,yzz = c*h4/6,4*a*h1/3,-h0/2-b*h3/3,4*a*h2/3
    s = 2**.5
    return (2/5)**.5*jnp.stack([jnp.stack(x,axis=1) for x in (
        (xxx,xyy,xzz,s*xxz,s*xxy,s*xyz),
        (xxy,yyy,yzz,s*xyz,s*xyy,s*yyz),
        (xxz,yyz,zzz,s*xzz,s*xyz,s*yzz))],axis=1)


def unpack_symmetric(Q_N6C):
    return Q_N6C[:,[0,4,3,4,1,5,3,5,2]].reshape(Q_N6C.shape[0],3,3,Q_N6C.shape[-1])*jnp.asarray(
        [[1,2**-.5,2**-.5],[2**-.5,1,2**-.5],[2**-.5,2**-.5,1]],dtype=Q_N6C.dtype)[None,:,:,None]


def pack_symmetric(Q_N33C):
    return Q_N33C[:,[0,1,2,0,0,1],[0,1,2,2,1,2]]*jnp.asarray([1,1,1,2**.5,2**.5,2**.5],dtype=Q_N33C.dtype)[None,:,None]


def product_delta(T_NXC, alpha_PC, beta_PC):
    S_NC,V_N3C = T_NXC[:,0],T_NXC[:,1:4]
    a_NC = (V_N3C*V_N3C).sum(1)
    dS_NC = S_NC*(alpha_PC[0]+S_NC*(alpha_PC[1]+S_NC*alpha_PC[2]))+(alpha_PC[3]+S_NC*alpha_PC[4])*a_NC
    dV_N3C = (beta_PC[0]+S_NC*(beta_PC[1]+S_NC*beta_PC[2])+beta_PC[3]*a_NC)[:,None]*V_N3C
    if T_NXC.shape[1] > 4:
        Q_N6C,H_N7C = T_NXC[:,4:10],T_NXC[:,10:17]
        Q_N33C,H_N36C = unpack_symmetric(Q_N6C),tensor_7to36(H_N7C)
        P_N33C = jnp.einsum('naxc,nxbc->nabc',Q_N33C,Q_N33C)
        R_N33C = jnp.einsum('naxc,nbxc->nabc',H_N36C,H_N36C)
        P_N6C,R_N6C = pack_symmetric(P_N33C),pack_symmetric(R_N33C)
        QV_N3C,B_N3C = (Q_N33C*V_N3C[:,None]).sum(2),(H_N36C*Q_N6C[:,None]).sum(2)
        b_NC,c_NC = (Q_N6C**2).sum(1),(H_N7C**2).sum(1)
        dS_NC += ((alpha_PC[5]+S_NC*alpha_PC[6])*b_NC+(alpha_PC[7]+S_NC*alpha_PC[8])*c_NC
            +alpha_PC[9]*(V_N3C*QV_N3C).sum(1)+alpha_PC[10]*(V_N3C*B_N3C).sum(1)
            +alpha_PC[11]*(Q_N6C*P_N6C).sum(1)+alpha_PC[12]*(Q_N6C*R_N6C).sum(1))
        VV_N6C = jnp.concatenate([V_N3C**2,2**.5*V_N3C*jnp.roll(V_N3C,1,axis=1)],axis=1)
        dV_N3C += ((beta_PC[4]*b_NC+beta_PC[5]*c_NC)[:,None]*V_N3C
            +(beta_PC[6]+S_NC*beta_PC[7])[:,None]*QV_N3C+(beta_PC[8]+S_NC*beta_PC[9])[:,None]*B_N3C
            +(H_N36C*(beta_PC[10]*VV_N6C+beta_PC[13]*P_N6C+beta_PC[15]*R_N6C)[:,None]).sum(2)
            +(beta_PC[11]*P_N33C*V_N3C[:,None]+beta_PC[12]*R_N33C*V_N3C[:,None]
              +beta_PC[14]*Q_N33C*B_N3C[:,None]).sum(2))
    return jnp.concatenate([dS_NC[:,None],dV_N3C],axis=1)


def map_angular_channels(T_NXB, delta_LSCC):
    N,X,B = T_NXB.shape
    blocks_NXSC = jnp.split(T_NXB.reshape(N,X,2,B//2),(1,4,10)[:len(delta_LSCC)-1],axis=1)
    return T_NXB+jnp.concatenate([jnp.einsum('nxsc,scd->nxsd',t,w) for t,w in
        zip(blocks_NXSC,delta_LSCC,strict=True)],axis=1).reshape(N,X,B)


class initial_products(nn.Module):
    """Return a zero-initialized equivariant correction to the four context rows."""
    map_inputs: bool = False
    @nn.compact
    def __call__(self,T_NXC):
        angular,C = T_NXC.shape[1] > 4,T_NXC.shape[-1]
        if self.map_inputs:
            delta_LSCC = self.param('input_maps',nn.initializers.zeros,(2+2*angular,2,C//2,C//2))
            T_NXC = map_angular_channels(T_NXC,delta_LSCC)
        alpha_PC = self.param('scalar',nn.initializers.zeros,(5+8*angular,C))
        beta_PC = self.param('vector',nn.initializers.zeros,(4+12*angular,C))
        return product_delta(T_NXC,alpha_PC,beta_PC)

"""Angular-order mixing on the axis side of the original DP contraction."""
import jax.numpy as jnp


def mix_axis(T_nYW, T_axis_nYA, delta_lWA, use_2nd):
    """Apply one channel map per order, shared across its spatial components.

    Delta is initialized at zero. T_axis_nYA includes the original
    selectors and the existing vector-squared term, if present.
    """
    sizes = (1,3,6) if use_2nd else (1,3)
    cuts = (1,4) if use_2nd else (1,)
    assert T_nYW.shape[1] == T_axis_nYA.shape[1] == sum(sizes)
    blocks = jnp.split(T_nYW,cuts,axis=1)
    if len(delta_lWA)==1:
        delta_lWA = (delta_lWA[0],)*len(blocks)
    delta_nYA = jnp.concatenate([T_ndW@W_WA for T_ndW,W_WA in zip(blocks,delta_lWA,strict=True)],axis=1)
    return (T_axis_nYA+delta_nYA).swapaxes(1,2)@T_nYW

import jax.numpy as jnp
import jax
from jax import vmap, value_and_grad, lax
import flax.linen as nn
from .utils import *
from .mp_transport import first_message, message_invariants
from jax.sharding import PartitionSpec as PSpec

_MP_VARIANTS = (None, 'a4_v1', 'full_v1')

class DPModel(nn.Module):
    params: dict

    @property
    def _mp_depth(self):
        variant = self.params.get('mp_variant')
        if variant not in _MP_VARIANTS:
            raise ValueError(f'Unknown checkpoint MP variant: {variant!r}.')
        if variant is not None and not self.params.get('use_mp', False):
            raise ValueError('The checkpoint MP variant requires use_mp=True.')
        return _MP_VARIANTS.index(variant)

    def get_input(self, coord, static_args, nbrs_nm):
        type_idx = np.asarray(static_args['type_idx'])
        valid_types = self.params['valid_types']
        nbrs_nm, order_nm = neighbor_data(nbrs_nm)
        if order_nm is not None:
            order_nm = [[order_nm[i][j] for j in valid_types] for i in valid_types]
        assert_type_idx_in_valid_types(type_idx, valid_types)
        type_count = np.bincount(type_idx, minlength=self.params['ntypes'])[valid_types]
        compress = self.params.get('is_compressed', False)
        if self.params['atomic']:
            nsel = [list(valid_types).index(i) for i in self.params['nsel']]
        else:
            nsel = list(range(len(type_count)))
        K = 1 if static_args.get('use_neighborlist', False) else (jax.device_count() if nbrs_nm is not None else 1)
        coord = reorder_by_device(coord, type_idx, K=K)
        if nbrs_nm is not None:
            nbrs_nm = [[nbrs_nm[i][j] for j in valid_types] for i in valid_types]
            type_count_new = [-(-type_count[i]//K) for i in range(len(type_count))]
            mask = jnp.ones_like(coord[:,0]) if K == 1 else get_mask_by_device(type_count)
            return coord, type_count_new, mask, compress, K, nsel, nbrs_nm, order_nm
        else:
            return coord, type_count, jnp.ones_like(coord[:,0]), compress, 1, nsel, None, None
            
    @nn.compact
    def __call__(self, coord_N3, box_33, static_args, nbrs_nm=None):
        mp_depth = self._mp_depth
        if nbrs_nm is None and static_args.get('use_neighborlist', False):
            type_idx = tuple(static_args['type_idx'])
            type_count = tuple(np.bincount(type_idx, minlength=self.params['ntypes']))
            nbrs_nm = get_neighbor_list(lax.stop_gradient(coord_N3),
                                        lax.stop_gradient(box_33),
                                        type_idx, type_count, self.params['rcut'],
                                        static_args['max_nbrs'])
        # prepare input parameters
        coord_N3, type_count, mask, compress, K, nsel, nbrs_nm, order_nm = self.get_input(coord_N3, static_args, nbrs_nm)
        A = self.params['axis']
        # compute relative coordinates x_3NM, distance r_NM, s(r) and normalized s(r)
        x_n3m, r_nm = get_relative_coord(coord_N3, box_33, type_count, static_args.get('lattice',None), nbrs_nm, K)
        sr_nm = [[sr(r, self.params['rcut']) for r in R] for R in r_nm]
        sr_norm_nm = [[r/std for r in R] for R,std in zip(sr_nm,self.params['sr_std'])]
        sr_centernorm_nm = [[(r-mean)/std for r in R] for R,mean,std in zip(sr_nm,self.params['sr_mean'],self.params['sr_std'])]
        # environment matrix: sr_norm_nm (0th-order), R_n3m (1st-order), R2_n6m (2nd-order)
        x_norm_n3m = [[x/(r+1e-16)[:,None] for x,r in zip(X,R)] for X,R in zip(x_n3m,r_nm)]
        R_n3m = [[3**0.5 * sr[:,None] * x for sr,x in zip(SR,X)] for SR,X in zip(sr_norm_nm,x_norm_n3m)]
        R_n4m = [[concat([sr[:,None],r], axis=1) for sr,r in zip(SR,R)] for SR,R in zip(sr_norm_nm,R_n3m)]
        extra_nD = [None]*len(nsel)
        # compute embedding net and atomic features T
        if not self.params.get('use_mp', False): # original DP without message passing
            R_nselXm = [[environment_matrix(sr,x,self.params['use_2nd']) for sr,x
                        in zip(sr_norm_nm[i],x_norm_n3m[i])] for i in nsel]
            T_NselXW = concat([sum([embedding_net(self.params['embed_widths'])(sr[:,:,None],compress,rx) for sr,rx in
                        zip(sr_centernorm_nm[nsel[i]], R_nselXm[i])]) for i in range(len(nsel))], K=K) / self.params['Nnbrs']
        else: # Message Passing: Y=#types; B=2C, D=4C
            C, E = self.params['embed_widths'][-1], self.params['embedMP_widths'][0]
            centers = range(len(type_count)) if mp_depth else nsel
            embed_nmE = [[embedding_net(self.params['embed_widths']+(E,), out_linear_only=True)(sr[:,:,None],
                            compress) for sr in sr_centernorm_nm[i]] for i in centers]
            embed_2_nmC = [[[embedding_net(self.params['embed_widths'])(sr[:,:,None],compress) for sr in SR]
                            for SR in sr_centernorm_nm] for _ in range(2)]
            T_n4B = [sum([embedding_accumulate(r4,concat([e0,e1],axis=-1)) for r4,e0,e1 in zip(R4,E0,E1)])
                      / self.params['Nnbrs'] for R4,E0,E1 in zip(R_n4m,embed_2_nmC[0],embed_2_nmC[1])]
            T_2_n4C = [[t[...,k*C:(k+1)*C] for t in T_n4B] for k in range(2)]
            context_n4B = T_n4B
            if mp_depth:
                from .initial_products import initial_products
                R_nYm = [[concat([environment_matrix(sr,x,self.params['use_2nd']),sr[:,None]*tensor_3to7(x,axis=1)/7**.5],axis=1)
                          for sr,x in zip(SR,X)] for SR,X in zip(sr_norm_nm,x_norm_n3m)]
                R_n13m = [[rx[:,4:] if self.params['use_2nd'] else concat([
                    environment_matrix(sr,x,True)[:,4:],rx[:,-7:]],axis=1)
                    for rx,sr,x in zip(RX,SR,X)] for RX,SR,X in zip(R_nYm,sr_norm_nm,x_norm_n3m)]
                QH_n13B = [sum([embedding_accumulate(rx,concat([e0,e1],axis=-1)) for rx,e0,e1 in zip(RX,E0,E1)])
                          / self.params['Nnbrs'] for RX,E0,E1 in zip(R_n13m,embed_2_nmC[0],embed_2_nmC[1])]
                context_nXB = [concat([t,qh],axis=1) for t,qh in zip(T_n4B,QH_n13B)]
                context_n4B = [t+initial_products(map_inputs=True,name=f'initial_products_{z}')(x)*m[:,None,None]
                    for t,x,m,z in zip(T_n4B,context_nXB,split(mask,type_count,K=K),self.params['valid_types'])]
            context_2_n4C = [[t[...,k*C:(k+1)*C] for t in context_n4B] for k in range(2)]
            T_nD = [(t[:,:,None]*t[:,:,:4,None]).sum(1).reshape(-1,min(4,C)*C) for t in context_2_n4C[0]]
            T_n3C = [t[:,1:] for t in context_2_n4C[0]]
            def get_F_args(i,j):
                S_n1E = linear_norm(E)(T_nD[i])[:,None]
                W_DE, norm_s_1 = linear_norm(E)(T_nD[j], params_only=True)
                V_n31E = linear_norm(E)(T_n3C[i])[:,:,None]
                W_CE, norm_v_1 = linear_norm(E)(T_n3C[j], params_only=True)
                return (W_DE,norm_s_1,W_CE,norm_v_1,nbrs_nm[i][j] if nbrs_nm is not None else None,
                        order_nm[i][j] if order_nm is not None else None,R_n3m[i][j],S_n1E,V_n31E), (self.param('layer_norm_%d_%d'%(i,j), ones_init, (1,))**2 if self.params['atomic'] else 1)
            args_nY = [[get_F_args(i,j) for j in range(len(type_count))] for i in centers]
            F_Yn = [message_fields(t,[a[j][0] for a in args_nY],K) for j,t in enumerate(context_2_n4C[1])]
            F_nmE = [[(F_Yn[j][i]+emb)*args_nY[i][j][1] for j,emb in enumerate(EMB)] for i,EMB in enumerate(embed_nmE)]
            if mp_depth:
                embed_mp_nmW = [[embedding_net(self.params['embedMP_widths'], in_bias_only=True,
                            dt_layers=range(2,len(self.params['embedMP_widths'])))(f) for f in F] for F in F_nmE]
                T_nYW = [sum([embedding_accumulate(rx,e) for rx,e in zip(RX,E)]) / self.params['Nnbrs']
                          for RX,E in zip(R_nYm,embed_mp_nmW)]
                masks = split(mask,type_count,K=K)
                sender_n4C = [t*m[:,None,None] for t,m in zip(T_2_n4C[1],masks)]
                U_n6H = first_message(4,name='first_transport')(sender_n4C,embed_mp_nmW,
                    sr_norm_nm,x_norm_n3m,nbrs_nm,order_nm,K)
                U_n6H = [u/self.params['Nnbrs'] for u in U_n6H]
                if mp_depth == 2:
                    F_nselmW = linear_message()([t[:,:4] for t in T_nYW],R_n3m,nsel,nbrs_nm,order_nm,K)
                    T_nYW = [T_nYW[i]+sum([embedding_accumulate(rx,f) for rx,f in zip(R_nYm[i],F)])
                             / self.params['Nnbrs'] for i,F in zip(nsel,F_nselmW)]
                else:
                    T_nYW = [T_nYW[i] for i in nsel]
                extra_nD = message_invariants(4,name='transport_readout')(U_n6H,[t[:,:-7] for t in T_nYW],nsel)
                T_NselYW = concat(T_nYW,K=K)
                T_NselXW, T_Nsel7W = T_NselYW[:,:-7], T_NselYW[:,-7:]
            else:
                R_nselXm = [[environment_matrix(sr,x,self.params['use_2nd']) for sr,x
                            in zip(sr_norm_nm[i],x_norm_n3m[i])] for i in nsel]
                T_NselXW = concat([sum([embedding_net(self.params['embedMP_widths'], in_bias_only=True,
                            dt_layers=range(2,len(self.params['embedMP_widths'])))(f, reducer=rx)
                            for f,rx in zip(F,RX)]) for F,RX in zip(F_nmE, R_nselXm)],K=K) / self.params['Nnbrs']
        # compute fitting net with input G = T @ T_sub; energy is sum of output; A for any axis dimension
        T_NselW, T_Nsel3W, T_Nsel6W = T_NselXW[:,0]+self.param('Tbias',zeros_init,T_NselXW.shape[-1:]), T_NselXW[:,1:4], T_NselXW[:,4:] 
        if mp_depth:
            use_2nd = self.params['use_2nd']
            counts = [type_count[i] for i in nsel]
            moments = zip(*(split(T,counts,K=K) for T in (T_NselW,T_Nsel3W,T_Nsel6W)))
            deltas = [self.param(f"axis_delta_{self.params['valid_types'][i]}",zeros_init,
                                 (2+int(use_2nd),T_NselW.shape[-1],A)) for i in nsel]
            G_NselAW = concat([invariant_features(*T,A,use_2nd,delta)
                               for T,delta in zip(moments,deltas,strict=True)],K=K)
            G_NselAW = concat([G_NselAW,T_Nsel7W[:,:,:A].swapaxes(1,2) @ T_Nsel7W],axis=1)
            G_NselAW = concat([G_NselAW,tensor_cubic_trace(T_Nsel6W)],axis=1)
        else:
            G_NselAW = invariant_features(T_NselW,T_Nsel3W,T_Nsel6W,A,self.params['use_2nd'])
        debug = T_NselXW
        if not self.params['atomic']: # Energy prediction
            fit_n1 = [fitting_net(self.params['fit_widths'])(G,extra) for G,extra in zip(split(G_NselAW.reshape(G_NselAW.shape[0],-1),type_count,0,K=K),extra_nD)]
            pred = (mask * concat([f[:,0]+Eb for f,Eb in zip(fit_n1,self.params['Ebias'])], K=K)).sum()
        else: # Atomic prediction
            out_norm = np.broadcast_to(self.params['out_norm'], (self.params['ntypes'],))
            sel_count = [type_count[i] for i in nsel]
            fit_nselW = [fitting_net(self.params['fit_widths'], use_final=self.params['type'] == 'atomic_scalar')(G,extra) for G,extra in zip(split(G_NselAW.reshape(G_NselAW.shape[0],-1),sel_count,0,K=K),extra_nD)]
            real_type_count = np.bincount(static_args['type_idx'], minlength=self.params['ntypes'])
            if self.params['type'] == 'atomic_scalar':
                pred = [f[:real_type_count[t],0] * out_norm[t] + self.params['Ebias'][t] for t,f in zip(self.params['nsel'],fit_nselW)]
            else:
                T_NselYW = ((T_Nsel6W + tensor_3to6(T_Nsel3W, axis=1) + T_NselW[:,None] * jnp.array([1,1,1,0,0,0])[:,None])
                             if self.params['type'] == 'atomic_t2' else T_Nsel3W)
                T_nselYW = split(T_NselYW, sel_count, 0, K=K)
                pred = [(f[:,None]*T).sum(-1)[:real_type_count[t]] * out_norm[t] for t,f,T in zip(self.params['nsel'],fit_nselW,T_nselYW)]
                debug = T_NselYW
            pred = concat([lax.with_sharding_constraint(p, PSpec()) if K > 1 else p for p in pred])
            pred = pred[atomic_inverse_perm(static_args['type_idx'], self.params['nsel'])]
            if self.params['type'] == 'atomic_t2': # tensor_6to9
                s = 2**-0.5
                pred = pred[:, [0,4,3,4,1,5,3,5,2]] * jnp.array([1,s,s,s,1,s,s,s,1])
        return (pred if self.params['atomic'] else pred * self.params['out_norm']), debug

    def energy(self, variables, coord_N3, box_33, static_args, nbrs_nm=None):
        pred, _ = self.apply(variables, coord_N3, box_33, static_args, nbrs_nm)
        return pred

    def energy_and_force(self, variables, coord_N3, box_33, static_args, nbrs_nm=None):
        (pred, _), g = value_and_grad(self.apply, argnums=1, has_aux=True)(variables, coord_N3, box_33, static_args, nbrs_nm)
        return pred, -g

    def energy_force_virial(self, variables, coord_N3, box_33, static_args, nbrs_nm=None):
        '''Configurational virial in eV; row-vector cell, stress = -virial / volume.'''
        e, (g_N3, g_33) = value_and_grad(self.energy, argnums=(1,2))(variables, coord_N3, box_33, static_args, nbrs_nm)
        return e, -g_N3, -g_N3.T @ coord_N3 - g_33.T @ box_33
    
    def wc_predict(self, variables, coord_N3, box_33, static_args, nbrs_nm=None):
        wc_relative = self.apply(variables, coord_N3, box_33, static_args, nbrs_nm)[0]
        nsel_mask = np.isin(np.asarray(static_args['type_idx']), self.params['nsel'])
        return coord_N3[nsel_mask] + wc_relative
    
    def get_loss_fn(self, order='l2'):
        if self.params['atomic'] is False:
            def loss_ef(variables, batch_data, pref, static_args):
                predict = self.energy_force_virial if 'v' in pref else self.energy_and_force
                e, f, *v = vmap(predict, (None, 0, 0, None))(variables, batch_data['coord'], batch_data['box'], static_args)
                if order == 'l2':
                    le = ((batch_data['energy'] - e)**2).mean() / (f.shape[1])**2
                    lf = ((batch_data['force'] - f)**2).mean()
                elif order == 'l1-mixed':
                    le = jnp.abs(batch_data['energy'] - e).mean() / f.shape[1]
                    sq = ((batch_data['force'] - f)**2).mean(-1)
                    lf = jnp.where(sq > 0, jnp.sqrt(jnp.where(sq > 0, sq, 1.)), 0.).mean()
                if 'v' in pref:
                    sq = ((batch_data['virial'] - v[0])**2).mean((1,2)) / f.shape[1]**2
                    lv = sq.mean() if order == 'l2' else jnp.where(sq > 0, jnp.sqrt(jnp.where(sq > 0, sq, 1.)), 0.).mean()
                losses = (le, lf, lv) if 'v' in pref else (le, lf)
                return sum(pref[q]**(1 if order == 'l2' else .5)*l for q,l in zip('efv',losses)), losses
            loss_and_grad = value_and_grad(loss_ef, has_aux=True)
            return loss_ef, loss_and_grad
        else:
            vmap_apply = vmap(self.apply, (None, 0, 0, None))
            def loss_atomic(variables, batch_data, static_args):
                pred, _ = vmap_apply(variables, batch_data['coord'], batch_data['box'], static_args)
                if order == 'l2':
                    return ((batch_data['atomic'] - pred)**2).mean()
                elif order == 'l1-mixed':
                    sq = ((batch_data['atomic'] - pred)**2).mean(tuple(range(2,pred.ndim)))
                    return jnp.where(sq > 0, jnp.sqrt(jnp.where(sq > 0, sq, 1.)), 0.).mean()
            loss_and_grad = value_and_grad(loss_atomic)
            return loss_atomic, loss_and_grad

    def get_observable_loss_fn(self):
        vmap_energy = vmap(self.energy, (None, 0, 0, None))
        def loss_obs(variables, batch_data, pref, static_args, temperature, target_observable):
            e = vmap_energy(variables, batch_data['coord'], batch_data['box'], static_args)
            kb = 8.617333262e-5
            beta = 1 / (kb * temperature)
            logweights = - beta * (e - batch_data['energy'])
            logweights -= jnp.amax(logweights)  # for numerical stability, we displace the exponents of the weights
            weights = jnp.exp(logweights)
            observable = batch_data['observable']
            if len(observable.shape) == 1:
                observable = observable[:, None]  # ensure observable is 2D
            obs_avg = jnp.sum(observable * weights[:, None], axis=0) / jnp.sum(weights) # observable reweighted expectation value
            lobs = jnp.mean((obs_avg - target_observable)**2)
            return pref['obs']*lobs, (lobs, obs_avg, observable, logweights)
        loss_and_grad = value_and_grad(loss_obs, has_aux=True)
        return loss_obs, loss_and_grad

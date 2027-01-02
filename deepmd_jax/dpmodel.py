import jax.numpy as jnp
import jax
from jax import vmap, value_and_grad, lax
import flax.linen as nn
from .utils import *
from jax.sharding import PartitionSpec as PSpec

class DPModel(nn.Module):
    params: dict
    def get_input(self, coord, static_args, nbrs_nm):
        type_idx = np.asarray(static_args['type_idx'])
        valid_types = np.asarray(self.params['valid_types'], dtype=int)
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
            mask = jnp.ones_like(coord[:, 0]) if K == 1 else get_mask_by_device(type_count)
            return coord, type_count_new, mask, compress, K, nsel, nbrs_nm, order_nm
        else:
            return coord, type_count, jnp.ones_like(coord[:, 0]), compress, 1, nsel, None, None
            
    @nn.compact
    def __call__(self, coord_N3, box_33, static_args, nbrs_nm=None):
        if 'embeddings' in self.variables.get('params', {}):
            return block_energy(self.params, self.variables, coord_N3, box_33, static_args, nbrs_nm)
        lattice = static_args.get('lattice')
        counts = np.bincount(static_args['type_idx'], minlength=self.params['ntypes'])
        native = self.params.get('use_mp', False) or self.params['atomic']
        initializing = self.is_initializing()
        stacked = 'stacked_embedding_net_0' in self.variables.get('params', {})
        packed = (self.params.get('batch_types', False) and (not native or not initializing)
                  and (native or initializing or stacked)
                  and not self.params.get('is_compressed', False)
                  and (lattice is None or len(lattice['lattice_cand']) == 1)
                  and np.all(counts > 0) and len(counts) == len(self.params['valid_types']))
        runtime = static_args.get('runtime')
        if runtime is not None:
            coord_N3 = coord_N3[runtime[0]]
        capacities = static_args.get('max_nbrs') if static_args.get('use_neighborlist', False) else None
        if not packed and nbrs_nm is None and static_args.get('use_neighborlist', False):
            type_idx = tuple(static_args['type_idx'])
            type_count = tuple(np.bincount(type_idx, minlength=self.params['ntypes']))
            nbrs_nm = get_neighbor_list(
                lax.stop_gradient(coord_N3), lax.stop_gradient(box_33), type_idx, type_count,
                self.params['rcut'], static_args['max_nbrs'],
            )
        # prepare input parameters
        coord_N3, type_count, mask, compress, K, nsel, nbrs_nm, order_nm = self.get_input(
            coord_N3, static_args, nbrs_nm,
        )
        A = self.params['axis']
        batched = stacked or (initializing and self.params.get('batch_types', False) and not native
                              and K == 1 and all(int(c) > 0 for c in type_count))
        if runtime is not None:
            mask = runtime[1]
        if packed and not initializing:
            features = vectorized_descriptor(
                self.params, self.variables, coord_N3, box_33, type_count, capacities, nbrs_nm, nsel, K,
                None if runtime is None else mask,
            )
            T_NselXW = features / self.params['Nnbrs']
        elif packed:
            features = packed_descriptor(coord_N3, box_33, type_count, self.params, capacities, nbrs_nm)
            T_NselXW = features / self.params['Nnbrs']
        else:
            # compute relative coordinates x_3NM, distance r_NM, s(r) and normalized s(r)
            x_n3m, r_nm = get_relative_coord(coord_N3, box_33, type_count, static_args.get('lattice', None), nbrs_nm, K)
            sr_nm = [[sr(r, self.params['rcut']) for r in R] for R in r_nm]
            sr_norm_nm = [[r/std for r in R] for R, std in zip(sr_nm, self.params['sr_std'])]
            sr_centernorm_nm = [[(r-mean)/std for r in R] for R, mean, std in
                                zip(sr_nm, self.params['sr_mean'], self.params['sr_std'])]
            # environment matrix: sr_norm_nm (0th-order), R_n3m (1st-order), R2_n6m (2nd-order)
            x_norm_n3m = [[x/(r+1e-16)[:, None] for x, r in zip(X, R)] for X, R in zip(x_n3m, r_nm)]
            R_n3m = [[3**0.5 * sr[:, None] * x for sr, x in zip(SR, X)] for SR, X in zip(sr_norm_nm, x_norm_n3m)]
            R_n4m = [[concat([sr[:, None], r], axis=1) for sr, r in zip(SR, R)] for SR, R in zip(sr_norm_nm, R_n3m)]
            R_nselXm = [[environment_matrix(sr, x, self.params['use_2nd']) for sr, x
                        in zip(sr_norm_nm[i], x_norm_n3m[i])] for i in nsel]
            radial_net = embedding_net
            # compute embedding net and atomic features T
            if not self.params.get('use_mp', False): # original DP without message passing
                if batched:
                    features = batched_descriptor(self, sr_centernorm_nm, R_nselXm, nsel, self.params['embed_widths'])
                else:
                    features = concat([
                        sum([radial_net(self.params['embed_widths'])(s[:, :, None], compress, matrix)
                            for s, matrix in zip(sr_centernorm_nm[kind], R_nselXm[i])])
                        for i, kind in enumerate(nsel)
                    ], K=K)
                T_NselXW = features / self.params['Nnbrs']
            else: # Message Passing: Compute atomic features T; linear transform, add into F; Y=#types; B=2C, D=4C
                C, E = self.params['embed_widths'][-1], self.params['embedMP_widths'][0]
                embed_nselmE = [[radial_net(self.params['embed_widths']+(E,), out_linear_only=True)(sr[:, :, None],
                                compress) for sr in sr_centernorm_nm[nsel[i]]] for i in range(len(nsel))]
                embed_2_nmC = [[[radial_net(self.params['embed_widths'])(sr[:, :, None], compress) for sr in SR]
                                for SR in sr_centernorm_nm] for _ in range(2)]
                T_n4B = [sum([embedding_accumulate(r4, concat([e0, e1], axis=-1)) for r4, e0, e1 in zip(R4, E0, E1)])
                          / self.params['Nnbrs'] for R4, E0, E1 in zip(R_n4m, embed_2_nmC[0], embed_2_nmC[1])]
                T_2_n4C = [[t[..., k*C:(k+1)*C] for t in T_n4B] for k in range(2)]
                T_nD = [(t[:, :, None]*t[:, :, :4, None]).sum(1).reshape(-1, 4*C) for t in T_2_n4C[0]]
                T_n3C = [t[:, 1:] for t in T_2_n4C[0]]
                def get_F_args(i, j):
                    S_n1E = linear_norm(E)(T_nD[i])[:, None]
                    W_DE, norm_s_1 = linear_norm(E)(T_nD[j], params_only=True)
                    V_n31E = linear_norm(E)(T_n3C[i])[:, :, None]
                    W_CE, norm_v_1 = linear_norm(E)(T_n3C[j], params_only=True)
                    scale = self.param('layer_norm_%d_%d' % (i, j), ones_init, (1,))**2 if self.params['atomic'] else 1
                    neighbors = nbrs_nm[i][j] if nbrs_nm is not None else None
                    order = order_nm[i][j] if order_nm is not None else None
                    return (W_DE, norm_s_1, W_CE, norm_v_1, neighbors, order, R_n3m[i][j], S_n1E, V_n31E), scale
                args_nselY = [[get_F_args(i, j) for j in range(len(type_count))] for i in nsel]
                F_Ynsel = [message_fields(t, [a[j][0] for a in args_nselY], K) for j, t in enumerate(T_2_n4C[1])]
                F_nselmE = [[(F_Ynsel[j][i]+emb)*args_nselY[i][j][1] for j, emb in enumerate(EMB)]
                             for i, EMB in enumerate(embed_nselmE)]
                T_NselXW = concat([sum([embedding_net(self.params['embedMP_widths'], in_bias_only=True,
                            dt_layers=range(2, len(self.params['embedMP_widths'])))(f, reducer=rx)
                            for f, rx in zip(F, RX)]) for F, RX in zip(F_nselmE, R_nselXm)], K=K) / self.params['Nnbrs']

        # compute fitting net with input G = T @ T_sub; energy is sum of output; A for any axis dimension
        T_NselW, T_Nsel3W, T_Nsel6W = T_NselXW[:,0]+self.param('Tbias',zeros_init,T_NselXW.shape[-1:]), T_NselXW[:,1:4], T_NselXW[:,4:] 
        G_NselAW = invariant_features(T_NselW, T_Nsel3W, T_Nsel6W, A, self.params['use_2nd'])
        debug = T_NselXW
        if not self.params['atomic']: # Energy prediction
            G_list = split(G_NselAW.reshape(G_NselAW.shape[0], -1), type_count, 0, K=K)
            if batched:
                fit_n1 = stacked_fitting_net(tuple(self.params['fit_widths']))(G_list)
            elif packed:
                fit_n1 = apply_type_fitting(self.variables['params'], G_list, self.params['fit_widths'], True)
            else:
                fit_n1 = [fitting_net(self.params['fit_widths'])(G) for G in G_list]
            pred = (mask * concat([f[:, 0]+Eb for f, Eb in zip(fit_n1, self.params['Ebias'])], K=K)).sum()
        else: # Atomic prediction
            out_norm = np.broadcast_to(self.params['out_norm'], (self.params['ntypes'],))
            sel_count = [type_count[i] for i in nsel]
            inputs = split(G_NselAW.reshape(G_NselAW.shape[0], -1), sel_count, 0, K=K)
            final = self.params['type'] == 'atomic_scalar'
            if packed:
                fit_nselW = apply_type_fitting(self.variables['params'], inputs, self.params['fit_widths'], final)
            else:
                fit_nselW = [fitting_net(self.params['fit_widths'], use_final=final)(item) for item in inputs]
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
                pred = pred[:, [0, 4, 3, 4, 1, 5, 3, 5, 2]] * jnp.array([1, s, s, s, 1, s, s, s, 1])
        return (pred if self.params['atomic'] else pred * self.params['out_norm']), debug

    def energy(self, variables, coord_N3, box_33, static_args, nbrs_nm=None):
        pred, _ = self.apply(variables, coord_N3, box_33, static_args, nbrs_nm)
        return pred

    def energy_and_force(self, variables, coord_N3, box_33, static_args, nbrs_nm=None):
        (pred, _), g = value_and_grad(self.apply, argnums=1, has_aux=True)(
            variables, coord_N3, box_33, static_args, nbrs_nm,
        )
        return pred, -g

    def energy_force_virial(self, variables, coord_N3, box_33, static_args, nbrs_nm=None):
        '''Configurational virial in eV; row-vector cell, stress = -virial / volume.'''
        e, (g_N3, g_33) = value_and_grad(self.energy, argnums=(1, 2))(variables, coord_N3, box_33, static_args, nbrs_nm)
        return e, -g_N3, -g_N3.T @ coord_N3 - g_33.T @ box_33
    
    def wc_predict(self, variables, coord_N3, box_33, static_args, nbrs_nm=None):
        nsel_mask = np.isin(np.asarray(static_args['type_idx']), self.params['nsel'])
        if not nsel_mask.any():
            return coord_N3[:0]
        wc_relative = self.apply(variables, coord_N3, box_33, static_args, nbrs_nm)[0]
        return coord_N3[nsel_mask] + wc_relative
    
    def get_loss_fn(self, order='l2'):
        if self.params['atomic'] is False:
            def loss_ef(variables, batch_data, pref, static_args):
                if 'runtime' in batch_data:
                    static_args = dict(static_args, runtime=batch_data['runtime'])
                predict = self.energy_force_virial if 'v' in pref else self.energy_and_force
                e, f, *v = vmap(predict, (None, 0, 0, None))(
                    variables, batch_data['coord'], batch_data['box'], static_args,
                )
                padded = 'padded_atoms' in static_args
                atoms = batch_data['runtime'][-1] if padded else f.shape[1]
                if order == 'l2':
                    le = ((batch_data['energy'] - e)**2).mean() / atoms**2
                    lf = ((batch_data['force'] - f)**2).mean()
                elif order == 'l1-mixed':
                    le = jnp.abs(batch_data['energy'] - e).mean() / atoms
                    sq = ((batch_data['force'] - f)**2).mean(-1)
                    lf = mean_root_error(sq)
                if padded:
                    # Ghost forces and labels are zero. Normalize over physical atoms only.
                    lf = lf * f.shape[1] / atoms
                if 'v' in pref:
                    sq = ((batch_data['virial'] - v[0])**2).mean((1, 2)) / atoms**2
                    lv = sq.mean() if order == 'l2' else mean_root_error(sq)
                losses = (le, lf, lv) if 'v' in pref else (le, lf)
                return sum(pref[q]**(1 if order == 'l2' else .5)*l for q, l in zip('efv', losses)), losses
            loss_and_grad = value_and_grad(loss_ef, has_aux=True)
            return loss_ef, loss_and_grad
        else:
            vmap_apply = vmap(self.apply, (None, 0, 0, None))
            def loss_atomic(variables, batch_data, static_args):
                has_runtime = 'runtime' in batch_data
                call_static = dict(static_args, runtime=batch_data['runtime']) if has_runtime else static_args
                pred, _ = vmap_apply(variables, batch_data['coord'], batch_data['box'], call_static)
                scale = (
                    pred.shape[1] / batch_data['runtime'][-2]
                    if ('padded_sel_atoms' in static_args and has_runtime and pred.shape[1] > 0)
                    else 1.0
                )
                if order == 'l2':
                    return ((batch_data['atomic'] - pred)**2).mean() * scale
                elif order == 'l1-mixed':
                    sq = ((batch_data['atomic'] - pred)**2).mean(tuple(range(2, pred.ndim)))
                    return mean_root_error(sq) * scale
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


def apply_pair_network(params, start, widths, values, **options):
    """Apply one native embedding per type pair, preserving all residual conventions."""
    pairs = values.shape[0] * values.shape[1]
    weights = stack_modules(params, "embedding_net", start, pairs)
    network = embedding_net(tuple(widths), parent=None, **options)
    inputs = values.reshape((pairs,) + values.shape[2:])
    outputs = jax.vmap(network.apply)({"params": weights}, inputs)
    return outputs.reshape(values.shape[:2] + outputs.shape[1:])


def apply_type_fitting(params, inputs, widths, final):
    """Batch fitting networks for selected atomic types or MP energies."""
    network = fitting_net(tuple(widths), use_final=final, parent=None)
    sizes = [len(item) for item in inputs]
    padded = jnp.stack([jnp.pad(item, ((0, max(sizes) - len(item)), (0, 0))) for item in inputs])
    weights = stack_modules(params, "fitting_net", 0, len(inputs))
    output = jax.vmap(network.apply)({"params": weights}, padded)
    return [output[index, :size] for index, size in enumerate(sizes)]


def message_descriptor(config, params, radial, matrix, selected, neighbors):
    """Evaluate two message channels and gather projected neighbors for every selected type."""
    types = len(radial)
    pairs = len(selected) * types
    widths = tuple(config["embed_widths"])
    message_widths = tuple(config["embedMP_widths"])
    channels = widths[-1]
    values = radial[..., None]
    direct = apply_pair_network(params, 0, widths + message_widths[:1], values[selected], out_linear_only=True)
    first = apply_pair_network(params, pairs, widths, values)
    second = apply_pair_network(params, pairs + types ** 2, widths, values)
    moments = jnp.einsum("abnxm,abnmc->anxc", matrix[:, :, :, :4],
                         jnp.concatenate([first, second], axis=-1)) / config["Nnbrs"]
    center = moments[selected, ..., :channels]
    target = moments[..., channels:]

    def project(features, offset, source):
        weights = stack_modules(params, "linear_norm", offset, pairs, stride=4)
        kernel = weights["Dense_0"]["kernel"].reshape(len(selected), types, *weights["Dense_0"]["kernel"].shape[1:])
        features = features[:, None] if source else features[None]
        return (features @ kernel) * weights["norm"].reshape(len(selected), types, 1, 1)

    def invariants(tensor):
        # The original projection flattens (4, channels) in row-major order.
        product = tensor[..., :4].swapaxes(-1, -2) @ tensor
        return product.reshape(*tensor.shape[:2], -1)

    def vectors(tensor, offset, source):
        flattened = tensor[:, :, 1:].reshape(len(tensor), -1, channels)
        return project(flattened, offset, source).reshape(len(selected), types, tensor.shape[1], 3, -1)

    scalar_center = project(invariants(center), 0, True)
    scalar_target = project(invariants(target), 1, False)
    vector_center = vectors(center, 2, True)
    vector_target = vectors(target, 3, False)
    if neighbors is None:
        scalar = scalar_target[:, :, None]
        vector = vector_target[:, :, None]
    else:
        indices = neighbors[selected]
        rows = jnp.arange(len(selected))[:, None, None, None]
        columns = jnp.arange(types)[None, :, None, None]
        scalar = scalar_target[rows, columns, indices]
        vector = vector_target[rows, columns, indices]
    angular = matrix[selected, :, :, 1:4].swapaxes(-1, -2)
    field = scalar_center[:, :, :, None] + scalar
    field += (angular[..., None] * (vector_center[:, :, :, None] + vector)).sum(-2)
    field += direct
    if config["atomic"]:
        norms = jnp.stack([params[f"layer_norm_{i}_{j}"] for i in selected for j in range(types)])
        field *= norms.reshape(len(selected), types, 1, 1, 1) ** 2
    messages = apply_pair_network(
        params, pairs + 2 * types ** 2, message_widths, field, in_bias_only=True,
        dt_layers=tuple(range(2, len(message_widths))),
    )
    return jnp.einsum("abnxm,abnmc->anxc", matrix[selected], messages)


def vectorized_descriptor(config, variables, coord, box, counts, capacities, neighbors, selected, devices, valid):
    """Apply single-image descriptors to sorted coordinates, including device padding."""
    params = variables["params"]
    selected = np.asarray(selected)
    if devices > 1:
        coord = jnp.concatenate(split(coord, counts, K=devices))
        counts = tuple(int(size * devices) for size in counts)
    if neighbors is not None:
        capacities = tuple(entry.shape[1] for entry in neighbors[0])
        neighbors = jnp.stack([
            jnp.stack([jnp.pad(entry, ((0, max(counts) - len(entry)), (0, max(capacities) - entry.shape[1])),
                               constant_values=int(counts[j])) for j, entry in enumerate(row)])
            for row in neighbors
        ])
    delta, radius, slots = packed_pairs(
        coord, box, counts, config["rcut"], capacities, neighbors, return_slots=True, atom_mask=valid,
    )
    radial = sr(radius, config["rcut"])
    scale = jnp.asarray(config["sr_std"])[:, None, None, None]
    directions = (delta / (radius[..., None] + 1e-16)).swapaxes(-1, -2)
    environment = jax.vmap(jax.vmap(lambda s, x: environment_matrix(s, x, config["use_2nd"])))
    matrix = environment(radial / scale, directions)
    radial = (radial - jnp.asarray(config["sr_mean"])[:, None, None, None]) / scale
    if devices > 1:
        radial = jax.lax.with_sharding_constraint(radial, PSpec(None, None, "atom", None))
        matrix = jax.lax.with_sharding_constraint(matrix, PSpec(None, None, "atom", None, None))
    if config["use_mp"]:
        output = message_descriptor(config, params, radial, matrix, selected, slots)
    elif config["atomic"]:
        embedded = apply_pair_network(params, 0, config["embed_widths"], radial[selected, ..., None])
        output = jnp.einsum("abnxm,abnmc->anxc", matrix[selected], embedded)
    else:
        network = stacked_embedding_net(tuple(config["embed_widths"]), parent=None)
        output = network.apply({"params": params["stacked_embedding_net_0"]}, radial, matrix)
    features = [output[i, :counts[k]] for i, k in enumerate(selected)]
    if devices > 1:
        return concat(features, K=devices)
    return jnp.concatenate(features)


def block_atomic_descriptor(config, variables, runtime, target_kinds, delta, radius):
    """Evaluate non-MP atomic models (DW, atomic_t2, atomic_scalar) on selected center blocks only."""
    (
        sel_indices,
        _sel_mask,
        active,
        sel_z_idx,
        sel_raw_type,
        sel_valid_pos,
        _target_indices,
        _target_valid,
        _target_species,
        _target_starts,
        out_gather_idx,
        out_valid_mask,
        _real_sel_count,
        _n_real_atoms,
    ) = runtime
    weights = variables["params"]
    valid_types_np = np.asarray(config["valid_types"], dtype=np.int32)
    n_valid_types = len(valid_types_np)
    valid_pos_lut_np = np.full(int(config["ntypes"]), 0, dtype=np.int32)
    valid_pos_lut_np[valid_types_np] = np.arange(n_valid_types, dtype=np.int32)
    active_valid_pos = jnp.asarray(valid_pos_lut_np, dtype=jnp.int32)[active]

    pair = sel_z_idx[:, None] * n_valid_types + active_valid_pos[None, :]
    lookup_pair = pair if target_kinds is None else pair[:, target_kinds]

    scale = jnp.asarray(config["sr_std"])[sel_valid_pos, None, None, None]
    mean = jnp.asarray(config["sr_mean"])[sel_valid_pos, None, None, None]
    radial = sr(radius, config["rcut"])
    directions = (delta / (radius[..., None] + 1e-16)).swapaxes(-1, -2)
    environment = jax.vmap(jax.vmap(lambda s, x: environment_matrix(s, x, config["use_2nd"])))
    matrix = environment(radial / scale, directions)
    values = ((radial - mean) / scale)[..., None]

    network = embedding_net(tuple(config["embed_widths"]), parent=None)
    if "wannier_tables" in variables:
        # Preserve the native interpolation and its coordinate derivative.
        tables = jax.tree.map(lambda value: value[lookup_pair], variables["wannier_tables"])

        def interpolate(table, inputs):
            return network.apply({"compress_var": table}, inputs, compress=True)

        embedded = jax.vmap(jax.vmap(interpolate))(tables, values)
    else:
        emb_params = jax.tree.map(lambda value: value[lookup_pair], weights["embeddings"][0])
        embedded = jax.vmap(jax.vmap(network.apply))({"params": emb_params}, values)

    tensor = jnp.einsum("hbnxm,hbnmc->hnxc", matrix, embedded) / config["Nnbrs"]
    tensor = tensor.reshape(sel_indices.size, *tensor.shape[-2:])
    t_0 = tensor[:, 0] + weights["Tbias"]
    t_3 = tensor[:, 1:4]
    t_6 = tensor[:, 4:]
    features = invariant_features(t_0, t_3, t_6, config["axis"], config["use_2nd"])

    use_final = config["type"] == "atomic_scalar"
    fitting = fitting_net(tuple(config["fit_widths"]), use_final=use_final, parent=None)
    fit_weights = jax.tree.map(lambda value: value[sel_z_idx], weights["fitting_net_blocks"])
    fit_out = jax.vmap(fitting.apply)({"params": fit_weights}, features.reshape(*sel_indices.shape, -1))

    out_norm_arr = jnp.asarray(np.broadcast_to(config["out_norm"], (config["ntypes"],)), dtype=tensor.dtype)
    if use_final:
        ebias_arr = jnp.asarray(config["Ebias"], dtype=tensor.dtype)
        per_slot = (fit_out[..., 0] * out_norm_arr[sel_raw_type, None] + ebias_arr[sel_raw_type, None]).reshape(-1)
        pred = jnp.where(out_valid_mask, per_slot[out_gather_idx], 0.0)
        return pred, tensor

    if config["type"] == "atomic_t2":
        diag_mask = jnp.array([1, 1, 1, 0, 0, 0], dtype=tensor.dtype)[:, None]
        t_yw = t_6 + tensor_3to6(t_3, axis=1) + t_0[:, None, :] * diag_mask
    else:
        t_yw = t_3
    fit_flat = fit_out.reshape(sel_indices.size, -1)
    slot_norm = jnp.repeat(out_norm_arr[sel_raw_type], sel_indices.shape[1])
    per_slot = (fit_flat[:, None, :] * t_yw).sum(-1) * slot_norm[:, None]
    pred = jnp.where(out_valid_mask[:, None], per_slot[out_gather_idx], 0.0)
    if config["type"] == "atomic_t2":
        inv_sqrt2 = 2 ** -0.5
        scale_9 = jnp.array(
            [1, inv_sqrt2, inv_sqrt2, inv_sqrt2, 1, inv_sqrt2, inv_sqrt2, inv_sqrt2, 1], dtype=pred.dtype,
        )
        pred = pred[:, [0, 4, 3, 4, 1, 5, 3, 5, 2]] * scale_9
    return pred, t_yw


def block_energy(config, variables, coord, box, static, neighbors):
    """Evaluate blocked energy or selected-center atomic predictions on active species."""
    lattice = dict(static.get("lattice") or {})
    runtime = static.get("runtime")
    width = static.get("block_width", 0)
    external = None
    tile_counts = static.get("tile_counts", ())
    target_kinds = np.repeat(np.arange(len(tile_counts)), tile_counts) if tile_counts else None

    # MP needs moments for every neighbor species before selecting output rows.
    if config.get("atomic", False) and not config.get("use_mp"):
        if runtime is None:
            types = np.asarray(static["type_idx"])
            counts = np.bincount(types, minlength=config["ntypes"])
            raw_nsel_count = int(np.isin(types, config["nsel"]).sum())
            if raw_nsel_count == 0:
                out_shape = (0,) if config["type"] == "atomic_scalar" else ((0, 9) if config["type"] == "atomic_t2" else (0, 3))
                return jnp.zeros(out_shape, dtype=coord.dtype), jnp.zeros((0, 3, config["embed_widths"][-1]), dtype=coord.dtype)
            block_sz = min(64, max(1, max(counts)))
            runtime = selected_type_blocks(types, config["nsel"], config["valid_types"], block_sz)
            lattice["dense_width"] = max(counts)
            neighbors, _ = neighbor_data(neighbors)
            if neighbors is not None:
                external, target_kinds = selected_block_neighbor_list(
                    neighbors, runtime, counts, config["nsel"], lattice.get("lattice_max", 1), 1
                )
            elif static.get("use_neighborlist"):
                width = max(static["max_nbrs"])
        delta, radius, targets = selected_block_relative_coord(
            coord, box, runtime, lattice, width, external, config["rcut"], tile_counts
        )
        if static.get("compact_images"):
            counts_arr = np.asarray(tile_counts)
            col_width = radius.shape[-1] // lattice["lattice_max"]
            compact, _ = compact_neighbor_columns(radius, config["rcut"], counts_arr, counts_arr, col_width)
            rows = jnp.arange(radius.shape[0])[:, None, None, None]
            centers = jnp.arange(radius.shape[2])[None, None, :, None]
            tile = compact // radius.shape[-1]
            offset = compact % radius.shape[-1]
            valid = tile < len(target_kinds)
            selected = rows, tile, centers, offset
            delta = jnp.where(valid[..., None], delta[selected], 0)
            radius = jnp.where(valid, radius[selected], 0)
        return block_atomic_descriptor(config, variables, runtime, target_kinds, delta, radius)

    if runtime is None:
        types = np.asarray(static["type_idx"])
        counts = np.bincount(types, minlength=config["ntypes"])
        runtime = type_blocks(types, min(64, max(counts)))
        lattice["dense_width"] = max(counts)
        neighbors, _ = neighbor_data(neighbors)
        if neighbors is not None:
            tile = 8 if config["use_mp"] else 1
            external, target_kinds = block_neighbor_list(
                neighbors, runtime, counts, lattice.get("lattice_max", 1), tile,
            )
        elif static.get("use_neighborlist"):
            width = max(static["max_nbrs"])
    delta, radius, targets = block_relative_coord(
        coord, box, runtime, lattice, width, external, config["rcut"], tile_counts,
    )
    if static.get("compact_images"):
        counts = np.asarray(tile_counts)
        width = radius.shape[-1] // lattice["lattice_max"]
        compact, _ = compact_neighbor_columns(radius, config["rcut"], counts, counts, width)
        rows = jnp.arange(radius.shape[0])[:, None, None, None]
        centers = jnp.arange(radius.shape[2])[None, None, :, None]
        tile = compact // radius.shape[-1]
        offset = compact % radius.shape[-1]
        valid = tile < len(target_kinds)
        selected = rows, tile, centers, offset
        delta = jnp.where(valid[..., None], delta[selected], 0)
        radius = jnp.where(valid, radius[selected], 0)
        targets = jnp.where(valid, targets[selected], 0)
    return block_descriptor(config, variables, runtime, target_kinds, delta, radius, targets)


def block_descriptor(config, variables, runtime, target_kinds, delta, radius, targets):
    """Evaluate the native embedding, optional messages and fitting network on center blocks."""
    indices, mask, active, species, _, _ = runtime
    weights = variables["params"]
    atomic_mp = config.get("atomic", False) and config.get("use_mp", False)
    # Geometry uses raw IDs; embeddings, fittings and biases use trained-species positions.
    trained = [int(t) for t in config["valid_types"]]
    types = len(trained)
    valid_lut = np.zeros(int(config["ntypes"]), dtype=np.int32)
    valid_lut[trained] = np.arange(types, dtype=np.int32)
    active = valid_lut[active] if isinstance(active, np.ndarray) else jnp.asarray(valid_lut)[active]
    center_types = active[species]
    rows = slice(None)
    center_keys = center_types
    pair = center_types[:, None] * types + active[None]
    lookup_pair = pair if target_kinds is None else pair[:, target_kinds]
    direct_pair = lookup_pair
    if atomic_mp:
        selected = np.asarray([trained.index(t) for t in config["nsel"]], dtype=np.int32)
        rows = np.flatnonzero(np.isin(center_types, selected))
        if not rows.size:
            shape = {"atomic": (0, 3), "atomic_scalar": (0,), "atomic_t2": (0, 9)}
            return jnp.zeros(shape[config["type"]], delta.dtype), jnp.zeros((0, 3, config["embedMP_widths"][-1]), delta.dtype)
        selection_index = np.zeros(types, dtype=int)
        selection_index[selected] = np.arange(len(selected))
        center_keys = selection_index[center_types[rows]]
        direct_pair = center_keys[:, None] * types + active[None]
        if target_kinds is not None:
            direct_pair = direct_pair[:, target_kinds]
    scale = jnp.asarray(config["sr_std"])[center_types, None, None, None]
    radial = sr(radius, config["rcut"])
    directions = (delta / (radius[..., None] + 1e-16)).swapaxes(-1, -2)
    environment = jax.vmap(jax.vmap(lambda s, x: environment_matrix(s, x, config["use_2nd"])))
    matrix = environment(radial / scale, directions)
    values = ((radial - jnp.asarray(config["sr_mean"])[center_types, None, None, None]) / scale)[..., None]

    def embed(group, widths, inputs, **options):
        network = embedding_net(tuple(widths), parent=None, **options)
        keys = direct_pair if group in (0, 3) else lookup_pair
        if group < 3 and "message_tables" in variables:
            tables = jax.tree.map(lambda value: value[keys], variables["message_tables"][str(group)])

            def interpolate(table, inputs):
                return network.apply({"compress_var": table}, inputs, compress=True)

            return jax.vmap(jax.vmap(interpolate))(tables, inputs)
        params = jax.tree.map(lambda value: value[keys], weights["embeddings"][group])
        return jax.vmap(jax.vmap(network.apply))({"params": params}, inputs)

    widths = config["embed_widths"]
    if config["use_mp"]:
        message = config["embedMP_widths"]
        direct = embed(0, widths + message[:1], values[rows], out_linear_only=True)
        first = embed(1, widths, values)
        second = embed(2, widths, values)
        moments = jnp.einsum("hbnxm,hbnmc->hnxc", matrix[:, :, :, :4],
                             jnp.concatenate([first, second], axis=-1)) / config["Nnbrs"]
        center, target = jnp.split(moments, 2, axis=-1)

        def project(tensor, offset):
            source = offset % 2 == 0
            if source:
                keys = center_keys[:, None] * types + active[None]
                tensor = tensor[rows]
            else:
                receivers = np.arange(len(selected)) if atomic_mp else active
                keys = receivers[None, :] * types + center_types[:, None]
            projection = weights["projections"][offset]
            if offset < 2:
                features = tensor[..., :4].swapaxes(-1, -2) @ tensor
                features = features.reshape(*tensor.shape[:2], -1)
            else:
                features = tensor[:, :, 1:].reshape(len(tensor), -1, widths[-1])
            result = (features[:, None] @ projection["Dense_0"]["kernel"][keys])
            result *= projection["norm"][keys].reshape(*keys.shape, 1, 1)
            result = result.reshape(*keys.shape, indices.shape[1], -1)
            if source:
                if target_kinds is not None:
                    result = result[:, target_kinds]
                return result[:, :, :, None]
            by_type = result.swapaxes(0, 1).reshape(len(receivers), indices.size, -1)
            receiver_keys = center_keys if atomic_mp else species[rows]
            return by_type[receiver_keys[:, None, None, None], targets[rows]]

        scalar = project(center, 0) + project(target, 1)
        vectors = project(center, 2) + project(target, 3)
        angular = matrix[rows, :, :, 1:4, :].swapaxes(-1, -2)
        field = scalar + (angular[..., None] * vectors.reshape(*targets[rows].shape, 3, -1)).sum(-2)
        field = field + direct
        if atomic_mp:
            norms = weights["atomic_layer_norms"][direct_pair]
            field *= norms.reshape(*direct_pair.shape, 1, 1, 1) ** 2
        embedded = embed(3, message, field, in_bias_only=True, dt_layers=tuple(range(2, len(message))))
    else:
        embedded = embed(0, widths, values[rows])
    tensor = jnp.einsum("hbnxm,hbnmc->hnxc", matrix[rows], embedded) / config["Nnbrs"]
    if atomic_mp:
        # Restore original atom order after dropping padding and unselected rows.
        slots = np.flatnonzero(mask[rows])
        ordered = slots[np.argsort(indices[rows].ravel()[slots])]
        tensor = tensor.reshape(indices[rows].size, *tensor.shape[-2:])
        features = invariant_features(
            tensor[:, 0] + weights["Tbias"], tensor[:, 1:4], tensor[:, 4:], config["axis"], config["use_2nd"],
        )
        fitting = fitting_net(tuple(config["fit_widths"]), use_final=config["type"] == "atomic_scalar", parent=None)
        params = jax.tree.map(lambda value: value[center_keys], weights["fitting_net_blocks"])
        fit = jax.vmap(fitting.apply)({"params": params}, features.reshape(*indices[rows].shape, -1))
        raw_types = np.asarray(trained)[center_types[rows]]
        norm = np.broadcast_to(config["out_norm"], (config["ntypes"],))[raw_types]
        scale = jnp.repeat(jnp.asarray(norm, dtype=tensor.dtype), indices.shape[1])
        if config["type"] == "atomic_scalar":
            bias = jnp.repeat(jnp.asarray(config["Ebias"])[raw_types], indices.shape[1])
            prediction = fit.reshape(-1) * scale + bias
            return prediction[ordered], tensor[ordered]

        vectors = tensor[:, 1:4]
        if config["type"] == "atomic_t2":
            diagonal = jnp.array([1, 1, 1, 0, 0, 0], dtype=tensor.dtype)[:, None]
            scalar = tensor[:, 0] + weights["Tbias"]
            vectors = tensor[:, 4:] + tensor_3to6(vectors, axis=1) + scalar[:, None] * diagonal
        prediction = (fit.reshape(len(tensor), 1, -1) * vectors).sum(-1) * scale[:, None]
        if config["type"] == "atomic_t2":
            s = 2 ** -0.5
            factors = jnp.array([1, s, s, s, 1, s, s, s, 1], dtype=tensor.dtype)
            prediction = prediction[:, [0, 4, 3, 4, 1, 5, 3, 5, 2]] * factors
        return prediction[ordered], vectors[ordered]

    tensor = tensor.reshape(indices.size, *tensor.shape[-2:])
    features = invariant_features(
        tensor[:, 0] + weights["Tbias"], tensor[:, 1:4], tensor[:, 4:], config["axis"], config["use_2nd"],
    )
    fitting = fitting_net(tuple(config["fit_widths"]), parent=None)
    fit_weights = jax.tree.map(lambda value: value[center_types], weights["fitting_net_blocks"])
    output = jax.vmap(fitting.apply)({"params": fit_weights}, features.reshape(*indices.shape, -1))
    energy = output[..., 0] + jnp.asarray(config["Ebias"])[center_types, None]
    return (mask * energy).sum() * config["out_norm"], tensor

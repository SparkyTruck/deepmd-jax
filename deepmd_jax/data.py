import numpy as np
import jax
import jax.numpy as jnp
from jax import vmap
from glob import glob
from functools import partial
from flax.core import FrozenDict
from os.path import abspath
from time import time
from ase.io import read
from .utils import packed_pairs, shift, get_relative_coord, get_max_nbrs, neighborlist_is_efficient, sr


@partial(jax.jit, static_argnums=(2,3,4,5))
def _get_stats_batch(coord, box, type_idx, type_count, rcut, lattice_args):
    def one_frame(coord, box):
        if len(lattice_args['lattice_cand']) == 1:
            capacities = lattice_args['max_nbrs'] if lattice_args['use_neighborlist'] else None
            sorted_coord = coord[np.argsort(type_idx, kind='stable')]
            _, radius = packed_pairs(sorted_coord, box, type_count, rcut, capacities)
            widths = type_count if capacities is None else capacities
            # Restore the original reduction order without padded slots.
            keep = np.arange(max(widths)) < np.asarray(widths)[:, None]
            radial = sr(radius.transpose(0, 2, 1, 3)[:, :, keep], rcut)
            sr_nM = [radial[i, :size] for i, size in enumerate(type_count)]
        else:
            # Compute all retained images once in stable type order, then split just the center axis.
            sorted_coord = coord[np.argsort(type_idx, kind="stable")]
            _, distances = get_relative_coord(sorted_coord, box, (len(coord),), lattice_args, None, K=1)
            radial = sr(distances[0][0], rcut)
            sr_nM = jnp.split(radial, np.cumsum(type_count)[:-1], axis=0)
        sr_sum = jnp.array([s.sum() for s in sr_nM])
        sr_sum2 = jnp.array([(s**2).sum() for s in sr_nM])
        sr_count = jnp.array([(s > 1e-15).sum() for s in sr_nM])
        Nnbrs = (jnp.concatenate(sr_nM, axis=0) > 0).sum(1).mean() + 1
        return jnp.array([sr_sum, sr_sum2, sr_count, Nnbrs*jnp.ones_like(sr_sum)])
    return jax.lax.map(lambda x: one_frame(*x), (coord, box))


def _classify_path(p):
    return 'extxyz' if isinstance(p, str) and p.lower().endswith(('.xyz', '.extxyz')) else 'dp'


def _flatten_paths(paths):
    for p in paths:
        if isinstance(p, list):
            yield from _flatten_paths(p)
        else:
            yield p


def Dataset(paths, labels, params=None, chemical_types=None):
    """
    Create a dataset object from file paths.

    This function dispatches to the appropriate dataset class based on the input paths
    and formats. It supports DeepMD (DP) format (.npy files in directories) and
    extended XYZ format (.xyz/.extxyz files).

    Parameters
    ----------
    paths : str or list of str
        File paths to load data from. For DP format, paths should be strings pointing
        to directories containing 'type.raw' and 'set.*/' subdirectories with .npy files.
        For extxyz format, paths should be strings ending in '.xyz' or '.extxyz'.
        If paths is a list, it creates a composite dataset from multiple subsets.
    labels : list of str
        List of data labels to load, e.g., ['coord', 'energy', 'force'].
    params : dict, optional
        Additional parameters for dataset configuration, such as 'atomic_sel'.
    chemical_types : list of int, optional
        List of atomic numbers defining the chemical types. If None, inferred from data.

    Returns
    -------
    DatasetLeaf, DatasetGroup, ExtXYZDataset, or DPDataset
        - DatasetLeaf: For single composition groups.
        - DatasetGroup: For composite datasets with multiple subsets.
        - ExtXYZDataset: For extxyz files, groups frames by ordered species into DatasetLeaf subsets.
        - DPDataset: For a DP format directory.

    Constraints:
    - Mixing DP directories and extxyz files in the same paths list is not supported.
    """
    flat_paths = [paths] if isinstance(paths, str) else list(_flatten_paths(paths))
    if len(flat_paths) == 1:
        path = flat_paths[0]
        if _classify_path(path) == 'extxyz':
            return ExtXYZDataset([path], labels, params, chemical_types)
        return DPDataset(path, labels, params, chemical_types)

    formats = {_classify_path(p) for p in flat_paths}
    if len(formats) > 1:
        raise ValueError('Mixing DP and extxyz paths is not supported: %s' % (paths,))

    if formats == {'extxyz'}:
        return ExtXYZDataset(flat_paths, labels, params, chemical_types)
    leaves = [DPDataset(p, labels, params, chemical_types) for p in flat_paths]
    return DatasetGroup(leaves, chemical_types)


class DatasetLeaf:
    """
    Internal dataset class for in-memory data of a single composition.

    Data is stored in the input atom order. The model receives ``type_idx`` and
    handles type sorting internally.
    """
    def __init__(self, labels, params, type_arr, data, paths=None):
        self.chemical_types = getattr(self, 'chemical_types', None)
        self.type_idx = np.array(type_arr, dtype=int)
        self.type = self.type_idx
        self.data = data
        self.natoms = len(self.type_idx)
        self.nframes = len(self.data['coord'])
        for l in labels:
            assert self.data[l].shape[0] == self.nframes, \
                f"{l}.npy has {self.data[l].shape[0]} frames, expected {self.nframes}"
        self.pointer = self.nframes
        self.type_count = np.array([(self.type_idx == i).sum() for i in range(max(self.type_idx) + 1)])
        self.ntypes = len(self.type_count)
        self.valid_types = np.arange(self.ntypes)
        self.nsel = params.get('atomic_sel', None)
        if self.nsel is not None:
            self.nsel = [i for i in self.nsel if i in range(self.ntypes)]
        if any(['atomic' in l for l in labels]):
            self.nlabels = sum(self.type_count[self.nsel])
            if not self.nlabels:
                raise ValueError('atomic_sel must select at least one atom in every dataset subset.')
        else:
            self.nlabels = self.natoms
        for l in labels:
            if l in ['coord', 'force']:
                self.data[l] = self.data[l].reshape(self.data[l].shape[0], -1, 3)
            if l == 'energy':
                self.data[l] = self.data[l].reshape(-1)
            if l == 'virial':
                self.data[l] = self.data[l].reshape(self.nframes, 3, 3)
            if 'atomic' in l:
                try:
                    self.data[l] = self.data[l].reshape(self.data[l].shape[0], self.nlabels) if params.get('atomic_scalar', False) else self.data[l].reshape(self.data[l].shape[0], self.nlabels, -1)
                    assert params.get('atomic_scalar', False) or self.data[l].shape[2] in (3, 9)
                except Exception:
                    raise ValueError('Atomic scalar label must have 1 component per atom.' if params.get('atomic_scalar', False) else 'Atomic label must have 3 (vector) or 9 (3x3 tensor) components per atom.')
        self.data['box'] = self.data['box'].reshape(-1, 3, 3)
        self.data['coord'] = np.array(vmap(shift)(self.data['coord'], self.data['box']))
        if paths is not None:
            print('# Dataset loaded: %d frames/%d atoms. Path:' % (self.nframes, self.natoms),
                  ''.join(['\n# \t\'%s\'' % abspath(path) for path in paths]))

    def count_max(self):
        return np.array(self.type_count)

    def fill_type(self, ntypes):
        self.type_count = np.pad(self.type_count, (0, ntypes - len(self.type_count)))

    def _get_stats(self, rcut, bs):
        if not hasattr(self, 'lattice_args'):
            raise AttributeError("lattice_args not set. Call compute_lattice_candidate(rcut) before get_stats.")
        batch = self.get_batch(bs)[0]
        s = np.array(_get_stats_batch(batch['coord'], batch['box'], tuple(self.type_idx),
                                      tuple(self.type_count), rcut, FrozenDict(self.lattice_args)))
        return np.concatenate([s[:,:3].sum(0), s[:,3:].mean(0)], axis=0)

    def get_stats(self, rcut, bs):
        self.params = {'ntypes': self.ntypes, 'rcut': rcut}
        sr_sum, sr_sum2, sr_count, Nnbrs = self._get_stats(rcut, bs)
        sr_sum, sr_sum2, sr_count = sr_sum[self.valid_types], sr_sum2[self.valid_types], sr_count[self.valid_types]
        self.params['valid_types'] = self.valid_types
        self.params['sr_mean'] = sr_sum / sr_count
        self.params['sr_std'] = np.sqrt(sr_sum2 / sr_count - self.params['sr_mean']**2)
        self.params['Nnbrs'] = Nnbrs[0]
        if self.chemical_types is not None:
            self.params['chemical_types'] = self.chemical_types
        return self.params

    def get_batch(self, batch_size, type='frame'):
        if type == 'label':
            batch_size = int(batch_size / self.nlabels + 1)
        if self.pointer + batch_size > self.nframes:
            self.pointer = 0
            perm = np.random.permutation(self.nframes)
            self.data = {l: self.data[l][perm] for l in self.data}
        batch = {
            'atomic' if 'atomic' in l else l:
            self.data[l][self.pointer:min(self.pointer + batch_size, self.nframes)]
            for l in self.data
        }
        self.pointer += batch_size
        return batch, tuple(self.type_idx), self.lattice_args

    def compute_lattice_candidate(self, rcut, use_neighbor_list_when_possible=True, mp=False):
        self.lattice_args = compute_lattice_candidate(self.data['box'], rcut)
        use_neighborlist = bool(use_neighbor_list_when_possible and
                                len(self.lattice_args['lattice_cand']) == 1)
        if use_neighborlist:
            type_idx, type_count = tuple(self.type_idx), tuple(self.type_count)
            tic = time()
            max_nbrs = get_max_nbrs(self.data['coord'], self.data['box'], type_idx,
                                  type_count, rcut, self.lattice_args["ortho"])
            max_nbrs = tuple(map(int, np.array(max_nbrs)))
            print('# Neighborlist max neighbors per type:', max_nbrs,
                  'Time: %.2f s' % (time() - tic))
            if not neighborlist_is_efficient(max_nbrs, self.natoms, mp):
                use_neighborlist, max_nbrs = False, None
        else:
            max_nbrs = None
        self.lattice_args.update({'use_neighborlist': use_neighborlist,
                                  'max_nbrs': max_nbrs,
                                  'verified_capacity': bool(use_neighborlist)})

    def fit_energy(self, energy_mean=None, valid_types=None):
        '''Fit per-type biases to energy means in get_leaves() order.'''
        type_count, label_mean = [np.array(x) for x in zip(*self._get_energy_stats())]
        type_count = type_count[:, self.valid_types if valid_types is None else valid_types]
        return np.linalg.lstsq(type_count, label_mean if energy_mean is None else energy_mean, rcond=1e-3)[0].astype(np.float32)

    def _get_atomic_stats(self, atomic_sel):
        label = self.data[next(label for label in self.data if 'atomic' in label)]
        label_types = np.repeat(self.type_idx[np.isin(self.type_idx, atomic_sel)], np.prod(label.shape[2:], dtype=int))
        label = label.reshape(len(label), -1)
        ntypes = len(self.type_count)
        return np.array([
            len(label) * np.bincount(label_types, minlength=ntypes),
            np.bincount(label_types, label.sum(0,dtype=np.float64), minlength=ntypes),
            np.bincount(label_types, np.einsum('ij,ij->j',label,label,dtype=np.float64), minlength=ntypes)
        ])[:,atomic_sel]

    def _get_energy_stats(self):
        return [(self.type_count, self.data['energy'].mean())]

    def get_flattened_data(self):
        return [{'data': self.data, 'type_idx': self.type_idx, 'lattice_args': self.lattice_args}]

    def get_leaves(self):
        return [self]


class DPDataset(DatasetLeaf):
    """
    Dataset for DeepMD (DP) format directories.

    Loads data from DP training directories containing type.raw and set.*/ subdirs
    with .npy files. Concatenates data across all sets in the directory.
    """
    def __init__(self, path, labels, params=None, chemical_types=None):
        self.chemical_types = tuple(chemical_types) if chemical_types else None
        type_arr = np.genfromtxt(path + '/type.raw').astype(int)
        data = {
            l: np.concatenate([np.load(s + l + '.npy') for s in sorted(glob(path + '/set.*/'))])
            for l in labels
        }
        super().__init__(labels, params or {}, type_arr, data, paths=[path])


def get_atomic_stats(dataset, atomic_sel):
    if not atomic_sel or any(t < 0 or t >= dataset.ntypes for t in atomic_sel):
        raise ValueError('atomic_sel must contain types present in the training dataset.')
    count, label_sum, label_sum2 = sum(leaf._get_atomic_stats(atomic_sel) for leaf in dataset.get_leaves())
    if not count.all():
        raise ValueError('No atomic labels found for selected type(s) %s.'
                         % np.asarray(atomic_sel)[count == 0].tolist())
    Ebias = np.zeros(dataset.ntypes, dtype=np.float32)
    Ebias[atomic_sel] = label_sum / count
    out_norm = np.ones(dataset.ntypes, dtype=np.float32)
    out_norm[atomic_sel] = np.sqrt(np.maximum(label_sum2 / count - (label_sum / count)**2, 0.))
    return Ebias, np.where(out_norm > 0, out_norm, 1.).astype(np.float32)


class DatasetGroup:
    """
    Composite dataset made from multiple subset datasets.

    A DatasetGroup represents a mixture of DatasetLeaf subsets. Sampling across
    subsets is weighted by subset size, stored in self.prob, so larger subsets are
    selected more often during batch generation.
    """
    def __init__(self, subsets, chemical_types=None):
        self.subsets = subsets
        self.chemical_types = tuple(chemical_types) if chemical_types else None
        self.nframes = sum([subset.nframes for subset in self.subsets])
        self.ntypes = max([subset.ntypes for subset in self.subsets])
        [subset.fill_type(self.ntypes) for subset in self.subsets]
        self.prob = np.array([subset.nframes for subset in self.subsets]) / self.nframes
        self.type_count = self.count_max()
        self.valid_types = np.arange(self.ntypes)[self.type_count > 0]
        if self.chemical_types is None:
            cts = {s.chemical_types for s in self.subsets if s.chemical_types is not None}
            if len(cts) > 1:
                raise ValueError('Inconsistent chemical_types across subsets: %s' % cts)
            if cts:
                self.chemical_types = cts.pop()

    def count_max(self):
        return np.array([subset.count_max() for subset in self.subsets]).max(0)

    def fill_type(self, ntypes):
        for subset in self.subsets:
            subset.fill_type(ntypes)

    def _get_stats(self, rcut, bs):
        s = np.stack([subset._get_stats(rcut, bs) for subset in self.subsets], axis=-1)
        return (s * self.prob).sum(-1)

    def get_stats(self, rcut, bs):
        self.params = {'ntypes': self.ntypes, 'rcut': rcut}
        sr_sum, sr_sum2, sr_count, Nnbrs = self._get_stats(rcut, bs)
        sr_sum, sr_sum2, sr_count = sr_sum[self.valid_types], sr_sum2[self.valid_types], sr_count[self.valid_types]
        self.params['valid_types'] = self.valid_types
        self.params['sr_mean'] = sr_sum / sr_count
        self.params['sr_std'] = np.sqrt(sr_sum2 / sr_count - self.params['sr_mean']**2)
        self.params['Nnbrs'] = Nnbrs[0]
        if self.chemical_types is not None:
            self.params['chemical_types'] = self.chemical_types
        return self.params

    def get_batch(self, batch_size, type='frame'):
        subset = np.random.choice(len(self.subsets), p=self.prob)
        return self.subsets[subset].get_batch(batch_size, type)

    def compute_lattice_candidate(self, rcut, use_neighbor_list_when_possible=True, mp=False):
        for subset in self.subsets:
            subset.compute_lattice_candidate(rcut, use_neighbor_list_when_possible, mp)

    fit_energy = DatasetLeaf.fit_energy

    def _get_energy_stats(self):
        return sum([subset._get_energy_stats() for subset in self.subsets], [])

    def get_flattened_data(self):
        return sum([subset.get_flattened_data() for subset in self.subsets], [])

    def get_leaves(self):
        return sum([s.get_leaves() for s in self.subsets], [])


class ExtXYZDataset(DatasetGroup):
    """
    Dataset for extended XYZ (.xyz/.extxyz) files.

    Parses frames using ASE and groups them by composition before constructing
    internal DatasetLeaf subsets. Each composition group becomes one leaf.
    """
    def __init__(self, paths, labels, params=None, chemical_types=None):
        raw_frames = []
        all_zs = set()
        for path in paths:
            atoms_list = read(path, index=':')
            if not isinstance(atoms_list, list):
                atoms_list = [atoms_list]
            for atoms in atoms_list:
                if not np.all(atoms.pbc) or atoms.cell.rank != 3 or not np.isfinite(atoms.cell.volume) or atoms.cell.volume <= 0:
                    raise ValueError("ExtXYZ requires three periodic axes and a nonsingular cell.")
                zs = np.asarray(atoms.get_atomic_numbers(), dtype=int)
                all_zs.update(zs.tolist())
                entry = {'_zs': zs, '_source_index': len(raw_frames)}
                for l in labels:
                    if l == 'box':
                        entry['box'] = np.asarray(atoms.get_cell().array, dtype=np.float32)
                    elif l == 'coord':
                        entry['coord'] = np.asarray(atoms.get_positions(), dtype=np.float32)
                    elif l == 'force':
                        entry['force'] = np.asarray(atoms.get_forces(), dtype=np.float32)
                    elif l == 'energy':
                        entry['energy'] = np.asarray(atoms.get_potential_energy(), dtype=np.float32)
                    elif l == 'virial':
                        entry[l] = np.asarray(atoms.info[l] if l in atoms.info else
                                              -atoms.get_stress(voigt=False)*atoms.get_volume(), dtype=np.float32)
                    else:
                        if l in atoms.arrays:
                            entry[l] = np.asarray(atoms.arrays[l], dtype=np.float32)
                        elif l in atoms.info:
                            entry[l] = np.asarray(atoms.info[l], dtype=np.float32)
                        else:
                            raise ValueError('Label %s not found in extxyz frame from %s' % (l, path))
                raw_frames.append(entry)

        if chemical_types is None:
            chemical_types = tuple(sorted(all_zs))
        else:
            unknown = all_zs - set(chemical_types)
            if unknown:
                raise ValueError(
                    'Atomic numbers %s in extxyz files not in chemical_types=%s'
                    % (sorted(unknown), chemical_types))
        self.chemical_types = chemical_types
        z_to_idx = {z: i for i, z in enumerate(chemical_types)}
        ntypes = len(chemical_types)

        groups = {}
        for entry in raw_frames:
            zs = entry.pop('_zs')
            types = np.array([z_to_idx[int(z)] for z in zs], dtype=int)
            # Coordinates, forces and selected atomic labels stay in input order.
            grp = groups.setdefault(tuple(types), {'type': types, 'frames': []})
            grp['frames'].append(entry)

        subsets = []
        for grp in groups.values():
            frames = grp['frames']
            data = {l: np.stack([f[l] for f in frames]) for l in labels}
            data['_source_index'] = np.asarray([f['_source_index'] for f in frames], dtype=np.int64)
            subsets.append(DatasetLeaf(labels, params or {}, grp['type'], data))

        super().__init__(subsets, chemical_types=chemical_types)
        print('# Dataset loaded (extxyz): %d frames in %d species-order group(s). Path:'
              % (len(raw_frames), len(subsets)),
              ''.join(['\n# \t\'%s\'' % abspath(p) for p in paths]))


_octants = np.indices((2,2,2)).reshape(3,-1).T*2-1

@jax.jit
def _image_bound(h, sites, keep, cap, r, radius):
    # Depth-first packets: one batch of pending parents per level, no frontier truncation.
    depth = 14; last = .5**(depth+1); levels = jnp.arange(depth+1)
    lanes = jnp.arange(min(32,max(1,32768//(len(sites)-1))))
    shell = last*jnp.linalg.norm(_octants@h,axis=1).max()
    def visit(state):
        stack,n,keep,cap,R = state
        z = jnp.where(n,levels,-1).max(); start = jnp.maximum(n[z]-len(lanes),0); a = .5**(z+2)
        c = (stack[z,start+lanes,None,:]+a*_octants).reshape(-1,3)
        live = ((lanes[:,None]<n[z]-start)&((z!=0)|(_octants[:,0]<0))).reshape(-1,1)
        v = (c@h)[:,None]-sites; d2 = (v*v).sum(-1)
        # Lower bound over descendant tile centers, including their final cutoff shell.
        lo = jnp.linalg.norm(jnp.maximum(abs(v)-(a-last)*abs(h).sum(0),0.),axis=-1)-shell
        hit = live & jnp.where(z+1==depth,lo<=r,d2<r*r)
        seen = hit.any(0); keep = keep | seen | seen[::-1]; cap = jnp.maximum(cap,hit.sum(1).max())
        wide = live & (d2<R*R)
        R = jnp.where(z+1==depth,r,jnp.where((wide & ~keep).any() | (wide.sum(1)>cap).any(),(R+r)/2,R))
        near = live & (lo<=R); split = (near & ~keep).any(1) | (near.sum(1)>cap)
        stack = stack.at[z+1].set(c[jnp.nonzero(split,size=len(c))[0]])
        return stack,n.at[z].set(start).at[z+1].set(split.sum()),keep,cap,R
    state = jnp.zeros((depth+1,8*len(lanes),3)),(levels==0).astype(int),keep,cap,radius
    return jax.lax.while_loop(lambda s:s[1].any(),visit,state)[2:]

def compute_lattice_candidate(boxes, rcut, print_info=True):
    b = np.asarray(boxes,dtype=np.float64); rcut = float(rcut)
    if (b==b[:1]).all(): b=b[:1]
    ortho = not b[:,[0,0,1,1,2,2],[1,2,0,2,0,1]].any()
    n = np.ceil(rcut*np.linalg.norm(np.linalg.inv(b),axis=1)-.5).astype(int)
    ids = np.flatnonzero(n.any(1)); ids = ids[np.argsort(abs(np.linalg.det(b[ids])))]
    g,mask,cap = b@b.transpose(0,2,1),{(0,0,0)},np.int64(1)
    while len(ids):
        i,ids = ids[0],ids[1:]; m = np.indices(2*n[i]+1).reshape(3,-1).T-n[i]
        # Symmetric translation padding reuses executables and makes m -> -m a reversal.
        pad = ((1<<max(5,(len(m)-1).bit_length()))+1-len(m))//2
        sites = np.pad(m@b[i],((pad,pad),(0,0)),constant_values=np.inf)
        keep = np.pad([tuple(v) in mask for v in m],pad)
        keep,cap,R = jax.device_get(_image_bound(b[i],sites,keep,cap,rcut,rcut*(1+bool(len(ids)))))
        mask.update(map(tuple,m[keep[pad:pad+len(m)]]))
        covered = (n[ids]<=n[i]).all(1)&(np.linalg.eigvalsh(g[ids]-(rcut/float(R))**2*g[i])[:,0]>1e-12*g[i].trace())
        ids = ids[~(covered | (b[ids]==b[i]).all((1,2)))]
    if print_info: print('# Lattice vectors for neighbor images: Max %d out of %d candidates.' % (cap,len(mask)))
    return dict(lattice_cand=tuple(sorted(mask)),lattice_max=int(cap),ortho=ortho)

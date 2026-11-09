# DeepMD-jax

Welcome to **DeepMD-jax v0.2.1**!

<p align="center">
  <b>Fast, hackable neural-network force fields and molecular dynamics in JAX.</b>
</p>

> 🧪 **Lean and research-hackable.** All Python. Both the *neural networks* and the *MD engine*. Customize your own routines.
>
> ⚡ **Blistering throughput.** A default DeepMD-jax-implemented [Deep Potential](https://doi.org/10.1103/PhysRevLett.120.143001) model benchmarks at **2.2 million MD steps/day** for a **100k-atom** liquid-water system on a single **RTX 4090 GPU** — all without giving up source-level control.

DeepMD-jax is separate from [DeepMD-kit](https://github.com/deepmodeling/deepmd-kit).

## Supported Features

- **Deep Potential (DP)**: Fast energy and force predictions for molecular dynamics and materials simulation.
- **Enhanced Accuracy** — optional [DP-MP](https://pubs.rsc.org/en/content/articlehtml/2024/cp/d4cp01483a) message-passing architecture for enhanced accuracy.
- **Atom-wise vector/tensor** prediction — [Deep Wannier](https://doi.org/10.1103/PhysRevB.102.041121)-style models for atom-wise observables such as dipoles/Wannier centers and polarizability tensors.
- **Long-range electrostatics** — [DPLR](https://doi.org/10.1063/5.0083669)-style explicit long-range Coulomb interactions for systems where short-range models are not enough.
- **Hybrid ab initio + empirical training** — Empirical-observable training ([article](https://arxiv.org/abs/2511.14352)).
- Built-in **MD and PIMD** engine — end-to-end `NVE`, `NVT`, `NVT_langevin`, and `NPT` workflows, including NVT/NPT path-integral MD, implemented in JAX with inspiration from [jax-md](https://github.com/jax-md/jax-md).
- **Multi-GPU and distributed** simulation support — automatic multi-GPU MD, no manual configuration.

## Installation
```
git clone https://github.com/SparkyTruck/deepmd-jax.git
cd deepmd-jax
pip install -e .
```

## Hardware Requirements

It is recommended to have one GPU for training and one or more GPUs for simulation. For common `float32` jobs, the RTX 4090/5090 is most cost-effective.

## Quick Start

### Step 1: Prepare Your Dataset
Training data can be either [DeepMD-kit format](https://docs.deepmodeling.com/projects/deepmd/en/r2/data/system.html) directories or ASE-readable extended XYZ files (`.xyz`/`.extxyz`). For energy models, extxyz frames should contain lattice/cell, species, positions, energy, and forces. Do not mix DeepMD directories and extxyz files in the same `train_data_path` list. Currently only periodic systems are supported.

### Step 2: Train a Deep Potential Force Field

```python
from deepmd_jax.train import train

train(
      model_type='energy',                   # Model type
      rcut=6.0,                              # Cutoff radius
      save_path='model.pkl',                 # Path to save the trained model
      train_data_path='/energy/force/data/', # Path (or a list of paths) to the training dataset
      step=1000000,                          # Number of training steps
)
```

The default values for the other arguments in [`train()`](https://github.com/SparkyTruck/deepmd-jax/blob/main/deepmd_jax/train.py) like learning rate, batch size, model width, etc. are usually a solid baseline. The one parameter you may want to change is `mp=True` to enable DP-MP for better accuracy.

### Step 3: Perform a Simulation

Prepare numpy arrays for `initial_position` `(n, 3)`, `box` `()`, `(1,)`, `(3,)`, or `(3, 3)`, and `type_idx` `(n,)`. `mass` gives one mass per atom type.

```python
from deepmd_jax.md import Simulation

sim = Simulation(
    model_path='model.pkl',
    box=box,
    type_idx=type_idx,
    mass=[15.9994, 1.0078],            # ordered by type.raw if type 0=O,1=H; extxyz chemical_types=(1,8) would use [1.0078,15.9994]
    routine='NVT',                     # 'NVE', 'NVT', 'NVT_langevin', or 'NPT'
    dt=0.5,                            # femtoseconds
    initial_position=initial_position, # Angstroms
    temperature=300,                   # Kelvin; required for NVT/NPT/PIMD
)

trajectory = sim.run(10000)
print(trajectory['position'].shape)    # (10001, n, 3), includes the initial frame
trajectory = sim.run(10000)
print(trajectory['position'].shape)    # (10000, n, 3), continuation omits the old initial frame
```

Routine choices:
- `NVE`: velocity-Verlet, no thermostat.
- `NVT`: Nose-Hoover thermostat.
- `NVT_langevin`: BAOAB Langevin thermostat, with friction `1/tau_t`.
- `NPT`: Nose-Hoover thermostat/barostat; set `pressure` in bar. `couple_axes` controls isotropic, semi-isotropic, or anisotropic orthorhombic box fluctuations.

For PIMD, use the same setup and set `n_bead > 1` with `routine='NVT'` or `routine='NPT'`:

```python
sim = Simulation(
    ...,
    n_bead=16,  # number of ring-polymer beads
)
```

`initial_position` may be `(n, 3)` and replicated to all beads, or explicitly `(n_bead, n, 3)`. PIMD `NVT` uses a PILE-L Langevin thermostat; PIMD `NPT` uses PILE-L plus a Langevin barostat. See [`md.py`](https://github.com/SparkyTruck/deepmd-jax/blob/main/deepmd_jax/md.py) for extra controls such as `tau_t`, `tau_p`, and `couple_axes`.

## More Features and Usages

### Fine-tuning a Model

```python
train(
    init_model_path='pretrained_model.pkl',
    fitting_only=True,  # omit to train all network parameters
    adjust_energy_bias=True,  # constant energy shift adaptation, default False
    # ...
)
```

Adjust `step`, `lr`, `lr_limit`, and loss prefactors such as `s_pref_e`, `l_pref_e`, `s_pref_f`, and `l_pref_f` for your task.

### Testing a Model

Use `test()` to evaluate a model on one or more datasets:
```python
from deepmd_jax.train import test
error_metrics, test_results = test(model_path, data_paths)
```
`test_results` contains a list of configs containing the predicted and true values for each configuration.
### Evaluating a Model

Use `evaluate()` on a batch of configurations with the same `type_idx`, where no ground truth is needed:
```python
from deepmd_jax.train import evaluate
predictions = evaluate(model_path, coords, boxes, type_idx)
```

### Loss Metrics

Energy losses for training and testing are reported per atom. Force losses, and losses for other
atom-wise predictions, are reported per Cartesian component. The default
training loss is `l1-mixed`, which is an MAE over configurations and atoms, with
an RMS reduction inside each force or atomic vector; this makes training less
sensitive to outlier vector components. You can instead pass `loss="l2"` to
train with the conventional mean-squared loss. Testing reports `l1_mixed`, `rmse` (l2), and `mae` (l1) in `error_metrics`.

### Atom-wise quantity prediction (Deep Wannier/Polarizability)

```python
train(
      model_type='atomic',                   # Model type
      rcut=6.0,                              # Cutoff radius
      atomic_sel=[0],                        # indicating Wannier centers are associated to atoms of type 0
      save_path='wannier.pkl',               # Path to save the trained model
      train_data_path='/wannier/data/',      # Path (or a list of paths) to the training dataset
      step=100000,                           # Number of training steps
)
```

| `model_type` | Prediction per<br>selected atom | Default label file | Label shape |
| --- | --- | --- | --- |
| `atomic` | O(3)-equivariant<br>3-vector<br>e.g. Wannier centroid | `atomic_dipole.npy` | `(nframes, n_selected_atoms, 3)` |
| `atomic_t2` | O(3)-equivariant<br>Symmetric 3×3 tensor<br>e.g. polarizability | `atomic_polarizability.npy` | `(nframes, n_selected_atoms, 9)` |
| `atomic_scalar` | Invariant scalar<br>e.g. atomic energy | `atomic_energy.npy` | `(nframes, n_selected_atoms)` |

Use `atomic_sel` to select atom types and `atomic_data_prefix` to override the `atomic_*` label prefix. Flattened per-frame labels are also accepted.

### Training a DPLR Model
```python
# train a Wannier model first and then train DPLR
train(
      model_type='dplr',                     # Model type
      rcut = 6.0,                            # Cutoff radius
      save_path = 'dplr_model.pkl',          # Path to save the trained model
      dplr_wannier_model_path='wannier.pkl', # Path to the trained Wannier model
      train_data_path='/energy/force/data/', # Path (or a list of paths) to the training dataset
      step=1000000,                          # Number of training steps
      dplr_q_atoms=[6, 1],                   # Charge of atomic cores of each type (eg. oxygen and hydrogen)
      dplr_q_wc = [-8],                      # Charge of Wannier centers associated to each atom in atomic_sel type
)
```

### Training a Hybrid Ab Initio and Empirical Model
```python
train(
      model_type='energy',                   # Model type
      hybrid=True,                           # Set hybrid to true
      rcut = 6.0,                            # Cutoff radius
      save_path = 'model.pkl',               # Path to save the trained model
      train_data_path='/energy/force/data/', # Path (or a list of paths) to the training dataset
      step=1000000,                          # Number of training steps
      obs_train_data_path = '/hybrid/data',  # Path (or a list of paths) with observable dataset
      obs_temperature = 320,                 # Temperature in Kelvin corresponding to observable dataset
      obs_target = 1.0,                      # Target (empirical) value of the observable
      obs_batch_size = 100,                  # Batch size for observable loss. Usually >> 1 to allow reweighting
      obs_s_pref = 0.02,                     # Starting value of prefactor in the observable loss term
      obs_l_pref = 100,                      # Last value of prefactor in the observable loss term
)
```

### Running with ASE

An ASE calculator is provided and can be used to run energy minimizations or molecular dynamics. This is a minimal example with the same `initial_position`, `type_idx`, and `box` of shape `(3, 3)` or `(3,)`:
```python
from deepmd_jax.md import DPJaxCalculator
from ase import Atoms
from ase.md.langevin import Langevin
from ase import units

calc = DPJaxCalculator(model_path="./model.pkl", type_idx=type_idx)

type_map = {0: "O", 1: "H"}
symbols = [type_map[i] for i in type_idx]
atoms = Atoms(
    symbols=symbols,
    positions=initial_position,
    cell=box,
    pbc=True
)

atoms.set_calculator(calc)

dyn = Langevin(atoms, timestep=0.5 * units.fs, temperature_K=300, friction=0.01)
dyn.run(10)  # 10 MD steps
```

The ASE calculator may run slower than the built-in `Simulation`, but you can take advantage of the rich ASE features, such as minimization routines, enhanced sampling, non-orthorhombic NPT simulations, etc.

### Precision Settings

By default, single precision `float32` is used for both training and simulation, which I find to be generally sufficient. However, if you need double precision, enable it at the **beginning** of your script with:

```python
import jax
jax.config.update('jax_enable_x64', True)
```

### Multi-GPU and distributed GPU simulations

Training currently uses only one GPU.
For a single node with multiple GPUs, simulation uses all visible GPUs automatically.
For distributed simulations, call `jax.distributed.initialize()` before importing `deepmd_jax`.
But do import `deepmd_jax` before other JAX GPU computations.
The following example demonstrates running on two nodes with four GPUs per node:

```python
import jax
jax.distributed.initialize(local_device_ids=[0, 1, 2, 3])
from deepmd_jax.md import Simulation
sim = Simulation(...)
sim.run(10000)
```

```bash
srun -N 2 -n 2 --ntasks-per-node=1 --gpus-per-task=4 python run.py
```

Guard your own file writes with `if jax.process_index() == 0`.

Water benchmarks on Perlmutter A100 GPUs, four GPUs per node; one-GPU references extrapolated from smaller cells:

<img src="docs/multi_gpu_scaling.png" width="480" alt="Scaling of DP, DP-MP, DPLR, and 64-bead DP PIMD on Perlmutter">

### Units

The default units are Angstrom, eV, femtosecond, and their derived units. The only exceptions are the parameters `temperature` (Kelvin), `pressure` (bar), and `mass` (Dalton) when initializing `Simulation()`.

### Printing Trajectories on the Fly

Pass `dump_prefix` to stream XYZ files instead of keeping the trajectory in memory. When `dump_prefix` is set, `sim.run()` returns `None` instead of a trajectory dictionary. The default `dump_content="positions"` writes `{prefix}_position.xyz` for classical MD; for PIMD, positions are split by bead as `{prefix}_position_bead0.xyz` etc., and `{prefix}_centroid.xyz` is also written. Use `dump_content="all"` to also write velocities. Files are overwritten unless `dump_mode='append'`.

```python
# Writes every 10 steps; overwrites unless dump_mode='append'.
# under PIMD this writes traj_position_bead*.xyz and traj_centroid.xyz;
sim.run(100000, dump_prefix="traj", dump_interval=10, dump_mode="append")
```

For XYZ output, pass `type_symbols=[...]` to `Simulation` unless the model was trained from extxyz (which already stores `chemical_types` in the model).

## Roadmap

To-do list:
- [ ] Model deviation API.
- [ ] Transfer learning API.
- [ ] Enhanced sampling.

This project is in active development, and if you encounter any issues, please feel free to contact me or open an issue on the GitHub page. You are also welcome to make custom modifications and pull requests. Have fun! 🚀

## Troubleshooting

If jax doesn't see a GPU when there is one, it could be due to the environment variable `LD_LIBRARY_PATH` not pointing to the right CUDA libraries. The simplest fix is running `unset LD_LIBRARY_PATH` in bash before launching python.
For jupyter notebooks, you can install a kernel with
```bash
python -m ipykernel install --user --name deepmd-jax-cuda12 --display-name "Python (deepmd-jax-cuda12)" --env LD_LIBRARY_PATH ""
```
In certain HPC environments, an alternative solution is to `module load` a latest CUDA 12 version.

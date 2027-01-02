# DeepMD-JAX Accelerated

This branch speeds up training and molecular dynamics (MD) in [DeepMD-JAX](https://github.com/SparkyTruck/deepmd-jax). Existing Python scripts use automatic selection by default.

## What improves

- **Training.** Batching operations across element pairs can reduce compilation time and the cost of each training step.
- **Molecular dynamics.** Combining descriptor calculations reduces memory traffic and can shorten each MD step, even when trajectory output is infrequent.
- **Message passing (MP).** Models with MP can benefit especially from fusion because fewer intermediate arrays need to be stored and read back at each step. This can improve simulation speed and reduce peak memory use.
- **Frequent trajectory output.** Transferring frames while the previous batch is written reduces time spent waiting for I/O.

## Installation

Use Python 3.12 or later in a separate environment. The package imports as `deepmd_jax`.

```bash
git clone --depth 1 --single-branch --branch main-fast https://github.com/Xiang-LongDu/deepmd-jax.git deepmd-jax-main-fast
cd deepmd-jax-main-fast
python -m pip install -e .
```

### Running on different GPUs

**Keep your usual training and MD scripts.** Activate the environment above
and request a GPU as usual. If the job already runs GPU JAX in that environment,
you normally need no changes to the Slurm submission script. Keep the site's
GPU request, resource limits and device visibility settings. The scheduler
allocates the GPU. DeepMD-JAX adapts to the devices JAX can see.

| Stage | Automatic behavior | What you may need to do |
| --- | --- | --- |
| Training | The training planner selects a layout for the model, species and hardware. Training needs no custom CUDA build. | Leave `training_layout="auto"`. |
| First GPU MD run on Linux | With the default `use_cuda_ffi=True`, the loader looks for a local library, then a cached build. If both are absent it runs the build script once under a lock. | Allow extra startup time. If your cluster only provides the CUDA toolkit through a module, load it before the first run or prebuild once as described below. |
| Later runs and GPU changes | The same portable library can serve different GPU models. At startup the loader probes each local device. The planner selects compatible operations using precision, model shapes, neighbor capacity and device memory. | Leave `CUDA_ARCHS` unset. No model-specific GPU flags or per-job rebuild commands are needed for supported targets. |
| JAX fallback | If the optional build fails or the runtime or GPU is incompatible, MD uses JAX. JAX can still run on the GPU. | Check `CUDA FFI` for availability and `Local potential layout` for the selected path. Set `use_cuda_ffi=False` to skip the custom build and loading entirely. |

The Python installation alone does not guarantee a working GPU driver or CUDA
compiler. To check visibility inside a GPU allocation, run
`python -c "import jax; print(jax.devices())"`. If only CPU devices appear,
check the GPU allocation and JAX installation first.

## Training

### Choosing a run mode

The default, `long`, favors steady throughput. For a quick test, set the mode before starting Python.

```bash
export DEEPMD_JAX_RUN_MODE=short
```

Unset the variable to restore the default. With automatic layout selection, eligible non-MP atomic models can use blocking for faster startup and vectorization for sustained training. Standard GPU MD limits tuning for one-time operations. The integration loop can spend longer compiling in long mode. An explicit `DEEPMD_JAX_MD_AUTOTUNE_LEVEL` overrides the loop policy. Compare total elapsed time for short jobs and steady steps per second for long runs.

### Reproducibility and model deviation

- In `train`, set `seed` to control initialization, statistics sampling and batch order. Validation uses a separate stream. GPU results can still differ slightly between compilations.
- With automatic label batching, each system uses `max(1, label_bs // nlabels)` frames per batch. Set `batch_size` explicitly for fixed-size comparisons.
- In standard `Simulation`, pass companion checkpoints via `model_deviation_paths`. The primary model counts once. Byte-identical copies are ignored, so include at least one distinct companion. Keep species IDs and element metadata consistent across checkpoints. PIMD reports deviation using physical bead forces.


The accelerated training loop groups compatible input shapes so JAX can reuse compiled functions. It packs type-specific network parameters and processes atoms and neighbors in blocks. Block sizes account for the atom counts of each species to limit work on padded entries. For atomic targets such as Deep Wannier (DW), the blocked path computes descriptors for selected center species.

| Workload | Automatic selection |
| --- | --- |
| Short-range energy (DPSR), with or without MP | Uses blocked training when eligible. Batching type-pair operations reduces the number of separate computations in the compiled graph. |
| Long-range energy (DPLR) | Uses blocking with or without MP when eligible. Set `training_layout="vectorized"` to use the previous DPLR+MP layout. |
| DW and other atomic targets | For eligible models without MP, the planner chooses blocking or vectorization based on the GPU, run mode and selected-center fraction. Eligible single-device atomic models with MP use blocking. |
| Mixed sizes or uneven species populations | Compatible shapes can share compilation. A large difference in species counts or neighbor capacity can increase padding and reduce the benefit. |

Blocking requires a single device, a non-hybrid model and a complete set of active types. Use `training_layout="auto"` for normal runs. The startup log identifies the selected layout. Use `"native"` for reference comparisons, or `"blocked"` and `"vectorized"` to test a specific layout. Different reduction orders can produce small floating-point differences, especially with MP.

## Molecular dynamics

The simulation planner selects the short-range energy and Wannier paths independently after allocating the neighbor list. It uses the actual capacity for each species, the number of selected atoms, model widths, precision and available GPU memory.

| Workload | Where the speedup comes from |
| --- | --- |
| Compressed FP32 potentials | Compatible CUDA kernels combine radial table lookup and descriptor accumulation, reducing intermediate memory traffic. Local fusion requires one device, a neighbor list, a single periodic image candidate and classical MD. |
| Large systems or many neighbors | The planner sizes batches from the available memory. With MP it can tile the calculation or recompute intermediate values to limit peak memory. A larger box alone does not guarantee a larger speedup. |
| Multiple chemical species | The planner uses direct fitting for a single active center species. With several active species, it can batch fitting operations when the GPU architecture supports it. |
| MP models | Full CUDA fusion is available for compatible compressed FP32 networks with uniform MP widths of 32 or 64 and up to four MP layers. The planner prioritizes full fusion when eligible. Under memory pressure, other shapes can use tiled recomputation to reduce intermediate storage. |
| DPLR | The energy and DW networks can use different layouts. CUDA charge assignment can also accelerate the mesh calculation. The remaining long-range work limits the overall reduction in time per step. |
| Frequent trajectory output | A background writer processes one batch while the next batch transfers from the device. This overlap helps most when writing frequently. The simulation waits for outstanding writes before returning. |

Some MD optimizations draw on ideas from [NVIDIA cuPotential](https://github.com/NVIDIA/cuPotential). The implementation applies spatial ordering of neighbor data and fused GPU operations to DeepMD-JAX descriptors. cuPotential is not a runtime dependency.

### Training and simulation options

Existing scripts can keep their defaults. Set these keywords on the indicated
entry point. The layout controls how operations are grouped. CUDA switches
allow individual kernels when the device, model and precision support them.

| Entry point | Keyword and default | When to change it |
| --- | --- | --- |
| `train` | `training_layout="auto"` | Use `"native"` for the original parameter layout, `"vectorized"` to batch type operations or `"blocked"` to process species in blocks. Explicit blocking requires one device, complete active types and a non-hybrid energy or DPLR model or a non-MP atomic model. Unsupported explicit blocking raises an error. |
| `Simulation` | `potential_layout="auto"` | Select the local potential implementation. `"native"` uses the model graph. `"fused"` requests combined descriptor operations where supported. This setting alone does not disable mesh kernels. |
| `Simulation` | `sr_layout=None`, `atomic_layout=None` | Inherit `potential_layout`. Override either with `"auto"`, `"native"` or `"fused"` to tune the short-range energy and atomic (e.g. Wannier) networks independently. |
| `Simulation` | `use_cuda_ffi=True` | Set to `False` to use JAX for all operators, including on GPU. This takes precedence over the other CUDA switches and preserves the requested precision. |
| `Simulation` | `use_cuda_mp=True` | Set to `False` to disable both custom message-passing (MP) stages while retaining other eligible CUDA operations. |
| `Simulation` | `use_cuda_stage3=True` | Set to `False` to disable full MP fusion while allowing the CUDA MP frontend. Requires `use_cuda_mp=True` to take effect. |
| `Simulation` | `use_cuda_mesh=True` | Set to `False` to use JAX for DPLR charge assignment to the mesh, independently of local descriptor fusion. |
| `Simulation` | `trim_mp_padding=False` | Opt in to a narrower sorted neighbor list for eligible fully fused classical CUDA runs with the default `neighbor_buffer_ratio=1.2`. Overflow can trigger replay and offset the memory savings. |

For a JAX-only comparison, pass `use_cuda_ffi=False` to `Simulation`. To compare
with the original local model graph as well, add `potential_layout="native"`.
For frequent XYZ output, supply `type_symbols` to `Simulation` and call
`sim.run(steps, dump_prefix="traj", dump_interval=1)`. The interval counts
integration steps and defaults to `report_interval`. Background writing is
automatic. Use `dump_mode="append"` to retain existing frames.

### Where the acceleration code lives

The public entry points remain in [train.py](deepmd_jax/train.py) and
[md.py](deepmd_jax/md.py). Trajectory handling stays in `md.py` and
`md_utils.py`. [acceleration.py](deepmd_jax/acceleration.py) selects layouts,
configures compilation caching and checks that optional CUDA bindings come
from the same package. The operator files sit beside the original modules.

[simulation_ops.py](deepmd_jax/simulation_ops.py) implements the JAX operators.
[cupo_ffi.py](deepmd_jax/cupo_ffi.py) registers the optional kernels in
[cupo_kernels.cu](deepmd_jax/cupo_kernels.cu). Only the custom CUDA path
needs the library produced by `build_ffi.sh`.

### Optional CUDA prebuild

For short jobs, compute nodes without a compiler or a read-only runtime
environment, you can prebuild once in a writable checkout. Use the same
Python environment and a compatible toolkit. No GPU is required for compilation.

```bash
PYTHON="$(command -v python)" bash deepmd_jax/build_ffi.sh
```

The script finds `nvcc` via `NVCC`, `CUDA_HOME/bin`, `CUDA_PATH/bin` or
`PATH`, in that order. It needs JAX FFI headers and a compatible C++ compiler.
The shared CUDA runtime must be available when loading the library.
By default it builds all standard targets reported by `nvcc` from compute
capability 6.0 onward and includes PTX for the highest target. A compatible
driver may use that PTX on newer GPUs. An older GPU requires a toolkit
that still supports it. To reduce build time and size for a fixed fleet,
`CUDA_ARCHS` accepts comma-separated numeric targets from
`nvcc --list-gpu-code` without the `sm_` prefix. This override limits portability.

A manual build writes `libcupo_dpjax_portable.so` beside the bindings and
takes priority over automatic builds. Rebuild it after changing JAX, the
toolkit or kernel sources. Automatic builds use `$XDG_CACHE_HOME/deepmd_jax`
(default `~/.cache/deepmd_jax`) and leave the installation untouched.
The cache key includes source contents, Python environment path, JAX version,
host architecture and target override. If only the toolkit changes, use the
manual build to refresh the library. This cache is separate from JAX's
compilation cache.

### Reusing compiled functions

For repeated runs with compatible shapes and hardware, enable the optional persistent compilation cache before constructing a model or simulation.

```python
from pathlib import Path
from deepmd_jax.acceleration import enable_compilation_cache

enable_compilation_cache(Path.home() / ".cache" / "deepmd_jax_accelerated")
```

Alternatively, set `DEEPMD_JAX_CACHE_DIR` before launching training or MD. Use a trusted, private directory. If an existing directory is readable by others, the helper uses a private subdirectory. It rejects directories writable by other users. The cache affects the Python process and takes time and disk space to populate. Choose a fresh directory after changing the backend or CUDA library.

## Performance

These bulk-water charts describe the benchmark configurations used for the original comparison. Compilation estimates can differ from current long-mode startup times. The charts compare **Original** and **Accelerated** on RTX 4090 and V100. Speedup is original time divided by accelerated time for the same metric. The training and MD charts show estimated compilation overhead on the left and steady time per step on the right. The trajectory chart compares steady time per step only.

### Training

![Estimated compilation and steady training time by model and GPU](docs/training.png)

Energy models benefit in both startup and steady training. MP shows the clearest reduction in compilation overhead. The steady-state gain for DW is smaller and is negligible on RTX 4090.

### Molecular dynamics

![Compilation and steady simulation time for 4096 water molecules on RTX 4090 and V100](docs/simulation.png)

Steady-state acceleration is more pronounced on RTX 4090 than on V100 for all three models. On both GPUs, the steady-state speedup is larger for DPSR+MP than for DPSR. For DPSR+MP with 4096 water molecules, peak JAX memory use fell from about 3000 MiB to 310–440 MiB across the two GPUs.

### Trajectory output

The output comparison uses the same 4096-water system with frames saved every 1, 10 or 100 steps.

![Steady time per step and speedup by trajectory output interval on RTX 4090 and V100](docs/trajectory.png)

Writing every step gave the largest speedup, about 7.8× on RTX 4090 and 5.1× on V100. As the interval grows, writing accounts for less of the time per step and the gains approach those of regular MD. Shared storage load can also influence these timings.

## Development credits

The acceleration changes were developed with assistance from **gpt-6.3-Astra** and **gemini-4-carbon**.

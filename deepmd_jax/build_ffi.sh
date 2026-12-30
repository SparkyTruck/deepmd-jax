#!/usr/bin/env bash
# Build the optional JAX CUDA operators beside the bindings or in the requested cache directory.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${PYTHON:-python3}
nvcc=${NVCC:-}
if [[ -z "$nvcc" ]]; then
    for root in "${CUDA_HOME:-}" "${CUDA_PATH:-}"; do
        if [[ -n "$root" && -x "$root/bin/nvcc" ]]; then
            nvcc="$root/bin/nvcc"
            break
        fi
    done
fi
nvcc=${nvcc:-nvcc}
if ! command -v "$nvcc" >/dev/null; then
    echo "CUDA compiler unavailable. Set NVCC or CUDA_HOME, or add nvcc to PATH." >&2
    exit 1
fi

nvcc=$(readlink -f -- "$(command -v "$nvcc")")
cuda_lib64=$(dirname -- "$(dirname -- "$nvcc")")/lib64

include=$(JAX_PLATFORMS=cpu "$python_bin" -c 'import jax.ffi; print(jax.ffi.include_dir())')
if [[ ! -f "$include/xla/ffi/api/ffi.h" ]]; then
    echo "JAX FFI headers missing from $include. Check PYTHON." >&2
    exit 1
fi

# Enumerate ordinary architectures even on hosts without a visible GPU.
# The kernels require at least compute capability 6.0. Exclude specialized
# targets (e.g. architecture-specific suffixes) from the portable build.
supported=$("$nvcc" --list-gpu-code | sed -nE 's/^sm_([0-9]+)$/\1/p' | awk '$1 >= 60' | sort -nu)
if [[ -z "$supported" ]]; then
    echo "No compatible CUDA targets reported by nvcc." >&2
    exit 1
fi
targets=$supported
if [[ -n "${CUDA_ARCHS:-}" ]]; then
    requested=${CUDA_ARCHS//,/ }
    read -r -a codes <<< "$requested"
    if (( ${#codes[@]} == 0 )); then
        echo "CUDA_ARCHS must contain at least one numeric target." >&2
        exit 1
    fi
    for code in "${codes[@]}"; do
        if [[ ! "$code" =~ ^[0-9]+$ ]] || ! grep -Fxq "$code" <<< "$supported"; then
            echo "Unsupported CUDA target '$code'. Supported targets: ${supported//$'\n'/ }" >&2
            exit 1
        fi
    done
    targets=$(printf '%s\n' "${codes[@]}" | sort -nu)
fi

flags=()
if [[ -d "$cuda_lib64" ]]; then
    flags+=(-Xlinker -rpath -Xlinker "$cuda_lib64")
fi
while read -r code; do
    flags+=("-gencode" "arch=compute_$code,code=sm_$code")
done <<< "$targets"
# Include one forward-JIT option for newer devices with an adequate driver.
code=${targets##*$'\n'}
flags+=("-gencode" "arch=compute_$code,code=compute_$code")
output_dir=${1:-$here}
output="$output_dir/libcupo_dpjax_portable.so"
temporary=$(mktemp "$output_dir/libcupo_build_XXXXXXXX")
echo "CUDA targets: ${targets//$'\n'/ }"
"$nvcc" -O3 -std=c++17 -shared --cudart shared -Xcompiler -fPIC \
    -diag-suppress=940,2473 -isystem "$include" "${flags[@]}" "$here/cupo_kernels.cu" -o "$temporary"
# Publish a complete binary with a completion timestamp, even when the linker
# retained the temporary file timestamp.
touch -- "$temporary"
chmod 755 "$temporary"
mv -f -- "$temporary" "$output"
echo "Built $output"

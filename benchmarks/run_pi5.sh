#!/usr/bin/env bash
# A reproducible fit and inference suite. The long inference case checkpoints
# completed results in the output directory.
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 MNIST.npz OUTPUT_DIRECTORY" >&2
    exit 2
fi

dataset=$(realpath "$1")
mkdir -p "$2"
results=$(realpath "$2")
source_root=$(cd "$(dirname "$0")/.." && pwd)
cd "$source_root"
if [[ -x .venv/bin/python ]]; then
    python="$source_root/.venv/bin/python"
else
    python=$(command -v python3)
fi
if [[ -z ${KNN5_LIBC_HEADERS:-} && -f .build-deps/sysroot/usr/include/stdint.h ]]; then
    export KNN5_LIBC_HEADERS="$source_root/.build-deps/sysroot"
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

{
    echo "MNIST SHA-256"
    sha256sum "$dataset" | cut -d ' ' -f 1
    echo "System"
    grep -E '^PRETTY_NAME=' /etc/os-release
    uname -m
    lscpu | grep -E '^Architecture:|^CPU\(s\):|^Model name:|^CPU max MHz:|^Flags:'
    gcc --version | head -1
    free -m
    if [[ -r /sys/devices/system/cpu/cpu2/cpufreq/scaling_governor ]]; then
        printf 'Governor: '
        cat /sys/devices/system/cpu/cpu2/cpufreq/scaling_governor
    fi
    if [[ -r /sys/class/thermal/thermal_zone0/temp ]]; then
        printf 'Starting CPU temperature (millidegrees C): '
        cat /sys/class/thermal/thermal_zone0/temp
    fi
    "$python" -B - <<'PY'
import sys
import numpy
import scipy
import sklearn
from threadpoolctl import threadpool_info
print("Python", sys.version.split()[0])
print("NumPy", numpy.__version__, "SciPy", scipy.__version__, "scikit-learn", sklearn.__version__)
print("Thread pools:", [(item["internal_api"], item.get("version"), item["num_threads"]) for item in threadpool_info()])
PY
} > "$results/environment.txt"

"$python" -B -u benchmarks/compare_pi_assembly_sklearn_fit.py "$dataset" --assembly-workers 1 \
    | tee "$results/fit-single-core.txt"
"$python" -B -u benchmarks/compare_pi_assembly_sklearn_fit.py "$dataset" --assembly-workers 2 \
    | tee "$results/fit-two-workers.txt"
"$python" -B -u benchmarks/benchmark_pi_norm_modes.py "$dataset" \
    | tee "$results/fit-norm-modes.txt"
"$python" -B -u benchmarks/sklearn_fit_ram.py "$dataset" \
    | tee "$results/fit-sklearn-n-jobs.txt"
"$python" -B -u benchmark_knn5_mnist_inference.py "$dataset" --test-count 64 \
    | tee "$results/inference-64.txt"
"$python" -B -u benchmarks/benchmark_mnist_inference_sizes.py "$results/inference-sizes" --dataset "$dataset" \
    | tee "$results/inference-sizes.txt"

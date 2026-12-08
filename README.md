# MNIST kNN on the Raspberry Pi 5

An AArch64 port of the [Pi Zero 2 W MNIST kNN benchmark](https://github.com/tunguz/pi-zero2-mnist-knn). Both platforms use exhaustive Euclidean 5-NN with uniform voting. The benchmarks use all 60,000 MNIST training images and up to all 10,000 test images.

## Pi 5 vs. Pi Zero 2 W benchmarks

All runs used the same 60,000 MNIST training images in RAM and scikit-learn 1.6.1. The Pi Zero 2 W timings come from its earlier benchmark runs.

### Fit on one pinned core

Median milliseconds across nine fits after warm-up. Each method ran on CPU 2 with data already loaded. Eager assembly fits include squared-norm computation.

| Fit path | Pi 5 (ms) | Pi Zero 2 W (ms) | Pi 5 speedup over Zero 2 W | Pi 5 speedup vs. same-dtype scikit-learn |
|---|---:|---:|---:|---:|
| Assembly `uint8`, no norms | 0.079 | 0.335 | 4.24× | 73.1× |
| Assembly `uint8`, eager norms | 4.410 | 27.162 | 6.16× | 1.31× |
| scikit-learn `uint8` | 5.775 | 24.942 | 4.32× | — |
| Assembly `float32`, eager norms | 13.879 | 85.641 | 6.17× | 1.59× |
| scikit-learn `float32` | 22.123 | 165.677 | 7.49× | — |

### Inference

Times are in seconds and exclude fit and data preparation. Batches of 1, 16, and 128 images show the median of three runs on CPU 2. The full 10,000-image test set was timed once per method with four pinned workers. Assembly and scikit-learn used the same normalized inputs for the `float32` runs.

| Test images | Board | Assembly `uint8`, no norms | Assembly `uint8`, prepared norms | Assembly `float32` | scikit-learn `float32` | Correct, all methods |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Pi 5 | 0.0035 | 0.0037 | 0.0140 | 0.0941 | 1/1 |
| 1 | Pi Zero 2 W | 0.0399 | 0.0442 | 0.1187 | 1.5064 | 1/1 |
| 16 | Pi 5 | 0.0335 | 0.0310 | 0.1320 | 0.1824 | 16/16 |
| 16 | Pi Zero 2 W | 0.6336 | 0.7009 | 1.7701 | 3.0179 | 16/16 |
| 128 | Pi 5 | 0.2627 | 0.2317 | 1.0067 | 0.8950 | 126/128 |
| 128 | Pi Zero 2 W | 5.0661 | 5.6044 | 14.0678 | 14.7792 | 126/128 |
| 10,000 | Pi 5 | **5.4864** | 5.9419 | 27.6592 | 75.5620 | 9,688/10,000 |
| 10,000 | Pi Zero 2 W | 114.6751 | 137.2111 | 463.1361 | 541.8264 | 9,688/10,000 |

All methods on both boards produced identical labels and reached **96.88%** accuracy on the full test set.

#### Full 10,000-image inference speedups

Each speedup divides the baseline time by the Pi 5 method's time. The Pi Zero 2 W baseline uses the same method as the Pi 5 row.

| Pi 5 method | Speedup vs. same method on Pi Zero 2 W | Speedup vs. Pi 5 scikit-learn `float32` |
|---|---:|---:|
| Assembly `uint8`, no norms | 20.90× | 13.77× |
| Assembly `uint8`, prepared norms | 23.09× | 12.72× |
| Assembly `float32` | 16.74× | 2.73× |
| scikit-learn `float32` | 7.17× | 1.00× |

### Fit with one to four workers

Median milliseconds from a separate set of fit runs. The deferred total includes the initial fit and the subsequent norm pass. Assembly workers used separate pinned cores. Scikit-learn ran on CPU 2 with the listed `n_jobs` setting.

| Board | Workers / scikit-learn `n_jobs` | Assembly `uint8`, no norms | Assembly `uint8`, eager norms | Assembly `uint8`, deferred total | scikit-learn `uint8` | Assembly `float32`, eager norms | scikit-learn `float32` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pi 5 | 1 | **0.046** | **3.470** | **3.482** | 5.786 | **13.881** | 22.753 |
| Pi Zero 2 W | 1 | 0.268 | 27.094 | 27.270 | 25.180 | 85.471 | 165.758 |
| Pi 5 | 2 | 0.121 | 3.972 | 3.976 | 5.786 | 15.221 | 22.770 |
| Pi Zero 2 W | 2 | 0.737 | 24.369 | 24.353 | 25.181 | 82.883 | 165.775 |
| Pi 5 | 3 | 0.139 | 4.365 | 4.343 | 5.809 | 16.541 | 22.786 |
| Pi Zero 2 W | 3 | 1.044 | 26.062 | 26.152 | 25.183 | 86.101 | 165.663 |
| Pi 5 | 4 | 0.204 | 4.614 | 4.612 | 5.788 | 17.553 | 22.761 |
| Pi Zero 2 W | 4 | 1.448 | 27.686 | 27.475 | 25.126 | 90.184 | 165.747 |

[Full benchmark report and methodology](reports/benchmarks.md) · [Raw timings and predictions](reports/data)

## Source

| File | Purpose |
|---|---|
| [knn5_mnist_neon.S](knn5_mnist_neon.S) | AArch64 label validation, exact `uint8` squared norms, and top-five search using NEON `UDOT` |
| [knn5_mnist_fit_f32_neon.S](knn5_mnist_fit_f32_neon.S) | AArch64 pixel expansion, `float32` norms, and direct squared-distance NEON search |
| [knn5_a64.inc](knn5_a64.inc) | Shared ordered top-five insertion macro |
| [knn5.h](knn5.h) and [knn5_api.c](knn5_api.c) | Native API, training-block scheduling, and uniform voting |
| [benchmarks](benchmarks) | Fit, norm-mode, and inference benchmark entry points |

The `uint8` path keeps exact integer distances and supports optional squared norms. The `float32` path computes distances from direct differences. Equal distances favor lower training indices, and tied votes favor lower digit labels. Batched prediction uses training blocks of 512 rows for `uint8` or 128 rows for `float32`.

## Reproduce on a Pi 5

Use 64-bit Linux on a Pi 5 with GCC and Python. The measured runs used Ubuntu 24.04, Python 3.12.3, and the versions in [requirements.txt](requirements.txt). A compiler with the C development headers can build the shared libraries directly.

```sh
python3 -m venv --without-pip .venv
python3 -m pip --python .venv/bin/python install --no-cache-dir -r requirements.txt
```

If GCC is already available on Ubuntu and only the C headers are missing, the build supports extracting those headers locally as an alternative to installing system packages. Run this from the repository root:

```sh
mkdir -p .build-deps
(cd .build-deps && apt-get download libc6-dev && dpkg-deb -x libc6-dev_*.deb sysroot)
```

The suite detects `.build-deps/sysroot`. Individual benchmark scripts can use it by setting `KNN5_LIBC_HEADERS="$PWD/.build-deps/sysroot"`.

The suite expects an archive with `Xtr`, `ytr`, `Xte`, and `yte` members in the same layout as the Pi Zero benchmark. Both runs used the same file, with SHA-256 `bb4813b12a37b1afec37b305bd60ba99bc64ef1addf61c82157ace9812fa7439`. To prepare the canonical data, use the [Keras MNIST archive](https://keras.io/api/datasets/mnist/) and the included converter:

```sh
mkdir -p ~/datasets/mnist
python3 - <<'PYTHON'
from urllib.request import urlretrieve

urlretrieve(
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
    "/tmp/keras-mnist.npz",
)
PYTHON
.venv/bin/python benchmarks/prepare_mnist.py /tmp/keras-mnist.npz ~/datasets/mnist/mnist.npz
```

Run all fit and inference cases:

```sh
benchmarks/run_pi5.sh ~/datasets/mnist/mnist.npz .benchmark-runs/pi5
```

The suite sets BLAS and OpenMP to one thread per worker. Fit tests vary the number of pinned workers. Inference uses one pinned core for batches of 1, 16, 64, and 128 images and four pinned workers for the full test set. Completed full-suite inference cases are checkpointed. Use a new output directory for a fresh run.

Raw logs and per-image predictions for the cross-generation comparison are under [reports/data](reports/data).

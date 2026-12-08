# MNIST kNN on the Raspberry Pi 5

An AArch64 port of the [Pi Zero 2 W MNIST kNN benchmark](https://github.com/tunguz/pi-zero2-mnist-knn). Both platforms use exhaustive Euclidean 5-NN with uniform voting. The benchmarks use all 60,000 MNIST training images and up to all 10,000 test images.

[Pi 5 and Pi Zero 2 W results](reports/benchmarks.md)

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

# MNIST kNN on the Raspberry Pi 5

An AArch64 port of the [Pi Zero 2 W MNIST kNN benchmark](https://github.com/tunguz/pi-zero2-mnist-knn). Both platforms use exact Euclidean 5-NN with uniform voting. The benchmarks use all 60,000 MNIST training images and up to all 10,000 test images.

## Full MNIST int8 neural network

The 784 → 64 → 10 network was trained on all 60,000 MNIST training images. Both builds used the same exported weights and all 10,000 test images. The packed AArch64 NEON SDOT kernel computes four output neurons together, sharing input loads.

| Pinned cores | Original (s) | Packed (s) | Speedup | Accuracy in both builds |
|---:|---:|---:|---:|---:|
| 1 | 0.0449 | 0.0127 | 3.55× | 9,757/10,000 (97.57%) |
| 2 | 0.0234 | 0.0073 | 3.20× | 9,757/10,000 (97.57%) |
| 3 | 0.0160 | 0.0052 | 3.08× | 9,757/10,000 (97.57%) |
| 4 | 0.0122 | 0.0042 | 2.93× | 9,757/10,000 (97.57%) |

Times are medians of three full passes in 128-image batches. Each original and packed pair ran in the same session. Every prediction and all 100,000 integer class scores matched the NumPy reference on every pass.

[Source and reproduction commands](benchmarks/int8-network/README.md) · [Raw results](benchmarks/int8-network/results) · [Comparison across all three boards](https://github.com/tunguz/pico2-mnist-benchmarks#full-10000-image-int8-comparison)

## Gemini Neon 4 benchmarks

The Pi 5 uses the `combined_box` kernels. They screen candidates in 64-row training blocks using NEON dot products over a pooled central region, then compute full squared distances for the surviving rows. `combined_full` pools across the whole image and was faster for single-core `float32` batches.

### Inference before and after Gemini Neon 4

Times are in seconds. Batches of 1–128 images use the median of five runs on CPU 2. Each 10,000-image time is one full pass with four pinned workers. All tests used the same 60,000 training images in RAM. Speedups use unrounded timings.

| Test images | Assembly path | Before Gemini | `combined_full` | `combined_box` | Box speedup vs. before Gemini | scikit-learn `float32` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Assembly `uint8`, no norms | 0.0017 | 0.0017 | 0.0017 | 1.01× | 0.0915 |
| 1 | Assembly `uint8`, prepared norms | 0.0017 | 0.0017 | 0.0017 | 1.00× | 0.0915 |
| 1 | Assembly `float32` | 0.0069 | 0.0059 | 0.0059 | 1.17× | 0.0915 |
| 16 | Assembly `uint8`, no norms | 0.0123 | 0.0076 | 0.0066 | 1.86× | 0.1787 |
| 16 | Assembly `uint8`, prepared norms | 0.0125 | 0.0076 | 0.0066 | 1.90× | 0.1787 |
| 16 | Assembly `float32` | 0.0654 | 0.0221 | 0.0285 | 2.29× | 0.1787 |
| 64 | Assembly `uint8`, no norms | 0.0388 | 0.0197 | 0.0155 | 2.50× | 0.4838 |
| 64 | Assembly `uint8`, prepared norms | 0.0390 | 0.0196 | 0.0154 | 2.53× | 0.4838 |
| 64 | Assembly `float32` | 0.2108 | 0.0407 | 0.0459 | 4.60× | 0.4838 |
| 128 | Assembly `uint8`, no norms | 0.0768 | 0.0388 | 0.0300 | 2.56× | 0.8902 |
| 128 | Assembly `uint8`, prepared norms | 0.0775 | 0.0387 | 0.0298 | 2.60× | 0.8902 |
| 128 | Assembly `float32` | 0.4201 | 0.0798 | 0.0885 | 4.75× | 0.8902 |
| 10,000 | Assembly `uint8`, no norms | 1.8193 | 0.8746 | 0.6402 | 2.84× | 74.8320 |
| 10,000 | Assembly `uint8`, prepared norms | 2.3216 | 0.8411 | 0.6297 | 3.69× | 74.8320 |
| 10,000 | Assembly `float32` | 11.2177 | 3.4967 | 2.3619 | 4.75× | 74.8320 |

Both variants reproduced the previous assembly’s ordered top five and squared distances for every test image. Both also matched all 10,000 scikit-learn predictions and reached **96.88%** accuracy.

### Fit before and after Gemini Neon 4

Median milliseconds from nine interleaved fits on CPU 2. The training arrays were already in RAM. The scikit-learn column uses the dtype shown in each row.

| Assembly fit path | Before Gemini | `combined_full` | `combined_box` | scikit-learn | Box speedup vs. before Gemini |
| --- | ---: | ---: | ---: | ---: | ---: |
| Assembly `uint8`, no norms | 0.068 | 0.020 | 0.020 | 4.630 | 3.40× |
| Assembly `uint8`, prepared norms | 3.754 | 3.573 | 3.518 | 4.824 | 1.07× |
| Assembly `float32`, prepared norms | 14.635 | 13.758 | 13.757 | 20.672 | 1.06× |

The separate `uint8` to normalized `float32` conversion benchmark fell from 40.04 ms to 25.23 ms with `combined_box`, producing identical output.

[Gemini benchmark report](reports/gemini-neon4.md) · [Raw timings and predictions](reports/data/gemini-neon4)

## Pi 5 vs. Pi Zero 2 W benchmarks

The Pi 5 assembly results use `combined_box`. The Pi Zero 2 W results use its latest recorded optimized assembly and scikit-learn runs. Both boards used the same in-memory MNIST dataset, pinned cores, and batch sizes.

### Fit on one pinned core

Timings are median milliseconds across nine fits. Assembly speedups use scikit-learn with the same dtype on the same board.

| Fit path | Pi 5 (ms) | Pi Zero 2 W (ms) | Pi 5 vs. Zero 2 W | Pi 5 vs. scikit-learn | Pi Zero 2 W vs. scikit-learn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Assembly `uint8`, no norms | 0.020 | 0.333 | 16.54× | 229.99× | 75.98× |
| Assembly `uint8`, prepared norms | 3.518 | 27.129 | 7.71× | 1.32× | 0.93× |
| scikit-learn `uint8` | 4.630 | 25.303 | 5.47× | 1.00× | 1.00× |
| Assembly `float32`, prepared norms | 13.757 | 85.398 | 6.21× | 1.50× | 1.94× |
| scikit-learn `float32` | 20.672 | 165.875 | 8.02× | 1.00× | 1.00× |

### Inference by test batch size

Times are in seconds and exclude data loading, conversion, and fitting. Small batches ran on CPU 2 and report medians of five Pi 5 runs and three Pi Zero 2 W runs. The full set used four pinned workers on each board. Scikit-learn used normalized `float32` inputs.

| Test images | Inference path | Pi 5 (s) | Pi Zero 2 W (s) | Pi 5 vs. Zero 2 W | Pi 5 vs. scikit-learn | Pi Zero 2 W vs. scikit-learn |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Assembly `uint8`, no norms | 0.0017 | 0.0320 | 18.74× | 53.49× | 47.08× |
| 1 | Assembly `uint8`, prepared norms | 0.0017 | 0.0295 | 17.25× | 53.44× | 51.08× |
| 1 | Assembly `float32` | 0.0059 | 0.0643 | 10.96× | 15.59× | 23.47× |
| 1 | scikit-learn `float32` | 0.0915 | 1.5082 | 16.49× | 1.00× | 1.00× |
| 16 | Assembly `uint8`, no norms | 0.0066 | 0.2739 | 41.30× | 26.95× | 11.12× |
| 16 | Assembly `uint8`, prepared norms | 0.0066 | 0.2725 | 41.34× | 27.11× | 11.18× |
| 16 | Assembly `float32` | 0.0285 | 1.0985 | 38.49× | 6.26× | 2.77× |
| 16 | scikit-learn `float32` | 0.1787 | 3.0470 | 17.05× | 1.00× | 1.00× |
| 128 | Assembly `uint8`, no norms | 0.0300 | 2.0195 | 67.29× | 29.66× | 7.38× |
| 128 | Assembly `uint8`, prepared norms | 0.0298 | 2.0060 | 67.29× | 29.86× | 7.43× |
| 128 | Assembly `float32` | 0.0885 | 5.4771 | 61.91× | 10.06× | 2.72× |
| 128 | scikit-learn `float32` | 0.8902 | 14.9065 | 16.75× | 1.00× | 1.00× |
| 10,000 | Assembly `uint8`, no norms | 0.6402 | 41.3372 | 64.57× | 116.89× | 10.65× |
| 10,000 | Assembly `uint8`, prepared norms | 0.6297 | 41.1381 | 65.33× | 118.85× | 10.70× |
| 10,000 | Assembly `float32` | 2.3619 | 191.5952 | 81.12× | 31.68× | 2.30× |
| 10,000 | scikit-learn `float32` | 74.8320 | 440.2905 | 5.88× | 1.00× | 1.00× |

All four methods on both boards predicted the same labels. They correctly classified 1/1, 16/16, 126/128, and 9,688/10,000 images in the four batches.

### Full 10,000-image inference speedups

Each row compares the Pi 5 with the matching Pi Zero 2 W method and with the Pi 5’s four-worker scikit-learn run.

| Pi 5 method | vs. same method on Pi Zero 2 W | vs. Pi 5 scikit-learn `float32` |
| --- | ---: | ---: |
| Assembly `uint8`, no norms | 64.57× | 116.89× |
| Assembly `uint8`, prepared norms | 65.33× | 118.85× |
| Assembly `float32` | 81.12× | 31.68× |
| scikit-learn `float32` | 5.88× | 1.00× |

[Pi Zero 2 W assembly results](https://github.com/tunguz/pi-zero2-mnist-knn/tree/832bbfc04e047a159572215ed01f673f1b35c812/reports/data/zero2-assembly-refresh) · [Pi Zero 2 W scikit-learn results](https://github.com/tunguz/pi-zero2-mnist-knn/tree/832bbfc04e047a159572215ed01f673f1b35c812/reports/data/zero2-sklearn-refresh)

## Full MNIST inference scaling

Each worker handles 64 queries per call. Cores were pinned in the order 2, 3, 1, 0. BLAS and OpenMP used one thread per worker. Times are seconds, with speedups in parentheses relative to one worker on the same board.

| Board | Inference path | 1 worker | 2 workers | 3 workers | 4 workers |
| --- | --- | ---: | ---: | ---: | ---: |
| Pi 5 | Assembly `uint8`, no norms | 2.28 | 1.15 (1.98×) | 0.79 (2.88×) | 0.64 (3.56×) |
| Pi 5 | Assembly `uint8`, prepared norms | 2.27 | 1.15 (1.97×) | 0.79 (2.86×) | 0.63 (3.60×) |
| Pi 5 | Assembly `float32` | 6.67 | 3.44 (1.94×) | 2.44 (2.74×) | 2.36 (2.83×) |
| Pi 5 | scikit-learn `float32` | 76.53 | 41.97 (1.82×) | 52.01 (1.47×) | 74.83 (1.02×) |
| Pi Zero 2 W | Assembly `uint8`, no norms | 157.30 | 79.43 (1.98×) | 53.50 (2.94×) | 41.34 (3.81×) |
| Pi Zero 2 W | Assembly `uint8`, prepared norms | 156.28 | 78.85 (1.98×) | 53.10 (2.94×) | 41.14 (3.80×) |
| Pi Zero 2 W | Assembly `float32` | 453.50 | 247.05 (1.84×) | 163.62 (2.77×) | 191.60 (2.37×) |
| Pi Zero 2 W | scikit-learn `float32` | 1423.89 | 827.77 (1.72×) | 494.75 (2.88×) | 440.29 (3.23×) |

[Pi 5 assembly scaling](reports/gemini-neon4.md#full-10000-image-inference) · [Pi 5 scikit-learn scaling](reports/data/gemini-neon4/sklearn-inference-scaling.json) · [Pi Zero 2 W scaling](https://github.com/tunguz/pi-zero2-mnist-knn/tree/8c684e013b8f0c1dee693b9fecd996971cfa8dfa/reports/data/inference-scaling)

## Fit with one to four workers

Median milliseconds from separate norm-mode sweeps on the two boards. Deferred totals include the initial fit and a second pass to compute norms. Pi 5 assembly cells show before Gemini → `combined_box`. Assembly used pinned workers. The scikit-learn columns report `n_jobs` on CPU 2.

| Board | Workers / `n_jobs` | `uint8`, no norms | `uint8`, eager norms | `uint8`, deferred total | scikit-learn `uint8` | `float32`, eager norms | scikit-learn `float32` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pi 5 | 1 | 0.043 → 0.044 | 3.455 → 3.475 | 3.500 → 3.495 | 5.581 | 13.891 → 13.873 | 22.601 |
| Pi Zero 2 W | 1 | 0.268 | 27.094 | 27.270 | 25.180 | 85.471 | 165.758 |
| Pi 5 | 2 | 0.118 → 0.117 | 4.050 → 4.080 | 4.070 → 4.095 | 5.564 | 15.278 → 15.462 | 22.611 |
| Pi Zero 2 W | 2 | 0.737 | 24.369 | 24.353 | 25.181 | 82.883 | 165.775 |
| Pi 5 | 3 | 0.134 → 0.143 | 4.454 → 4.618 | 4.460 → 4.527 | 5.597 | 16.579 → 16.850 | 22.599 |
| Pi Zero 2 W | 3 | 1.044 | 26.062 | 26.152 | 25.183 | 86.101 | 165.663 |
| Pi 5 | 4 | 0.200 → 0.198 | 4.742 → 4.720 | 4.698 → 4.622 | 5.592 | 17.534 → 17.544 | 22.620 |
| Pi Zero 2 W | 4 | 1.448 | 27.686 | 27.475 | 25.126 | 90.184 | 165.747 |

[Pi 5 norm-mode timings before Gemini](reports/data/pi5-refresh/fit-norm-modes.txt) · [Pi 5 Gemini norm-mode timings](reports/data/gemini-neon4/fit-norm-modes.txt) · [Pi 5 scikit-learn fit timings](reports/data/gemini-neon4/fit-sklearn-n-jobs.txt) · [Pi Zero 2 W norm-mode report](https://github.com/tunguz/pi-zero2-mnist-knn/blob/8c684e013b8f0c1dee693b9fecd996971cfa8dfa/reports/multicore-fit.md)

## Earlier benchmark reports

[Original cross-board benchmarks](reports/benchmarks.md) · [First Pi 5 optimization and paired fit results](reports/optimization.md) · [Pi Zero 2 W optimization report](https://github.com/tunguz/pi-zero2-mnist-knn/blob/6c1be5d619e53eef8a200b394c0a92b1f0a8ff33/reports/zero2-optimization.md)

## Source

| File | Purpose |
|---|---|
| [knn5_mnist_neon.S](knn5_mnist_neon.S) | AArch64 label validation, exact `uint8` squared norms, and top-five search using NEON `UDOT` |
| [knn5_mnist_fit_f32_neon.S](knn5_mnist_fit_f32_neon.S) | AArch64 pixel expansion, `float32` norms, and direct squared-distance NEON search |
| [knn5_a64.inc](knn5_a64.inc) | Shared ordered top-five insertion macro |
| [knn5.h](knn5.h) and [knn5_api.c](knn5_api.c) | Native API, training-block scheduling, and uniform voting |
| [benchmarks](benchmarks) | Fit, norm-mode, and inference benchmark entry points |
| [benchmarks/gemini-neon4](benchmarks/gemini-neon4) | Gemini comparison harnesses and the `combined_full` source overrides |

The `uint8` path keeps exact integer distances and supports optional squared norms. The `float32` path computes distances from direct differences. Equal distances favor lower training indices, and tied votes favor lower digit labels. Batched prediction screens training rows in blocks of 64 for both dtypes.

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

Run the standard fit and inference suite:

```sh
benchmarks/run_pi5.sh ~/datasets/mnist/mnist.npz .benchmark-runs/pi5
```

The suite sets BLAS and OpenMP to one thread per worker. Fit tests vary the number of pinned workers. Inference uses one pinned core for batches of 1, 16, 64, and 128 images and four pinned workers for the full test set. Completed full-suite inference cases are checkpointed. Use a new output directory for a fresh run.

Raw logs and per-image predictions for the cross-generation comparison are under [reports/data](reports/data).

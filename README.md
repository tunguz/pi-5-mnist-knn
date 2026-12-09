# MNIST kNN on the Raspberry Pi 5

An AArch64 port of the [Pi Zero 2 W MNIST kNN benchmark](https://github.com/tunguz/pi-zero2-mnist-knn). Both platforms use exact Euclidean 5-NN with uniform voting. The benchmarks use all 60,000 MNIST training images and up to all 10,000 test images.

## Gemini Neon 4 benchmarks

The Pi 5 uses the `combined_box` kernels. They screen candidates in 64-row tiles using NEON dot products over a pooled central region, then compute full squared distances for the survivors. The `combined_full` variant pools across the whole image and was faster for single-core `float32` inference.

### Full 10,000-image inference with four pinned workers

Times are in seconds. All methods used the same 60,000 training images in RAM.

| Assembly path | Before Gemini | combined_full | combined_box | combined_box speedup |
|---|---:|---:|---:|---:|
| `uint8`, no norms | 1.8193 | 0.8746 | **0.6402** | 2.84× |
| `uint8`, prepared norms | 2.3216 | 0.8411 | **0.6297** | 3.69× |
| `float32` | 11.2177 | 3.4967 | **2.3619** | 4.75× |

Scikit-learn `float32` took 74.8320 s with four workers. Both variants matched its predictions on all 10,000 images and reached **96.88%** accuracy. Both also matched the previous assembly’s ordered neighbors and squared distances on every image.

### Fit on one pinned core

Median milliseconds over nine runs with the training arrays already in RAM. Each scikit-learn fit used the dtype shown in its row.

| Assembly path | Before Gemini | combined_full | combined_box | scikit-learn |
|---|---:|---:|---:|---:|
| `uint8`, no norms | 0.068 | 0.020 | 0.020 | 4.630 |
| `uint8`, prepared norms | 3.754 | 3.573 | 3.518 | 4.824 |
| `float32`, prepared norms | 14.635 | 13.758 | 13.757 | 20.672 |

[Full benchmark report and reproduction steps](reports/gemini-neon4.md) · [Raw timings and predictions](reports/data/gemini-neon4)

## Optimized Pi 5 vs. Pi Zero 2 W benchmarks

These cross-board results use the Pi 5 build from before Gemini Neon 4. Both optimized builds ran exact Euclidean 5-NN on the same 60,000 MNIST training images in RAM. The timings compare each board with its native assembly build and operating environment. Cross-board speedups divide the Pi Zero 2 W time by the Pi 5 time. Speedups vs. scikit-learn divide the scikit-learn time by the method time on the same board. The optimized assembly and scikit-learn 1.6.1 benchmarks on both boards were refreshed on December 8, 2026, using the same dataset, CPU pinning, and inference batch sizes.

### Optimized fit on one pinned core

Median milliseconds across nine timed fits after warm-up on CPU 2. Input arrays were already loaded. Eager fits include squared-norm preparation. Each assembly fit is compared with scikit-learn using the same input dtype.

| Fit path | Pi 5 (ms) | Pi Zero 2 W (ms) | Pi 5 vs. Zero 2 W | Pi 5 vs. scikit-learn | Pi Zero 2 W vs. scikit-learn |
|---|---:|---:|---:|---:|---:|
| Assembly `uint8`, no norms | 0.079 | 0.333 | 4.22× | 73.41× | 75.98× |
| Assembly `uint8`, eager norms | 4.421 | 27.129 | 6.14× | 1.31× | 0.93× |
| scikit-learn `uint8` | 5.799 | 25.303 | 4.36× | 1.00× | 1.00× |
| Assembly `float32`, eager norms | 13.917 | 85.398 | 6.14× | 1.57× | 1.94× |
| scikit-learn `float32` | 21.826 | 165.875 | 7.60× | 1.00× | 1.00× |

The Pi Zero 2 W’s eager `uint8` assembly fit took about 7% longer than scikit-learn’s `uint8` fit.

### Optimized inference by test batch size

Times are in seconds and exclude fit, loading, and normalization. The 1-, 16-, and 128-image results are medians of three runs on CPU 2. The full test set was timed once per method with four pinned workers. All inference speedups vs. scikit-learn use its normalized `float32` baseline. Inference speedups are calculated from unrounded timings.

| Test images | Inference path | Pi 5 (s) | Pi Zero 2 W (s) | Pi 5 vs. Zero 2 W | Pi 5 vs. scikit-learn | Pi Zero 2 W vs. scikit-learn |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Assembly `uint8`, no norms | 0.0018 | 0.0320 | 18.01× | 53.92× | 47.08× |
| 1 | Assembly `uint8`, prepared norms | 0.0017 | 0.0295 | 17.04× | 55.32× | 51.08× |
| 1 | Assembly `float32` | 0.0066 | 0.0643 | 9.68× | 14.45× | 23.47× |
| 1 | scikit-learn `float32` | 0.0959 | 1.5082 | 15.73× | 1.00× | 1.00× |
| 16 | Assembly `uint8`, no norms | 0.0123 | 0.2739 | 22.27× | 15.12× | 11.12× |
| 16 | Assembly `uint8`, prepared norms | 0.0125 | 0.2725 | 21.88× | 14.94× | 11.18× |
| 16 | Assembly `float32` | 0.0657 | 1.0985 | 16.72× | 2.83× | 2.77× |
| 16 | scikit-learn `float32` | 0.1860 | 3.0470 | 16.38× | 1.00× | 1.00× |
| 128 | Assembly `uint8`, no norms | 0.0768 | 2.0195 | 26.28× | 11.87× | 7.38× |
| 128 | Assembly `uint8`, prepared norms | 0.0776 | 2.0060 | 25.86× | 11.75× | 7.43× |
| 128 | Assembly `float32` | 0.4234 | 5.4771 | 12.94× | 2.15× | 2.72× |
| 128 | scikit-learn `float32` | 0.9119 | 14.9065 | 16.35× | 1.00× | 1.00× |
| 10,000 | Assembly `uint8`, no norms | 1.7787 | 41.3372 | 23.24× | 41.51× | 10.65× |
| 10,000 | Assembly `uint8`, prepared norms | 1.8090 | 41.1381 | 22.74× | 40.82× | 10.70× |
| 10,000 | Assembly `float32` | 10.8299 | 191.5952 | 17.69× | 6.82× | 2.30× |
| 10,000 | scikit-learn `float32` | 73.8353 | 440.2905 | 5.96× | 1.00× | 1.00× |

The three assembly methods and scikit-learn produced identical labels across both boards and correctly classified **9,688 of 10,000 images (96.88%)**.

[Pi 5 refreshed raw results](https://github.com/tunguz/pi-5-mnist-knn/tree/main/reports/data/pi5-refresh) · [Pi 5 optimization report](https://github.com/tunguz/pi-5-mnist-knn/blob/48f49f03b4a9c86f3f24d7d4155d8527c762759b/reports/optimization.md) · [Pi Zero 2 W optimization report](https://github.com/tunguz/pi-zero2-mnist-knn/blob/6c1be5d619e53eef8a200b394c0a92b1f0a8ff33/reports/zero2-optimization.md) · [Pi Zero 2 W refreshed assembly raw results](https://github.com/tunguz/pi-zero2-mnist-knn/tree/main/reports/data/zero2-assembly-refresh) · [Pi Zero 2 W refreshed scikit-learn raw results](https://github.com/tunguz/pi-zero2-mnist-knn/tree/main/reports/data/zero2-sklearn-refresh)

## Full MNIST inference scaling

These cross-board scaling results use the Pi 5 build from before Gemini Neon 4. Each run predicted all 10,000 test images against 60,000 in-memory training images. Workers were pinned in the order **2, 3, 1, 0**, with 64 queries per worker per batch and one BLAS and OpenMP thread per worker. The 1-, 2-, and 3-worker columns are new measurements. The 4-worker column uses the previously measured full-set run on each board with the same batch size and pinning.

Times are in seconds. Parentheses show speedup relative to one worker for the same method on the same board. Fit, loading, normalization, and checkpoint writes are outside the timed inference.

After an out-of-memory interruption on the Pi Zero 2 W, the two-worker scikit-learn run completed in a fresh process.

| Board | Inference path | 1 worker (s) | 2 workers (s, speedup) | 3 workers (s, speedup) | 4 workers (s, speedup) |
|---|---|---:|---:|---:|---:|
| Pi 5 | Assembly `uint8`, no norms | 5.99 | 3.00 (2.00×) | 2.06 (2.91×) | 1.78 (3.37×) |
| Pi 5 | Assembly `uint8`, prepared norms | 6.06 | 3.03 (2.00×) | 2.08 (2.91×) | 1.81 (3.35×) |
| Pi 5 | Assembly `float32` | 33.40 | 16.81 (1.99×) | 11.79 (2.83×) | 10.83 (3.08×) |
| Pi 5 | scikit-learn `float32` | 76.81 | 41.82 (1.84×) | 53.40 (1.44×) | 73.84 (1.04×) |
| Pi Zero 2 W | Assembly `uint8`, no norms | 157.30 | 79.43 (1.98×) | 53.50 (2.94×) | 41.34 (3.81×) |
| Pi Zero 2 W | Assembly `uint8`, prepared norms | 156.28 | 78.85 (1.98×) | 53.10 (2.94×) | 41.14 (3.80×) |
| Pi Zero 2 W | Assembly `float32` | 453.50 | 247.05 (1.84×) | 163.62 (2.77×) | 191.60 (2.37×) |
| Pi Zero 2 W | scikit-learn `float32` | 1423.89 | 827.77 (1.72×) | 494.75 (2.88×) | 440.29 (3.23×) |

Predictions matched across all worker counts, methods, and boards, with **9,688 of 10,000 images correct (96.88%)**.

[Pi 5 scaling measurements](https://github.com/tunguz/pi-5-mnist-knn/tree/main/reports/data/inference-scaling) · [Pi Zero 2 W scaling measurements](https://github.com/tunguz/pi-zero2-mnist-knn/tree/main/reports/data/inference-scaling) · [Pi 5 four-worker results](https://github.com/tunguz/pi-5-mnist-knn/tree/fa58f82b9d1bcfc64b3b1469f95865e083101af8/reports/data/pi5-refresh) · [Pi Zero 2 W four-worker assembly results](https://github.com/tunguz/pi-zero2-mnist-knn/tree/832bbfc04e047a159572215ed01f673f1b35c812/reports/data/zero2-assembly-refresh) · [Pi Zero 2 W four-worker scikit-learn results](https://github.com/tunguz/pi-zero2-mnist-knn/tree/832bbfc04e047a159572215ed01f673f1b35c812/reports/data/zero2-sklearn-refresh)

## Pi 5 optimization benchmarks

The original and optimized kernels ran on the same Pi 5 with all 60,000 training images in RAM. The optimized kernels reached at least **2×** in **14 of 15** inference cases, with identical predictions and **96.88%** accuracy on the full test set. Fit times stayed close to baseline.

### Inference before and after optimization

Assembly cells show baseline → optimized seconds, followed by the speedup in parentheses. The smaller cases are three-run medians on one pinned core. The 10,000-image results are one timed pass per method on four pinned workers. The 64-image case comes from the neighbor diagnostic.

| Test images | Assembly `uint8`, no norms | Assembly `uint8`, prepared norms | Assembly `float32` | scikit-learn `float32`, optimized suite (s) | Correct, all methods |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0034 → 0.0018 (1.93×) | 0.0037 → 0.0017 (2.10×) | 0.0140 → 0.0066 (2.10×) | 0.0944 | 1/1 |
| 16 | 0.0336 → 0.0123 (2.73×) | 0.0310 → 0.0124 (2.49×) | 0.1321 → 0.0658 (2.01×) | 0.1821 | 16/16 |
| 64 | 0.1280 → 0.0390 (3.28×) | 0.1170 → 0.0390 (3.00×) | 0.5030 → 0.2130 (2.36×) | 0.4860 | 63/64 |
| 128 | 0.2558 → 0.0769 (3.33×) | 0.2323 → 0.0776 (2.99×) | 1.0043 → 0.4235 (2.37×) | 0.8953 | 126/128 |
| 10,000 | 5.4670 → 1.7719 (3.09×) | 6.0454 → 1.7667 (3.42×) | 27.7574 → 10.0776 (2.75×) | 73.5412 | 9,688/10,000 |

### Paired fit before and after optimization

Cells show baseline → optimized median milliseconds and the speedup. In the two-worker case, norm preparation used CPUs 2 and 3. The zero-copy fit and scikit-learn each used CPU 2.

| Fit path | One assembly worker, baseline → optimized (speedup) | Two assembly workers, baseline → optimized (speedup) |
|---|---:|---:|
| Assembly `uint8`, no norms | 0.076 → 0.079 (0.96×) | 0.075 → 0.082 (0.91×) |
| Assembly `uint8`, eager norms | 4.408 → 4.413 (1.00×) | 4.846 → 4.816 (1.01×) |
| scikit-learn `uint8` | 5.795 → 5.757 (1.01×) | 5.767 → 5.850 (0.99×) |
| Assembly `float32`, eager norms | 13.969 → 13.926 (1.00×) | 15.277 → 15.254 (1.00×) |
| scikit-learn `float32` | 21.932 → 21.853 (1.00×) | 21.860 → 21.869 (1.00×) |

### Fit with one to four workers before and after optimization

This separate worker sweep reports baseline → optimized median milliseconds and speedup. Deferred totals include the fit and the later norm pass.

| Workers | Assembly `uint8`, no norms | Assembly `uint8`, eager norms | Assembly `uint8`, deferred total | Assembly `float32`, eager norms |
|---:|---:|---:|---:|---:|
| 1 | 0.044 → 0.045 (0.98×) | 3.477 → 3.467 (1.00×) | 3.492 → 3.472 (1.01×) | 13.871 → 13.898 (1.00×) |
| 2 | 0.120 → 0.121 (0.99×) | 4.099 → 4.063 (1.01×) | 4.123 → 3.991 (1.03×) | 15.207 → 15.231 (1.00×) |
| 3 | 0.133 → 0.135 (0.99×) | 4.536 → 4.565 (0.99×) | 4.513 → 4.541 (0.99×) | 16.538 → 16.595 (1.00×) |
| 4 | 0.225 → 0.199 (1.13×) | 4.759 → 4.749 (1.00×) | 4.681 → 4.651 (1.01×) | 17.525 → 17.562 (1.00×) |

[Optimization report and methodology](reports/optimization.md) · [Baseline raw results](reports/data/optimization/baseline) · [Optimized raw results](reports/data/optimization/optimized)

## Pi 5 vs. Pi Zero 2 W benchmarks

All runs used the same 60,000 MNIST training images in RAM and scikit-learn 1.6.1. The Pi Zero 2 W timings come from its earlier benchmark runs. The tables in this section use the original Pi 5 port.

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

Run all fit and inference cases:

```sh
benchmarks/run_pi5.sh ~/datasets/mnist/mnist.npz .benchmark-runs/pi5
```

The suite sets BLAS and OpenMP to one thread per worker. Fit tests vary the number of pinned workers. Inference uses one pinned core for batches of 1, 16, 64, and 128 images and four pinned workers for the full test set. Completed full-suite inference cases are checkpointed. Use a new output directory for a fresh run.

Raw logs and per-image predictions for the cross-generation comparison are under [reports/data](reports/data).

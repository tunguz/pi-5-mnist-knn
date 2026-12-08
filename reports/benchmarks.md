# MNIST kNN benchmarks on the Raspberry Pi 5 and Pi Zero 2 W

The Pi 5 classified all 10,000 MNIST test images in **5.49 s** with `uint8` assembly and no norm preparation. That was **13.77× faster** than scikit-learn on the Pi 5 and **20.90× faster** than the corresponding Pi Zero 2 W run. With the same `float32` inputs as scikit-learn, assembly took **27.66 s** versus **75.56 s**. All four methods on both boards gave the same predictions and **96.88%** test accuracy.

## Setup

- Pi 5 Model B Rev 1.1 with four Cortex-A76 cores, a 2.4 GHz maximum clock, 7,933 MiB visible RAM, 64-bit Ubuntu 24.04.5, GCC 13.3.0, and Python 3.12.3. The CPU governor was `ondemand`. [Pi 5 environment log](data/environment.txt)
- Pi Zero 2 W with four Cortex-A53 cores, 32-bit Raspberry Pi OS, and the optimized AArch32 NEON implementation. The comparison uses the earlier recorded runs. It includes the effects of the hardware, compiler and OS environment, and the AArch64 port. The Pi 5 port uses NEON `UDOT` for exact integer dot products and searches training rows in cache-sized blocks. [Pi Zero 2 W benchmark archive](https://github.com/tunguz/pi-zero2-mnist-knn/tree/224128a732469d2c458c1b2b5c990c4482a34890/reports)
- Both used the same canonical MNIST archive and scikit-learn 1.6.1. Every measurement used all 60,000 training images in RAM. The benchmark processes reported zero swap. Both inference implementations use exhaustive Euclidean 5-NN and uniform voting.

## Fit on one pinned core

Median milliseconds across nine fits after warm-up, with matched input arrays within each dtype and both implementations pinned to CPU 2. The measurements exclude loading and normalization. The zero-copy assembly path validates labels and retains the input buffers. The eager assembly paths also compute squared norms, which scikit-learn's brute-force fit skips.

| Fit path | Pi 5 (ms) | Pi Zero 2 W (ms) | Pi 5 speedup over Zero 2 W |
|---|---:|---:|---:|
| Assembly `uint8`, no norms | 0.079 | 0.335 | 4.24× |
| Assembly `uint8`, eager norms | 4.410 | 27.162 | 6.16× |
| scikit-learn `uint8` | 5.775 | 24.942 | 4.32× |
| Assembly `float32`, eager norms | 13.879 | 85.641 | 6.17× |
| scikit-learn `float32` | 22.123 | 165.677 | 7.49× |

On the Pi 5, the eager assembly fits were **1.31× faster** for `uint8` and **1.59× faster** for `float32` than the same-dtype scikit-learn fits. The zero-copy `uint8` fit was **73.1× faster** than the `uint8` scikit-learn fit.

[Pi 5 paired single-core timings](data/fit-single-core.txt) · [Pi 5 paired two-worker timings](data/fit-two-workers.txt) · [Pi Zero 2 W paired fit report](https://github.com/tunguz/pi-zero2-mnist-knn/blob/224128a732469d2c458c1b2b5c990c4482a34890/reports/assembly-fit.md#zero-copy-fit-and-optional-preparation)

## Multicore fit and norm preparation

Median milliseconds from an independent set of fit runs. Assembly workers were pinned in core order 2, 3, 1, 0. Deferred total includes the fit and the later norm pass. The separate scikit-learn runs varied `n_jobs` with CPU affinity fixed to core 2. This setting controls neighbor search, so its fit timings stayed flat.

| Assembly workers / scikit-learn `n_jobs` | Assembly `uint8`, no norms | Assembly `uint8`, eager norms | Assembly `uint8`, deferred total | scikit-learn `uint8` | Assembly `float32`, eager norms | scikit-learn `float32` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | **0.046** | **3.470** | **3.482** | 5.786 | **13.881** | 22.753 |
| 2 | 0.121 | 3.972 | 3.976 | 5.786 | 15.221 | 22.770 |
| 3 | 0.139 | 4.365 | 4.343 | 5.809 | 16.541 | 22.786 |
| 4 | 0.204 | 4.614 | 4.612 | 5.788 | 17.553 | 22.761 |

One worker gave the lowest fit times on the Pi 5 in every tested norm mode. On the Pi Zero 2 W, two workers gave the fastest eager fits with norms at 24.369 ms for `uint8` and 82.883 ms for `float32`. The Pi 5 deferred `uint8` fit by itself took 0.035–0.041 ms across worker counts. All eager and deferred norms matched their serial references.

[Pi 5 norm-mode timings](data/fit-norm-modes.txt) · [Pi 5 scikit-learn timings](data/fit-sklearn-n-jobs.txt) · [Pi Zero 2 W norm-mode matrix](https://github.com/tunguz/pi-zero2-mnist-knn/blob/224128a732469d2c458c1b2b5c990c4482a34890/reports/multicore-fit.md#final-norm-mode-matrix)

## Inference

Seconds spent predicting after fit and data preparation. The small batches used the first test images and report medians of three runs on CPU 2. Each full-set result is one timed pass with four pinned workers and up to 64 queries per worker per batch. The two assembly `uint8` paths use raw pixels. Assembly `float32` and scikit-learn use the same normalized `float32` pixels.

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

| Full-set inference path | Pi 5 speedup over Zero 2 W | Pi 5 speedup over Pi 5 scikit-learn |
|---|---:|---:|
| Assembly `uint8`, no norms | 20.90× | 13.77× |
| Assembly `uint8`, prepared norms | 23.09× | 12.72× |
| Assembly `float32` | 16.74× | 2.73× |
| scikit-learn `float32` | 7.17× | 1.00× |

Prepared `uint8` norms gave the shortest Pi 5 times at 16 and 128 images. The no-norm path was fastest at 1 and 10,000 images. In the same-dtype comparison on the Pi 5, scikit-learn was faster at 64 and 128 images, while assembly was faster at 1, 16, and 10,000 images.

[Pi 5 raw timings and labels](data/pi-5-inference.json) · [Pi 5 inference log](data/inference-sizes.txt) · [Pi Zero 2 W raw timings and labels](data/pi-zero-2-w-inference.json)

### Prediction and neighbor agreement

Every saved digit prediction agreed across both boards, all four methods, and all four batch sizes. The full-set check covered predicted labels. A separate 64-image check compared ordered neighbor indices and normalized Euclidean distances.

| 64-image diagnostic | Pi 5 median (s) | Pi Zero 2 W median (s) | Maximum distance error vs. scikit-learn |
|---|---:|---:|---:|
| Assembly `uint8`, no norms | 0.128 | 2.533 | 3.6130152e-7 |
| Assembly `uint8`, prepared norms | 0.117 | 2.816 | 3.6130152e-7 |
| Assembly `float32` | 0.504 | 7.055 | 6.7812346e-7 |
| scikit-learn `float32` | 0.491 | 8.319 | Reference |

The assembly paths matched all 64 labels and all 320 ordered neighbor indices from scikit-learn on each board. All methods classified 63 of the 64 images correctly. The maximum absolute distance errors were the same across both boards.

[Pi 5 numerical check](data/inference-64.txt) · [Pi Zero 2 W inference report](https://github.com/tunguz/pi-zero2-mnist-knn/blob/224128a732469d2c458c1b2b5c990c4482a34890/reports/inference.md)

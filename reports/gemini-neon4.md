# Gemini Neon 4 kNN benchmark on Raspberry Pi 5

Measured December 8, 2026. The benchmark compares fresh Pi 5 builds of `combined_full` and `combined_box` against the previous assembly at `afa46c9`. [Baseline commit](https://github.com/tunguz/pi-5-mnist-knn/commit/afa46c9968115b69f83ab49c9ff44e943dd043c5)

## Full 10,000-image inference

Each time is one full pass in seconds. The speedup compares `combined_box` against the previous assembly for the same worker count and dtype. The last column uses the four-worker scikit-learn `float32` run.

| Assembly mode | Workers | Before Gemini | combined_full | combined_box | Box speedup | Box vs. scikit-learn |
|---|---:|---:|---:|---:|---:|---:|
| `uint8`, no norms | 1 | 5.9824 | 3.0016 | 2.2770 | 2.63× | — |
| `uint8`, no norms | 2 | 2.9946 | 1.5285 | 1.1526 | 2.60× | — |
| `uint8`, no norms | 3 | 2.0472 | 1.0371 | 0.7904 | 2.59× | — |
| `uint8`, no norms | 4 | 1.8193 | 0.8746 | 0.6402 | 2.84× | 116.9× |
| `uint8`, prepared norms | 1 | 6.0186 | 2.9922 | 2.2651 | 2.66× | — |
| `uint8`, prepared norms | 2 | 3.0114 | 1.5209 | 1.1471 | 2.63× | — |
| `uint8`, prepared norms | 3 | 2.0623 | 1.0234 | 0.7914 | 2.61× | — |
| `uint8`, prepared norms | 4 | 2.3216 | 0.8411 | 0.6297 | 3.69× | 118.8× |
| `float32` | 1 | 33.2082 | 6.1228 | 6.6731 | 4.98× | — |
| `float32` | 2 | 16.7004 | 3.4688 | 3.4351 | 4.86× | — |
| `float32` | 3 | 11.6744 | 3.1542 | 2.4370 | 4.79× | — |
| `float32` | 4 | 11.2177 | 3.4967 | 2.3619 | 4.75× | 31.7× |

Scikit-learn `float32` took **74.8320 s** with four workers. All 37 runs produced **9,688/10,000 correct (96.88%)** and agreed on every predicted label.

## Single-core inference

Median milliseconds over five interleaved runs per case. Scikit-learn inference used normalized `float32`.

| Assembly mode | Images | Before Gemini | combined_full | combined_box | scikit-learn |
|---|---:|---:|---:|---:|---:|
| `uint8`, no norms | 1 | 1.721 | 1.695 | 1.710 | — |
| `uint8`, no norms | 16 | 12.308 | 7.604 | 6.633 | — |
| `uint8`, no norms | 64 | 38.769 | 19.691 | 15.518 | — |
| `uint8`, no norms | 128 | 76.831 | 38.781 | 30.010 | — |
| `uint8`, prepared norms | 1 | 1.715 | 1.709 | 1.711 | — |
| `uint8`, prepared norms | 16 | 12.503 | 7.610 | 6.592 | — |
| `uint8`, prepared norms | 64 | 39.042 | 19.613 | 15.424 | — |
| `uint8`, prepared norms | 128 | 77.464 | 38.711 | 29.810 | — |
| `float32` | 1 | 6.852 | 5.862 | 5.865 | 91.451 |
| `float32` | 16 | 65.360 | 22.145 | 28.541 | 178.718 |
| `float32` | 64 | 210.785 | 40.724 | 45.867 | 483.837 |
| `float32` | 128 | 420.134 | 79.776 | 88.465 | 890.154 |

## Single-core fit

Median milliseconds over nine interleaved runs. All 60,000 training images were already in RAM. Scikit-learn used the same dtype as the assembly row. The norm-free assembly fit validates labels and saves references to the original buffers.

| Assembly mode | Before Gemini | combined_full | combined_box | scikit-learn |
|---|---:|---:|---:|---:|
| `uint8`, no norms | 0.068 | 0.020 | 0.020 | 4.630 |
| `uint8`, prepared norms | 3.754 | 3.573 | 3.518 | 4.824 |
| `float32` | 14.635 | 13.758 | 13.757 | 20.672 |

In a separate assembly conversion test, expanding the 60,000 images from `uint8` to normalized `float32` took 40.04 ms with the previous assembly, 25.29 ms with `combined_full`, and 25.23 ms with `combined_box`. All outputs matched exactly.

## Correctness and code inspection

The two snapshots use four-way NEON dot-product screening over 64-row training tiles, followed by full squared-distance calculations for the surviving rows. `combined_full` pools across the whole image, while `combined_box` uses 96 pooled values from a central region. Both also unroll conversion by four pixels. The projection pays off when the code can reuse it across queries.

All three versions passed the repo’s fit, invalid-input, exact-distance, unaligned-input, tie, and float-offset fixtures. The neighbor check compared ordered top-five neighbors and their squared distances against the previous assembly for all 10,000 images using 64-query batches.

| Assembly mode | combined_full matching top fives | combined_box matching top fives | Full max distance error | Box max distance error |
|---|---:|---:|---:|---:|
| `uint8`, no norms | 10,000/10,000 | 10,000/10,000 | 0 | 0 |
| `uint8`, prepared norms | 10,000/10,000 | 10,000/10,000 | 0 | 0 |
| `float32` | 10,000/10,000 | 10,000/10,000 | 0 | 0 |

`combined_full` matched 390/390 ordered top fives on six extra float32 fixtures with duplicate rows and varied offsets and scales. Its largest absolute squared-distance difference was 0.

`combined_box` matched 390/390 ordered top fives on six extra float32 fixtures with duplicate rows and varied offsets and scales. Its largest absolute squared-distance difference was 0.

[Additional neighbor checks](data/gemini-neon4/ordered_neighbors.json) · [Neighbor check log](data/gemini-neon4/neighbors.log)

## Setup and reproduction

Raspberry Pi 5 Model B Rev 1.1, 64-bit Ubuntu 24.04.5 LTS, Linux `6.8.0-1047-raspi`, GCC 13.3.0, NumPy 2.0.2, and scikit-learn 1.6.1. GCC built each variant with `-O3 -mcpu=cortex-a76`. The board used the `ondemand` governor.

All methods used the same 60,000 training images and 10,000 test images, with `k=5` and Euclidean distance. MNIST archive SHA-256 is `bb4813b12a37b1afec37b305bd60ba99bc64ef1addf61c82157ace9812fa7439`. CPU 2 ran single-core cases. Multiworker cases pinned workers to CPUs 2, 3, 1, and 0 in that order. Each worker handled 64 test images per call. BLAS and OpenMP used one thread each. Data loading, conversion, and fitting were outside the inference timings. No process swap was used.

Run the following from a checkout containing the Gemini Neon 4 release. Use Python from the Pi repo's environment. If the system C headers are unavailable, set `KNN5_LIBC_HEADERS` as described in the [README](../README.md#reproduce-on-a-pi-5).

```sh
scratch=$(mktemp -d)
for version in current combined_full combined_box; do
    mkdir "$scratch/$version"
    git archive afa46c9968115b69f83ab49c9ff44e943dd043c5 | tar -x -C "$scratch/$version"
done
cp benchmarks/gemini-neon4/combined_full/* "$scratch/combined_full/"
cp knn5_api.c knn5_mnist_neon.S knn5_mnist_fit_f32_neon.S "$scratch/combined_box/"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 benchmarks/gemini-neon4/benchmark_candidates.py "$scratch" "$HOME/datasets/mnist/mnist.npz" "$scratch/results"
python3 benchmarks/gemini-neon4/check_neighbors.py "$scratch" "$HOME/datasets/mnist/mnist.npz" "$scratch/results"
```

The benchmark records source hashes for all three builds. The neighbor check adds a wrapper in a temporary build to expose the internal `uint8` batch path.

[Raw timings, full predictions, and source hashes](data/gemini-neon4/comparison.json) · [Benchmark log](data/gemini-neon4/benchmark.log) · [Benchmark harness](../benchmarks/gemini-neon4/benchmark_candidates.py) · [Neighbor harness](../benchmarks/gemini-neon4/check_neighbors.py) · [combined_full source overrides](../benchmarks/gemini-neon4/combined_full)

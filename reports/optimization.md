# Pi 5 exact kNN optimization

The optimized Pi 5 code ran full-set inference in **1.772 s** for `uint8` without norms, **1.767 s** with norms, and **10.078 s** for `float32`. These were **3.09×**, **3.42×**, and **2.75×** the speeds of the original kernels. All modes kept the same 96.88% accuracy. 14 of 15 inference cases reached 2×. Single-image `uint8` inference without norms reached 1.93×. Fit timings remained close to baseline.

## Kernel changes

- A small-query scan starts with the highest-energy 128-pixel band that leaves space for a wider second check. It compares the partial squared distance to the current fifth-neighbor distance, then widens the band or computes the full distance only for candidates that pass. Software prefetching brings in upcoming bands.
- Batches of eight or more `uint8` queries use a projection of each training block. The kernel floors the mean of each 2×2 cell to a byte. If the projected Euclidean distance is `p`, the original distance is at least `2 × max(0, p − 14)`. Cauchy–Schwarz gives the factor of two, and there are 196 cells with less than one unit of rounding error in each difference. The bound skips rows that cannot enter the top five. Survivors are evaluated at all 784 pixels, with the integer dot-product identity when norms are available.
- Batched `float32` inference uses progressively longer contiguous subranges. All float bounds preserve each accumulator's input order. The full distance for each survivor uses the original FMA summation order.
- Fit retains the original image and label buffers. Label validation uses four independent NEON accumulators on 64-byte blocks. The squared-norm kernels still read the original buffers and compute every requested norm. Inference projections are generated within the timed prediction.

## Inference on the Pi 5

All measurements used 60,000 MNIST training images in RAM. Results show baseline → optimized seconds and the speedup in parentheses. Cases through 128 images are three-run medians on CPU 2. The 64-image timings come from the neighbor diagnostic. Full-set timings are one pass per method on four pinned workers. Fit, data loading, and normalization are excluded.

| Test images | Assembly `uint8`, no norms | Assembly `uint8`, prepared norms | Assembly `float32` | scikit-learn `float32`, optimized suite (s) | Correct, all methods |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0034 → 0.0018 (1.93×) | 0.0037 → 0.0017 (2.10×) | 0.0140 → 0.0066 (2.10×) | 0.0944 | 1/1 |
| 16 | 0.0336 → 0.0123 (2.73×) | 0.0310 → 0.0124 (2.49×) | 0.1321 → 0.0658 (2.01×) | 0.1821 | 16/16 |
| 64 | 0.1280 → 0.0390 (3.28×) | 0.1170 → 0.0390 (3.00×) | 0.5030 → 0.2130 (2.36×) | 0.4860 | 63/64 |
| 128 | 0.2558 → 0.0769 (3.33×) | 0.2323 → 0.0776 (2.99×) | 1.0043 → 0.4235 (2.37×) | 0.8953 | 126/128 |
| 10,000 | 5.4670 → 1.7719 (3.09×) | 6.0454 → 1.7667 (3.42×) | 27.7574 → 10.0776 (2.75×) | 73.5412 | 9,688/10,000 |

Every saved label at 1, 16, 128, and 10,000 images matched the original assembly, the optimized assembly, and scikit-learn. In the 64-image diagnostic, each assembly path matched all 320 ordered scikit-learn neighbors. The maximum absolute normalized distance differences were 3.6130152e-7 for the `uint8` paths and 6.7812346e-7 for `float32`.

[Baseline predictions and timings](data/optimization/baseline/inference-sizes/results.json) · [Optimized predictions and timings](data/optimization/optimized/inference-sizes/results.json) · [Optimized neighbor diagnostic](data/optimization/optimized/inference-64.txt)

## Fit on the Pi 5

Values are medians in milliseconds. The paired comparison used the same in-memory array within each dtype. The one-worker assembly fits and scikit-learn were pinned to CPU 2. Norm preparation in the paired two-worker fits used CPUs 2 and 3. The zero-copy fit in that harness used only CPU 2. The separate worker sweep also tested splitting label validation across cores.

| Fit path | One assembly worker, baseline → optimized (speedup) | Two assembly workers, baseline → optimized (speedup) |
|---|---:|---:|
| Assembly `uint8`, no norms | 0.076 → 0.079 (0.96×) | 0.075 → 0.082 (0.91×) |
| Assembly `uint8`, eager norms | 4.408 → 4.413 (1.00×) | 4.846 → 4.816 (1.01×) |
| scikit-learn `uint8` | 5.795 → 5.757 (1.01×) | 5.767 → 5.850 (0.99×) |
| Assembly `float32`, eager norms | 13.969 → 13.926 (1.00×) | 15.277 → 15.254 (1.00×) |
| scikit-learn `float32` | 21.932 → 21.853 (1.00×) | 21.860 → 21.869 (1.00×) |

An independent read-only streaming test on the same core took 3.311 ms to read the entire 47.04 MB `uint8` buffer and 13.580 ms for the 188.16 MB `float32` buffer. The optimized one-worker norm-mode trials took 3.467 ms for the eager `uint8` fit and 13.898 ms for the eager `float32` fit. Halving those fit times would require each pass to read the same bytes substantially faster than the measured read-only loop. Prefetching and paired-load experiments on the norm loops did not deliver a consistent gain.

### One through four workers

Separate norm-mode trials use nine fits per case after warm-up. Deferred time includes the fit and the later norm pass. The worker count is an assembly setting.

| Workers | Assembly `uint8`, no norms | Assembly `uint8`, eager norms | Assembly `uint8`, deferred total | Assembly `float32`, eager norms |
|---:|---:|---:|---:|---:|
| 1 | 0.044 → 0.045 (0.98×) | 3.477 → 3.467 (1.00×) | 3.492 → 3.472 (1.01×) | 13.871 → 13.898 (1.00×) |
| 2 | 0.120 → 0.121 (0.99×) | 4.099 → 4.063 (1.01×) | 4.123 → 3.991 (1.03×) | 15.207 → 15.231 (1.00×) |
| 3 | 0.133 → 0.135 (0.99×) | 4.536 → 4.565 (0.99×) | 4.513 → 4.541 (0.99×) | 16.538 → 16.595 (1.00×) |
| 4 | 0.225 → 0.199 (1.13×) | 4.759 → 4.749 (1.00×) | 4.681 → 4.651 (1.01×) | 17.525 → 17.562 (1.00×) |

## Reproduction

Both versions ran sequentially on the same Pi 5 with Ubuntu 24.04.5, GCC 13.3.0, scikit-learn 1.6.1, and the same MNIST archive. The baseline is commit `4faa3a3`. The optimized run uses the kernels in this checkout. Both ran the same suite under the `ondemand` governor, with one BLAS and OpenMP thread per worker. The benchmarks reported zero process swap.

[Benchmark runner](../benchmarks/run_pi5.sh) · [Baseline raw logs](data/optimization/baseline) · [Optimized raw logs](data/optimization/optimized) · [Read-only streaming measurements](data/optimization/streaming-read.txt) · [Fixture checks](data/optimization/fixtures.txt)

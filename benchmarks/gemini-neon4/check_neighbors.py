#!/usr/bin/env python3
"""Compare ordered top-five results on MNIST and offset float32 fixtures."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as ct
from functools import partial
from itertools import cycle
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import benchmark_candidates as bench
import numpy as np

f32 = bench.f32
u8 = bench.u8
verify = bench.verify

BRIDGE = """
void check_neighbors_u8_batch(const Knn5Uint8 *model, const uint8_t *queries,
                              uint32_t count, uint32_t *indices, uint32_t *distances)
{
    neighbors_u8_batch(model, queries, count, indices, distances);
}
"""
SOURCE_FILES = (*bench.NATIVE_SOURCES, "knn5.h", "knn5_a64.inc", "knn5_mnist_reference.c", "native_build.py")


def uint8_search(build):
    library = ct.CDLL(str(Path(build) / "fit_f32.so"))
    search = library.check_neighbors_u8_batch
    search.argtypes = [ct.POINTER(u8.FittedModel), verify.BYTE_ARRAY, ct.c_uint32,
                       verify.INDEX_ARRAY, verify.INDEX_ARRAY]
    search.restype = None
    return search


def compare(expected, actual):
    expected_ids, expected_distances = expected
    ids, distances = actual
    dtype = np.int64 if distances.dtype == np.uint32 else np.float64
    ordered = np.all(expected_ids == ids, axis=1)
    return {
        "checked_queries": len(ordered),
        "same_ordered_indices": int(np.count_nonzero(ordered)),
        "max_absolute_squared_distance_error": float(np.abs(
            expected_distances.astype(dtype) - distances.astype(dtype)
        ).max()),
    }


def batched_neighbors(pools, search, model, queries, dtype):
    indices = np.empty((len(queries), 5), dtype=np.uint32)
    distances = np.empty((len(queries), 5), dtype=dtype)

    def submit(part):
        status = search(ct.byref(model), queries[part], part.stop - part.start,
                        indices[part], distances[part])
        if status not in (None, 0):
            raise RuntimeError("Neighbor search failed")

    size = bench.workloads.BLOCK
    parts = [slice(start, min(start + size, len(queries))) for start in range(0, len(queries), size)]
    jobs = [pool.submit(submit, part) for pool, part in zip(cycle(pools), parts)]
    for job in jobs:
        job.result()
    return indices, distances


def stress_near_ties(libraries):
    rng = np.random.default_rng(7215)
    labels = (np.arange(261) % 10).astype(np.uint8)
    records = {}
    for offset, spread in [(0., 1.), (16384., 0.03125), (1048576., 0.25), (-1048576., 0.25),
                           (0., 1e-18), (0., 1e16)]:
        samples = rng.integers(-4, 5, size=(261, 784)).astype(np.float32) * np.float32(spread)
        samples[0:4] = samples[77]
        samples[197:201] = samples[181]
        samples += np.float32(offset)
        queries = np.vstack([samples[:5], samples[196:203], samples[-1:],
                             rng.choice(samples, size=52, axis=0)])
        expected = None
        findings = {}
        for version, (_, _, fp) in libraries.items():
            norms = (ct.c_float * len(samples))()
            model = f32.fit_block(fp[1], np.ctypeslib.as_ctypes(samples), np.ctypeslib.as_ctypes(labels),
                                  norms, 0, len(samples))
            actual = verify.float_neighbors(fp[2], model, queries)
            if expected is None:
                expected = actual
            findings[version] = compare(expected, actual)
        records[f"offset={offset:g}, spread={spread:g}"] = findings
    return records


def main():
    with np.load(bench.args.dataset, allow_pickle=False) as archive:
        train, labels = archive["Xtr"], archive["ytr"].astype(np.uint8)
        queries = archive["Xte"]
    float_train = np.divide(train, np.float32(255), dtype=np.float32)
    float_queries = np.divide(queries, np.float32(255), dtype=np.float32)
    train_images = np.ctypeslib.as_ctypes(float_train)
    train_labels = np.ctypeslib.as_ctypes(labels)
    data = {}

    with TemporaryDirectory(prefix="knn5-check-neighbors-") as directory, ExitStack() as stack:
        scratch = Path(directory)
        libraries = {}
        searches = {}
        pools = [stack.enter_context(ThreadPoolExecutor(max_workers=1, initializer=bench.os.sched_setaffinity,
                                                       initargs=(0, {cpu}))) for cpu in bench.CPU_ORDER]
        assert [pool.submit(bench.os.sched_getaffinity, 0).result() for pool in pools] == [
            {cpu} for cpu in bench.CPU_ORDER
        ]
        clean_root = bench.args.root
        try:
            bench.args.root = scratch
            for version in bench.VERSIONS:
                source_dir = scratch / version
                source_dir.mkdir()
                for file in SOURCE_FILES:
                    copyfile(clean_root / version / file, source_dir / file)
                with (source_dir / "knn5_api.c").open("a") as stream:
                    stream.write(BRIDGE)
                libraries[version] = bench.build_functions(version, source_dir)
                searches[version] = uint8_search(source_dir)
        finally:
            bench.args.root = clean_root

        for index, mode in enumerate(bench.MODES):
            reference = None
            finding = {}
            for version, (_, u8_api, fp) in libraries.items():
                if index == 2:
                    _, model, norms = f32.fit_model(fp[1], train_images, train_labels, 1, None)
                    actual = batched_neighbors(pools, fp[2], model, float_queries, np.float32)
                else:
                    _, model, norms = u8.fit_model(u8_api[0], train, labels, prepare_norms=(index == 1))
                    actual = batched_neighbors(pools, searches[version], model, queries, np.uint32)
                if reference is None:
                    reference = actual
                finding[version] = compare(reference, actual)
                print(mode, version, finding[version], flush=True)
            data[mode] = finding
        data["float32 supplemental fixtures"] = stress_near_ties(libraries)
    path = bench.args.output / "ordered_neighbors.json"
    path.write_text(bench.json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()

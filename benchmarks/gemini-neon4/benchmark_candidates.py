#!/usr/bin/env python3
"""Compare Pi 5 kNN source snapshots using one MNIST array and pinned inference workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as ct
from functools import partial
from hashlib import file_digest
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

import numpy as np
import sklearn
from sklearn.metrics._pairwise_distances_reduction import ArgKmin
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_info

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("dataset", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.root = args.root.resolve()
args.output.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(args.root / "current"))
sys.path.insert(0, str(args.root / "current/benchmarks"))

import benchmark_knn5_mnist as u8
import benchmark_knn5_mnist_fit_f32 as f32
import benchmark_knn5_mnist_inference as verify
import benchmark_mnist_inference_sizes as workloads

VERSIONS = ("current", "combined_full", "combined_box")
CPU_ORDER = (2, 3, 1, 0)
MODES = ("uint8, no norms", "uint8, prepared norms", "float32")
SCIKIT = "scikit-learn"
NATIVE_SOURCES = ("knn5_api.c", "knn5_mnist_neon.S", "knn5_mnist_fit_f32_neon.S")
results = {"environment": {}, "fixtures": {}, "fit_ms": {}, "expansion_ms": {},
           "small_inference_s": {}, "full_inference": {}, "neighbor_checks": {}}


def commit_results():
    path = args.output / "comparison.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2) + "\n")
    tmp.replace(path)


def median_summary(values, digits):
    return {name: round(median(runs), digits) for name, runs in values.items()}


def build_functions(version, build):
    path = args.root / version / "native_build.py"
    spec = importlib.util.spec_from_file_location(f"native_build_{version}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = u8.build_library, f32.build_library
    try:
        u8.build_library = f32.build_library = module.build_library
        funcs, prepared = u8.load_functions(build)
        expansion, float_fit = f32.load_functions(build)
    finally:
        u8.build_library, f32.build_library = original
    float_search, float_predict = verify.float_inference_functions(build, f32.FittedModel)
    return funcs, prepared, (expansion, float_fit, float_search, float_predict)


def warm_timed(operation, names, repeats=9, warmup=2):
    samples = {name: [] for name in names}
    for trial in range(-warmup, repeats):
        order = trial % len(names)
        for name in names[order:] + names[:order]:
            elapsed = operation(name)
            if trial >= 0:
                samples[name].append(elapsed)
    return samples


def sklearn_model(train, labels):
    model = KNeighborsClassifier(n_neighbors=5, algorithm="brute", metric="euclidean", n_jobs=1)
    model.fit(train, labels)
    assert np.shares_memory(train, model._fit_X)
    return model


def sklearn_fit_ms(train, labels):
    model = KNeighborsClassifier(n_neighbors=5, algorithm="brute", metric="euclidean", n_jobs=1)
    start = perf_counter()
    model.fit(train, labels)
    elapsed = (perf_counter() - start) * 1000
    assert model._fit_X.dtype == train.dtype and np.shares_memory(model._fit_X, train)
    return elapsed


def run_fit(mode, fitter, train, labels):
    def measure(version):
        if version == SCIKIT:
            return sklearn_fit_ms(train, labels)
        return 1000 * fitter(version)[0]

    samples = warm_timed(measure, (*VERSIONS, SCIKIT))
    results["fit_ms"][mode] = samples
    print("Fit", mode, median_summary(samples, 3), flush=True)
    return {name: fitter(name)[1:] for name in VERSIONS}


def run_small(mode, predictors, queries, reference):
    records = {}
    for count in (1, 16, 64, 128):
        def measure(version):
            start = perf_counter()
            actual = predictors[version](queries[:count])
            elapsed = perf_counter() - start
            np.testing.assert_array_equal(actual, reference[:count], err_msg=f"{mode}, {version}, {count}")
            return elapsed
        samples = warm_timed(measure, tuple(predictors), repeats=5, warmup=1)
        records[str(count)] = samples
        print("Inference", mode, "images", count, median_summary(samples, 6), flush=True)
    results["small_inference_s"][mode] = records
    commit_results()


def run_full(mode, predictors, queries, truth, reference, ordinal):
    records = {}
    for workers in (1, 2, 3, 4):
        case = {}
        order = (workers + ordinal) % len(VERSIONS)
        versions = VERSIONS[order:] + VERSIONS[:order]
        if SCIKIT in predictors and workers == 4:
            versions += (SCIKIT,)
        with ExitStack() as stack:
            cpus = CPU_ORDER[1:workers]
            pools = [stack.enter_context(ThreadPoolExecutor(max_workers=1, initializer=os.sched_setaffinity,
                                                             initargs=(0, {cpu}))) for cpu in cpus]
            assert [pool.submit(os.sched_getaffinity, 0).result() for pool in pools] == [{cpu} for cpu in cpus]
            for version in versions:
                name = f"{mode}, {version}, {workers} workers"
                timings, actual = workloads.time_full(name, predictors[version], queries, pools)
                workloads.check_swap()
                agreement = int(np.count_nonzero(actual == reference))
                correct = int(np.count_nonzero(actual == truth))
                case[version] = {"seconds": timings[0], "agree": agreement, "correct": correct,
                                 "predictions": actual.tolist()}
                records[str(workers)] = case
                results["full_inference"][mode] = records
                commit_results()
                print("Full", name, f"{timings[0]:.4f} s", f"{correct}/10000 correct",
                      f"{agreement}/10000 agreement", flush=True)
                assert agreement == len(reference), name


def uint8_inference(train, labels, queries, truth, reference, libraries):
    for index, mode in enumerate(MODES[:2]):
        models = run_fit(
            mode,
            lambda version: u8.fit_model(libraries[version][1][0], train, labels, prepare_norms=(index == 1)),
            train, labels,
        )
        predictors = {name: partial(workloads.call_uint8, libraries[name][1][2], models[name][0]) for name in VERSIONS}
        run_small(mode, predictors, queries, reference)
        run_full(mode, predictors, queries, truth, reference, index)
        if index == 1:
            findings = {}
            reference_indices = None
            reference_distances = None
            for version in VERSIONS:
                search = libraries[version][1][1]
                model = models[version][0]
                neighbors = [u8.neighbors(lambda q, i, d: search(ct.byref(model), q, i, d), query)
                             for query in queries[:64]]
                indices, distances = map(np.stack, zip(*neighbors))
                if reference_indices is None:
                    reference_indices, reference_distances = indices, distances
                findings[version] = {
                    "exact_ordered_queries": int(np.count_nonzero(np.all(indices == reference_indices, axis=1))),
                    "max_absolute_squared_distance_error": int(np.max(np.abs(
                        distances.astype(np.int64) - reference_distances.astype(np.int64)))),
                }
            results["neighbor_checks"]["uint8 single-query API"] = findings
            commit_results()


def float32_inference(train, labels, queries, truth, reference, libraries):
    normalized = np.ascontiguousarray(train, dtype=np.float32)
    normalized /= np.float32(255)
    normalized_queries = np.divide(queries, np.float32(255), dtype=np.float32)
    images = np.ctypeslib.as_ctypes(normalized)
    stored_labels = np.ctypeslib.as_ctypes(labels)
    models = run_fit("float32", lambda name: f32.fit_model(libraries[name][2][1], images, stored_labels, 1, None),
                     normalized, labels)
    baseline = sklearn_model(normalized, labels)
    assert ArgKmin.is_usable_for(normalized_queries[:1], normalized, "euclidean")

    def predict_sklearn(batch):
        with sklearn.config_context(working_memory=24, pairwise_dist_chunk_size=128):
            return baseline.predict(batch)

    predictors = {name: partial(verify.float_predict, libraries[name][2][3], models[name][0]) for name in VERSIONS}
    predictors[SCIKIT] = predict_sklearn
    run_small("float32", predictors, normalized_queries, reference)
    run_full("float32", predictors, normalized_queries, truth, reference, 2)
    findings = {}
    ref_i = ref_d = None
    for version in VERSIONS:
        indices, distances = verify.float_neighbors(libraries[version][2][2], models[version][0], normalized_queries[:128])
        if ref_i is None:
            ref_i, ref_d = indices, distances
        findings[version] = {
            "exact_ordered_queries": int(np.count_nonzero(np.all(indices == ref_i, axis=1))),
            "max_absolute_squared_distance_error": float(np.max(np.abs(distances - ref_d))),
        }
    results["neighbor_checks"]["float32 batched API"] = findings
    print("Ordered float32 neighbors", findings, flush=True)
    commit_results()


def expansion(train, libraries):
    output = np.empty(train.shape, dtype=np.float32)
    lookup = (ct.c_float * 256)(*(pixel / 255 for pixel in range(256)))
    start = ct.cast(train.ctypes.data, ct.c_char_p)
    expected = train.astype(np.float32) / np.float32(255)

    def measure(version):
        expand = libraries[version][2][0]
        begin = perf_counter()
        expand(start, train.size, lookup, output.ctypes.data)
        elapsed = (perf_counter() - begin) * 1000
        np.testing.assert_array_equal(output, expected)
        return elapsed

    results["expansion_ms"] = warm_timed(measure, VERSIONS, repeats=5)
    print("Data expansion only", median_summary(results["expansion_ms"], 3), flush=True)
    commit_results()


def main():
    assert set(CPU_ORDER) == os.sched_getaffinity(0)
    os.sched_setaffinity(0, {CPU_ORDER[0]})
    with args.dataset.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    assert digest == "bb4813b12a37b1afec37b305bd60ba99bc64ef1addf61c82157ace9812fa7439"
    with np.load(args.dataset, allow_pickle=False) as archive:
        train, labels = archive["Xtr"], np.ascontiguousarray(archive["ytr"], dtype=np.uint8)
        queries, truth = archive["Xte"], archive["yte"]
    assert train.shape == (60000, 784) and train.dtype == np.uint8
    assert queries.shape == (10000, 784) and queries.dtype == np.uint8
    file = args.root / "current/reports/data/pi5-refresh/inference-sizes/results.json"
    reference = np.array(json.loads(file.read_text())["Scikit-learn float32"]["10000"]["predictions"])
    results["environment"] = {
        "dataset_sha256": digest, "cpu_order": CPU_ORDER, "queries_per_worker": workloads.BLOCK,
        "kernel": os.uname().release, "numpy": np.__version__, "sklearn": sklearn.__version__,
        "threadpools": [(pool["internal_api"], pool["num_threads"]) for pool in threadpool_info()],
        "starting_temperature_c": int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000,
        "source_sha256": {version: {name: file_digest((args.root / version / name).open("rb"), "sha256").hexdigest()
                                     for name in NATIVE_SOURCES} for version in VERSIONS},
    }
    assert all(count == 1 for _, count in results["environment"]["threadpools"])
    with ExitStack() as stack:
        libraries = {}
        for version in VERSIONS:
            build = stack.enter_context(TemporaryDirectory(prefix=f"knn5-{version}-"))
            libraries[version] = build_functions(version, build)
            funcs, u8_api, fp = libraries[version]
            try:
                u8.verify_against_numpy(funcs, u8_api)
                f32.verify_fixtures(*fp[:2])
                verify.verify_float_fixtures(f32, *fp[1:])
            except Exception:
                results["fixtures"][version] = traceback.format_exc()
                commit_results()
                raise
            results["fixtures"][version] = "passed"
            print(f"Correctness fixtures passed for {version}", flush=True)
        commit_results()
        expansion(train, libraries)
        uint8_inference(train, labels, queries, truth, reference, libraries)
        float32_inference(train, labels, queries, truth, reference, libraries)
    workloads.check_swap()
    results["environment"]["ending_temperature_c"] = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    commit_results()
    print("Complete. Zero process swap used.", flush=True)


if __name__ == "__main__":
    main()

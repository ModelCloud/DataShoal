# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Compare time and peak process RSS for complete and streamed Parquet reads on macOS/Linux."""

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def reader(args):
    path = str(args.shard)
    if args.backend == "DataShoal":
        from datashoal import load
        from datashoal._jit import native

        if native() is None:
            raise RuntimeError("The native codec is required for this benchmark")

        def read():
            dataset = load(path, type="dataset")
            return (dataset.collect(),) if args.mode == "normal" else dataset.batches(args.batch_size)
    elif args.backend == "PyArrow":
        import pyarrow.parquet as pq

        def stream():
            with pq.ParquetFile(path) as file:
                for batch in file.iter_batches(batch_size=args.batch_size):
                    yield batch.to_pylist()

        def read():
            return (pq.read_table(path).to_pylist(),) if args.mode == "normal" else stream()
    else:
        import datasets as hf

        hf.disable_progress_bars()

        def read():
            if args.mode == "normal":
                return (hf.Dataset.from_parquet(path, cache_dir=args.cache).to_list(),)
            dataset = hf.IterableDataset.from_parquet(path).with_format("arrow")
            return (b.to_pylist() for b in dataset.iter(batch_size=args.batch_size))

    return read


def worker(args):
    read = reader(args)
    if args.prepare:
        for _ in read():
            pass
        return
    times = []
    for i in range(args.runs + 2):
        gc.collect()
        start = time.perf_counter_ns()
        count = sum(len(batch) for batch in read())
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if i == 0:
            # Includes imports and one complete read, before later runs or output verification.
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            mib = peak / (1048576 if sys.platform == "darwin" else 1024)
        if i >= 2:
            times.append(elapsed)
    digest = hashlib.sha256()
    for batch in read():
        for row in batch:
            digest.update(json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode())
            digest.update(b"\n")
    print(json.dumps(dict(ms=statistics.median(times), mib=mib, n=count, sha256=digest.hexdigest())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path, help="JSON-compatible calibration rows in a local Parquet shard")
    parser.add_argument("--runs", type=int, default=11)
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--backend", choices=("DataShoal", "PyArrow", "Datasets"), help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("normal", "streaming"), help=argparse.SUPPRESS)
    parser.add_argument("--cache", help=argparse.SUPPRESS)
    parser.add_argument("--prepare", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.runs, args.processes, args.batch_size) < 1:
        parser.error("runs, processes and batch-size must be positive")
    if args.backend:
        return worker(args)
    from importlib.metadata import version

    print(
        platform.platform(),
        platform.python_version(),
        ", ".join(f"{name} {version(name)}" for name in ("datashoal", "pyarrow", "datasets")),
    )
    with tempfile.TemporaryDirectory() as cache:
        cmd = [
            sys.executable,
            __file__,
            str(args.shard.resolve()),
            "--cache",
            cache,
            "--runs",
            str(args.runs),
            "--batch-size",
            str(args.batch_size),
        ]
        env = dict(os.environ, HF_HUB_OFFLINE="1")
        subprocess.run(cmd + ["--backend", "Datasets", "--mode", "normal", "--prepare"], check=True, env=env)
        cases = [
            (lib, mode) for mode in ("normal", "streaming") for lib in ("DataShoal", "PyArrow", "Datasets")
        ]
        schedule = cases * args.processes
        random.Random(42).shuffle(schedule)
        results = {case: [] for case in cases}
        for lib, mode in schedule:
            output = subprocess.check_output(cmd + ["--backend", lib, "--mode", mode], env=env, text=True)
            results[lib, mode].append(json.loads(output))
        signatures = {(r["sha256"], r["n"]) for records in results.values() for r in records}
        if len(signatures) != 1:
            raise ValueError("Backends returned different rows or different row order")
        print("signature:", signatures.pop())
        print("mode       library      median ms    first-pass peak MiB")
        for (lib, mode), records in results.items():
            print(
                f"{mode:<10} {lib:<10} {statistics.median(r['ms'] for r in records):10.2f}"
                f" {statistics.median(r['mib'] for r in records):21.1f}"
            )


if __name__ == "__main__":
    main()

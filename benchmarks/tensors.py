# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Measure local file I/O with equal owned-byte results against the Rust SafeTensors package."""

import argparse
import hashlib
import random
import statistics
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from datashoal import SafeTensors as st


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mib", type=int, default=64)
    parser.add_argument("--runs", type=int, default=21)
    parser.add_argument("--chunk-kib", type=int, default=64 << 10, help="DataShoal I/O limit in KiB")
    parser.add_argument("--workdir", type=Path, help="parent directory for the benchmark files")
    args = parser.parse_args()
    if min(args.mib, args.runs, args.chunk_kib) < 1:
        parser.error("mib, runs and chunk-kib must be positive")
    limits = st.TensorLimits(max_chunk_bytes=args.chunk_kib << 10)
    data = np.arange(args.mib * (1 << 18), dtype=np.int32)
    expected = hashlib.sha256(memoryview(data)).digest()
    raw = {"w": st.wire.TensorData("I32", data.shape, data)}
    arrays = {"w": data}
    chunk = min(1 << 20, limits.max_chunk_bytes)
    with tempfile.TemporaryDirectory(dir=args.workdir) as tmp:
        root = Path(tmp)
        source = root / "source.safetensors"
        save_file(arrays, source)

        def ds_write():
            st.save(root / "ds", raw, limits=limits)

        def rust_write():
            save_file(arrays, root / "rust")

        def ds_read():
            with st.load(source, limits=limits) as archive:
                return archive.read("w")

        def rust_read():
            with safe_open(source, framework="numpy") as archive:
                return archive.get_tensor("w").tobytes()

        def ds_chunks():
            with st.load(source, limits=limits) as archive:
                yield from archive.chunks("w", size=chunk)

        def rust_chunks():
            with safe_open(source, framework="numpy") as archive:
                view = archive.get_slice("w")
                step = chunk // data.itemsize
                for i in range(0, data.size, step):
                    yield view[i : i + step].tobytes()

        def consume(chunks):
            return sum(len(block) for block in chunks())

        ds_write()
        rust_write()
        for path in (root / "ds", root / "rust"):
            with safe_open(path, framework="numpy") as archive:
                assert hashlib.sha256(archive.get_tensor("w")).digest() == expected
        for read in (ds_read, rust_read):
            assert hashlib.sha256(read()).digest() == expected
        for chunks in (ds_chunks, rust_chunks):
            digest = hashlib.sha256()
            for block in chunks():
                digest.update(block)
            assert digest.digest() == expected
        operations = {
            "write": (ds_write, rust_write),
            "read owned bytes": (ds_read, rust_read),
            "stream owned chunks": (lambda: consume(ds_chunks), lambda: consume(rust_chunks)),
        }
        rng = random.Random(42)
        print(f"SafeTensors {version('safetensors')}, {args.mib} MiB I32, {chunk >> 10} KiB stream chunks, "
              f"{args.chunk_kib} KiB DataShoal I/O cap")
        for label, pair in operations.items():
            samples = [[], []]
            order = [0, 1] * args.runs
            rng.shuffle(order)
            for i in order:
                start = time.perf_counter_ns()
                pair[i]()
                samples[i].append((time.perf_counter_ns() - start) / 1e6)
            print(label, *(f"{statistics.median(series):.2f} ms" for series in samples))


if __name__ == "__main__":
    main()

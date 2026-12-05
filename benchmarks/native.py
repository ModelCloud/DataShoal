# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""A/B the JIT accelerator against another checkout on small, medium and large inputs.

Parquet entry points replay the exact native calls made while reading PyArrow files and writing
calibration rows. Both builds run in one process on identical inputs and alternate rounds, so the
reported median of per-round ratios is robust to drift. Requires PyArrow, lz4 and cramjam.

    python benchmarks/native.py --baseline ../DataShoal-main
"""

import argparse
import gc
import importlib.util
import json
import os
import pickle
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cramjam
import lz4.frame
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datashoal import Parquet, _jit  # noqa: E402

SIZES = {"small": 64, "medium": 8_000, "large": 200_000}
WORDS = ["the", "model", "quantize", "token", "layer", "attention", "weight", "calibration",
         "dataset", "gradient", "héllo", "naïve", "日本語", "emoji😀", "data", "shard"]


def load_build(tree, cache):
    """Compile a checkout's accelerator in a subprocess and load it under a private name."""
    code = "import sys; sys.path.insert(0, sys.argv[1]); from datashoal._jit import native; print(native().__file__)"
    env = dict(os.environ, DATASHOAL_JIT_CACHE=str(cache))
    path = subprocess.run([sys.executable, "-c", code, str(Path(tree) / "src" if (Path(tree) / "src" / "datashoal").is_dir() else Path(tree))], env=env, check=True,
                          capture_output=True, text=True).stdout.strip().splitlines()[-1]
    spec = importlib.util.spec_from_file_location("datashoal._native", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Recorder:
    def __init__(self, module, log, limit=40):
        self.module, self.log, self.limit = module, log, limit

    def __getattr__(self, name):
        fn = getattr(self.module, name)

        def call(*args):
            if name == "snappy_region":
                region, start, length, size = args
                name_, args_ = "snappy", (bytes(region[start : start + length]), size)
            else:
                name_, args_ = name, args
            calls = self.log.setdefault(name_, [])
            if len(calls) < self.limit:
                calls.append(args_)
            return fn(*args)

        return call


def fixtures(rng, root, native):
    def sentence(lo, hi, utf8=True):
        words = WORDS if utf8 else WORDS[:10] + WORDS[14:]
        return " ".join(rng.choice(words) for _ in range(rng.randint(lo, hi)))

    out = {}
    blob = " ".join(sentence(5, 50) for _ in range(40_000)).encode()
    noise = rng.randbytes(32 << 20)
    shapes = {
        "small": dict(keyed=64, lz4=1024, snappy=1024, chunk=16 << 10, header=8, tensor=1 << 20),
        "medium": dict(keyed=4096, lz4=16 << 10, snappy=64 << 10, chunk=1 << 20, header=800, tensor=64 << 20),
        "large": dict(keyed=64 << 10, lz4=128 << 10, snappy=8 << 20, chunk=32 << 20, header=40_000,
                      tensor=256 << 20),
    }
    for label, n in SIZES.items():
        table = pa.table({
            "id": pa.array(range(n), pa.int64()),
            "text": [sentence(4, 300) for _ in range(n)],
            "label": [rng.choice(["train", "test", "valid", None]) for _ in range(n)],
            "tokens": [[rng.randrange(1 << 15) for _ in range(rng.randint(0, 24))] for _ in range(n)],
            "messages": [[{"role": rng.choice(["user", "assistant"]), "content": sentence(3, 60)}
                          for _ in range(rng.randint(1, 6))] for _ in range(n)],
        })
        log = {}
        _jit._module = Recorder(native, log)
        try:
            for dictionary in (True, False):
                path = root / f"{label}-{int(dictionary)}.parquet"
                pq.write_table(table, path, compression="snappy", use_dictionary=dictionary, row_group_size=n)
                rows = Parquet.load(path).collect()
            rows = [{"text": r["text"], "messages": r["messages"]} for r in rows[:50_000]]
            Parquet.save(root / f"{label}-w.parquet", rows, row_group_size=len(rows),
                          schema={"text": "string", "messages": [{"content": "string", "role": "string"}]})
        finally:
            _jit._module = native
        shape = shapes[label]
        log["blake3_keyed"] = [(noise[: shape["keyed"]], bytes(range(32)))]
        raw = blob[: shape["lz4"]]
        log["lz4"] = [(lz4.frame.compress(raw, block_size=lz4.frame.BLOCKSIZE_MAX64KB, content_checksum=False,
                                          block_linked=True, store_size=False), len(raw))]
        raw = (blob * 2)[: shape["snappy"]]
        log["snappy_text"] = [(bytes(cramjam.snappy.compress_raw(raw)), len(raw))]
        log["chunk"] = noise[: shape["chunk"]]
        names = [f"layer.{i}.weight" for i in range(shape["header"])]
        header = {k: {"dtype": "F16", "shape": [64, 64], "data_offsets": [i * 8192, (i + 1) * 8192]}
                  for i, k in enumerate(names)}
        log["wire_check_header"] = [(json.dumps(header).encode(), 1 << 20, 8, 1 << 10)]
        tensor = root / f"tensor-{label}.bin"
        with open(tensor, "wb") as handle:
            while handle.tell() < shape["tensor"]:
                handle.write(noise[: shape["tensor"] - handle.tell()])
        log["tensor"] = (tensor, shape["tensor"])
        out[label] = log
    return out


def runner(module, name, calls):
    fn = getattr(module, name)

    def run():
        start = time.perf_counter()
        for args in calls:
            fn(*args)
        return time.perf_counter() - start

    return run


def compare(old, new, rounds):
    first = old()
    repeats = max(1, int(0.05 / max(first, 1e-7)))
    ratios, base, cand = [], [], []
    for r in range(rounds):
        gc.collect()
        # Alternate which build runs first in each round.
        if r % 2:
            b = min(new() for _ in range(repeats))
            a = min(old() for _ in range(repeats))
        else:
            a = min(old() for _ in range(repeats))
            b = min(new() for _ in range(repeats))
        base.append(a)
        cand.append(b)
        ratios.append(a / b)
    return min(base), min(cand), statistics.median(ratios)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True, help="checkout to compare against")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    candidate = _jit.native()
    if candidate is None:
        parser.error("native codec unavailable")
    print(f"{platform.machine()} {platform.processor() or ''} CPython {platform.python_version()}")
    results = {}
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        baseline = load_build(args.baseline, root / "jit")
        data = fixtures(random.Random(1234), root, candidate)
        for label, log in data.items():
            cases = {}
            for name in ("compact_fields", "snappy", "snappy_text", "dictionary_values", "byte_arrays", "binary_levels",
                         "unpack_bits", "list_column", "dense_lists", "records", "split_struct", "split_list",
                         "encode_levels", "blake3_keyed", "lz4", "wire_check_header"):
                calls = log.get(name)
                if not calls:
                    continue
                target = "snappy" if name == "snappy_text" else name
                baseline_target = target if hasattr(baseline, target) else {"compact_fields": "fields", "blake3_keyed": "keyed", "wire_check_header": "tensor_header_limits"}[target]
                valid = []
                for call in calls:
                    try:
                        getattr(baseline, baseline_target)(*call)
                        valid.append(call)
                    except (ValueError, EOFError):
                        pass  # Short page-header prefixes retry with a larger read.
                cases[name] = (runner(baseline, baseline_target, valid), runner(candidate, target, valid))

            def chunker(module, data=log["chunk"]):
                boundary = module.chunk_boundary if hasattr(module, "chunk_boundary") else module.boundary
                def run():
                    start, begin = 0, time.perf_counter()
                    while start < len(data):
                        start = boundary(data, start)
                    return time.perf_counter() - begin
                return run

            cases["boundary"] = (chunker(baseline), chunker(candidate))
            if hasattr(candidate, "wire_read"):
                path, size = log["tensor"]
                fd = os.open(path, os.O_RDONLY)

                def reader(read, fd=fd, size=size):
                    def run():
                        start = time.perf_counter()
                        read(fd, 0, size, False)
                        return time.perf_counter() - start
                    return run

                # Older benchmark checkouts used these two names for the same reader.
                baseline_read = getattr(baseline, "wire_read", None) or getattr(baseline, "wire_read_bytes", None)
                if baseline_read is None:
                    baseline_read = baseline.tensor_read
                cases["wire_read"] = (reader(baseline_read), reader(candidate.wire_read))
            for name, (old, new) in cases.items():
                a, b, ratio = compare(old, new, args.rounds)
                results[f"{name}/{label}"] = {"baseline": a, "candidate": b, "speedup": ratio}
                print(f"{name:22s} {label:6s} baseline {a * 1e6:12.1f} us  candidate {b * 1e6:12.1f} us  "
                      f"{ratio:5.2f}x", flush=True)
            if "tensor" in log and hasattr(candidate, "wire_read"):
                os.close(fd)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

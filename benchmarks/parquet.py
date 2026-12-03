# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Compare warm calibration workloads. Run with the neuralmagic/calibration llm.parquet path."""

import argparse
import gc
import platform
import random
import statistics
import tempfile
import time
from pathlib import Path

import datasets as hf
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from datashoal import read_parquet, read_parquet_buffers, write_parquet
from datashoal._jit import native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration_shard", type=Path)
    parser.add_argument("--runs", type=int, default=7)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if native() is None:
        parser.error("native codec unavailable")
    hf.disable_progress_bars()
    print(
        f"{platform.machine()} CPython {platform.python_version()}, PyArrow {pa.__version__}, NumPy {np.__version__}, Datasets {hf.__version__}"
    )
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        calibration = args.calibration_shard
        numeric = path / "numeric.parquet"
        ids = np.arange(250_000, dtype=np.int32)
        pq.write_table(
            pa.table({"id": ids}), numeric, row_group_size=16_384, use_dictionary=False, compression="snappy"
        )
        table = pq.read_table(calibration)
        rows = table.to_pylist()
        schema = {"text": "string", "messages": [{"content": "string", "role": "string"}]}
        cases = {}
        for label, file, columns in [
            ("chat", calibration, None),
            ("text", calibration, ["text"]),
            ("ids", numeric, ["id"]),
        ]:

            def shoal(file=file, columns=columns):
                return read_parquet(file, columns=columns).collect()

            def arrow(file=file, columns=columns):
                return pq.read_table(file, columns=columns).to_pylist()

            def streaming(file=file, columns=columns):
                source = hf.IterableDataset.from_parquet(str(file), columns=columns).with_format("arrow")
                rows = []
                for batch in source.iter(batch_size=8192):
                    rows.extend(batch.to_pylist())
                return rows

            def cached(file=file, columns=columns):
                return hf.Dataset.from_parquet(
                    str(file), columns=columns, cache_dir=str(path / "hf-cache")
                ).to_list()

            assert shoal() == arrow() == streaming() == cached()
            cases[label + "/DataShoal"] = shoal
            cases[label + "/PyArrow"] = arrow
            cases[label + "/Datasets streaming"] = streaming
            cases[label + "/Datasets cached"] = cached

        cases["array/DataShoal+NumPy"] = lambda: np.frombuffer(
            b"".join(read_parquet_buffers(numeric, "id")), dtype=np.int32
        )
        cases["array/PyArrow+NumPy"] = lambda: pq.read_table(numeric)["id"].combine_chunks().to_numpy()

        def hf_cached_array():
            dataset = hf.Dataset.from_parquet(str(numeric), columns=["id"], cache_dir=str(path / "hf-cache"))
            return dataset.with_format("arrow")[:]["id"].combine_chunks().to_numpy()

        def hf_streaming_array():
            source = hf.IterableDataset.from_parquet(str(numeric), columns=["id"]).with_format("arrow")
            return pa.concat_tables(list(source.iter(batch_size=8192)))["id"].combine_chunks().to_numpy()

        cases["array/Datasets streaming"] = hf_streaming_array
        cases["array/Datasets cached"] = hf_cached_array
        for name in (
            "array/DataShoal+NumPy",
            "array/PyArrow+NumPy",
            "array/Datasets cached",
            "array/Datasets streaming",
        ):
            np.testing.assert_array_equal(cases[name](), ids)

        cases["write/DataShoal"] = lambda: write_parquet(
            path / "shoal.parquet", rows, schema=schema, row_group_size=1000
        )
        cases["write/PyArrow"] = lambda: pq.write_table(
            pa.Table.from_pylist(rows, schema=table.schema),
            path / "arrow.parquet",
            row_group_size=1000,
            compression=None,
            use_dictionary=False,
            write_statistics=False,
        )
        for fn in cases.values():
            fn()
        assert pq.read_table(path / "shoal.parquet").to_pylist() == rows
        assert read_parquet(path / "arrow.parquet").collect() == rows
        samples = {key: [] for key in cases}
        rng = random.Random(0)
        order = list(cases)
        for _ in range(args.runs):
            rng.shuffle(order)
            for key in order:
                gc.collect()
                start = time.perf_counter_ns()
                output = cases[key]()
                samples[key].append((time.perf_counter_ns() - start) / 1e6)
                del output
        for key, ms in samples.items():
            print(f"{key:<24} {statistics.median(ms):7.2f} ms")


if __name__ == "__main__":
    main()

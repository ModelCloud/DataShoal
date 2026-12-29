<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors -->

<h1 align="center"><img src="https://raw.githubusercontent.com/ModelCloud/DataShoal/main/assets/datashoal-banner.webp" alt="DataShoal — data for LLM workflows"></h1>

DataShoal is a fast, lightweight data ingestion and processing library for LLM modeling and quantization. It provides reusable building blocks for streaming calibration data, reading and writing checkpoint weights, and moving model artifacts. Local and cached reads work offline by default. The runtime uses LogBar for logging and PyPcre for all regular expressions. [LogBar](https://github.com/ModelCloud/LogBar) · [PyPcre](https://github.com/ModelCloud/PyPcre)

[Documentation wiki](https://github.com/ModelCloud/DataShoal/wiki) · [Python API](https://github.com/ModelCloud/DataShoal/wiki/API-Reference) · [Native ABI](https://github.com/ModelCloud/DataShoal/wiki/Native-Extension-ABI) · [Quickstart](https://github.com/ModelCloud/DataShoal/wiki/Installation-and-Quickstart)

## Supported data and formats

| Data | Inputs and formats | What you can do |
| --- | --- | --- |
| Text and structured records | Plain text, JSON, JSONL, CSV, Python row iterables, or ordered shards. Text formats also support gzip and, on Python 3.14+, Zstandard. | Stream, sample, filter, transform, and batch rows. Preserve nested chat messages, token IDs, and attention masks. |
| Columnar datasets | Parquet and supported uncompressed Arrow IPC streams, including compatible Hugging Face dataset shards. Parquet supports booleans, integers, floats, strings, binary values, lists, and structs. | Project columns, stream Python rows, sample Arrow rows, read flat numeric Parquet buffers, and write Parquet. |
| Model weights | SafeTensors files, in-memory archives, and sharded checkpoint indexes. | Validate metadata, read selected weights or byte ranges, stream tensor data, and write archives. PyTorch tensor and shard-index operations are optional. |
| Model and dataset artifacts | Local paths, Hugging Face and ModelScope caches and repositories. | Resolve cached files and snapshots, opt in to downloads, or upload to Hugging Face through native Xet support. |

DataShoal supports free-threaded CPython. Independent readers can run concurrently with the GIL disabled.

## Install

DataShoal requires CPython 3.11 or newer, including free-threaded builds, and its C11 native extension. Packages ship C sources only. Install the CPython development headers (`Python.h`) for your interpreter and a C11 compiler (`cc`/`gcc`/`clang`, or MSVC `cl` on Windows; set `CC` to choose one). The first operation that needs the extension compiles it and caches it per user, interpreter ABI and compiler. Set `DATASHOAL_JIT_CACHE` to move the cache. On POSIX, the cache and each of its parent directories must be modifiable only by you or root (sticky directories such as `/tmp` are allowed); otherwise the build is refused because another user could swap in their own library.

If the extension cannot be built or loaded, that first operation raises `datashoal.NativeExtensionError`. Its message includes the compiler or loader reason. There is no Python fallback. Install the missing compiler or headers, then restart Python. Importing DataShoal on another Python implementation raises `ImportError`. [Installation and troubleshooting](https://github.com/ModelCloud/DataShoal/wiki/Installation-and-Quickstart)

With pip from PyPI:

```sh
pip install datashoal
```

With uv from PyPI:

```sh
uv pip install datashoal
# or add it to a uv project
uv add datashoal
```

From source:

```sh
git clone https://github.com/ModelCloud/DataShoal.git
cd DataShoal
pip install .        # or: uv pip install .
```

## Usage

### 1. Preview a local dataset

Given a local JSONL file with one record per line, read its first three rows:

```python
from datashoal import load

rows = load("train.jsonl", type="dataset")
print(rows.take(3))
```

### 2. Write and read a SafeTensors checkpoint

Save two weights from a Python buffer, then read them back. PyTorch is optional.

```python
from struct import pack, unpack
from datashoal import SafeTensors as st

scale = st.wire.TensorData("F32", (2,), pack("<2f", 1.25, 2.5))
st.save("example.safetensors", {"scale": scale})

with st.load("example.safetensors") as archive:
    assert archive.wire.tensors["scale"].shape == (2,)
    assert unpack("<2f", archive.read("scale")) == (1.25, 2.5)
```

For large weights, iterate over `archive.chunks("scale")`. With PyTorch installed, `archive.torch("scale")` returns a writable tensor. A sharded `SafeTensors.index` applies `max_tensors` to each archive. [SafeTensors guide](https://github.com/ModelCloud/DataShoal/wiki/SafeTensors)

To convert a legacy PyTorch ZIP state-dict shard, use
`st.convert_pytorch_zip("pytorch_model.bin", "model.safetensors")`.
DataShoal streams contiguous, little-endian tensor payloads and checks their
CRC before publishing. The converter interprets tensor descriptors without
unpickling objects or importing PyTorch. [Legacy conversion limits and examples](https://github.com/ModelCloud/DataShoal/wiki/SafeTensors#convert-a-legacy-pytorch-zip-shard)

### 3. Sample across several shards

Read your training files in a stable order. Filter out blank text, then select up to 128 examples with a repeatable seed. Sampling scans every shard and keeps only the selected rows in memory.

```python
from pathlib import Path
from datashoal import load

shards = sorted(Path("calibration").glob("train-*.jsonl.gz"))
train = load(shards, type="dataset").filter(lambda row: row["text"].strip())
calibration_rows = train.sample(128, seed=42)
```

### 4. Fetch once and process offline

Pin a public calibration dataset to a specific revision. Run the first call on a connected machine to populate its cache. Later runs using that cache can omit download permission entirely.

```python
from datashoal import load

repo = "neuralmagic/calibration"
shard = dict(type="dataset", file="llm.parquet",
             revision="fb6bc2f8c66543876fb31613f5872b9030220e15")
load(repo, **shard, download=True)

calibration_rows = load(repo, **shard).sample(128, seed=42)
```

For checkpoints, `load("org/model", type="model")` returns a cached snapshot directory. Add `file="config.json"` to get one file, or `provider="modelscope"` to select ModelScope. See the wiki for [loading options](https://github.com/ModelCloud/DataShoal/wiki/Loading-Reference), [Hub uploads](https://github.com/ModelCloud/DataShoal/wiki/Xet-and-Uploads) and [HF compatibility](https://github.com/ModelCloud/DataShoal/wiki/Hugging-Face-Compatibility).

## Template rendering

DataShoal no longer renders templates. Source templates (`datashoal.templates`) and chat templates (`datashoal.chat_templates`) were removed. Use [Tokenicer](https://github.com/ModelCloud/Tokenicer) for chat-template compilation and rendering. DataShoal does not depend on Tokenicer; install it separately with `pip install tokenicer`.

```python
from tokenicer.chat_template import Template

template = Template("{% for message in messages %}{{ message.content }}{% endfor %}")
assert template.render(messages=[{"role": "user", "content": "Hello"}]) == "Hello"
```

`tokenicer.load_chat_template("chat_template.jinja")` compiles a local checkpoint template file, and its `render(messages, add_generation_prompt=True)` returns the prompt text. `tokenicer.chat_template.parse(source)` returns the syntax tree without rendering.

## Size and speed

At the measured revision, on the workloads below, DataShoal read owned weight bytes **2.7× as fast as SafeTensors**, and collected Parquet chat rows **1.18× as fast as PyArrow** and **1.17× as fast as cached HF Datasets**.

| Workload | Reference implementation | DataShoal LOC | Reference LOC | LOC factor | DataShoal time | Reference time | Speed factor |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Collect 10,000 Parquet chat rows as Python dictionaries | PyArrow 26.0.1 | 7,593 | 72,760 | 0.10× | **26.87 ms** | 31.65 ms | 1.18× |
| Collect the same rows from a Parquet stream | HF Datasets 5.2.0, streaming | 7,593 | 43,311 | 0.18× | **26.87 ms** | 73.90 ms | 2.75× |
| Collect the same rows using a prepared Arrow cache | HF Datasets 5.2.0, cached | 7,593 | 43,311 | 0.18× | **26.87 ms** | 31.37 ms | 1.17× |
| Read 250,000 Parquet IDs into a contiguous NumPy array | PyArrow 26.0.1 + NumPy | 7,593 | 72,760 | 0.10× | **1.82 ms** | 4.31 ms | 2.37× |
| Read 64 MiB of I32 weights into owned bytes | SafeTensors 0.8.0, NumPy binding | 1,410† | 4,792† | 0.29× | **8.34 ms** | 22.79 ms | 2.73× |
| Write 64 MiB of I32 weights to tmpfs | SafeTensors 0.8.0, NumPy binding | 1,410† | 4,792† | 0.29× | 39.18 ms | 39.22 ms | 1.00× |
| Write 64 MiB of I32 weights to a disk-backed directory | SafeTensors 0.8.0, NumPy binding | 1,410† | 4,792† | 0.29× | 110.46 ms | 110.51 ms | 1.00× |

Times are warm medians on an NVIDIA GB10 host with Linux arm64 and CPython 3.12.14. LOC factor is DataShoal LOC divided by reference LOC. Below 1× means DataShoal uses fewer lines. Speed factor is reference time divided by DataShoal time. Above 1× means DataShoal runs faster. The Parquet and SafeTensors comparisons use 31 rounds. Each comparison checks equivalent output. Writes use the same source array and finish without a durable flush. Both SafeTensors write comparisons are effectively tied.

The PyArrow and HF Datasets rows use DataShoal's full package count. PyArrow's 72,760 lines cover the Python, Cython, and C++ binding sources in its source distribution. HF Datasets' 43,311 lines cover its Python package. These figures describe package footprint across different feature sets. [Benchmark methods and reproduction](https://github.com/ModelCloud/DataShoal/wiki/Runtime-and-Performance#source-size-and-speed-comparison)

† The SafeTensors rows use **checkpoint-specific source LOC**. DataShoal's 1,410 lines cover its archive code, native I/O, wire layout, and tensor adapters. The reference's 4,792 lines cover its production Rust core and native Python binding, package initializer, and NumPy and PyTorch adapters. The full SafeTensors package, including its other Python adapters, has 5,363 production LOC. [Counted files and method](https://github.com/ModelCloud/DataShoal/wiki/Runtime-and-Performance#source-size-and-speed-comparison)

## Parquet benchmarks

Each cell shows **elapsed time / peak process memory** for the same Python chat records. Lower is better for both. Streaming consumed 1,024 rows at a time.

| Rows | Mode | DataShoal | PyArrow | HF Datasets |
| ---: | --- | ---: | ---: | ---: |
| 10,000 | Collect | **7.55 ms / 92 MiB** | 9.24 ms / 257 MiB | 9.29 ms / 187 MiB |
| 10,000 | Stream | **7.66 ms / 75 MiB** | 11.72 ms / 119 MiB | 9.83 ms / 203 MiB |
| 100,000 | Collect | 90.97 ms / **433 MiB** | 92.91 ms / 1,065 MiB | **88.98 ms** / 723 MiB |
| 100,000 | Stream | **70.81 ms / 95 MiB** | 117.81 ms / 240 MiB | 72.44 ms / 343 MiB |

DataShoal used the least memory in all four cases. HF Datasets reopened a prepared local cache for collection. The 100,000-row fixture repeats the smaller chat corpus ten times. Each library ran in separate processes on an Apple M5 Ultra. [Benchmark methods and reproduction](https://github.com/ModelCloud/DataShoal/wiki/Runtime-and-Performance#reproduce-the-comparison)

### Parquet projection, numeric reads and writes

Median elapsed time across 51 warm runs on an Apple M5 Ultra. Lower is faster. Each reader returns the full output named in the row, including HF Datasets when reading from a stream.

| Operation | DataShoal | PyArrow | HF Datasets (streaming) | HF Datasets (cached) |
| --- | ---: | ---: | ---: | ---: |
| Read 10,000 chat records as Python rows | **6.88 ms** | 7.92 ms | 13.59 ms | 7.21 ms |
| Read only the text column of 10,000 chat records | **2.94 ms** | 3.26 ms | 9.15 ms | 3.45 ms |
| Read 250,000 integer IDs as Python rows | **9.00 ms** | 10.68 ms | 12.44 ms | 12.07 ms |
| Read 250,000 integer IDs into a NumPy array | 3.89 ms | **0.86 ms** | 1.99 ms | 2.03 ms |
| Write 10,000 chat records to uncompressed Parquet | **6.99 ms** | 7.50 ms | Not measured | Not measured |

[Benchmark details and reproduction](https://github.com/ModelCloud/DataShoal/wiki/Runtime-and-Performance#parquet-projection-numeric-reads-and-writes)

## SafeTensors benchmarks

Median elapsed time for one 64 MiB integer tensor on an Apple M5 Ultra. Lower is faster.

| Operation | DataShoal | SafeTensors 0.8.0 (Rust, NumPy interface) |
| --- | ---: | ---: |
| Read the full tensor into owned bytes | **2.89 ms** | 5.16 ms |
| Stream the tensor in owned 1 MiB chunks | **2.34 ms** | 7.67 ms |
| Write the tensor to a local file | 5.29 ms | **4.83 ms** |

DataShoal publishes writes atomically. [Benchmark details and reproduction](https://github.com/ModelCloud/DataShoal/wiki/Runtime-and-Performance#safetensors-file-io)

### SafeTensors I/O chunk sizes

Bulk owned reads, positional reads into caller buffers, and vectored raw-buffer saves use up to **64 MiB** per transfer, subject to `TensorLimits.max_chunk_bytes`. Vectored saves combine small buffers without copying them into a second payload. Default `archive.chunks()` output and file-copy scratch buffers use up to **8 MiB**.

The warm Linux arm64 tmpfs sweep used 17 rounds for a 256 MiB native owned read and 21 rounds for a 64 MiB vectored write. Lower is faster. The 64 MiB cap gave the fastest measured read and stayed within 0.22 ms of the fastest write in the sweep.

| Chunk limit | Read 256 MiB | Write 64 MiB |
| ---: | ---: | ---: |
| 64 KiB | 21.23 ms | |
| 1 MiB | 20.45 ms | 41.82 ms |
| 2 MiB | 21.04 ms | 41.37 ms |
| 4 MiB | 20.49 ms | 41.53 ms |
| 8 MiB | 21.69 ms | 41.32 ms |
| 16 MiB | 20.63 ms | **41.26 ms** |
| 32 MiB | 20.28 ms | 41.51 ms |
| 64 MiB | **20.15 ms** | 41.48 ms |

The paired write sweep covered 1–64 MiB. An independent 64 KiB write sweep measured 42.41 ms. [Benchmark methods](https://github.com/ModelCloud/DataShoal/wiki/Runtime-and-Performance#source-size-and-speed-comparison)

## Native accelerator benchmarks

Speedup of the current JIT accelerator over the previous release on identical inputs. Each cell is the median ratio of 15 alternating rounds with both builds loaded in one process.

| Entry point | Used by | Small | Medium | Large |
| --- | --- | ---: | ---: | ---: |
| LZ4 frame decode | Xet downloads | **2.00x** | **3.49x** | **4.12x** |
| Keyed BLAKE3 (64 B / 4 KiB / 64 KiB) | Xet hashing | 1.26x | **1.94x** | **3.23x** |
| Content-defined chunking | Xet uploads | **1.48x** | **1.98x** | **2.10x** |
| Positional tensor read (1 / 64 / 256 MiB) | SafeTensors | 1.00x | **1.51x** | **2.56x** |
| Level encoding | Parquet writes | **1.59x** | **1.79x** | **1.71x** |
| Repetition levels | Parquet reads | **1.54x** | **1.66x** | **1.41x** |
| Snappy page decode | Parquet reads | **1.32x** | 1.18x | 1.17x |
| Page and footer metadata | Parquet reads | 1.18x | 1.18x | 1.19x |

String, dictionary and record assembly spend their time creating Python objects and stay within 5% of the previous release. Text packing no longer attaches a cached UTF-8 copy to every non-ASCII input string. That copy previously kept 15.3 MiB alive after writing a 15.7 MiB file. Measured on x86-64 with CPython 3.14.4. [Reproduce with `benchmarks/native.py`](https://github.com/ModelCloud/DataShoal/wiki/Runtime-and-Performance#native-accelerator)

### Parquet bit packing

Apple M5 Ultra, warm JIT, 65,535 values per call. CPython 3.14.10, median
of three runs, each taking the median of 11 alternating rounds of 100 calls.
Lower is better. For each bit width, seed a fresh `random.Random(42)` and
generate a list with `rng.randrange(1 << width)`. Encode with `encode_levels`
and decode the payload after its three-byte header with `unpack_bits`.
The 9-bit case exercises the general path.

| Operation | acacdb1 (ns/item) | Updated (ns/item) |
| --- | ---: | ---: |
| Encode 1-bit to bytes | 1.234 | 1.233 |
| Decode 1-bit to integers | 0.792 | 0.781 |
| Encode 2-bit to bytes | 1.176 | 1.242 |
| Decode 2-bit to integers | 0.763 | 0.762 |
| Encode 3-bit to bytes | 1.246 | 1.260 |
| Decode 3-bit to integers | 1.849 | 0.957 |
| Encode 4-bit to bytes | 1.555 | 1.215 |
| Decode 4-bit to integers | 1.613 | 0.794 |
| Encode 5-bit to bytes | 1.506 | 1.117 |
| Decode 5-bit to integers | 1.696 | 0.971 |
| Encode 6-bit to bytes | 1.546 | 1.264 |
| Decode 6-bit to integers | 1.745 | 0.953 |
| Encode 7-bit to bytes | 1.621 | 1.275 |
| Decode 7-bit to integers | 1.670 | 0.986 |
| Encode 8-bit to bytes | 1.624 | 1.287 |
| Decode 8-bit to integers | 1.618 | 0.825 |
| Encode 9-bit to bytes | 4.948 | 4.980 |
| Decode 9-bit to integers | 8.669 | 8.637 |

Public API throughput on the same host with CPython 3.13.15, median of 30
alternating rounds. Higher is better. Use one uncompressed row group of 65,535
rows with a single nullable column. For zero-based row index `i`, store null
when `i % 11 == 0`. Otherwise use `i % 3 == 0` for Boolean, `i` for int64 and
`str(i)` for string. Read with `Parquet.load(path).collect()` and write with
`Parquet.save`. Each pair produced identical files and matched PyArrow.
Compare within each table because the two runs used different baselines.

Nullable column read optimization

| Operation | 12eff45 (million rows/s) | d874e35 (million rows/s) |
| --- | ---: | ---: |
| Boolean rows to file | 21.87 | 20.80 |
| Boolean file to rows | 26.19 | 39.93 |
| int64 rows to file | 18.98 | 19.49 |
| int64 file to rows | 23.09 | 35.25 |
| String rows to file | 19.21 | 18.96 |
| String file to rows | 22.96 | 33.10 |

Flat column write optimization, with a fresh paired run against `d874e35`.
The native writer validates rows and keeps only present values while building
definition levels for flat schemas. The read path is unchanged.

| Operation | d874e35 (million rows/s) | Updated (million rows/s) |
| --- | ---: | ---: |
| Boolean rows to file | 22.34 | 50.97 |
| Boolean file to rows | 42.27 | 41.99 |
| int64 rows to file | 19.22 | 38.24 |
| int64 file to rows | 36.54 | 36.01 |
| String rows to file | 18.80 | 37.55 |
| String file to rows | 35.74 | 35.66 |

For RLE Boolean reads, use the same host, Python version, nullable row pattern,
row group size and timing method. Write the input once with PyArrow 27.0.0
using `data_page_version="2.0"` and `compression="NONE"`. After warming the JIT,
time only `Parquet.load(path).collect()`. The rows matched both the source and
PyArrow. Higher throughput is better.

| Boolean file to rows, non-null value at row i | f93916a (million rows/s) | Updated (million rows/s) |
| --- | ---: | ---: |
| `i % 3 == 0` | 32.90 | 42.14 |
| `(i // 16) % 2 == 0` | 21.11 | 42.26 |
| `(i // 256) % 2 == 0` | 33.19 | 42.38 |

The one-bit dictionary optimization below uses the same 30 alternating
rounds. The isolated call decodes 65,535 indices from a single packed run
of 8,192 bytes of `0x96` with dictionary `(False, True)`. The file benchmark
includes row construction and uses the nullable mixed Boolean input above.

| Workload | 9fdb7bd (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Native dictionary expansion | 1,140.97 | 2,372.32 |
| Boolean file to rows, `i % 3 == 0` | 41.76 | 42.92 |

Wider complete dictionaries use the same host and 30-round timing method.
For each width `w`, decode 65,535 integer indices from a packed run of
`8192 * w` bytes of `0x96` with dictionary `tuple(range(1 << w))`.
The file test uses the PyArrow settings above with one integer column
`i % (1 << w)` and checks all rows against PyArrow.

| Workload | 37ad0c0 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Native dictionary, 1 bit (control) | 2,379.46 | 2,368.68 |
| Native dictionary, 2 bits | 871.37 | 1,580.75 |
| Native dictionary, 4 bits | 963.46 | 1,479.62 |
| Native dictionary, 8 bits | 947.21 | 1,311.26 |
| Integer file to rows, 4 entries | 43.60 | 44.03 |
| Integer file to rows, 16 entries | 43.48 | 43.87 |
| Integer file to rows, 256 entries | 43.31 | 43.55 |

For binary definition and repetition levels, decode 65,535 levels from one
packed run of 8,192 bytes of `0x96`. Each of 30 alternating rounds averages
250 native calls including result release. The end-to-end control uses the
nullable mixed Boolean file above, one read per round. Both use the same
host and Python version. File throughput changed by less than 1%.

| Workload | 859669a (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Native binary level expansion | 9,012.89 | 26,713.53 |
| Boolean file to rows, `i % 3 == 0` | 42.12 | 42.53 |

Reusing the count of present leaf values avoids scanning definition levels
on write. Use the same 65,535-row public API workloads and 30 alternating
rounds above. The required Boolean read uses PyArrow 27.0.0 with a non-nullable
Boolean field, `i % 3 == 0`, data page version 2.0 and no compression.
All file pairs were byte-identical and decoded to the source rows in both
DataShoal and PyArrow.

| Operation | 316c613 (million rows/s) | Updated (million rows/s) |
| --- | ---: | ---: |
| Nullable Boolean rows to file | 50.67 | 52.75 |
| Nullable Boolean file to rows | 41.72 | 41.80 |
| Nullable int64 rows to file | 37.35 | 39.06 |
| Nullable int64 file to rows | 36.18 | 36.12 |
| Nullable string rows to file | 35.97 | 36.74 |
| Nullable string file to rows | 35.12 | 34.25 |
| Required Boolean file to rows | 44.78 | 45.37 |

Flat writes reuse the two definition-level integers for the whole row group
and validate row types once. The same 65,535-row nullable workloads above
use 30 alternating rounds. File pairs were byte-identical and matched
PyArrow. Reads are included as controls.

| Operation | cb01a4f (million rows/s) | Updated (million rows/s) |
| --- | ---: | ---: |
| Boolean rows to file | 52.60 | 57.78 |
| Boolean file to rows | 42.11 | 43.46 |
| int64 rows to file | 40.52 | 42.93 |
| int64 file to rows | 36.15 | 36.14 |
| String rows to file | 39.06 | 41.64 |
| String file to rows | 35.98 | 35.10 |

PLAIN Boolean packing validates eight values at a time and handles the
partial byte separately. On the same host and Python version, the native
benchmark packs a tuple of 65,535 values (`i % 3 == 0`) over 30 alternating
rounds. The public API rows use the nullable Boolean workload above and
report the median of five 30-round runs. Output matched PyArrow and files
were byte-identical. The full write speed varied within a few percent.

| Operation | ba34d89 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Native Boolean packing | 3,397.11 | 4,681.04 |
| Boolean rows to file | 57.79 | 58.12 |
| Boolean file to rows | 41.99 | 41.90 |

Flat writes now store one definition byte per row before bit packing.
These results use the same nullable 65,535-row workloads and 30 alternating
rounds. The file pairs were byte-identical and matched PyArrow. Reads serve
as controls.

| Operation | 4e413a8 (million rows/s) | Updated (million rows/s) |
| --- | ---: | ---: |
| Boolean rows to file | 58.13 | 65.11 |
| Boolean file to rows | 41.77 | 42.02 |
| int64 rows to file | 42.52 | 46.86 |
| int64 file to rows | 36.26 | 36.39 |
| String rows to file | 39.82 | 43.80 |
| String file to rows | 34.27 | 34.62 |

The binary level packer gathers eight validated bytes into one output
byte. The native benchmark uses width 1 and 65,535 definition bytes
(`i % 3 == 0`). The public API measurements use the same nullable workloads
above. All results are medians of 30 alternating rounds. Files matched
byte for byte and agreed with PyArrow. End-to-end results varied by about 3%.

| Operation | 2b57f62 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Native binary level packing | 3,845.54 | 20,699.42 |
| Boolean rows to file | 65.04 | 64.69 |
| Boolean file to rows | 41.17 | 41.45 |
| int64 rows to file | 46.43 | 46.29 |
| int64 file to rows | 35.93 | 35.94 |
| String rows to file | 45.08 | 46.39 |
| String file to rows | 35.46 | 34.38 |

Numeric buffer reads reuse immutable PLAIN page bytes and check the
decoded value count for nulls. Time `list(Parquet.load_buffers(path, "flag"))`
on the same host over 30 alternating rounds, using one uncompressed row
group of 65,535 int64 values equal to their row index. The optional column
uses DataShoal's writer with no nulls. The required column uses PyArrow 27
with page version 2.0 and dictionaries disabled. Both matched PyArrow and
the source values. The row controls use the nullable int64 workload above.

| Operation | 6c74100 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Optional int64 to buffers | 645.27 | 1,026.33 |
| Required int64 to buffers | 637.55 | 817.48 |
| Nullable int64 rows to file | 45.50 | 45.13 |
| Nullable int64 file to rows | 33.91 | 34.02 |

Small pages can reuse the payload already read with their header. Numeric
buffer reads also skip allocating omitted levels and dense definition runs.
The table uses the same optional and required int64 buffer benchmarks above,
with either one group or groups of 96 rows. Both inputs contain 65,535
values and matched PyArrow. Results are medians of 30 alternating rounds.

| Operation | 4668176 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Optional int64, one group | 997.36 | 1,048.56 |
| Required int64, one group | 831.10 | 849.04 |
| Optional int64, 96 rows per group | 15.27 | 16.95 |
| Required int64, 96 rows per group | 15.04 | 16.71 |

Tracking the next page offset from the header and payload lengths avoids
extra seeks and position queries. Repeating the same 65,535-value benchmark
for 30 alternating rounds gave these medians. All values matched PyArrow.

| Operation | 23d3db8 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Optional int64, one group | 983.65 | 1,020.66 |
| Required int64, one group | 860.41 | 873.32 |
| Optional int64, 96 rows per group | 17.53 | 18.81 |
| Required int64, 96 rows per group | 17.07 | 18.28 |

Required flat columns omit both level streams. Passing their values directly
to the buffer decoder gave the following medians over 30 alternating rounds
using the same 65,535-value inputs. Optional columns are included as controls.
All four outputs matched PyArrow.

| Operation | 4e05294 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Optional int64, one group | 1,093.76 | 1,103.73 |
| Required int64, one group | 886.85 | 902.37 |
| Optional int64, 96 rows per group | 18.96 | 18.87 |
| Required int64, 96 rows per group | 18.31 | 19.25 |

For optional flat V1 columns, the buffer reader recognizes the exact
length-prefixed run of present values before opening a level stream.
The same 65,535-value inputs matched PyArrow. Medians from 30 alternating
rounds include required columns as controls.

| Operation | 18b99b2 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Optional int64, one group | 1,076.54 | 1,115.49 |
| Required int64, one group | 885.35 | 880.16 |
| Optional int64, 96 rows per group | 18.76 | 20.68 |
| Required int64, 96 rows per group | 19.33 | 19.06 |

Direct loops check required and optional integer fields without allocating
generators for every header and metadata record. The same 65,535-value
inputs matched PyArrow. Results are medians of 30 alternating rounds.

| Operation | 8f45abb (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Optional int64, one group | 1,122.26 | 1,143.88 |
| Required int64, one group | 863.48 | 909.95 |
| Optional int64, 96 rows per group | 20.73 | 25.18 |
| Required int64, 96 rows per group | 19.12 | 22.79 |

The footer reader now checks row counts, adds uncompressed sizes and
collects local chunk extents in one pass over the row groups. The same
65,535-value inputs matched PyArrow over 30 alternating benchmark rounds.
The table reports median throughput.

| Operation | b0fc0f7 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Optional int64, one group | 1,137.26 | 1,138.91 |
| Required int64, one group | 816.21 | 825.21 |
| Optional int64, 96 rows per group | 25.03 | 26.81 |
| Required int64, 96 rows per group | 23.22 | 24.83 |

The reader computes both level depths in one pass and encodes the selected
numeric column path once per load. The same 65,535-value inputs matched
PyArrow. Results are medians of 30 alternating rounds.

| Operation | d26d1f3 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Optional int64, one group | 1,129.51 | 1,172.88 |
| Required int64, one group | 903.41 | 909.42 |
| Optional int64, 96 rows per group | 26.68 | 28.38 |
| Required int64, 96 rows per group | 24.09 | 25.21 |

When a single-column file starts with a small chunk, the numeric buffer
reader can share one read across nearby row groups. Multi-column files
keep their existing projection behavior. These medians cover 30 alternating
rounds with 65,535 values per file. All outputs matched PyArrow.

| Operation | bdcd55a (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Optional int64, one group | 1,171.15 | 1,183.48 |
| Required int64, one group | 927.10 | 925.20 |
| Optional int64, 96 rows per group | 27.96 | 33.42 |
| Required int64, 96 rows per group | 25.66 | 29.75 |

The reader reuses page header definitions, numeric widths and existing
byte views. The same 65,535-value inputs matched PyArrow. Results are
medians of 30 alternating rounds.

| Operation | 3698de1 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Optional int64, one group | 1,201.57 | 1,228.79 |
| Required int64, one group | 903.15 | 919.79 |
| Optional int64, 96 rows per group | 33.30 | 34.19 |
| Required int64, 96 rows per group | 29.32 | 30.03 |

The writer reuses serialized PLAIN headers for matching counts and sizes
and shares dense V1 level prefixes with the reader. All files matched the
baseline byte for byte and decoded correctly in PyArrow. Medians cover
30 alternating rounds of 65,535 int64 values. The gzip input has a null
every seventh row. The uncompressed inputs also serve as read controls.

| Operation | e3c9fb4 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Encode, one group | 46.72 | 48.08 |
| Encode, 96 rows per group | 7.67 | 9.40 |
| Encode, gzip with nulls, 96 rows per group | 2.44 | 2.57 |
| Read buffers, one group | 1,157.78 | 1,135.63 |
| Read buffers, 96 rows per group | 34.50 | 34.18 |

The writer now collects column chunks and row-group sizes in one pass
and skips redundant metadata accounting for scalar values. All three
65,535-value files matched DataShoal 0.1.8 byte for byte and were checked
against PyArrow. The table reports medians of 30 alternating rounds.
The gzip input has a null every seventh row.

| Operation | 0.1.8 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Encode, one group | 46.45 | 47.91 |
| Encode, 96 rows per group | 9.45 | 10.11 |
| Encode, gzip with nulls, 96 rows per group | 2.58 | 2.61 |
| Read buffers, one group | 1,204.31 | 1,196.99 |
| Read buffers, 96 rows per group | 33.66 | 33.90 |

Writing variable-length integers directly into the compact metadata buffer
avoids temporary byte strings. All three 65,535-value files matched the
baseline byte for byte and decoded correctly in PyArrow. The table reports
medians of 30 alternating rounds. The gzip input has a null every seventh row.

| Operation | e455291 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Encode, one group | 46.50 | 45.89 |
| Encode, 96 rows per group | 10.02 | 10.98 |
| Encode, gzip with nulls, 96 rows per group | 2.62 | 2.68 |
| Read buffers, one group | 1,237.47 | 1,263.33 |
| Read buffers, 96 rows per group | 34.27 | 34.50 |

The writer prepares the column paths, level depths and fixed metadata
once per file. All three 65,535-value files matched the baseline byte for
byte and decoded correctly in PyArrow. Results are medians of four runs with
30 alternating rounds each. The gzip input has a null every seventh row.

| Operation | a5cd1ad (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Encode, one group | 47.24 | 46.30 |
| Encode, 96 rows per group | 10.94 | 11.58 |
| Encode, gzip with nulls, 96 rows per group | 2.68 | 2.72 |
| Read buffers, one group | 1,194.50 | 1,143.97 |
| Read buffers, 96 rows per group | 34.52 | 34.13 |

The Parquet writer counts the metadata items in the first row group and
charges the same cost for each subsequent group. The same three inputs above
matched the baseline byte for byte and decoded correctly in PyArrow. Each
rate is the median of 30 alternating rounds.

| Operation | a00fb9c (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Encode, one group | 47.03 | 47.67 |
| Encode, 96 rows per group | 11.44 | 12.76 |
| Encode, gzip with nulls, 96 rows per group | 2.72 | 2.79 |

The compact writer emits one- and two-byte integers directly and encodes
struct lists without repeating type dispatch for each entry. These same three
files matched DataShoal 0.1.9 byte for byte and decoded correctly in PyArrow.
Rates are medians of three runs with 30 alternating rounds per run.

| Operation | 0.1.9 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Encode, one group | 45.48 | 46.16 |
| Encode, 96 rows per group | 12.99 | 13.26 |
| Encode, gzip with nulls, 96 rows per group | 2.78 | 2.80 |

Each Parquet column chunk uses the same PLAIN and RLE encoding IDs. The
writer emits their compact list as three fixed bytes. The three files above
matched the previous writer byte for byte and decoded correctly in PyArrow.
Rates are medians of three runs with 30 alternating rounds each.

| Operation | a019737 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Encode, one group | 45.94 | 48.15 |
| Encode, 96 rows per group | 13.16 | 13.53 |
| Encode, gzip with nulls, 96 rows per group | 2.74 | 2.74 |

The Parquet writer reuses the cached definition prefix for dense flat
columns without copying it into a temporary buffer. The three files above
matched the previous writer byte for byte and decoded correctly in PyArrow.
Rates are medians of three runs with 30 alternating rounds each.

| Operation | efd48cc (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Encode, one group | 46.44 | 47.66 |
| Encode, 96 rows per group | 13.60 | 13.94 |
| Encode, gzip with nulls, 96 rows per group | 2.81 | 2.82 |

The Parquet writer tracks offsets from packed column sizes instead of
querying the file position for each column. The three files above
matched the previous writer byte for byte and decoded correctly in PyArrow.
Rates are medians of three runs with 30 alternating rounds each.

| Operation | c62b68e (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Encode, one group | 46.31 | 47.91 |
| Encode, 96 rows per group | 13.98 | 14.61 |
| Encode, gzip with nulls, 96 rows per group | 2.80 | 2.83 |

The Parquet writer reuses compiled numeric packers for repeated types
and counts. The three files above
matched the previous writer byte for byte and decoded correctly in PyArrow.
Rates are medians of three runs with 30 alternating rounds each.

| Operation | c8fb52f (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Encode, one group | 45.98 | 50.20 |
| Encode, 96 rows per group | 14.32 | 14.76 |
| Encode, gzip with nulls, 96 rows per group | 2.75 | 2.76 |

For a small uncompressed numeric chunk, the buffer reader recognizes a
complete PLAIN page by matching its exact header, dense level prefix and
payload length. Both layouts below returned the same 65,535 int64 values
as PyArrow. Rates are medians of three runs with 30 alternating rounds each.

| Operation | ae891f6 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Read buffers, one group | 1,033.41 | 1,028.00 |
| Read buffers, 96 rows per group | 32.34 | 44.75 |

After an exact page match, little-endian readers cast the verified payload
directly and skip the general decoder lookup. Both layouts returned the
same 65,535 int64 values as PyArrow. Rates are medians of three runs with
30 alternating rounds each.

| Operation | 418529a (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Read buffers, one group | 1,059.51 | 1,088.83 |
| Read buffers, 96 rows per group | 47.82 | 51.25 |

The buffer reader now prepares definition depth, byte width and numeric
format once per projected flat column. Both layouts matched PyArrow on
65,535 int64 values. Rates are medians of three runs with 30 alternating
rounds each.

| Operation | 6f26fca (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Read buffers, one group | 1,161.21 | 1,171.99 |
| Read buffers, 96 rows per group | 52.13 | 54.32 |

The numeric buffer reader probes up to 4 KiB for chunks that fit in that
limit. This covers a complete dense 256-row int64 page in one read. The
65,535-value outputs matched PyArrow for each layout. Rates are medians
of three runs of 30 alternating rounds.

| Operation | 4d6f36a (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Read buffers, 96 rows per group | 53.69 | 53.21 |
| Read buffers, 256 rows per group | 76.15 | 120.93 |
| Read buffers, one group | 1,146.38 | 1,129.11 |

The numeric buffer reader now covers a complete dense 1,024-row int64
page in its first read, bounded by the chunk size and 8,256 bytes. The
65,535 values matched PyArrow for every layout. Rates are medians of
three runs of 30 alternating rounds. Single-group timings varied.

| Operation | 89c45f3 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Read buffers, 96 rows per group | 53.48 | 53.19 |
| Read buffers, 256 rows per group | 120.06 | 119.75 |
| Read buffers, 1,024 rows per group | 204.19 | 320.59 |
| Read buffers, one group | 1,117.87 | 1,148.90 |

For single-column files with at least eight small groups, numeric buffer
reads now use at least 64 KiB of read-ahead. CPython 3.13 defaults to
8 KiB. CPython 3.14 already uses a larger buffer. All 65,535 int64 values
matched PyArrow in each layout. Rates are medians of three CPython 3.13
runs with 30 alternating rounds each. Single-group timings varied.

| Operation | aa894bb (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Read buffers, 96 rows per group | 53.25 | 55.05 |
| Read buffers, 256 rows per group | 120.44 | 127.64 |
| Read buffers, 1,024 rows per group | 319.81 | 319.29 |
| Read buffers, one group | 1,153.97 | 1,180.37 |

Numeric buffer reads can now consume a complete dense page of up to
2,048 values with one bounded read. All 65,535 int64 values matched
PyArrow in each layout. Rates are medians of three CPython 3.13 runs
with 30 alternating rounds each. Control timings varied.

| Operation | 0.1.10 (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Read buffers, 1,024 rows per group | 269.16 | 271.74 |
| Read buffers, 2,048 rows per group | 298.23 | 435.63 |
| Read buffers, one group | 960.22 | 998.00 |

Complete numeric chunks that fit the existing 64 KiB header probe limit
can now be read in one operation. Each layout matched PyArrow across
65,535 int64 values. Rates are medians of three CPython 3.13 runs of
30 alternating rounds. The 1,024, 2,048 and single-group controls varied.

| Operation | 3d6304d (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Read buffers, 1,024 rows per group | 296.54 | 299.62 |
| Read buffers, 2,048 rows per group | 446.20 | 453.01 |
| Read buffers, 4,096 rows per group | 479.45 | 631.79 |
| Read buffers, 6,144 rows per group | 572.57 | 738.77 |
| Read buffers, one group | 1,086.96 | 1,125.06 |

Dense numeric pages larger than 64 KiB can now skip general page parsing
when the header and levels match the canonical encoding and the payload
fits the declared extent. Each layout matched PyArrow on all 65,535 int64
values. Rates are medians of three CPython 3.13 runs with 30 alternating
rounds each.

| Operation | 9fb3ebe (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Read buffers, 1,024 rows per group | 321.61 | 317.65 |
| Read buffers, 2,048 rows per group | 488.76 | 485.97 |
| Read buffers, 4,096 rows per group | 691.21 | 687.58 |
| Read buffers, 6,144 rows per group | 781.54 | 788.00 |
| Read buffers, 8,192 rows per group | 697.18 | 792.56 |
| Read buffers, 16,384 rows per group | 884.36 | 959.64 |
| Read buffers, 32,768 rows per group | 1,010.18 | 1,073.99 |
| Read buffers, one group | 1,184.36 | 1,214.54 |

Medium dense numeric pages can use a single bounded read when the declared
extent matches the expected value bytes plus up to 64 bytes of metadata.
All layouts matched PyArrow across 65,535 int64 values. Each rate is the
median of three CPython 3.13 runs with 30 alternating rounds per run.

| Operation | a726b5b (million values/s) | Updated (million values/s) |
| --- | ---: | ---: |
| Read buffers, 1,024 rows per group | 318.61 | 313.66 |
| Read buffers, 6,144 rows per group | 775.76 | 759.83 |
| Read buffers, 8,192 rows per group | 798.60 | 857.83 |
| Read buffers, 16,384 rows per group | 973.59 | 1,004.36 |
| Read buffers, 32,768 rows per group | 1,080.97 | 1,106.46 |
| Read buffers, one group | 1,231.17 | 1,199.73 |

Numeric buffer reads now check once per chunk whether a dense page can
span the full extent. All layouts matched PyArrow across 65,535 int64 values.
Rates are medians of three CPython 3.13 runs with 30 alternating rounds each.

| Rows per group | dba0d93 (million values/s) | Updated (million values/s) |
| ---: | ---: | ---: |
| 96 | 49.06 | 51.12 |
| 256 | 115.29 | 116.62 |
| 1,024 | 283.65 | 295.31 |
| 2,048 | 456.29 | 465.13 |
| 8,192 | 795.97 | 820.90 |
| 32,768 | 1,014.08 | 1,049.26 |
| 65,535 | 1,046.48 | 1,066.34 |

On CPython 3.14, numeric Parquet buffer reads skip read-ahead for chunks
of 16 KiB or more. This avoids copying medium pages through the default
128 KiB buffer. All 12 layouts matched PyArrow across 65,535 int64 values.
Rates are medians of three runs with 30 alternating rounds each.

| Rows per group | 0240302 (million values/s) | Updated (million values/s) |
| ---: | ---: | ---: |
| 96 | 66.15 | 65.12 |
| 256 | 152.57 | 152.16 |
| 1,024 | 370.34 | 388.21 |
| 1,536 | 434.49 | 460.30 |
| 2,048 | 480.92 | 547.36 |
| 3,072 | 536.90 | 663.92 |
| 4,096 | 567.51 | 749.51 |
| 8,192 | 624.39 | 925.48 |
| 12,288 | 652.49 | 968.21 |
| 16,384 | 1,075.82 | 1,074.34 |
| 32,768 | 1,185.25 | 1,183.93 |
| 65,535 | 1,290.29 | 1,295.06 |

### Binary shard read overhead

On an Apple M5 Ultra with CPython 3.14, the reader now allocates a list
only for partial reads and clamps requested sizes with direct comparisons.
The table shows medians of three warm-cache runs of 30 alternating rounds.
The cursor returned 4,096 byte strings of 256 bytes from a 1 MiB file.
Parquet returned read-only buffers over 65,535 uncompressed int64 values
in one column. Higher rates are better.

| Operation | 5634c03 | Updated |
| --- | ---: | ---: |
| Cursor, million reads/s | 2.034 | 2.140 |
| Parquet, 96 rows/group, million values/s | 58.80 | 58.79 |
| Parquet, 256 rows/group, million values/s | 141.65 | 145.31 |
| Parquet, 1,024 rows/group, million values/s | 340.66 | 357.95 |
| Parquet, 2,048 rows/group, million values/s | 513.41 | 515.26 |
| Parquet, 4,096 rows/group, million values/s | 681.77 | 686.23 |
| Parquet, 8,192 rows/group, million values/s | 844.48 | 850.18 |
| Parquet, 32,768 rows/group, million values/s | 1,052.77 | 1,071.42 |
| Parquet, 65,535 rows/group, million values/s | 1,101.04 | 1,112.73 |

### Positional read loop

The cursor now handles partial reads directly. On an Apple M5 Ultra with
CPython 3.14, each rate below is the median of three warm-cache runs of
30 alternating rounds. Cursor reads returned 4,096 byte strings of 256
bytes from a 1 MiB file. Parquet returned read-only buffers over 65,535
uncompressed int64 values in one column. Higher rates are better.

| Operation | b30ec1d | Updated |
| --- | ---: | ---: |
| Cursor, million reads/s | 2.258 | 2.423 |
| Parquet, 96 rows/group, million values/s | 64.37 | 65.04 |
| Parquet, 256 rows/group, million values/s | 147.52 | 148.75 |
| Parquet, 1,024 rows/group, million values/s | 353.68 | 364.80 |
| Parquet, 2,048 rows/group, million values/s | 497.65 | 499.16 |
| Parquet, 4,096 rows/group, million values/s | 699.35 | 712.18 |
| Parquet, 8,192 rows/group, million values/s | 845.16 | 854.57 |
| Parquet, 32,768 rows/group, million values/s | 1,053.48 | 1,079.51 |
| Parquet, 65,535 rows/group, million values/s | 1,123.86 | 1,154.79 |

### Reading into byte buffers

The reader can fill contiguous one-dimensional unsigned byte views directly.
On an Apple M5 Ultra with CPython 3.14, each rate below is the median
of three warm-cache runs of 30 alternating rounds. The cursor filled a
256-byte bytearray 4,096 times from a 1 MiB file. Parquet returned read-only
buffers over 65,535 uncompressed int64 values in one column. Higher rates
are better. The 2,048-row control bypasses read-ahead.

| Operation | 36cc87f | Updated |
| --- | ---: | ---: |
| Cursor readinto, million reads/s | 1.579 | 1.652 |
| Parquet, 96 rows/group, million values/s | 64.54 | 65.41 |
| Parquet, 256 rows/group, million values/s | 146.82 | 148.84 |
| Parquet, 1,024 rows/group, million values/s | 359.51 | 362.36 |
| Parquet, 1,536 rows/group, million values/s | 408.26 | 427.34 |
| Parquet, 2,048 rows/group, million values/s | 520.04 | 521.16 |

### Parquet metadata checks

The reader indexes required integer fields directly. Each rate below
is the median of three warm-cache runs of 30 alternating rounds on an
Apple M5 Ultra with CPython 3.14. Parquet returned read-only buffers over
65,535 uncompressed int64 values in one column. Higher rates are better.

| Rows per group | 6913cea (million values/s) | Updated (million values/s) |
| ---: | ---: | ---: |
| 16 | 12.06 | 12.65 |
| 32 | 23.71 | 24.80 |
| 96 | 65.40 | 69.05 |
| 256 | 150.58 | 157.90 |
| 1,024 | 372.80 | 392.57 |
| 2,048 | 514.50 | 528.60 |
| 8,192 | 860.41 | 872.59 |

### Parquet chunk extent validation

The reader checks ordered local chunks as it visits the footer and sorts
extents only if a chunk starts before the preceding one ends. Each rate
is the median of three warm-cache runs of 30 alternating rounds on an
Apple M5 Ultra with CPython 3.14. Parquet returned read-only buffers over
65,535 uncompressed int64 values in one column. Higher rates are better.

| Rows per group | f03acff (million values/s) | Updated (million values/s) |
| ---: | ---: | ---: |
| 16 | 12.61 | 12.95 |
| 32 | 25.02 | 25.26 |
| 96 | 68.96 | 70.05 |
| 256 | 156.28 | 161.49 |
| 1,024 | 376.82 | 403.24 |
| 2,048 | 567.71 | 578.36 |
| 8,192 | 929.84 | 932.34 |

### Parquet row group validation

The reader keeps the row count and byte count it validates for each group.
Each rate is the median of six warm-cache runs of 30 alternating rounds
on an Apple M5 Ultra with CPython 3.14, with process order reversed for
three runs. Parquet returned read-only buffers over 65,535 uncompressed
int64 values in one column. Higher rates are better.

| Rows per group | 140e5d7 (million values/s) | Updated (million values/s) |
| ---: | ---: | ---: |
| 16 | 12.45 | 12.89 |
| 32 | 24.10 | 24.76 |
| 96 | 65.99 | 68.19 |
| 256 | 146.01 | 150.12 |
| 1,024 | 364.42 | 384.50 |
| 2,048 | 550.77 | 553.87 |
| 8,192 | 858.58 | 863.89 |

### Parquet column metadata validation

The reader reuses validated column sizes and value counts. Each rate
is the median of six warm-cache runs of 30 alternating rounds on an
Apple M5 Ultra with CPython 3.14. Process order reversed after three
runs. Parquet returned read-only buffers over 65,535 uncompressed int64
values in one column. Higher rates are better.

| Rows per group | e63af62 (million values/s) | Updated (million values/s) |
| ---: | ---: | ---: |
| 16 | 12.92 | 13.54 |
| 32 | 25.04 | 26.28 |
| 96 | 69.16 | 72.66 |
| 256 | 157.31 | 161.75 |
| 1,024 | 365.99 | 374.35 |
| 2,048 | 537.59 | 544.71 |
| 8,192 | 854.46 | 853.06 |

### Dense Parquet writes

The writer emits each uncompressed dense page header and definition levels
in one write. Rates below are medians of six warm-cache runs of eight
alternating rounds on an Apple M5 Ultra with CPython 3.14. Process order
reversed after three runs. Each save wrote 65,535 int64 values in one
column and both versions produced identical file hashes. Higher rates
are better.

| Rows per group | 8698103 (million values/s) | Updated (million values/s) |
| ---: | ---: | ---: |
| 16 | 5.32 | 5.42 |
| 96 | 18.77 | 19.09 |
| 256 | 28.35 | 28.29 |
| 1,024 | 38.47 | 38.50 |

### Compact integer field encoding

The writer encodes integer fields directly in the compact struct loop.
Rates below are medians of six warm-cache runs of eight alternating rounds
on an Apple M5 Ultra with CPython 3.14. Process order reversed after
three runs. Each save wrote 65,535 uncompressed int64 values in one column.
Both versions produced identical file hashes. Higher rates are better.

| Rows per group | 0c32d9b (million values/s) | Updated (million values/s) |
| ---: | ---: | ---: |
| 16 | 5.32 | 5.44 |
| 96 | 18.84 | 19.12 |
| 256 | 28.69 | 28.70 |
| 1,024 | 38.27 | 38.06 |

### Compact list and column path encoding

The writer emits short list headers and binary column path entries directly.
Rates below are medians of six warm-cache runs of eight alternating rounds
on an Apple M5 Ultra with CPython 3.14. Process order reversed after
three runs. Each save wrote 65,535 uncompressed int64 values in one column.
Both versions produced identical file hashes. Higher rates are better.

| Rows per group | 5eb612c (million values/s) | Updated (million values/s) |
| ---: | ---: | ---: |
| 16 | 5.45 | 5.58 |
| 96 | 18.95 | 19.11 |
| 256 | 28.22 | 28.54 |
| 1,024 | 37.71 | 38.05 |

## Attributions and citations 📚

DataShoal implements the Xet protocol for uploads to and downloads from the
Hugging Face Hub. Please credit Hugging Face’s Xet team when citing the protocol.

| Work | Authors / project | Reference |
| --- | --- | --- |
| DataShoal | ModelCloud.ai, [@qubitiium](https://x.com/qubitium), and DataShoal contributors | [Project](https://github.com/ModelCloud/DataShoal) |
| Xet | Hugging Face’s Xet team and contributors | [Protocol specification](https://huggingface.co/docs/xet/en/index) · [Reference implementation](https://github.com/huggingface/xet-core) |
| SafeTensors | SafeTensors contributors | [File format](https://github.com/safetensors/safetensors#format) · [Reference implementation](https://github.com/safetensors/safetensors) |

### Cite DataShoal, Xet and SafeTensors (BibTeX)

```bibtex
@misc{modelcloud_datashoal,
  author = {{ModelCloud.ai} and {@qubitiium} and {DataShoal contributors}},
  title  = {{DataShoal}},
  url    = {https://github.com/ModelCloud/DataShoal}
}

@misc{huggingface_xet_protocol,
  author = {{Hugging Face}},
  title  = {{Xet Protocol Specification}},
  url    = {https://huggingface.co/docs/xet/en/index}
}

@misc{safetensors_format,
  author = {{SafeTensors contributors}},
  title  = {{SafeTensors}},
  url    = {https://github.com/safetensors/safetensors}
}
```

## Used by

GPT-QModel uses DataShoal to streamline and accelerate data processing for LLM quantization. [Project](https://github.com/ModelCloud/GPTQModel)

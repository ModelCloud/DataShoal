<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors -->

<h1 align="center"><img src="https://raw.githubusercontent.com/ModelCloud/DataShoal/main/assets/datashoal.png" width="520" alt="DataShoal"></h1>

DataShoal loads calibration datasets and resolves or transfers model and dataset
artifacts with the Python standard library. The native API starts with
`load()`. By default it reads local paths and the shared Hugging Face cache
and makes **zero network requests**.

[Documentation wiki](https://github.com/ModelCloud/DataShoal/wiki) · [Installation and quickstart](https://github.com/ModelCloud/DataShoal/wiki/Installation-and-Quickstart) · [Loading reference](https://github.com/ModelCloud/DataShoal/wiki/Loading-Reference)

```python
from datashoal import DownloadConfig, load

model_dir = load("org/model", type="model")                    # cached snapshot
config = load("org/model", type="model", file="config.json")  # cached file
rows = load("org/corpus", type="dataset", split="train")       # iterable rows
local = load("train.jsonl.gz", type="dataset")
# Explicit network permission, still cache-first:
weights = load("org/model", type="model", file="model.safetensors", download=True)
# Refresh a cached model file from the provider.
config = load("org/model", type="model", file="config.json", download=DownloadConfig(force=True))
```

A whole repository resolves to a snapshot directory. An individual model file
resolves to a path. A supported dataset file opens as a row stream. For a
named split, DataShoal first checks the pinned snapshot for a complete,
unambiguous set of conventionally named Parquet, JSON, JSONL, CSV or text shards, then uses
cached Viewer pages. `download=True` and `download=DownloadConfig()` permit filling a cache miss.
Set `force=True` on the config to fetch fresh content even on a cache hit.
Omitting `download` keeps the load offline.
`HF_HUB_OFFLINE=1` takes precedence. A full snapshot cache hit requires the
Hub's `trees/<commit>.json` inventory and every listed file at its expected
size. In older caches without an inventory, individual completed files can
still be loaded by name. Specify a commit to select a different revision
from the cached branch ref.

## Parquet benchmarks

DataShoal read 10,000 nested chat records into Python dictionaries in **7.61 ms**. PyArrow took **8.09 ms** and Hugging Face Datasets took **13.76 ms** streaming the same Parquet shard. Reopening a prepared Datasets cache took **7.40 ms**, the fastest result for that workload.

| Workload | DataShoal | PyArrow | HF Datasets streaming | HF Datasets cached |
| --- | ---: | ---: | ---: | ---: |
| Read 10,000 nested chat rows | 7.61 ms | 8.09 ms | 13.76 ms | **7.40 ms** |
| Read only the text column from those rows | **3.03 ms** | 3.33 ms | 9.22 ms | 3.52 ms |
| Read 250,000 int32 IDs into Python rows | **8.54 ms** | 10.62 ms | 12.39 ms | 12.03 ms |
| Read those IDs into a contiguous NumPy array | **0.47 ms** | 0.87 ms | 2.04 ms | 2.05 ms |
| Write 10,000 chat rows to uncompressed Parquet | **7.22 ms** | 7.72 ms | — | — |

Times are medians of 51 runs in randomized order on an Apple M5 Ultra with CPython 3.12.14, DataShoal 0.1.0, PyArrow 26.0.1, Datasets 5.2.0 and NumPy 2.5.5. The JIT and local filesystem cache were warm. Each read includes opening the source and producing the indicated output. Datasets streaming reads Parquet in Arrow batches. Datasets cached reopens a prepared local Arrow cache, with initial cache preparation outside the timer. The benchmark checks output equality before timing. The write comparison uses identical Python rows, 1,000-row groups and uncompressed output for both writers.

To reproduce from a DataShoal checkout, run the following in a fresh CPython 3.12 environment. The comparison libraries are benchmark-only dependencies.

```sh
python -m pip install . 'pyarrow==26.0.1' 'datasets==5.2.0' 'numpy==2.5.5'
curl -fL https://huggingface.co/datasets/neuralmagic/calibration/resolve/fb6bc2f8c66543876fb31613f5872b9030220e15/llm.parquet -o llm.parquet
HF_HUB_OFFLINE=1 python benchmarks/parquet.py llm.parquet --runs 51
```

## Transfer model or dataset artifacts

```python
from datashoal import upload

commit = upload("checkpoint/", "org/model", type="model", message="Publish checkpoint")
```

`upload` accepts a regular file or directory and targets an existing Hub
repository. Supply a write token via `token=` or `HF_TOKEN`. Source directories
skip `.git`, `.cache`, and symlinked directories. The Hub preupload decision
selects ordinary Git metadata or Xet object storage. DataShoal reconstructs
Xet chunks directly from signed CAS ranges and checks the resulting SHA-256.
For writes it encodes content-defined chunks, registers xorbs and verification
shards, and submits one parent-checked Hub commit. Uploads use uncompressed
xorbs. On first codec use DataShoal builds its GIL-independent accelerator locally for
keyed BLAKE3, content-defined chunking, LZ4 and Parquet. Throughput on multi-GB model
uploads has not been benchmarked.

## Download from ModelScope

```python
from datashoal import load, modelscope

config = load("Qwen/Qwen2.5-0.5B", provider="modelscope", type="model",
              file="config.json", download=True)
license_path = modelscope.dataset_file_download(
    "tencent-community/CL-bench", "LICENSE.txt", local_files_only=False)
```

Use `provider="modelscope"` for a whole snapshot or a file. A supported dataset
shard opens as a row stream. The `datashoal.modelscope` namespace also provides
the path-returning `model_file_download`, `dataset_file_download`,
`snapshot_download`, and `dataset_snapshot_download` operations with
`revision`, `cache_dir`, `token`, and `local_files_only` options. They
default to cache-only access and the `master` revision. Transfers use
ModelScope's native API and `MODELSCOPE_API_TOKEN`. The current SDK's
`MODELSCOPE_CACHE/{models,datasets}/owner--name/snapshots/revision` layout
is shared. Individual SDK-cached files work offline. A whole-snapshot load
requires a DataShoal inventory to distinguish complete and partial snapshots.
An initial online load can populate the inventory and reuse matching local files.

## Calibrate from shards

```python
from pathlib import Path

from datashoal import read
from gptqmodel.quantization import CalibrationConfig

# Each JSON line is one row, e.g. {"text": "..."} or {"input_ids": [1, 2, 3]}.
train = read(*sorted(Path("calibration/train").glob("*.jsonl.gz")))
rows = train.sample(128, seed=42)
model.quantize(CalibrationConfig(dataset=rows, batch_size=1))
```

Here `model` is a loaded GPT-QModel model. For a quick run, `train.take(128)`
stops reading after the first 128 rows. Sampling scans every shard once, keeps
at most 128 selected rows in memory, and returns them in shuffled order.
The same seed and input order reproduce the sample. A smaller dataset returns
every row once.

## Read and transform

- `read(*paths)` opens shards on iteration, in the supplied order. Choose a
  split by passing its files. Each new pass reopens the files.
- `.jsonl` contains one JSON object per nonblank line. Nested fields such as
  `messages`, `input_ids`, and `attention_mask` retain their JSON structure.
- `.txt` produces one `{"text": line}` row per line, including empty lines.
  JSONL, text, and CSV support UTF-8 and gzip.
- `map(fn)` and `filter(fn)` return lazy datasets. `batches(size)` iterates
  lists of rows and includes the final partial batch.

```python
from datashoal import read

texts = (
    read("records.jsonl")
    .filter(lambda row: row["language"] == "en")
    .map(lambda row: {"text": row["body"]})
)
for batch in texts.batches(32):
    process(batch)
```

Use `Dataset(lambda: ...)` for a custom source that yields fresh rows on each
pass. Ordinary `for` loops work throughout.

## Local development

Install from this checkout with `python -m pip install .`. Run tests against
the source with `PYTHONPATH=src python -m unittest discover -s tests`.

## Hugging Face compatibility

Use the `hf_compat` namespace for Hugging Face–style loading and transforms.
`load_dataset(path, name=None, split=...)` returns an in-memory, indexable
dataset. Omitting `split` returns a mapping of split names to datasets.
For large datasets, `streaming=True` reads Viewer pages on demand.

```python
from datashoal import hf_compat

reviews = hf_compat.load_dataset("lhoestq/demo1", split="train", streaming=True, local_only=False)
calibration = list(reviews.map(lambda row: {"text": row["review"]}).take(128))
```

For a consumer that imports the HF names directly, enable the relevant shim
at application startup, before importing that consumer:

```python
from datashoal import hf_compat

hf_compat.install("datasets", "huggingface_hub")
from huggingface_hub import hf_hub_download
path = hf_hub_download("org/model", "config.json")  # cache only by default
```

The Hub shim exposes `hf_hub_download`, `snapshot_download`, and file-path
`upload_file`. Network fills require explicit `local_files_only=False`.
These are supported import surfaces for compatible consumers; applications
using other Hub services or submodules still need their own integration.

Indexable datasets support `len(ds)`, `ds[i]`, `ds["column"]`, column-oriented
slices, `column_names`, `select(indices)`, seeded `shuffle`, `filter`, and
`map`. A map merges the returned fields into each row. A batched map receives
and returns dictionaries of columns. Use `remove_columns` when replacing the
input schema, including when the transform changes the number of rows.
Transforms run in memory in a single process. Seeded shuffles are reproducible
within DataShoal and use Python's RNG.

```python
train = hf_compat.load_dataset("json", data_files={"train": "train.jsonl"}, split="train")
calibration = train.shuffle(seed=42).select(range(min(128, len(train))))
```

Local loaders accept JSON Lines (`"json"`), text and CSV shards. For rows
already in memory use `hf_compat.Dataset.from_list(rows)` or
`hf_compat.Dataset.from_dict(columns)`. For Hub sources the Viewer must
serve complete rows at the selected commit. Unavailable revisions, partial
results and truncated cells raise an error.

For bulk ingestion, download the original shards by filename and read locally.
`download` accepts any file format and returns its path. The local reader
supports JSONL, CSV with a header (values remain strings), and plain text.
Gzip works on Python 3.11+. Zstandard uses `compression.zstd` on Python
3.14+ builds that include it.

```python
from datashoal import download, read

path = download("lhoestq/demo1", "data/train.csv", revision="main")
reviews = read(path)
# After downloading, the same snapshot is available offline.
path = download("lhoestq/demo1", "data/train.csv", local_only=True)
```

### Cache layout and authentication

- **Original Hub files** use `$HF_HUB_CACHE/models--ORG--REPO/` or
  `$HF_HUB_CACHE/datasets--ORG--REPO/` with
  `refs/<revision>`, `blobs/<digest>` and `snapshots/<commit>/<filename>`.
  DataShoal verifies new downloads against the Git blob ID or LFS SHA-256
  before installing them. A snapshot downloaded by either client can be
  opened by the other.
- **Viewer pages** use the Hugging Face Datasets URL download cache at
  `$HF_DATASETS_CACHE/downloads/`, with SHA-256 URL filenames and JSON
  metadata sidecars. Page URLs include the commit, config, split and offset.
  These files contain JSON. Arrow tables prepared by `datasets.load_dataset`
  use a separate format and directory.
- Both roots default to `$HF_HOME/{hub,datasets}`. `HF_HOME` defaults to
  `$XDG_CACHE_HOME/huggingface` or `~/.cache/huggingface`.
  `HF_DATASETS_DOWNLOADED_DATASETS_PATH` can override the downloads directory.
- Pass `token=` or set `HF_TOKEN` for private or gated datasets. Use
  `local_only=True` or `HF_HUB_OFFLINE=1` to restrict reads to cached files
  or pages. Pin `revision` to a commit for reproducible runs.

### Calibration shards and split selection

`read()` accepts JSONL and JSON, including gzip-compressed C4 shards named
`.json.gz`. A JSON shard can contain one object per line or a top-level
array of objects. The reader decodes array records incrementally.

```python
from datashoal import hf_compat

rows = hf_compat.load_dataset("json", data_files={"train": ["a.json.gz", "b.jsonl"]},
                              split="train[:128]", streaming=True)
```

Integer prefixes stop after the requested rows. Percentage prefixes such as
`train[:10%]` materialize the split to determine its length. For explicit Hub
files, pass the repository ID and relative shard names. DataShoal pins the
revision and uses the shared cache, with network access gated by
`local_only=False`.

For local directories, specify a split and optionally a configuration name.
DataShoal finds ordered split shards and honors the file order in a saved HF
split's `state.json`. Saved, uncompressed Arrow IPC streams with text, binary,
integer or list fields can also be read directly. For a custom format, pass
`readers={".custom": read_custom_rows}` to `read()` or
`hf_compat.load_dataset()`. Each callback receives a local path and yields
row dictionaries. Each pass opens a fresh reader.

### Parquet

`read()`, `load(..., type="dataset")` and `hf_compat.load_dataset("parquet", ...)`
accept Parquet shards. Use `read_parquet` to read only selected top-level columns.

```python
from datashoal import read_parquet, write_parquet

write_parquet("train.parquet", [{"text": "hello", "input_ids": [42]}],
              schema={"text": "string", "input_ids": ["int32"]})
rows = read_parquet("train.parquet", columns=["input_ids"])
```

The writer requires an explicit schema. Fields can be nullable booleans,
int32/int64, float32/float64, binary, strings, lists or structs. Spell
booleans as `"bool"`, lists as `[element_type]`, and structs as field
dictionaries. It writes PLAIN data pages, groups 1,024 rows by default,
and atomically replaces the destination after writing the footer. Set
`row_group_size=` to tune memory usage and `compression="gzip"` to compress.

The reader supports V1 and V2 pages with PLAIN and dictionary values,
RLE booleans, nested lists and structs, and uncompressed, Snappy or gzip
pages. Zstandard pages require Python 3.14+ with `compression.zstd`.
Other encodings and logical types, including decimals and timestamps, can
raise an unsupported-format error. DataShoal implements the
[Apache Parquet format](https://parquet.apache.org/docs/file-format/) directly.
Use `read_parquet(path).collect()` for ordered, parallel materialization of an
entire shard. Iteration and `take(n)` stream a shard. For flat numeric columns
without null values, `read_parquet_buffers(path, column)` yields read-only
typed page buffers directly consumable by the Python buffer protocol.

### Local JIT compilation

The universal Python wheel and source distribution include the C sources.
Installing DataShoal and importing the package leave the compiler idle. The
first accelerated operation builds the extension using CPython's headers and
a C11 compiler (MSVC on Windows). Subsequent processes reuse the local build.
The cache is scoped by source, interpreter, ABI, architecture and compiler
configuration. Set `CC` to select a compiler or `DATASHOAL_JIT_CACHE` to set
a private cache directory. If compilation is unavailable, LogBar warns once
per process and decoding continues with the slower Python implementation.

## Releases

Publishing a GitHub Release builds, tests and uploads the wheel and source
distribution to PyPI. Set the Actions secret `PYPI_KEY` to the PyPI API token.
Manual workflow runs build artifacts by default and can opt into publishing.

## Free-threaded Python

DataShoal supports free-threaded CPython with `-X gil=0`. Separate passes
can run concurrently. Sharing one row or batch cursor distributes entries
across its consumers. Custom factories should provide a fresh iterable per
pass, and callbacks that share mutable state must synchronize it.
See the [project contract](AGENTS.md) and run
`python3.14t -X gil=0 -S tests/run_free_threaded.py` to verify a checkout.

## Attributions and citations 📚

DataShoal implements the Xet protocol for uploads to and downloads from the
Hugging Face Hub. Please credit Hugging Face’s Xet team when citing the protocol.

| Work | Authors / project | Reference |
| --- | --- | --- |
| DataShoal | ModelCloud.ai, [@qubitiium](https://x.com/qubitium), and DataShoal contributors | [Project](https://github.com/ModelCloud/DataShoal) |
| Xet | Hugging Face’s Xet team and contributors | [Protocol specification](https://huggingface.co/docs/xet/en/index) · [Reference implementation](https://github.com/huggingface/xet-core) |

### Cite DataShoal and the Xet protocol (BibTeX)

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
```

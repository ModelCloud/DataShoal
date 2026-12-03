# DataShoal

DataShoal streams local datasets as Python dictionaries. Use it to choose a
calibration sample before GPT-QModel tokenizes, pads, and packs the selected
rows. Python 3.11 or newer supplies the entire runtime and build toolchain.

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

## Hugging Face datasets

Read a named config and split through the Hugging Face Dataset Viewer. This
also works for Parquet-backed splits. DataShoal requests pages of up to 100
rows as iteration advances. Use `take` for a bounded request or `sample` to
sample across the whole split. The Viewer must serve complete rows at the
selected commit. Unavailable revisions, partial results and truncated cells
raise an error.

```python
from datashoal import hf_compat

reviews = hf_compat("lhoestq/demo1", config="default", split="train")
calibration = reviews.map(lambda row: {"text": row["review"]}).take(128)
```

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

- **Original Hub files** use `$HF_HUB_CACHE/datasets--ORG--REPO/` with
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

## Releases

Publishing a GitHub Release builds, tests and uploads the wheel and source
distribution to PyPI. Set the Actions secret `PYPI_KEY` to the PyPI API token.
Manual workflow runs build artifacts by default and can opt into publishing.

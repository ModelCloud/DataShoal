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
  Both formats support gzip and UTF-8.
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

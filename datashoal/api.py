# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Cache-first model artifacts and calibration datasets."""

import json
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import pcre

from . import hub, wire
from .dataset import _read
from .safetensors import _DEFAULT_LIMITS, TensorLimits, _load_archive, _save_archive


@dataclass(frozen=True, slots=True, kw_only=True)
class DownloadConfig:
    """Permit remote downloads and optionally refresh already cached content."""

    force: bool = False

    def __post_init__(self):
        if not isinstance(self.force, bool):
            raise TypeError("force must be a boolean")


def _snapshot_entries(snapshot, directories):
    root = snapshot.resolve()
    for name in directories:
        directory = snapshot / name
        if directory.is_dir() and directory.resolve().is_relative_to(root):
            for path in directory.iterdir():
                yield path.relative_to(snapshot), None


# datasets maps these filename and directory keywords to the canonical splits.
_SPLIT_KEYWORDS = {
    "train": ("train", "training"),
    "validation": ("validation", "valid", "dev", "val"),
    "test": ("test", "testing", "eval", "evaluation"),
}
# datasets keeps the split files whose extensions belong to the inferred builder.
_HF_FORMATS = {"json": "json", "jsonl": "json", "csv": "csv", "tsv": "csv",
               "parquet": "parquet", "arrow": "arrow", "txt": "text"}
# HF reads splits only from data/<split>-NNNNN-of-NNNNN* when any shard matches it.
_HF_SHARDED = pcre.compile(r"data/[^/]+-[0-9]{5}-of-[0-9]{5}[^/]*\.[^/]+")


def _hf_split_claims(split):
    """Return matchers for names datasets would assign to ``split`` by keyword."""
    keywords = "|".join(pcre.escape(keyword) for keyword in _SPLIT_KEYWORDS.get(split, (split,)))
    token = r"(?:.*[-._ 0-9])?(?:" + keywords + ")"
    return pcre.compile(token + r"[-._ 0-9].*"), pcre.compile(token + r"(?:[-._ 0-9].*)?")


def _hf_claims_other(entries, chosen, directories, snapshot, split, config, form, sharded, files_only):
    """Whether datasets would add files to the chosen split or read it from elsewhere.

    Another file of the same data format with the split keyword in its name, or
    a split-named directory, below the scanned directories joins or replaces
    the split in datasets. An HF sharded data/ layout takes precedence over
    keyword names.
    """
    if config == "default" and any(_HF_SHARDED.fullmatch(path.as_posix()) for path, _ in entries):
        return not sharded
    if sharded:
        return False
    file_claim, directory_claim = _hf_split_claims(split)
    for path, _ in entries:
        if path in chosen:
            continue
        base = next((parent for parent in path.parents if parent.as_posix() in directories), None)
        if base is None:
            continue
        parts = path.relative_to(base).parts
        # A tree inventory lists files; a snapshot scan also yields directories.
        if not files_only and (snapshot / path).is_dir() and not (snapshot / path).is_symlink():
            directories_below, name = parts, None
        else:
            directories_below, name = parts[:-1], parts[-1]
        if any(directory_claim.fullmatch(part) for part in directories_below):
            return True
        if (name is not None and file_claim.fullmatch(name)
                and any(_HF_FORMATS.get(suffix.lower()) == form for suffix in name.split(".")[1:])):
            return True
    return False


def _cached_split(repo, split, config, commit, token, force):
    """Recognize an unambiguous, conventional source split at one cached commit."""
    root = hub._repo_dir(repo)
    snapshot = root / "snapshots" / commit
    manifest = root / "trees" / f"{commit}.json"
    directories = {config, f"{config}/data", f"data/{config}"}
    if config == "default":
        directories.update({".", "data"})
    has_tree = manifest.is_file()
    if has_tree:
        tree = hub._cached_tree(root, commit)
        if tree is None:
            return None
        entries = [(Path(hub._relative(name)), meta) for name, meta in tree.items()]
    elif not force:
        # The shared HF snapshot can be partial. Only accept one conventional
        # layout with all the shard indices advertised by its filenames.
        hub._relative(config)
        entries = list(_snapshot_entries(snapshot, directories))
    else:
        return None

    groups = {}
    ignored = set()
    # Older datasets push_to_hub releases append each shard's 16-hex fingerprint,
    # as in train-00000-of-00002-0123456789abcdef.parquet; the HF sharded split
    # pattern ({split}-NNNNN-of-NNNNN*) reads those shards as the same split.
    pattern = pcre.compile(pcre.escape(split) + r"(?:-(\d+)-of-(\d+)(?:-[0-9a-f]{16})?)?"
                           r"\.(arrow|parquet|jsonl|json|csv|txt)(?:\.(gz|zst))?$")
    for path, meta in entries:
        match = pattern.fullmatch(path.name)
        if not match or path.parent.as_posix() not in directories:
            continue
        if match[3] in {"arrow", "parquet"} and match[4]:
            # Compressed Arrow and Parquet shards are not split sources.
            ignored.add(path)
            continue
        key = (path.parent, match[2], match[3], match[4])
        local = snapshot / path
        if not force and (not local.is_file() or (has_tree and local.stat().st_size != meta["size"])):
            return None
        groups.setdefault(key, []).append((int(match[1] or 0), local, meta))
    if len(groups) == 1:
        key, files = next(iter(groups.items()))
        files.sort()
        chosen = {path.relative_to(snapshot) for _, path, _ in files}
        sharded = (config == "default" and key[0].as_posix() == "data"
                   and all(_HF_SHARDED.fullmatch(name.as_posix()) for name in chosen))
        if (len(files) == int(key[1] or 1) and all(i == index for index, (i, _, _) in enumerate(files))
                and not _hf_claims_other(entries, chosen | ignored, directories, snapshot, split, config,
                                         _HF_FORMATS[key[2]], sharded, has_tree)):
            if force:
                for _, path, meta in files:
                    name = path.relative_to(snapshot).as_posix()
                    hub._snapshot_file(repo, "dataset", root, commit, name, meta, token, force=True)
            return _read(*(path for _, path, _ in files))
    return None


def _permission(download):
    if not isinstance(download, (bool, DownloadConfig)):
        raise TypeError("download must be a boolean or DownloadConfig")
    force = isinstance(download, DownloadConfig) and download.force
    allow = download is not False
    offline = hub._offline(not allow)
    return force, allow, offline


def _forced_offline(force, offline):
    if force and offline:
        raise PermissionError("HF_HUB_OFFLINE disables forced downloads")


def _locate(source, repo_type, file, revision, download, token, provider):
    """Resolve a local path or a cached (optionally downloaded) repository artifact."""
    force, allow, offline = _permission(download)
    if provider not in ("hf", "modelscope"):
        raise ValueError("provider must be hf or modelscope")
    if revision is None:
        revision = "master" if provider == "modelscope" else "main"
    local = Path(source).expanduser()
    if local.exists() or isinstance(source, Path):
        path = local / hub._relative(file) if file is not None else local
        if not path.exists():
            raise FileNotFoundError(path)
        return path.absolute()
    _forced_offline(force, offline)
    if provider == "modelscope":
        from . import modelscope
        return modelscope._artifact(source, repo_type, file, revision, token, not offline, force=force)
    return hub._artifact(source, repo_type, file, revision, token, allow, force=force)


def load(source, *, type, file=None, split=None, config="default", revision=None, download: bool | DownloadConfig = False, token=None, provider="hf", limits: TensorLimits | None = None):
    """Open a local path, a cached repository, an individual file, or a dataset split.

    Whole repositories and model files return paths. Dataset files, ordered lists of
    local dataset shards and named splits return repeatable row streams. SafeTensors
    files return an archive context manager. Pass True or a DownloadConfig to permit
    network access.
    """
    if type not in ("model", "dataset", "safetensors"):
        raise ValueError("type must be model, dataset or safetensors")
    if limits is not None:
        if type != "safetensors":
            raise ValueError("limits applies to SafeTensors archives")
        if not isinstance(limits, TensorLimits):
            raise TypeError("limits must be a TensorLimits instance")
    if split is not None and (file is not None or type != "dataset"):
        raise ValueError("split applies to a dataset and cannot be combined with file")
    if isinstance(source, (list, tuple)):
        if type != "dataset" or file is not None or split is not None:
            raise ValueError("a list of local shards applies to datasets without file or split")
        return _read(*source)
    repo_type = "model" if type == "safetensors" else type
    if split is not None:
        force, _, offline = _permission(download)
        if Path(source).expanduser().exists() or isinstance(source, Path):
            raise ValueError("choose a local split by supplying its shard path")
        if provider == "modelscope":
            raise ValueError("Select a ModelScope dataset shard by filename")
        if provider != "hf":
            raise ValueError("provider must be hf or modelscope")
        _forced_offline(force, offline)
        revision = revision or "main"
        root = hub._repo_dir(source)
        previous_ref = hub._ref_contents(root, revision) if force else None
        commit = hub._resolve_commit(source, revision, offline, token, force=force)
        cached = _cached_split(source, split, config, commit, token, force)
        if cached is not None:
            if force:
                hub._save_ref(root, revision, commit, previous=previous_ref)
            return cached
        return hub._split_rows(source, config, split, commit, token, offline,
                               force=force, refresh_revision=revision if force else None,
                               previous_ref=previous_ref)
    if type == "safetensors" and file is None and not (Path(source).expanduser().exists() or isinstance(source, Path)):
        raise ValueError("Select a SafeTensors repository shard with file=")
    path = _locate(source, repo_type, file, revision, download, token, provider)
    if type == "safetensors":
        if path.is_dir():
            raise ValueError("Select a SafeTensors shard by filename")
        return _load_archive(path, limits=_DEFAULT_LIMITS if limits is None else limits)
    return _read(path) if type == "dataset" and (path.is_file() or path.is_fifo()) else path


class Parquet:
    """Load and save Parquet shards."""

    @staticmethod
    def load(source, *, file=None, columns=None, revision=None, download: bool | DownloadConfig = False,
             token=None, provider="hf"):
        """Return a repeatable row stream, optionally projecting top-level columns."""
        from .parquet import _load
        return _load(_locate(source, "dataset", file, revision, download, token, provider), columns=columns)

    @staticmethod
    def load_buffers(source, column, *, file=None, revision=None, download: bool | DownloadConfig = False,
                     token=None, provider="hf"):
        """Yield typed, read-only page buffers of one flat numeric column without null values."""
        from .parquet import _load_buffers
        return _load_buffers(_locate(source, "dataset", file, revision, download, token, provider), column)

    @staticmethod
    def save(path, rows, *, schema, row_group_size=1024, compression="none"):
        """Atomically write row groups using an explicit mapping of names to types."""
        from .parquet import _save
        return _save(path, rows, schema=schema, row_group_size=row_group_size, compression=compression)


class ArrowIPC:
    """Load uncompressed Arrow IPC streams such as saved Hugging Face shards."""

    @staticmethod
    def load(source, *, file=None, columns=None, revision=None, download: bool | DownloadConfig = False,
             token=None, provider="hf"):
        """Return a repeatable row stream of text, binary, integer and list columns."""
        from .arrow import _load
        return _load(_locate(source, "dataset", file, revision, download, token, provider), columns=columns)

    @staticmethod
    def sample(paths, count, *, rng, columns=None):
        """Sample rows across ordered local shards in RNG order, decoding only the selected rows."""
        from .arrow import _sample
        return _sample(paths, count, rng=rng, columns=columns)


class _TorchRangeOperation:
    """Resolve optional PyTorch operations only when requested."""

    def __init__(self, name):
        self.name = name

    def __get__(self, instance, owner):
        if find_spec("torch") is None:
            raise AttributeError(f"{self.name} requires PyTorch")
        from . import torch_ranges
        return getattr(torch_ranges, self.name)


class SafeTensors:
    """Load and save tensor archives using DataShoal's cache and resource policies."""

    wire = wire
    TensorLimits = TensorLimits

    @staticmethod
    def load(source, *, file=None, revision=None, download: bool | DownloadConfig = False,
             token=None, provider="hf", limits: TensorLimits | None = None):
        """Return a context manager for one local or repository checkpoint shard."""
        return load(source, type="safetensors", file=file, revision=revision, download=download,
                    token=token, provider=provider, limits=limits)

    index = _TorchRangeOperation("CheckpointIndex")

    @staticmethod
    def save(path, tensors, *, metadata=None, limits=_DEFAULT_LIMITS, durable=False):
        """Atomically write named raw buffers or PyTorch tensors to a local archive."""
        return _save_archive(Path(path), tensors, metadata=metadata, limits=limits, durable=durable)

    @staticmethod
    def convert_pytorch_zip(src, dst, *, expected_keys=None, limits=_DEFAULT_LIMITS, durable=False):
        """Convert one dense torch.save ZIP shard and return its tensor byte counts."""
        from ._torch_zip import convert_pytorch_zip

        return convert_pytorch_zip(src, dst, expected_keys=expected_keys, limits=limits, durable=durable)

    @staticmethod
    def dumps(tensors, *, metadata=None, limits=_DEFAULT_LIMITS):
        """Encode a complete archive into owned bytes within the materialization budget."""
        return _save_archive(None, tensors, metadata=metadata, limits=limits)

    @staticmethod
    def loads(data, *, limits=_DEFAULT_LIMITS):
        """Open an archive from immutable bytes without temporary files."""
        if not isinstance(data, bytes):
            raise TypeError("data must be bytes")
        return _load_archive(data, limits=limits)


# The Hub accepts up to 256 files per preupload request.
_PREUPLOAD_BATCH_SIZE = 256


# Multiples of three preserve base64 groups between chunks.
_UPLOAD_CHUNK_SIZE = 3 * 65536

# Path components the Hub never accepts in a commit (huggingface_hub FORBIDDEN_FOLDERS).
_FORBIDDEN_UPLOAD_PARTS = frozenset({".git", ".cache"})


def _upload_destination(name):
    name = hub._relative(name)
    if not _FORBIDDEN_UPLOAD_PARTS.isdisjoint(name.split("/")):
        raise ValueError(f"Upload destination is under a forbidden .git or .cache folder: {name!r}")
    return name


def _write_regular_upload(output, reader, remote, size):
    import base64

    output.write(b'{"key":"file","value":{"path":' + json.dumps(remote).encode()
                 + b',"encoding":"base64","content":"')
    for remaining in range(size, 0, -_UPLOAD_CHUNK_SIZE):
        count = min(remaining, _UPLOAD_CHUNK_SIZE)
        block = reader.read(count)
        if len(block) != count:
            raise ValueError(f"Upload source changed while reading: {remote}")
        output.write(base64.b64encode(block))
    if reader.read(1):
        raise ValueError(f"Upload source changed while reading: {remote}")
    output.write(b'"}}\n')


def _open_upload_source(root, parts, item):
    """Open one upload source as a regular file without following a symlink.

    The walk only names files. A directory upload opens every component below the
    source root relative to its parent descriptor, so a file or directory swapped
    for a symlink after the walk is refused instead of read. A FIFO or device is
    refused without blocking.
    """
    import errno
    import os
    import stat

    nofollow = getattr(os, "O_NOFOLLOW", 0)
    cloexec = getattr(os, "O_CLOEXEC", 0)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0) | cloexec | nofollow
    try:
        if parts and nofollow and os.open in os.supports_dir_fd:
            directory_flags = os.O_RDONLY | os.O_DIRECTORY | nofollow | cloexec
            directory = os.open(root, directory_flags)
            try:
                for part in parts[:-1]:
                    child = os.open(part, directory_flags, dir_fd=directory)
                    os.close(directory)
                    directory = child
                descriptor = os.open(parts[-1], flags, dir_fd=directory)
            finally:
                os.close(directory)
        else:
            descriptor = os.open(item, flags)
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.EMLINK, errno.ENOTDIR):
            raise ValueError(f"Expected a regular file: {item}") from error
        raise
    try:
        status = os.fstat(descriptor)
        # Without O_NOFOLLOW the open may have followed a final symlink; the
        # opened file must then still be the entry the path names itself.
        if not stat.S_ISREG(status.st_mode) or (not nofollow and not os.path.samestat(status, os.lstat(item))):
            raise ValueError(f"Expected a regular file: {item}")
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


def upload(source, repo, *, type, file=None, revision=None, message="Upload with DataShoal", token=None):
    """Upload a file or directory into an existing repository in one Hub commit."""
    import base64
    import hashlib
    import os
    from collections import OrderedDict
    from tempfile import TemporaryFile
    from urllib.parse import quote

    from ._xet_upload import store
    from .xet import _request, _Session

    revision = "main" if revision is None else revision

    hub._repo_key(repo, type)
    hub._relative(revision)
    if hub._offline(False):
        raise PermissionError("HF_HUB_OFFLINE disables uploads")
    token = hub._read_token(token)
    if not token:
        raise ValueError("Uploading requires a Hub write token")
    if file is not None:
        _upload_destination(file)
    path = Path(source)
    if path.is_symlink():
        raise ValueError("Upload requires an explicit regular file or directory")
    if path.is_dir():
        def raise_walk_error(error):
            raise error

        files = []
        for directory, dirs, names in os.walk(path, onerror=raise_walk_error):
            dirs[:] = sorted(d for d in dirs if d not in _FORBIDDEN_UPLOAD_PARTS and not (Path(directory) / d).is_symlink())
            # A worktree or submodule checkout has a .git file that names a local path.
            for name in sorted(n for n in names if n not in _FORBIDDEN_UPLOAD_PARTS):
                item = Path(directory) / name
                if item.is_symlink() or not item.is_file():
                    raise ValueError(f"Expected a regular file: {item}")
                relative = item.relative_to(path)
                remote = _upload_destination(f"{file}/{relative.as_posix()}" if file else relative.as_posix())
                files.append((item, relative.parts, remote))
    elif path.is_file():
        files = [(path, (), _upload_destination(file or path.name))]
    else:
        raise FileNotFoundError(path)
    if not files:
        raise ValueError("Upload source is empty")
    info = hub._info(repo, revision, token, blobs=True, kind=type)
    parent = info["sha"]
    parent_lfs = {
        entry["rfilename"]: (entry["size"], entry["lfs"]["sha256"])
        for entry in info.get("siblings", ()) if entry.get("lfs")
    }
    base = f"{hub._HUB}/api/{type}s/{quote(repo)}"
    ref = quote(revision, safe="")
    session = _Session(repo, type, revision, "write", token)
    recent_xorbs = OrderedDict()
    header = {"key": "header", "value": {"summary": message, "description": "", "parentCommit": parent}}
    with TemporaryFile() as body:
        body.write(json.dumps(header).encode() + b"\n")
        header_end = body.tell()
        skipped_unchanged = False
        for start in range(0, len(files), _PREUPLOAD_BATCH_SIZE):
            batch = files[start : start + _PREUPLOAD_BATCH_SIZE]
            entries = []
            identities = {}
            for item, parts, remote in batch:
                with _open_upload_source(path, parts, item) as reader:
                    stat = os.fstat(reader.fileno())
                    identities[remote] = hub._file_identity(stat)
                    sample = base64.b64encode(reader.read(512)).decode("ascii")
                    entries.append({"path": remote, "sample": sample, "size": stat.st_size})
            query = {"files": entries}
            with _request(f"{base}/preupload/{ref}", token=token, body=json.dumps(query).encode(),
                          headers={"Content-Type": "application/json"}) as response:
                returned = json.load(response)["files"]
            if not isinstance(returned, list) or len(returned) != len(batch):
                raise ValueError("Expected one Hub preupload decision per file")
            decisions = {}
            for decision in returned:
                remote = decision.get("path") if isinstance(decision, dict) else None
                if not isinstance(remote, str) or remote not in identities or remote in decisions:
                    raise ValueError("Unexpected path in Hub preupload response")
                decisions[remote] = decision

            for item, parts, remote in batch:
                decision = decisions[remote]
                if decision.get("shouldIgnore"):
                    continue
                with _open_upload_source(path, parts, item) as reader:
                    stat = os.fstat(reader.fileno())
                    if hub._file_identity(stat) != identities[remote]:
                        raise ValueError(f"Upload source changed after preupload: {item}")
                    if decision["uploadMode"] == "regular" or stat.st_size == 0:
                        _write_regular_upload(body, reader, remote, stat.st_size)
                    elif decision["uploadMode"] == "lfs":
                        oid = decision.get("oid")
                        # The branch can move between reading its parent and preupload.
                        # Omit an operation only when the commit's parent has those bytes.
                        if oid is not None and parent_lfs.get(remote) == (stat.st_size, oid):
                            digest = hashlib.file_digest(reader, "sha256").hexdigest()
                            if hub._file_identity(os.fstat(reader.fileno())) != identities[remote]:
                                raise ValueError(f"Upload source changed while reading: {item}")
                            if digest == oid:
                                skipped_unchanged = True
                                continue
                            reader.seek(0)
                        digest, count = store(reader, session, recent=recent_xorbs)
                        op = {"key": "lfsFile",
                              "value": {"path": remote, "algo": "sha256", "oid": digest, "size": count}}
                        body.write(json.dumps(op).encode() + b"\n")
                    else:
                        raise ValueError("Unknown Hub upload mode")
                    if hub._file_identity(os.fstat(reader.fileno())) != identities[remote]:
                        raise ValueError(f"Upload source changed while reading: {item}")
        length = body.tell()
        if length == header_end:
            if skipped_unchanged:
                return parent
            raise ValueError("All files were ignored by the Hub")
        body.seek(0)
        with _request(f"{base}/commit/{ref}", token=token, body=body,
                      headers={"Content-Type": "application/x-ndjson", "Content-Length": str(length)}) as response:
            return json.load(response)["commitOid"]

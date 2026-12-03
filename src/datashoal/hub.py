"""Hugging Face dataset files and split rows, using the shared HF caches."""

import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .dataset import Dataset

_HUB = "https://huggingface.co"
_VIEWER = "https://datasets-server.huggingface.co"
_SHA = re.compile(r"[0-9a-f]{40}")


def _home():
    default = Path(os.getenv("XDG_CACHE_HOME", "~/.cache")) / "huggingface"
    return Path(os.getenv("HF_HOME", default)).expanduser()


def _repo_dir(repo):
    parts = repo.split("/")
    if len(parts) > 2 or any(
        not re.fullmatch(r"[\w.-]+", part) or ".." in part or "--" in part or part.startswith(".")
        for part in parts
    ):
        raise ValueError(f"Invalid dataset repo ID: {repo!r}")
    return Path(os.getenv("HF_HUB_CACHE", _home() / "hub")).expanduser() / ("datasets--" + "--".join(parts))


def _relative(name):
    if not name or "\\" in name or ":" in name or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError(f"Expected a relative Hub path: {name!r}")
    return name


def _offline(local_only):
    return local_only or os.getenv("HF_HUB_OFFLINE", "").upper() in {"1", "YES", "TRUE", "ON"}


def _open(url, token):
    request = Request(url)
    token = token or os.getenv("HF_TOKEN")
    if token:
        # Redirects to storage/CDN origins carry their own signed URLs.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urlopen(request, timeout=60)


@contextmanager
def _atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            yield tmp
            tmp.close()
            os.replace(temporary, path)
        finally:
            tmp.close()
            temporary.unlink(missing_ok=True)


def _write(path, data):
    with _atomic(path) as tmp:
        tmp.write(data)


def _cached_commit(root, revision):
    if _SHA.fullmatch(revision):
        return revision
    ref = root / "refs" / revision
    if not ref.is_file():
        raise FileNotFoundError(f"No cached revision {revision!r} in {root}")
    commit = ref.read_text().strip()
    if not _SHA.fullmatch(commit):
        raise ValueError(f"Invalid commit in {ref}")
    return commit


def _info(repo, revision, token, blobs=False):
    url = f"{_HUB}/api/datasets/{quote(repo)}/revision/{quote(revision, safe='')}"
    with _open(url + ("?blobs=true" if blobs else ""), token) as response:
        info = json.load(response)
    if not _SHA.fullmatch(info["sha"]) or (_SHA.fullmatch(revision) and info["sha"] != revision):
        raise ValueError("Hub returned an unexpected dataset commit")
    return info


def _save_ref(root, revision, commit):
    if revision != commit:
        _write(root / "refs" / revision, commit.encode("ascii"))


def download(repo: str, filename: str, *, revision: str = "main", local_only: bool = False,
             token: str | None = None) -> Path:
    """Return a Hub dataset file in its commit-pinned snapshot, in its original format."""
    root = _repo_dir(repo)
    _relative(filename)
    _relative(revision)
    offline = _offline(local_only)
    if offline or _SHA.fullmatch(revision):
        commit = _cached_commit(root, revision)
        snapshot = root / "snapshots" / commit / filename
        if snapshot.is_file():
            return snapshot
        if offline:
            raise FileNotFoundError(f"Missing cached dataset file: {snapshot}")

    info = _info(repo, revision, token, blobs=True)
    commit = info["sha"]
    entry = next((item for item in info["siblings"] if item["rfilename"] == filename), None)
    if entry is None:
        raise FileNotFoundError(f"{repo}@{commit} has no file {filename!r}")
    snapshot = root / "snapshots" / commit / filename
    if not snapshot.is_file():
        lfs = entry.get("lfs")
        digest = lfs["sha256"] if lfs else entry["blobId"]
        if not re.fullmatch(r"[0-9a-f]{64}" if lfs else r"[0-9a-f]{40}", digest):
            raise ValueError("Invalid blob digest in Hub metadata")
        blob = root / "blobs" / digest
        if not blob.is_file():
            size = entry["size"]
            checksum = hashlib.sha256() if lfs else hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
            url = f"{_HUB}/datasets/{quote(repo)}/resolve/{commit}/{quote(filename)}"
            with _open(url, token) as response, _atomic(blob) as tmp:
                while chunk := response.read(1024 * 1024):
                    checksum.update(chunk)
                    tmp.write(chunk)
                if tmp.tell() != size or checksum.hexdigest() != digest:
                    raise ValueError(f"Downloaded bytes do not match {repo}@{commit}/{filename}")
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        try:
            snapshot.symlink_to(os.path.relpath(blob, snapshot.parent))
        except FileExistsError:
            if not snapshot.is_file():
                raise
    _save_ref(root, revision, commit)
    return snapshot


def _viewer(repo, endpoint, params, commit, token, offline, validate):
    query = urlencode(dict(dataset=repo, **params, revision=commit))
    url = f"{_VIEWER}/{endpoint}?{query}"
    cache = Path(os.getenv("HF_DATASETS_CACHE", _home() / "datasets")).expanduser()
    directory = Path(os.getenv("HF_DATASETS_DOWNLOADED_DATASETS_PATH", cache / "downloads")).expanduser()
    path = directory / hashlib.sha256(url.encode()).hexdigest()
    if path.is_file():
        result = json.loads(path.read_bytes())
        validate(result)
        return result
    if offline:
        raise FileNotFoundError(f"Missing cached Viewer response for {url}")
    with _open(url, token) as response:
        if response.headers.get("X-Revision") != commit:
            raise ValueError(f"Dataset Viewer cannot serve {repo}@{commit}; download the source file instead")
        raw = response.read()
    page = json.loads(raw)
    validate(page)
    _write(path.with_suffix(".json"), json.dumps({"url": url, "etag": None}).encode())
    _write(path, raw)
    return page


def _validate_page(page, offset):
    rows = page["rows"]
    if page.get("partial") or any(item.get("truncated_cells") for item in rows):
        raise ValueError("Dataset Viewer returned partial data; download the source file instead")
    total = page["num_rows_total"]
    if total < offset + len(rows) or (not rows and offset < total):
        raise ValueError("Inconsistent Dataset Viewer page length")
    for index, item in enumerate(rows, offset):
        if item["row_idx"] != index or not isinstance(item["row"], dict):
            raise ValueError("Invalid Dataset Viewer row")


def _resolve_commit(repo, revision, offline, token):
    root = _repo_dir(repo)
    _relative(revision)
    if offline or _SHA.fullmatch(revision):
        return _cached_commit(root, revision)
    commit = _info(repo, revision, token)["sha"]
    _save_ref(root, revision, commit)
    return commit


def _splits(repo, config, commit, token, offline):
    def validate(response):
        if not response["splits"] or any(
            entry["config"] != config or entry["dataset"] != repo or not entry["split"]
            for entry in response["splits"]
        ):
            raise ValueError(f"Invalid split listing for {repo}/{config}")

    response = _viewer(repo, "splits", {"config": config}, commit, token, offline, validate)
    return [entry["split"] for entry in response["splits"]]


def _split_rows(repo, config, split, commit, token, offline):
    def rows():
        offset = 0
        while True:
            params = dict(config=config, split=split, offset=offset, length=100)
            page = _viewer(repo, "rows", params, commit, token, offline, lambda p: _validate_page(p, offset))
            for item in page["rows"]:
                yield item["row"]
            offset += len(page["rows"])
            if offset == page["num_rows_total"]:
                return

    return Dataset(rows)

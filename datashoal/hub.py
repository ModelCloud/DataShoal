# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Hugging Face dataset files and split rows, using the shared HF caches."""

import errno
import hashlib
import json
import os
import secrets
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import pcre

from ._file_lock import file_lock
from .dataset import Dataset

_HUB = "https://huggingface.co"
_VIEWER = "https://datasets-server.huggingface.co"
_SHA = pcre.compile(r"[0-9a-f]{40}")
_ANY_REF = object()


def _expand(path):
    # huggingface_hub expands "~" and then environment variables in its cache paths.
    return Path(os.path.expandvars(os.path.expanduser(path)))


def _home():
    default = os.path.join(os.getenv("XDG_CACHE_HOME", "~/.cache"), "huggingface")
    return _expand(os.getenv("HF_HOME", default))


def _repo_key(repo, kind="dataset"):
    if kind not in ("model", "dataset"):
        raise ValueError("type must be model or dataset")
    parts = repo.split("/")
    if len(parts) > 2 or any(
        not pcre.fullmatch(r"[\w.-]+", part) or ".." in part or "--" in part or part.startswith(".")
        for part in parts
    ):
        raise ValueError(f"Invalid dataset repo ID: {repo!r}")
    return kind + "s--" + "--".join(parts)


def _repo_dir(repo, kind="dataset"):
    key = _repo_key(repo, kind)
    cache = os.getenv("HF_HUB_CACHE")
    return (_expand(cache) if cache else _home() / "hub") / key


def _relative(name):
    if not name or "\\" in name or ":" in name or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError(f"Expected a relative Hub path: {name!r}")
    return name


def _env_true(*names):
    """Read a huggingface_hub boolean setting from the first non-empty variable."""
    setting = next((value for name in names if (value := os.getenv(name))), "")
    return setting.upper() in {"1", "YES", "TRUE", "ON"}


def _offline(local_only):
    if type(local_only) is not bool:
        raise TypeError("local_only must be a boolean")
    # huggingface_hub falls back to TRANSFORMERS_OFFLINE when HF_HUB_OFFLINE is unset or empty.
    return local_only or _env_true("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def _datasets_offline(local_only):
    """Offline mode for datasets-style loads.

    datasets also stays offline when ``HF_DATASETS_OFFLINE`` is true. Its false
    value cannot re-enable downloads that huggingface_hub keeps offline.
    """
    return _offline(local_only) or _env_true("HF_DATASETS_OFFLINE")


def _clean_token(token):
    return token.replace("\r", "").replace("\n", "").strip() or None


def _configured_token():
    """Return the token huggingface_hub would use: ``HF_TOKEN``, then the stored login."""
    if configured := _clean_token(os.getenv("HF_TOKEN") or ""):
        return configured
    # `hf auth login` stores the token at HF_TOKEN_PATH, by default $HF_HOME/token.
    path = _expand(os.getenv("HF_TOKEN_PATH") or _home() / "token")
    try:
        return _clean_token(path.read_text())
    except FileNotFoundError:
        return None


def _read_token(token):
    """Resolve an HF-style ``token`` argument to the credential to send.

    ``False`` requests anonymous access, ``None`` uses ``HF_TOKEN`` or the stored
    login when present, ``True`` requires one of them and a string is sent as given.
    As in huggingface_hub, ``HF_HUB_DISABLE_IMPLICIT_TOKEN`` makes ``None`` anonymous.
    """
    if token is False:
        return None
    if token is not None and token is not True and not isinstance(token, str):
        raise TypeError("token must be a string, True, False or None")
    if isinstance(token, str) and token:
        return token
    if token is not True and _env_true("HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        return None
    configured = _configured_token()
    if token is True and not configured:
        raise ValueError("token=True requires the HF_TOKEN environment variable or a stored `hf auth login` token")
    return configured


def _origin(url):
    address = urlsplit(url)
    scheme = address.scheme.lower()
    return scheme, address.hostname, address.port or {"http": 80, "https": 443}.get(scheme)


class _SameOriginRedirect(HTTPRedirectHandler):
    """Keep the Hub credential on same-origin redirects only.

    The Hub answers a renamed repository with a relative redirect to its new
    name, which still needs the credential. Redirects to storage/CDN origins
    carry their own signed URLs and never receive it. Once a chain leaves the
    origin, later hops do not regain the credential.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        credential = req.unredirected_hdrs.get("Authorization")
        if redirected is not None and credential and _origin(redirected.full_url) == _origin(req.full_url):
            redirected.add_unredirected_header("Authorization", credential)
        return redirected


_OPENER = build_opener(_SameOriginRedirect)


def _open(url, token):
    request = Request(url)
    token = _read_token(token)
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return _OPENER.open(request, timeout=60)


def _file_identity(stat):
    """Identify a filesystem object across stat() and fstat().

    Windows reports metadata change time, which can move when access time is
    refreshed during a read. The file ID and write time already identify content.
    """
    identity = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
    return identity if os.name == "nt" else identity + (stat.st_ctime_ns,)


_REPLACE_ATTEMPTS = 20


def _replace(temporary, path):
    """Publish a finished temporary file, retrying transient Windows sharing errors.

    Windows refuses to replace a file while another thread has it open, so concurrent
    cache readers can briefly block publication even though every write is complete.
    """
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if os.name != "nt" or attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(min(0.005 * 2**attempt, 0.1))


_TEMPORARY_FLAGS = (os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
                    | getattr(os, "O_NOINHERIT", 0) | getattr(os, "O_CLOEXEC", 0))


def _create_temporary(directory):
    """Create a unique file whose mode follows the process umask and default ACLs.

    ``tempfile`` creates owner-only files. Publishing one by rename would make
    shared cache entries and saved files unreadable to the group and other HF
    clients, so request the ordinary ``0o666`` creation mode instead.
    """
    while True:
        temporary = directory / f"tmp{secrets.token_hex(8)}"
        try:
            return temporary, os.open(temporary, _TEMPORARY_FLAGS, 0o666)
        except FileExistsError:
            continue


def _make_temporary_directory(directory):
    """Create a unique staging directory whose mode follows the process umask."""
    while True:
        temporary = directory / f"tmp{secrets.token_hex(8)}"
        try:
            temporary.mkdir(mode=0o777)
            return temporary
        except FileExistsError:
            continue


@contextmanager
def _atomic(path):
    path = path.absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary, fd = _create_temporary(path.parent)
    try:
        tmp = open(fd, "w+b")
    except BaseException:
        os.close(fd)
        temporary.unlink(missing_ok=True)
        raise
    with tmp:
        try:
            yield tmp
            tmp.close()
            _replace(temporary, path)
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


# Parsed tree manifests, keyed by path and file identity. Loading every shard of a
# large repository looks each one up in the same manifest, so re-parsing it per
# lookup made the loop quadratic. Callers must treat returned trees as read-only.
_TREE_CACHE_SIZE = 4
_TREES = OrderedDict()
_TREES_LOCK = Lock()


def _cached_tree(root, commit):
    """Return the file inventory recorded for ``commit``, or None when absent or unknown."""
    listing = root / "trees" / f"{commit}.json"
    if not listing.is_file():
        return None
    try:
        handle = listing.open("rb")
    except FileNotFoundError:
        return None
    with handle:
        key = os.fspath(listing.absolute()), _file_identity(os.fstat(handle.fileno()))
        with _TREES_LOCK:
            if key in _TREES:
                _TREES.move_to_end(key)
                return _TREES[key]
        manifest = json.loads(handle.read())
        # Cache only bytes read from the object the key identifies.
        unchanged = _file_identity(os.fstat(handle.fileno())) == key[1]
    tree = manifest["files"] if manifest.get("format_version") == 1 else None
    if unchanged:
        with _TREES_LOCK:
            _TREES[key] = tree
            _TREES.move_to_end(key)
            while len(_TREES) > _TREE_CACHE_SIZE:
                _TREES.popitem(last=False)
    return tree


def _info(repo, revision, token, blobs=False, kind="dataset"):
    url = f"{_HUB}/api/{kind}s/{quote(repo)}/revision/{quote(revision, safe='')}"
    with _open(url + ("?blobs=true" if blobs else ""), token) as response:
        info = json.load(response)
    if not _SHA.fullmatch(info["sha"]) or (_SHA.fullmatch(revision) and info["sha"] != revision):
        raise ValueError("Hub returned an unexpected dataset commit")
    return info


def _ref_contents(root, revision):
    try:
        return (root / "refs" / _relative(revision)).read_bytes()
    except FileNotFoundError:
        return None


def _save_ref(root, revision, commit, *, previous=_ANY_REF):
    if revision == commit:
        return
    locks = root / ".datashoal-ref-locks"
    locks.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(revision.encode()).hexdigest()
    with file_lock(locks / key):
        # Another refresh may finish while the original request is in flight.
        if previous is _ANY_REF or _ref_contents(root, revision) == previous:
            _write(root / "refs" / revision, commit.encode("ascii"))


def _blob_checksum(size, lfs):
    if lfs:
        return hashlib.sha256()
    return hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)


def _try_symlink(path, target):
    try:
        path.symlink_to(target)
    except (NotImplementedError, PermissionError):
        return False
    except OSError as error:
        if (error.errno not in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP)
                and getattr(error, "winerror", None) not in (50, 1314)):
            raise
        return False
    return True


class _CachedBlobMismatch(ValueError):
    """A regular snapshot copy could not verify its cached source."""


def _publish_snapshot(snapshot, blob, size, lfs, *, force):
    target = os.path.relpath(blob, snapshot.parent)
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    try:
        if _try_symlink(snapshot, target):
            return
    except FileExistsError:
        if force and not (snapshot.is_file() and snapshot.samefile(blob)):
            with TemporaryDirectory(dir=snapshot.parent) as tmp:
                link = Path(tmp) / "link"
                if _try_symlink(link, target):
                    _replace(link, snapshot)
                    return
        else:
            if not snapshot.is_file() or snapshot.stat().st_size != size:
                raise ValueError(f"Conflicting cache entry at {snapshot}")
            return

    checksum = _blob_checksum(size, lfs)
    with blob.open("rb") as source, _atomic(snapshot) as output:
        remaining = size
        while remaining and (chunk := source.read(min(remaining, 1 << 20))):
            output.write(chunk)
            checksum.update(chunk)
            remaining -= len(chunk)
        if remaining or source.read(1) or checksum.hexdigest() != blob.name:
            raise _CachedBlobMismatch(f"Cached bytes do not match {blob}")


def _snapshot_file(repo, kind, root, commit, filename, entry, token, *, force=False):
    snapshot = root / "snapshots" / commit / filename
    size = entry["size"]
    if not force and snapshot.is_file() and snapshot.stat().st_size == size:
        return snapshot
    digest = entry.get("lfs_sha256") or entry["blob_id"]
    lfs = "lfs_sha256" in entry
    if not pcre.fullmatch(r"[0-9a-f]{64}" if lfs else r"[0-9a-f]{40}", digest):
        raise ValueError("Invalid blob digest in Hub metadata")
    blob = root / "blobs" / digest

    def download_blob():
        with _atomic(blob) as tmp:
            checksum = _blob_checksum(size, lfs)
            if lfs:
                from .xet import reconstruct
                chunks = reconstruct(repo, kind, commit, filename, size, entry.get("xet_hash"), token)
            else:
                prefix = "datasets/" if kind == "dataset" else ""
                url = f"{_HUB}/{prefix}{quote(repo)}/resolve/{commit}/{quote(filename)}"
                def git_chunks():
                    # Read at most one byte past the declared size so an oversized
                    # response is rejected before it can fill the disk.
                    remaining = size + 1
                    with _open(url, token) as response:
                        while remaining and (chunk := response.read(min(remaining, 1024 * 1024))):
                            remaining -= len(chunk)
                            yield chunk
                chunks = git_chunks()
            # Close the source on every exit, so a rejected or failed write does not
            # leave the Hub response or the Xet window open in the suspended generator
            # for as long as the caller keeps the exception and its frames.
            try:
                for chunk in chunks:
                    if len(chunk) > size - tmp.tell():
                        raise ValueError(f"Downloaded bytes do not match {repo}@{commit}/{filename}")
                    tmp.write(chunk)
                    checksum.update(chunk)
            finally:
                if close := getattr(chunks, "close", None):
                    close()
            if tmp.tell() != size or checksum.hexdigest() != digest:
                raise ValueError(f"Downloaded bytes do not match {repo}@{commit}/{filename}")
    reused_blob = not force and blob.is_file() and blob.stat().st_size == size
    if not reused_blob:
        download_blob()
    try:
        _publish_snapshot(snapshot, blob, size, lfs, force=force)
    except _CachedBlobMismatch:
        if not reused_blob:
            raise
        download_blob()
        _publish_snapshot(snapshot, blob, size, lfs, force=force)
    return snapshot


def _artifact(repo, kind, filename, revision, token, allow_download, *, force=False):
    if type(allow_download) is not bool:
        raise TypeError("download must be a boolean")
    root = _repo_dir(repo, kind)
    _relative(revision)
    if filename is not None:
        _relative(filename)
    offline = _offline(not allow_download)
    try:
        commit = None if force else _cached_commit(root, revision)
    except FileNotFoundError:
        if offline:
            raise
        commit = None
    tree = None
    if commit:
        snap = root / "snapshots" / commit
        tree = _cached_tree(root, commit)
        if filename is not None and (snap / filename).is_file():
            if tree is None or (filename in tree and (snap / filename).stat().st_size == tree[filename]["size"]):
                return snap / filename
        if filename is None and tree is not None and snap.is_dir() and all(
            (snap / _relative(f)).is_file() and (snap / f).stat().st_size == e["size"] for f, e in tree.items()
        ):
            return snap
    if offline:
        raise FileNotFoundError(f"No complete cached {kind} {repo}@{revision} for {filename or 'whole snapshot'}")
    # The branch ref is republished only for a commit resolved by this request, and
    # only if no other client moved it while the metadata and bytes were in flight.
    previous = _ANY_REF
    if tree is None or (not _SHA.fullmatch(revision) and filename is not None and filename not in tree):
        previous = _ref_contents(root, revision)
        info = _info(repo, revision, token, blobs=True, kind=kind)
        commit = info["sha"]
        tree = {}
        for item in info["siblings"]:
            path = _relative(item["rfilename"])
            if type(item["size"]) is not int or item["size"] < 0:
                raise ValueError(f"Invalid file size in Hub metadata for {path}")
            entry = {"blob_id": item["blobId"], "size": item["size"]}
            if item.get("lfs"):
                entry.update(lfs_sha256=item["lfs"]["sha256"], lfs_size=item["size"])
            if item.get("xetHash"):
                entry["xet_hash"] = item["xetHash"]
            tree[path] = entry
        _write(root / "trees" / f"{commit}.json", json.dumps({"format_version": 1, "files": tree}).encode())
    if filename is not None and filename not in tree:
        raise FileNotFoundError(f"{repo}@{commit} has no {filename!r}")
    snap = root / "snapshots" / commit
    for path in ([filename] if filename is not None else tree):
        _snapshot_file(repo, kind, root, commit, _relative(path), tree[path], token, force=force)
    snap.mkdir(parents=True, exist_ok=True)
    if previous is not _ANY_REF:
        _save_ref(root, revision, commit, previous=previous)
    return snap / filename if filename is not None else snap


def _viewer(repo, endpoint, params, commit, token, offline, validate, *, force=False):
    query = urlencode(dict(dataset=repo, **params, revision=commit))
    url = f"{_VIEWER}/{endpoint}?{query}"
    cache = os.getenv("HF_DATASETS_CACHE")
    cache = Path(cache).expanduser() if cache else _home() / "datasets"
    directory = Path(os.getenv("HF_DATASETS_DOWNLOADED_DATASETS_PATH", cache / "downloads")).expanduser()
    path = directory / hashlib.sha256(url.encode()).hexdigest()
    if not force and path.is_file():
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


def _resolve_commit(repo, revision, offline, token, *, force=False):
    root = _repo_dir(repo)
    _relative(revision)
    if not force or offline or _SHA.fullmatch(revision):
        try:
            return _cached_commit(root, revision)
        except FileNotFoundError:
            if offline:
                raise
    previous = _ref_contents(root, revision)
    commit = _info(repo, revision, token)["sha"]
    if not force:
        _save_ref(root, revision, commit, previous=previous)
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


def _split_rows(repo, config, split, commit, token, offline, *, force=False,
                refresh_revision=None, previous_ref=None):
    publish = refresh_revision is not None and refresh_revision != commit
    if publish:
        ref_root = _repo_dir(repo)
        ref_lock = Lock()

    def promote_ref():
        nonlocal publish
        if refresh_revision is not None and refresh_revision != commit:
            with ref_lock:
                if publish:
                    _save_ref(ref_root, refresh_revision, commit, previous=previous_ref)
                    publish = False

    def rows():
        offset = 0
        total = None
        while True:
            params = dict(config=config, split=split, offset=offset, length=100)

            def validate(page):
                _validate_page(page, offset)
                if total is not None and page["num_rows_total"] != total:
                    raise ValueError("Dataset Viewer row count changed across pages")

            page = _viewer(repo, "rows", params, commit, token, offline, validate, force=force)
            total = page["num_rows_total"]
            items = page["rows"]
            offset += len(items)
            if offset == total:
                for item in items[:-1]:
                    yield item["row"]
                promote_ref()
                if items:
                    yield items[-1]["row"]
                return
            for item in items:
                yield item["row"]

    return Dataset(rows)

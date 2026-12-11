# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Native ModelScope model and dataset downloads using its repository API."""

import errno
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import count
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

import pcre

from . import hub
from ._file_lock import file_lock

_ENDPOINT = "https://www.modelscope.cn"
_ANY_REF = object()
_DATASET_PAGE_SIZE = 100


def _read_token(token):
    """Resolve the shared ``token`` argument for ModelScope requests.

    ``False`` requests anonymous access, ``None`` uses ``MODELSCOPE_API_TOKEN``
    when set, ``True`` requires it and a non-empty string is sent as given.
    """
    if token is False:
        return None
    if token is not None and token is not True and not isinstance(token, str):
        raise TypeError("token must be a string, True, False or None")
    if isinstance(token, str) and token:
        return token
    configured = os.getenv("MODELSCOPE_API_TOKEN")
    if token is True and not configured:
        raise ValueError("token=True requires the MODELSCOPE_API_TOKEN environment variable")
    return configured or None


def _get(url, token):
    request = Request(url)
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
        request.add_unredirected_header("Cookie", f"m_session_id={token}")
    return urlopen(request, timeout=90)


def _listing(base, endpoint, revision, token, **params):
    query = urlencode({"Revision": revision, **params})
    with _get(f"{base}/{endpoint}?{query}", token) as response:
        payload = json.load(response)
    if payload.get("Code") != 200:
        raise ValueError(f"ModelScope listing failed: {payload.get('Message')}")
    return payload["Data"]


def _dataset_pages(base, revision, token):
    pinned = revision if pcre.fullmatch("[0-9a-f]{40}", revision) else None
    for number in count(1):
        page = _listing(
            base, "tree", pinned or revision, token, Recursive="True",
            PageNumber=number, PageSize=_DATASET_PAGE_SIZE,
        )
        files = page["Files"]
        marker = (page.get("LatestCommitter") or {}).get("ShortId")
        if marker and (not isinstance(marker, str) or not pcre.fullmatch("[0-9a-f]{4,40}", marker)):
            raise ValueError("Invalid ModelScope inventory revision")
        if pinned and marker and not (pinned.startswith(marker) or marker.startswith(pinned)):
            raise ValueError("ModelScope inventory revision changed between pages")
        complete = len(files) < _DATASET_PAGE_SIZE
        yield files, complete
        if complete:
            return
        if pinned is None:
            if not marker:
                raise ValueError("ModelScope dataset listing continued without a pinned revision")
            pinned = marker


def _entries(base, kind, revision, token):
    if kind == "dataset":
        for page, _ in _dataset_pages(base, revision, token):
            yield from page
        return
    files = _listing(base, "files", revision, token, Recursive="True")["Files"]
    if len(files) < 3000:
        yield from files
        return
    pending = [""]
    while pending:
        root = pending.pop()
        children = _listing(base, "files", revision, token, Recursive="False", Root=root)["Files"]
        if len(children) >= 3000:
            raise ValueError("ModelScope truncated a directory listing")
        for item in children:
            path = hub._relative(item["Path"])
            if path.rpartition("/")[0] != root:
                raise ValueError("Invalid ModelScope directory listing")
            if item["Type"] == "tree":
                pending.append(path)
            else:
                yield item


def _parse_inventory(entries):
    files = {}
    seen = set()
    for item in entries:
        path = hub._relative(item["Path"])
        if path in seen:
            raise ValueError("ModelScope returned a duplicate entry")
        seen.add(path)
        if item["Type"] == "tree":
            continue
        if item["Type"] != "blob":
            raise ValueError("Unexpected ModelScope file listing")
        size, digest, commit = item["Size"], item["Sha256"], item["Revision"]
        if (type(size) is not int or size < 0 or not pcre.fullmatch("[0-9a-f]{64}", digest or "")
                or not pcre.fullmatch("[0-9a-f]{40}", commit or "")):
            raise ValueError(f"Incomplete ModelScope integrity metadata for {path}")
        files[path] = [size, digest, commit]
    return files


def _inventory(base, kind, revision, token):
    return _parse_inventory(_entries(base, kind, revision, token))


def _named_inventory(base, kind, revision, token, filename):
    if kind != "dataset":
        return _inventory(base, kind, revision, token), True
    complete = False

    def entries():
        nonlocal complete
        for page, complete in _dataset_pages(base, revision, token):
            yield from page
            if complete or any(item["Path"] == filename and item["Type"] == "blob" for item in page):
                return

    files = _parse_inventory(entries())
    return files, complete


def _identity(stat):
    return list(hub._file_identity(stat))


def _matches(path, entry, checks):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return False
    if stat.st_size != entry[0] or not path.is_file():
        return False
    # Reuse a successful SHA check only for the identical filesystem object.
    marker = checks / hashlib.sha256(os.fsencode(path)).hexdigest()
    identity = _identity(stat)
    try:
        if json.loads(marker.read_bytes()) == [entry[1], identity]:
            return True
    except (FileNotFoundError, ValueError):
        pass
    with path.open("rb") as cached:
        if (identity != _identity(os.fstat(cached.fileno()))
                or hashlib.file_digest(cached, "sha256").hexdigest() != entry[1]
                or identity != _identity(os.fstat(cached.fileno()))):
            return False
    _record_check(marker, entry[1], identity)
    return True


def _record_check(marker, digest, identity):
    try:
        hub._write(marker, json.dumps([digest, identity]).encode())
    except OSError as error:
        if not isinstance(error, PermissionError) and error.errno != errno.EROFS:
            raise


def _record_downloads(snapshot, written, files, checks):
    """Record the SHA-256 checks that downloads made while writing published files.

    ``written`` holds each file's status taken through the descriptor that wrote the
    verified bytes. Renaming the file or its directory changes only its path and,
    on POSIX, its ctime, so a published file with the same device, inode, size and
    mtime is that object. Anything else is hashed again on its next cached read.
    """
    for name, status in written.items():
        path = snapshot / name
        try:
            current = path.stat()
        except FileNotFoundError:
            continue
        if hub._file_identity(current)[:4] == hub._file_identity(status)[:4] and path.is_file():
            marker = checks / hashlib.sha256(os.fsencode(path)).hexdigest()
            _record_check(marker, files[name][1], _identity(current))


def _ref_contents(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _read_ref(path):
    data = _ref_contents(path)
    return None if data is None else json.loads(data)


def _establish_inventory(manifest, entries):
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(manifest.with_suffix(".lock")):
        files = _read_ref(manifest)
        if files is None:
            hub._write(manifest, json.dumps(entries).encode())
            return entries
        return files


def _generation_path(generations, name):
    if "/" in hub._relative(name):
        raise ValueError("Invalid ModelScope snapshot reference")
    return generations / name


def _download_files(base, token, snapshot, files, names, checks, *, force):
    """Download and verify ``names``; return the written status of each new file."""
    written = {}

    def fetch(name):
        target = None if snapshot is None else snapshot / hub._relative(name)
        size, digest, commit = files[name]
        if not force and _matches(target, files[name], checks):
            return
        query = urlencode({"Revision": commit, "FilePath": name})
        checksum = hashlib.sha256()
        total = 0
        destination = nullcontext() if target is None else hub._atomic(target)
        with _get(f"{base}?{query}", token) as response, destination as output:
            while block := response.read(1 << 20):
                total += len(block)
                if total > size:
                    break
                checksum.update(block)
                if output is not None:
                    output.write(block)
            if total != size or checksum.hexdigest() != digest:
                raise ValueError(f"Invalid ModelScope download for {name}")
            if output is not None:
                output.flush()
                written[name] = os.fstat(output.fileno())

    if len(names) == 1:
        fetch(next(iter(names)))
    elif names:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(fetch, names):
                pass
    return written


def _same_generation(snapshot, entries, checks):
    if not snapshot.is_dir() or snapshot.is_symlink():
        return False
    expected_dirs = {parent.as_posix() for name in entries for parent in Path(name).parents}
    found = set()

    def raise_walk_error(error):
        raise error

    try:
        for root, dirs, files in os.walk(snapshot, onerror=raise_walk_error):
            root = Path(root)
            for name in dirs:
                path = root / name
                if path.is_symlink() or path.relative_to(snapshot).as_posix() not in expected_dirs:
                    return False
            for name in files:
                path = root / name
                name = path.relative_to(snapshot).as_posix()
                if path.is_symlink() or name not in entries or not _matches(path, entries[name], checks):
                    return False
                found.add(name)
    except OSError:
        return False
    return found == entries.keys()


def _install_generation(staged, generations, address, entries, checks):
    # A directory rename exposes only fully verified files. If the address
    # is occupied by a damaged snapshot, try another deterministic slot.
    for slot in count():
        path = generations / (address if slot == 0 else f"{address}-{slot}")
        try:
            staged.rename(path)
        except OSError:
            if not path.exists() and not path.is_symlink():
                raise
            if not _same_generation(path, entries, checks):
                continue
        return path


def _publish_generation(base, token, generations, ref, entries, checks, *, whole=False, previous=_ANY_REF):
    try:
        state = _read_ref(ref)
        existing = _generation_path(generations, state["snapshot"]) if state and state["files"] == entries else None
    except (KeyError, TypeError, ValueError):
        existing = None

    if existing is not None and _same_generation(existing, entries, checks):
        _download_files(base, token, None, entries, entries, checks, force=True)
        if not _same_generation(existing, entries, checks):
            existing = None
    else:
        existing = None

    if existing is None:
        # Namespace by the reference as well as the payload so named-file
        # caches and complete snapshots remain independent.
        signature = json.dumps([ref.relative_to(generations.parent).as_posix(), entries], sort_keys=True).encode()
        address = hashlib.sha256(signature).hexdigest()
        generations.mkdir(parents=True, exist_ok=True)
        staged = hub._make_temporary_directory(generations)
        try:
            written = _download_files(base, token, staged, entries, entries, checks, force=True)
            existing = _install_generation(staged, generations, address, entries, checks)
        finally:
            shutil.rmtree(staged, ignore_errors=True)
        _record_downloads(existing, written, entries, checks)

    state = {"snapshot": existing.name, "files": entries}
    if whole:
        # Even an unchanged whole refresh supersedes earlier named-file lookups.
        state["generation"] = uuid4().hex
    ref.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(ref.with_suffix(".lock")):
        if previous is _ANY_REF or _ref_contents(ref) == previous:
            hub._write(ref, json.dumps(state).encode())
    return existing


def _artifact(repo, kind, filename, revision, token, download, cache_dir=None, endpoint=None, *, force=False):
    hub._repo_key(repo, kind)
    if token is not None and not isinstance(token, (bool, str)):
        raise TypeError("token must be a string, True, False or None")
    if repo.count("/") != 1:
        raise ValueError("ModelScope requires an owner/repository ID")
    hub._relative(revision)
    if filename is not None:
        hub._relative(filename)
    cache = cache_dir or os.getenv("MODELSCOPE_CACHE") or os.getenv("MS_CACHE_HOME") or "~/.cache/modelscope"
    root = Path(cache).expanduser() / (kind + "s") / repo.replace("/", "--")
    revision_key = hashlib.sha256(revision.encode()).hexdigest()
    manifest = root / "datashoal-trees" / (revision_key + ".json")
    current = root / "datashoal-current" / (revision_key + ".json")
    generations = root / "datashoal-snapshots"
    checks = root / "datashoal-verified"
    state = None if force and filename is None else _read_ref(current)
    generation = state.get("generation", state["snapshot"]) if state is not None else None
    snapshot = _generation_path(generations, state["snapshot"]) if state is not None else root / "snapshots" / revision
    files = state["files"] if state is not None else None
    if files is None and not force:
        files = _read_ref(manifest)
    if filename is not None:
        file_key = hashlib.sha256(filename.encode()).hexdigest()
        file_refs = _generation_path(root / "datashoal-files" / revision_key, generation or "legacy")
        file_ref = file_refs / (file_key + ".json")
        refreshed = None if force else _read_ref(file_ref)
        if refreshed is not None:
            file_snapshot = _generation_path(generations, refreshed["snapshot"])
            file_entries = refreshed["files"]
        else:
            file_snapshot, file_entries = snapshot, files
        path = file_snapshot / filename
        if not force and path.is_file() and (
            file_entries is None or filename in file_entries and _matches(path, file_entries[filename], checks)
        ):
            return path
    elif not force and files is not None and snapshot.is_dir() and all(
        _matches(snapshot / hub._relative(name), entry, checks) for name, entry in files.items()
    ):
        return snapshot
    if not download:
        raise FileNotFoundError(f"No complete cached ModelScope {kind} {repo}@{revision} for {filename or 'snapshot'}")
    token = _read_token(token)
    endpoint = (endpoint or os.getenv("MODELSCOPE_ENDPOINT") or _ENDPOINT).rstrip("/")
    if endpoint not in {"https://modelscope.cn", _ENDPOINT, "https://modelscope.ai", "https://www.modelscope.ai"}:
        raise ValueError("Expected an official HTTPS ModelScope endpoint")
    base = f"{endpoint}/api/v1/{kind}s/{quote(repo)}/repo"
    if force:
        target_ref = file_ref if filename is not None else current
        previous = _ref_contents(target_ref)
        if filename is not None:
            entries, _ = _named_inventory(base, kind, revision, token, filename)
            if filename not in entries:
                raise FileNotFoundError(f"{repo}@{revision} has no {filename!r}")
            refreshed = _publish_generation(base, token, generations, target_ref,
                                            {filename: entries[filename]}, checks, previous=previous)
            return refreshed / filename
        entries = _inventory(base, kind, revision, token)
        return _publish_generation(
            base, token, generations, target_ref, entries, checks, whole=True, previous=previous,
        )

    if filename is not None and file_entries is not None and filename in file_entries:
        written = _download_files(base, token, file_snapshot, file_entries, (filename,), checks, force=False)
        _record_downloads(file_snapshot, written, file_entries, checks)
        return file_snapshot / filename

    if files is None or filename is not None and filename not in files:
        if filename is None:
            entries, complete = _inventory(base, kind, revision, token), True
        else:
            entries, complete = _named_inventory(base, kind, revision, token, filename)
            if filename not in entries:
                raise FileNotFoundError(f"{repo}@{revision} has no {filename!r}")
        if files is None and complete:
            files = _establish_inventory(manifest, entries)
        # The inventory another worker published while this request was reading
        # metadata can differ. Keep its established cache intact.
        if filename is not None and (files is None or files.get(filename) != entries[filename]):
            refreshed = _publish_generation(base, token, generations, file_ref,
                                            {filename: entries[filename]}, checks)
            return refreshed / filename

    snapshot.mkdir(parents=True, exist_ok=True)
    names = (filename,) if filename is not None else files
    written = _download_files(base, token, snapshot, files, names, checks, force=False)
    _record_downloads(snapshot, written, files, checks)
    return snapshot / filename if filename is not None else snapshot

"""Node-local copies of model weights that live on slow shared storage.

``from_pretrained`` memory-maps safetensors files and pages them in on demand. On a
network filesystem every page fault is a small read, which a busy spinning-disk
pool serves at a fraction of its sequential bandwidth. With ``FLOW_CONTROL_WEIGHT_CACHE``
naming a directory on a local disk, the model directory is first copied there in
large sequential reads, once per machine, and the loader maps the copy.

Unset, nothing changes. A copy is valid while its size and mtime equal its
source's, so the directory may be wiped or reaped at any time; nothing here evicts
entries. Every hit bumps the copies' atime, the clock an atime-based reaper (and
``ls -u``) sorts by.
"""

import contextlib
import hashlib
import os
import re
import secrets
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import constants, snapshot_download
from huggingface_hub.errors import IncompleteSnapshotError

from .flock import exclusive_lock
from .logging import get_logger, warn_once

logger = get_logger(__name__)

ENV = "FLOW_CONTROL_WEIGHT_CACHE"
CHUNK_BYTES = 64 << 20
STREAMS = 4
"""Chunks of one file read concurrently: with several requests in flight a disk
array behind NFS streams about twice as fast as one sequential reader."""
HEADROOM_BYTES = 1 << 30
"""Free space a copy leaves on the cache's filesystem."""
_TMP_PREFIX = ".tmp-"
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".h5", ".msgpack")
_LIBRARY_WEIGHTS = ("model", "diffusion_pytorch_model")


def cache_dir() -> str | None:
    """``FLOW_CONTROL_WEIGHT_CACHE``, created if needed; None when unset or unusable."""
    path = os.environ.get(ENV, "").strip()
    if not path:
        return None
    path = os.path.abspath(os.path.expanduser(path))
    try:
        os.makedirs(path, exist_ok=True)
    except OSError as e:
        warn_once(
            logger,
            f"{ENV}={path} is unusable ({e}); weights load from their original location.",
        )
        return None
    return path


def pretrained_dir(
    name_or_path: str, subfolder: str | None = None, revision: str = "main"
) -> str | None:
    """A local copy of the directory ``from_pretrained(name_or_path, subfolder=...,
    revision=...)`` loads its weights from, to pass to ``from_pretrained`` instead.

    Hub repos are copied only under ``HF_HUB_OFFLINE=1``, where the local hub cache
    is what ``from_pretrained`` would read too. None when the cache is off or cannot
    serve the model; the caller then loads from the original location as before.
    """
    cache = cache_dir()
    if cache is None:
        return None
    if os.path.isdir(name_or_path):
        root = name_or_path
    elif not constants.HF_HUB_OFFLINE:
        warn_once(
            logger,
            f"{ENV} copies hub repos only with HF_HUB_OFFLINE=1; online, "
            "from_pretrained resolves and loads them in place.",
        )
        return None
    else:
        try:
            root = snapshot_download(
                name_or_path, revision=revision, local_files_only=True
            )
        except IncompleteSnapshotError as e:
            # Files of the repo this model does not read (a README) are missing.
            root = e.snapshot_path
        except (OSError, ValueError) as e:
            logger.info(f"Weight cache: {name_or_path} not resolved locally ({e}).")
            return None
    source = os.path.join(root, subfolder) if subfolder else root
    if not os.path.isdir(source):
        return None  # from_pretrained reports it
    if os.stat(source).st_dev == os.stat(cache).st_dev:
        logger.debug(f"Weight cache: {source} is on the cache's filesystem.")
        return None
    return _stage(cache, source, _model_files(source))


def _model_files(directory: str) -> list[str]:
    """What ``from_pretrained`` reads in a model directory: every file but weights,
    and of the weights the safetensors named the diffusers / transformers way
    (shards and variants included), or all of them when there are none. A repo may
    also hold open_clip, PyTorch or Flax copies of the same weights."""
    names = sorted(entry.name for entry in os.scandir(directory) if entry.is_file())
    weights = [name for name in names if name.endswith(_WEIGHT_SUFFIXES)]
    library = [
        name
        for name in weights
        if name.endswith(".safetensors") and name.startswith(_LIBRARY_WEIGHTS)
    ]
    skipped = set(weights) - set(library or weights)
    return [name for name in names if name not in skipped]


def _entry_name(source: str) -> str:
    """``<name>-<digest of the resolved path>``; a hub snapshot directory is named
    ``<org>--<repo>[--<subfolder>]``, its commit being part of the path."""
    path = os.path.realpath(source)
    parts = path.split(os.sep)
    label = parts[-1]
    for i, part in enumerate(parts[:-2]):
        if part.startswith("models--") and parts[i + 1] == "snapshots":
            label = "--".join([part.removeprefix("models--"), *parts[i + 3 :]])
            break
    label = re.sub(r"[^A-Za-z0-9._-]+", "--", label).strip(".-")[-96:]
    return f"{label}-{hashlib.sha256(os.fsencode(path)).hexdigest()[:16]}"


def _stage(cache: str, source: str, names: list[str]) -> str | None:
    """Make the cache entry of ``source`` hold exactly ``names``, under the entry's lock
    so the processes of one machine copy once; the entry, or None on failure."""
    local = os.path.join(cache, _entry_name(source))
    try:
        files = [(name, os.stat(os.path.join(source, name))) for name in names]
        if _stale(local, files):
            lock = os.path.join(cache, f".lock-{os.path.basename(local)}")
            with exclusive_lock(lock):
                stale = _stale(local, files)  # another process may have copied them
                if stale and not _fill(cache, source, local, names, stale):
                    return None
        now = time.time_ns()
        for name, st in files:
            os.utime(os.path.join(local, name), ns=(now, st.st_mtime_ns))
    except OSError as e:
        logger.warning(
            f"Weight cache: staging {source} failed ({e}); loading it in place."
        )
        return None
    logger.info(f"Weight cache: loading {source} from {local}")
    return local


def _stale(
    local: str, files: list[tuple[str, os.stat_result]]
) -> list[tuple[str, os.stat_result]]:
    """The files whose copy under ``local`` is missing or differs in size or mtime."""
    stale = []
    for name, st in files:
        try:
            copy = os.stat(os.path.join(local, name))
        except FileNotFoundError:
            stale.append((name, st))
            continue
        if (copy.st_size, copy.st_mtime_ns) != (st.st_size, st.st_mtime_ns):
            stale.append((name, st))
    return stale


def _fill(
    cache: str,
    source: str,
    local: str,
    names: list[str],
    stale: list[tuple[str, os.stat_result]],
) -> bool:
    need = sum(st.st_size for _, st in stale)
    free = shutil.disk_usage(cache).free
    if need + HEADROOM_BYTES > free:
        logger.warning(
            f"Weight cache: {source} needs {need / 2**30:.1f} GiB but {cache} has "
            f"{free / 2**30:.1f} GiB free; loading it in place."
        )
        return False
    os.makedirs(local, exist_ok=True)
    for entry in os.scandir(local):  # a killed copier's or a former source's files
        if entry.name not in names:
            os.unlink(entry.path)
    start = time.monotonic()
    for name, st in stale:
        _copy(os.path.join(source, name), os.path.join(local, name), st)
    elapsed = max(time.monotonic() - start, 1e-6)
    logger.info(
        f"Weight cache: copied {len(stale)} files ({need / 2**30:.2f} GiB) of {source} "
        f"in {elapsed:.1f} s ({need / 2**20 / elapsed:.0f} MiB/s)"
    )
    return True


def _copy(source: str, target: str, st: os.stat_result) -> None:
    """Copy through a temporary name in ``CHUNK_BYTES`` reads, ``STREAMS`` at a time;
    the copy keeps the source's mtime, half of its validity check."""
    tmp = os.path.join(
        os.path.dirname(target),
        f"{_TMP_PREFIX}{os.path.basename(target)}-{os.getpid()}-{secrets.token_hex(4)}",
    )
    src = os.open(source, os.O_RDONLY)
    try:
        dst = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(src, 0, 0, os.POSIX_FADV_SEQUENTIAL)
            os.ftruncate(dst, st.st_size)

            def chunk(offset: int) -> None:
                end = min(offset + CHUNK_BYTES, st.st_size)
                while offset < end:
                    data = memoryview(os.pread(src, end - offset, offset))
                    if not data:
                        raise OSError(f"{source} is shorter than {st.st_size} bytes")
                    while data:
                        written = os.pwrite(dst, data, offset)
                        data, offset = data[written:], offset + written

            with ThreadPoolExecutor(STREAMS) as pool:
                for _ in pool.map(chunk, range(0, st.st_size, CHUNK_BYTES)):
                    pass
            after = os.fstat(src)
            if (after.st_size, after.st_mtime_ns) != (st.st_size, st.st_mtime_ns):
                raise OSError(f"{source} changed while being copied")
            os.fdatasync(dst)
            os.utime(dst, ns=(time.time_ns(), st.st_mtime_ns))
        finally:
            os.close(dst)
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    finally:
        os.close(src)


if __name__ == "__main__":
    import json
    import tempfile
    import threading
    from unittest import mock

    from rich import print

    CHUNK_BYTES = 1 << 20  # several chunks per test file

    def write(path: str, data: bytes) -> None:
        with open(path, "wb") as f:
            f.write(data)

    def read(path: str) -> bytes:
        with open(path, "rb") as f:
            return f.read()

    def write_model(directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        write(os.path.join(directory, "config.json"), b'{"hidden": 4}')
        write(os.path.join(directory, "model.safetensors"), os.urandom(5_500_000))
        write(os.path.join(directory, "open_clip_model.safetensors"), b"\0" * 64)
        write(os.path.join(directory, "pytorch_model.bin"), b"\0" * 64)

    # The cache must sit on another filesystem than the sources to be used at all.
    with (
        tempfile.TemporaryDirectory() as root,
        tempfile.TemporaryDirectory(dir="/dev/shm") as cache,
    ):
        assert os.stat(root).st_dev != os.stat(cache).st_dev
        # A hub cache whose tree listing names a file that was never downloaded:
        # snapshot_download(local_files_only=True) calls the snapshot incomplete.
        hub, commit = os.path.join(root, "hub"), "0" * 40
        repo = os.path.join(hub, "models--org--model")
        write_model(os.path.join(repo, "snapshots", commit, "transformer"))
        os.makedirs(os.path.join(repo, "refs"))
        write(os.path.join(repo, "refs", "main"), commit.encode())
        os.makedirs(os.path.join(repo, "trees"))
        listing = {
            "format_version": 1,
            "files": {"README.md": {"size": 1, "blob_id": "0"}},
        }
        write(
            os.path.join(repo, "trees", f"{commit}.json"), json.dumps(listing).encode()
        )
        source = os.path.join(repo, "snapshots", commit, "transformer")
        names = ["config.json", "model.safetensors"]

        with mock.patch.object(constants, "HF_HUB_CACHE", hub):
            os.environ.pop(ENV, None)
            assert pretrained_dir("org/model", "transformer") is None  # cache off
            os.environ[ENV] = os.path.join(root, "cache")
            assert pretrained_dir(source) is None  # on the cache's filesystem
            os.environ[ENV] = cache
            with mock.patch.object(constants, "HF_HUB_OFFLINE", False):
                assert pretrained_dir("org/model", "transformer") is None
            with mock.patch.object(constants, "HF_HUB_OFFLINE", True):
                local = pretrained_dir("org/model", "transformer")
        assert local is not None, "an incomplete snapshot must still be served"
        assert os.path.basename(local).startswith("org--model--transformer-")
        assert sorted(os.listdir(local)) == names
        for name in names:
            copy, original = os.path.join(local, name), os.path.join(source, name)
            assert read(copy) == read(original), name
            assert os.stat(copy).st_mtime_ns == os.stat(original).st_mtime_ns

        real_copy = _copy

        def slow_copy(source: str, target: str, st: os.stat_result) -> None:
            time.sleep(0.2)  # long enough for concurrent stagers to queue on the lock
            real_copy(source, target, st)

        copier = mock.Mock(side_effect=slow_copy)
        with mock.patch(f"{__name__}._copy", copier):

            def copied() -> list[str]:
                targets = [os.path.basename(c.args[1]) for c in copier.call_args_list]
                copier.reset_mock()
                return targets

            # A hit copies nothing; a changed source is copied again, and files the
            # source no longer has leave the entry.
            assert pretrained_dir(source) == local and copied() == []
            time.sleep(0.01)  # a distinct mtime even on coarse-timestamp filesystems
            write(os.path.join(source, "model.safetensors"), os.urandom(3_000_000))
            os.remove(os.path.join(source, "config.json"))
            assert pretrained_dir(source) == local
            assert copied() == ["model.safetensors"]
            assert os.listdir(local) == ["model.safetensors"]
            assert read(os.path.join(local, "model.safetensors")) == read(
                os.path.join(source, "model.safetensors")
            )

            # Concurrent loaders of a new entry copy it once, and all get it.
            other = os.path.join(root, "other")
            write_model(other)
            results: list[str | None] = []
            threads = [
                threading.Thread(target=lambda: results.append(pretrained_dir(other)))
                for _ in range(4)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            assert copied() == names
            assert len(set(results)) == 1 and None not in results
    print(
        "[green]weight_cache: hub resolution, copy, refresh, single copier OK[/green]"
    )

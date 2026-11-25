"""An exclusive ``flock`` between the processes of one node. Stdlib only, so the
torch-free launch parent can take it too."""

import fcntl
import os
from collections.abc import Generator
from contextlib import contextmanager


@contextmanager
def exclusive_lock(path: str) -> Generator[int]:
    """Hold an exclusive ``flock`` on ``path``, creating the file if needed; yields
    the locked descriptor.

    A waiter that wakes up holding an inode ``path`` no longer names (the file was
    deleted and recreated meanwhile) locks the current file instead. The holder
    bumps the file's times so an atime-based disk reaper leaves it alone; a lock
    file deleted while held admits a second holder.
    """
    while True:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            held = os.fstat(fd)
            try:
                current = os.stat(path)
            except FileNotFoundError:
                current = None
        except BaseException:
            os.close(fd)
            raise
        if current is not None and (held.st_dev, held.st_ino) == (
            current.st_dev,
            current.st_ino,
        ):
            break
        os.close(fd)
    os.utime(fd)
    try:
        yield fd
    finally:
        os.close(fd)


if __name__ == "__main__":
    import tempfile
    import threading
    import time

    from rich import print

    with tempfile.TemporaryDirectory() as root:
        lock = os.path.join(root, ".lock")
        inside: list[int] = []
        overlap: list[int] = []

        def worker() -> None:
            with exclusive_lock(lock):
                inside.append(1)
                overlap.append(len(inside))
                time.sleep(0.01)
                inside.pop()

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert max(overlap) == 1, overlap

        # A waiter blocked on a lock file that is unlinked and recreated under it
        # must end up holding the new file, not the orphaned inode.
        ready, release, acquired = threading.Event(), threading.Event(), {}

        def holder() -> None:
            with exclusive_lock(lock):
                ready.set()
                release.wait(5)

        def waiter() -> None:
            with exclusive_lock(lock) as fd:
                acquired["ino"] = os.fstat(fd).st_ino

        threads = [threading.Thread(target=holder), threading.Thread(target=waiter)]
        threads[0].start()
        assert ready.wait(5)
        threads[1].start()
        time.sleep(0.2)
        os.unlink(lock)
        open(lock, "w").close()
        new_ino = os.stat(lock).st_ino
        release.set()
        for thread in threads:
            thread.join(5)
        assert acquired["ino"] == new_ino, (acquired, new_ino)
    print("[green]exclusive_lock: mutual exclusion and reaped lock files OK[/green]")

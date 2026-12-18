"""One independently installed vLLM server, owned by a placement rank."""

import hashlib
import os
import signal
import socket
import subprocess
import tempfile
import time
from contextlib import closing, suppress
from http.client import HTTPConnection
from pathlib import Path

import torch
from pydantic import PositiveFloat

from flow_control.fc2.runtime import Config


def socket_path(name: str, rank: int) -> Path:
    # Ranks in one torchrun job share a rendezvous port and a local temp directory.
    job = os.environ.get("MASTER_PORT", str(os.getpid()))
    key = hashlib.sha256(f"{os.getuid()}:{job}:{name}:{rank}".encode()).hexdigest()[:20]
    return Path(tempfile.gettempdir()) / f"fc2-{key}" / "api.sock"


class _Control(HTTPConnection):
    """Short synchronous requests on the device thread at placement boundaries."""

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.host)


class VllmServer(Config):
    executable: str = "vllm"
    args: tuple[str, ...] = ()
    sleep_mode: bool = True
    startup_timeout: PositiveFloat = 300

    def start(self, path: Path, model: str, device: torch.device) -> subprocess.Popen:
        if device.type != "cuda":
            raise ValueError("Place the managed vLLM server on a GPU rank")
        # vLLM owns its process group. A nested torchrun environment would
        # direct its workers back to FC2's rendezvous.
        env = os.environ.copy()
        for key in list(env):
            if key.startswith("TORCHELASTIC_") or key in {
                "RANK",
                "LOCAL_RANK",
                "WORLD_SIZE",
                "LOCAL_WORLD_SIZE",
                "GROUP_RANK",
                "ROLE_RANK",
                "ROLE_WORLD_SIZE",
                "MASTER_ADDR",
                "MASTER_PORT",
                "VIRTUAL_ENV",
                "PYTHONPATH",
            }:
                del env[key]
        index = torch.cuda.current_device()
        visible = env.get("CUDA_VISIBLE_DEVICES")
        env["CUDA_VISIBLE_DEVICES"] = (
            visible.split(",")[index] if visible else str(index)
        )
        env["VLLM_SERVER_DEV_MODE"] = "1" if self.sleep_mode else "0"
        args = [
            os.path.expanduser(self.executable),
            "serve",
            model,
            # Give the engine time to release its IPC resources before the
            # frontend reaps the worker. vLLM defaults to immediate abort.
            "--shutdown-timeout",
            "10",
            *self.args,
            "--served-model-name",
            model,
            "--uds",
            str(path),
        ]
        if self.sleep_mode:
            # The management routes are part of the Python serving frontend.
            env.setdefault("VLLM_USE_RUST_FRONTEND", "0")
            args.append("--enable-sleep-mode")
        path.parent.mkdir(mode=0o700)
        try:
            return subprocess.Popen(args, env=env, start_new_session=True)
        except BaseException:
            path.parent.rmdir()
            raise

    def wait_ready(self, path: Path, process: subprocess.Popen) -> None:
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if (code := process.poll()) is not None:
                raise RuntimeError(
                    f"vLLM exited during startup with code {code}. See its stderr."
                )
            with suppress(OSError), closing(_Control(str(path), timeout=2)) as conn:
                conn.request("GET", "/health")
                if conn.getresponse().status == 200:
                    return
            time.sleep(0.25)
        raise TimeoutError(
            f"vLLM failed to become ready within {self.startup_timeout}s"
        )

    def change(self, path: Path, *, sleep: bool) -> None:
        route = "/sleep?level=1" if sleep else "/wake_up"
        with closing(_Control(str(path), timeout=120)) as conn:
            conn.request("POST", route)
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(
                    f"vLLM {route} failed with HTTP {response.status}: {response.read(512)!r}"
                )

    def stop(self, path: Path, process: subprocess.Popen) -> None:
        try:
            if process.poll() is None:
                process.terminate()
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=20)
        finally:
            # The frontend can die before its engine workers finish.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            path.unlink(missing_ok=True)
            path.parent.rmdir()

"""`flow-control fc2-launch <cfg>`: run an FC2 job on one node.

The parent imports neither torch nor plugins. It reads the optional top-level
`launch` section, exports `launch.env`, runs the preprocessing configs, exports
the rest of the job's environment and then execs `flow-control fc2 <cfg>` with
the same patches: under torchrun on several ranks, alone for one. Every rank
re-reads the file and `scripts/fc2.py` drops `launch` before validating the
runtime.
"""

import os
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console
from rich.markup import escape

from flow_control.utils.config import format_config_patch_args, load_config_file

# flow_control.utils.logging imports torch.
console = Console(highlight=False, soft_wrap=True)


def fc2_command(config_path: str, *patches: str) -> list[str]:
    """`flow-control fc2 <cfg>` in this interpreter."""
    return [
        sys.executable,
        "-m",
        "flow_control.scripts.cli",
        "fc2",
        config_path,
        *patches,
    ]


def detect_gpus(env: Mapping[str, str]) -> int:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(
            f"Cannot count GPUs with nvidia-smi: {error}. A CPU job sets "
            '"device": "cpu" and gives the rank count in launch.devices.'
        )
    gpus = len(result.stdout.strip().splitlines())
    console.print(f"[blue]Detected {gpus} GPUs with nvidia-smi.[/blue]")
    return gpus


def detect_cpus(env: Mapping[str, str]) -> int:
    """`nproc`: the CPUs this process may use, or `OMP_NUM_THREADS` when set."""
    try:
        result = subprocess.run(
            ["nproc"], capture_output=True, text=True, check=True, env=env
        )
        return int(result.stdout)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        console.print(
            f"[yellow]nproc failed ({escape(str(error))}), using os.cpu_count().[/yellow]"
        )
        return os.cpu_count() or 1


def default_log_dir(env: Mapping[str, str]) -> str:
    """`logs/slurm-<job>[_<array task>]` under Slurm, else `logs/local-<time>-<pid>`."""
    job = env.get("SLURM_JOB_ID")
    if job:
        array = env.get("SLURM_ARRAY_TASK_ID")
        return str(Path("logs") / f"slurm-{f'{job}_{array}' if array else job}")
    return str(Path("logs") / f"local-{time.strftime('%Y%m%d%H%M%S')}-{os.getpid()}")


class LaunchConfig(BaseModel):
    """The `launch` section of an FC2 config. Only `fc2-launch` reads it."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, use_attribute_docstrings=True
    )

    devices: (
        Annotated[int, Field(ge=1)]
        | Annotated[list[int], Field(min_length=1)]
        | Literal["all"]
    ) = "all"
    """One rank per GPU: every GPU nvidia-smi lists, the first N, or these ids,
    exported as CUDA_VISIBLE_DEVICES. With "device": "cpu" a count or a list
    gives the number of ranks."""
    preprocess_config: str | list[str] | None = None
    """FC2 configs run in order with `flow-control fc2` before the job, without
    its patches."""
    trackio_dir: str | None = "./runs/.trackio"
    """Exported as TRACKIO_DIR unless `env` sets it."""
    env: dict[str, str] = {}
    """Exported first, so the preprocessing configs see it too."""

    def processes(self, device: str, env: Mapping[str, str]) -> int:
        """The rank count. nvidia-smi runs only to count `all` or check a count."""
        devices = self.devices
        if isinstance(devices, list):
            return len(devices)
        if device == "cpu":
            if not isinstance(devices, int):
                sys.exit(
                    'launch.devices must give the rank count, a number or a list, when "device" is "cpu"'
                )
            return devices
        gpus = detect_gpus(env)
        if not isinstance(devices, int):
            return gpus
        if devices > gpus:
            sys.exit(f"launch.devices is {devices} but only {gpus} GPUs are available")
        return devices

    def exports(
        self, processes: int, device: str, env: Mapping[str, str]
    ) -> dict[str, str]:
        """What the launcher sets after `self.env`, which `env` already holds."""
        result = {}
        if self.trackio_dir is not None and "TRACKIO_DIR" not in self.env:
            result["TRACKIO_DIR"] = self.trackio_dir
        if device != "cpu" and isinstance(self.devices, list):
            result["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, self.devices))
        if "OMP_NUM_THREADS" not in self.env:
            result["OMP_NUM_THREADS"] = str(max(1, detect_cpus(env) // processes))
        if not env.get("LOG_DIR"):
            result["LOG_DIR"] = default_log_dir(env)
        return result

    def preprocess_commands(self) -> list[list[str]]:
        configs = self.preprocess_config
        if isinstance(configs, str):
            configs = [configs]
        return [fc2_command(path) for path in configs or ()]


def job_command(config_path: str, processes: int, patches: Sequence[str]) -> list[str]:
    """torchrun on several ranks of this node; one process needs no launcher."""
    if processes == 1:
        return fc2_command(config_path, *patches)
    return [
        "torchrun",
        "--standalone",
        f"--nproc-per-node={processes}",
        "--module",
        "flow_control.scripts.cli",
        "fc2",
        config_path,
        *patches,
    ]


def run(
    config_path: str,
    updates: Sequence[str] = (),
    removes: Sequence[str] = (),
    *,
    dry_run: bool = False,
) -> None:
    """Export the job's environment, preprocess, then exec the job's command."""
    config = load_config_file(config_path, updates, removes)
    launch = LaunchConfig.model_validate(config.get("launch", {}))
    device = config.get("device", "auto")
    env = dict(os.environ)

    def export(values: Mapping[str, str]) -> None:
        for key, value in values.items():
            console.print(
                f"[blue]export[/blue] {escape(f'{key}={shlex.quote(value)}')}"
            )
            env[key] = value

    export(launch.env)
    for command in launch.preprocess_commands():
        console.print(f"[blue]run[/blue] {escape(shlex.join(command))}")
        if not dry_run and (code := subprocess.run(command, env=env).returncode):
            console.print(f"[red]Preprocessing failed with exit code {code}.[/red]")
            sys.exit(code)
    processes = launch.processes(device, env)
    export(launch.exports(processes, device, env))
    command = job_command(
        config_path, processes, format_config_patch_args(updates, removes)
    )
    console.print(f"[blue]exec[/blue] {escape(shlex.join(command))}")
    if dry_run:
        console.print("[yellow]Dry run: nothing was started.[/yellow]")
        return
    os.execvpe(command[0], command, env)


if __name__ == "__main__":
    from unittest import mock

    from rich import print

    gpus = mock.patch(f"{__name__}.detect_gpus", return_value=4)
    cpus = mock.patch(f"{__name__}.detect_cpus", return_value=16)
    with gpus as smi, cpus:
        # CPU jobs never ask nvidia-smi and export no CUDA_VISIBLE_DEVICES.
        for devices, expected in ((2, 2), ([5, 7, 9], 3)):
            launch = LaunchConfig(devices=devices)
            assert launch.processes("cpu", {}) == expected
            exports = launch.exports(expected, "cpu", {})
            assert "CUDA_VISIBLE_DEVICES" not in exports, exports
            assert exports["OMP_NUM_THREADS"] == str(16 // expected), exports
        assert not smi.called
        try:
            LaunchConfig().processes("cpu", {})
        except SystemExit as error:
            assert "rank count" in str(error.code)
        else:
            raise AssertionError("devices all on cpu must fail")

        # GPU jobs: all, a count within the GPUs, a list exported as ids.
        assert LaunchConfig().processes("auto", {}) == 4
        assert LaunchConfig(devices=3).processes("cuda", {}) == 3
        try:
            LaunchConfig(devices=5).processes("cuda", {})
        except SystemExit as error:
            assert "only 4 GPUs" in str(error.code)
        else:
            raise AssertionError("more devices than GPUs must fail")
        exports = LaunchConfig(devices=[2, 3]).exports(2, "auto", {})
        assert exports["CUDA_VISIBLE_DEVICES"] == "2,3", exports

        # launch.env wins over TRACKIO_DIR and OMP_NUM_THREADS, any LOG_DIR
        # already in the environment wins over the default.
        launch = LaunchConfig(env={"TRACKIO_DIR": "t", "OMP_NUM_THREADS": "3"})
        exports = launch.exports(2, "cuda", {"LOG_DIR": "mine"})
        assert exports.keys() == set(), exports
        assert LaunchConfig(trackio_dir=None).exports(1, "cuda", {}).keys() == {
            "OMP_NUM_THREADS",
            "LOG_DIR",
        }

    assert default_log_dir({"SLURM_JOB_ID": "12"}) == "logs/slurm-12"
    assert (
        default_log_dir({"SLURM_JOB_ID": "12", "SLURM_ARRAY_TASK_ID": "3"})
        == "logs/slurm-12_3"
    )
    assert default_log_dir({}).startswith("logs/local-")

    patches = format_config_patch_args(["entry.steps=1"], ["entry.validation"])
    assert job_command("a.jsonc", 1, patches)[1:] == [
        "-m",
        "flow_control.scripts.cli",
        "fc2",
        "a.jsonc",
        "--update",
        "entry.steps=1",
        "--remove",
        "entry.validation",
    ]
    assert job_command("a.jsonc", 2, patches)[:3] == [
        "torchrun",
        "--standalone",
        "--nproc-per-node=2",
    ]
    assert [
        c[-1] for c in LaunchConfig(preprocess_config="p.jsonc").preprocess_commands()
    ] == ["p.jsonc"]
    print("fc2_launch self-check passed")

import argparse
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from rich import print

from flow_control.scripts.seed import seed_is_current
from flow_control.training.launch_config import LaunchConfig
from flow_control.utils.config import (
    add_config_patch_arguments,
    format_config_patch_args,
    load_config_file,
)
from flow_control.utils.flock import exclusive_lock
from flow_control.utils.registry import load_plugins


def _load_launch_config(
    config_path: str,
    updates: Sequence[str] = (),
    removes: Sequence[str] = (),
) -> tuple[LaunchConfig, dict]:
    config_data = load_config_file(config_path, updates, removes)
    if "launch" not in config_data:
        raise ValueError("Launch configuration section is missing in the config file.")
    launch_config = LaunchConfig(**config_data["launch"])
    return launch_config, config_data


def _run_child(launch_config: LaunchConfig, config_data: dict) -> None:
    """Run the child process (invoked by torchrun)."""
    # Import any declared plugin modules for their registry side effects BEFORE
    # resolving the trainer (which validates the config and reads the registries).
    # Passed explicitly, never via env var. The trainer registry is imported here
    # (not at module top) to keep the launch parent torch-free.
    load_plugins(config_data.get("imports", []))

    from flow_control.training import import_builtin_trainers
    from flow_control.training.mixins import trainer_registry

    import_builtin_trainers()
    trainer_cls = trainer_registry.get(launch_config.type)
    if trainer_cls is None:
        raise ValueError(
            f"Unknown trainer type {launch_config.type!r}. Registered: "
            f"{sorted(trainer_registry.members())}. If it is a plugin trainer, add "
            "its module to the config's `imports`."
        )

    trainer = trainer_cls(**config_data)
    trainer.run()


_NETWORK_FILESYSTEMS = (
    "nfs",
    "nfs4",
    "cifs",
    "smb3",
    "9p",
    "lustre",
    "gpfs",
    "ceph",
    "beegfs",
    "glusterfs",
)


def _filesystem_type(path: str) -> str | None:
    """The type of the filesystem ``path`` (or its nearest existing parent) is on."""
    resolved = Path(path).resolve()
    existing = next(p for p in (resolved, *resolved.parents) if p.exists())
    try:
        device = os.stat(existing).st_dev
        with open("/proc/mounts") as f:
            for line in f:
                parts = line.split()
                if (
                    len(parts) >= 3
                    and os.path.exists(parts[1])
                    and os.stat(parts[1]).st_dev == device
                ):
                    return parts[2].lower()
    except OSError:
        pass
    return None


def try_preprocess_data(preprocess_config: str | list[str]) -> None:
    if isinstance(preprocess_config, str):
        configs = [preprocess_config]
    else:
        configs = preprocess_config

    for config in configs:
        command = [
            sys.executable,
            "-m",
            "flow_control.scripts.cli",
            "preprocess",
            config,
        ]
        print(f"[blue]Executing data preprocessing command:[/blue] {' '.join(command)}")
        try:
            subprocess.run(command, check=True)
            print("[green]Data preprocessing completed successfully.[/green]")
        except subprocess.CalledProcessError as e:
            code = e.returncode
            print(f"[red]Error during data preprocessing (exit code {code})[/red]")
            sys.exit(code)


def try_generate_dcp_seed(
    config_path: str,
    launch_config: LaunchConfig,
    config_data: dict,
    updates: Sequence[str] = (),
    removes: Sequence[str] = (),
) -> None | str:
    if launch_config.generate_dcp_seed:
        if "seed_checkpoint_dir" not in config_data:
            print(
                "[yellow]Warning:[/yellow] 'launch.generate_dcp_seed' is True but 'seed_checkpoint_dir' is not specified "
                "in the config. Skipping DCP seed generation."
            )
            return None
        dir = os.path.normpath(os.path.abspath(config_data["seed_checkpoint_dir"]))
        fs_type = _filesystem_type(dir)
        if fs_type in _NETWORK_FILESYSTEMS:
            print(
                f"[yellow]Warning:[/yellow] 'seed_checkpoint_dir' ({dir}) is on a network filesystem "
                f"({fs_type}); every rank reads the whole seed at start. Put it on node-local storage "
                "(a local disk or /dev/shm)."
            )
        os.makedirs(os.path.dirname(dir), exist_ok=True)
        # Launches on one node that share the directory build it one at a time.
        lock = os.path.join(os.path.dirname(dir), f".{os.path.basename(dir)}.lock")
        with exclusive_lock(lock):
            if seed_is_current(dir, config_data):
                print(f"[blue]Reusing the DCP seed checkpoint in:[/blue] {dir}")
                return dir
            if os.path.exists(dir):
                print(
                    f"[blue]Removing existing seed checkpoint directory:[/blue] {dir}"
                )
                shutil.rmtree(dir)
            print(f"[blue]Generating DCP seed checkpoint in:[/blue] {dir}")
            command = [
                sys.executable,
                "-m",
                "flow_control.scripts.cli",
                "seed",
                config_path,
                *format_config_patch_args(updates, removes),
            ]
            print(f"[blue]Executing command:[/blue] {' '.join(command)}")
            try:
                subprocess.run(command, check=True)
            except subprocess.CalledProcessError as e:
                code = e.returncode
                print(
                    f"[red]Error generating DCP seed checkpoint (exit code {code}) [/red]"
                )
                sys.exit(code)
            print(
                f"[green]DCP seed checkpoint generated successfully in {dir}.[/green]"
            )
            return dir
    return None


def _detect_num_gpus() -> int:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
    except Exception as e:
        print(f"[red]Error detecting GPUs with nvidia-smi: {e}[/red]")
        sys.exit(1)
    num_gpus = len(result.stdout.strip().splitlines())
    print(f"[blue]Detected {num_gpus} GPUs with nvidia-smi.[/blue]")
    return num_gpus


def _detect_nproc() -> int:
    try:
        result = subprocess.run(
            ["nproc"],
            capture_output=True,
            text=True,
            check=True,
        )
        num_cpus = int(result.stdout.strip())
        print(f"[blue]Detected {num_cpus} CPUs with nproc.[/blue]")
        return num_cpus
    except Exception as e:
        print(f"[red]Error detecting CPUs with nproc: {e}[/red]")
        fallback = os.cpu_count() or 0
        print(
            f"[yellow]Falling back to os.cpu_count(): {fallback} CPUs detected.[/yellow]"
        )
        return fallback


def _resolve_num_processes(launch_config: LaunchConfig) -> int:
    num_gpus = _detect_num_gpus()
    devices = launch_config.devices
    if devices == "all":
        return num_gpus
    if isinstance(devices, int):
        if devices > num_gpus:
            print(
                f"[red]Error: 'devices' is set to {devices} but only {num_gpus} GPUs are available.[/red]"
            )
            sys.exit(1)
        return devices
    if isinstance(devices, list):
        return len(devices)
    print(f"[red]Invalid 'devices' configuration: {devices}[/red]")
    sys.exit(1)


def _default_log_dir() -> str:
    job_id = os.getenv("SLURM_JOB_ID")
    if job_id:
        array = os.getenv("SLURM_ARRAY_TASK_ID")
        suffix = f"{job_id}_{array}" if array else job_id
        return str(Path("logs") / f"slurm-{suffix}")
    return str(Path("logs") / f"local-{time.strftime('%Y%m%d%H%M%S')}-{os.getpid()}")


def run(
    config_path: str,
    updates: Sequence[str] = (),
    removes: Sequence[str] = (),
) -> None:
    """Launch training as the parent process (sets up env, execs torchrun)."""
    launch_config, config = _load_launch_config(config_path, updates, removes)

    for k, v in launch_config.env.items():  # before the seed and preprocess steps too
        print(f"[blue]Setting environment variable:[/blue] {k}={v}")
        os.environ[k] = v
    try_generate_dcp_seed(config_path, launch_config, config, updates, removes)
    if launch_config.preprocess_config:
        try_preprocess_data(launch_config.preprocess_config)

    num_processes = _resolve_num_processes(launch_config)

    cmd = [
        "torchrun",
        "--nproc_per_node",
        str(num_processes),
        "-m",
        "flow_control.scripts.launch",
        config_path,
        *format_config_patch_args(updates, removes),
        "--type",
        launch_config.type,
    ]

    envs: dict[str, str] = {}
    if launch_config.trackio_dir is not None and "TRACKIO_DIR" not in launch_config.env:
        envs["TRACKIO_DIR"] = launch_config.trackio_dir
    if isinstance(launch_config.devices, list):
        envs["CUDA_VISIBLE_DEVICES"] = ",".join(str(d) for d in launch_config.devices)
    if "OMP_NUM_THREADS" not in launch_config.env:
        # omp_threads = max(1, (os.cpu_count() or 0) // num_processes)
        # Call `nproc` to get the number of CPUs available to this process
        omp_threads = max(1, _detect_nproc() // num_processes)
        envs["OMP_NUM_THREADS"] = str(omp_threads)
    if not os.getenv("LOG_DIR"):
        envs["LOG_DIR"] = _default_log_dir()
    for k, v in envs.items():
        print(f"[blue]Setting environment variable:[/blue] {k}={v}")
        os.environ[k] = v

    print(f"[blue]Executing command:[/blue] {' '.join(cmd)}")

    os.execvp(cmd[0], cmd)


def main():
    parser = argparse.ArgumentParser(
        description="Launch training with specified configuration."
    )
    parser.add_argument(
        "config_path", type=str, help="Path to the training configuration file."
    )
    parser.add_argument(
        "--type",
        type=str,
        default=None,
        help="Do not manually set this argument.",
    )
    add_config_patch_arguments(parser)
    args = parser.parse_args()

    if args.type:
        # This is child process (invoked by torchrun)
        launch_config, config_data = _load_launch_config(
            args.config_path, args.config_updates, args.config_removes
        )
        _run_child(launch_config, config_data)
    else:
        # This is parent process
        run(args.config_path, args.config_updates, args.config_removes)


if __name__ == "__main__":
    main()

"""Run an FC2 program. The CLI has already loaded any requested plugins."""

from typing import Any

from flow_control.fc2 import Runtime, register_builtins


def run(config: dict[str, Any]) -> None:
    register_builtins()
    # `launch` belongs to `fc2-launch` (scripts/fc2_launch.py), not the runtime.
    Runtime.model_validate(
        {key: value for key, value in config.items() if key != "launch"}
    ).run()

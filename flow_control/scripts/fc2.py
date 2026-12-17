"""Run an FC2 program. The CLI has already loaded any requested plugins."""

from typing import Any

from flow_control.fc2 import Runtime, register_builtins


def run(config: dict[str, Any]) -> None:
    register_builtins()
    Runtime.model_validate(config).run()

"""Generate JSON schemas for all trainer / inference config types.

Usage:
    flow-control schema [--output-dir DIR]
"""

import json
from pathlib import Path

from pydantic import TypeAdapter
from rich import print

DEFAULT_OUTPUT_DIR = "schema"


def _inject_schema_field(schema_dict: dict) -> dict:
    if "properties" not in schema_dict:
        schema_dict["properties"] = {}

    schema_dict["properties"]["$schema"] = {
        "title": "JSON Schema",
        "description": "VS Code schema declaration.",
        "type": "string",
    }
    # VSCode exclusive field to allow trailing commas in JSON files
    schema_dict["allowTrailingCommas"] = True
    return schema_dict


def generate_schemas() -> dict[str, dict]:
    """Return a mapping of config name -> JSON schema dict.

    One schema per registered trainer (``trainer_registry``) plus the standalone
    ``preprocess`` / ``pack`` / ``serve`` / ``reward-server`` configs, and ``fc2``: the
    FC2 ``Runtime`` plus the optional ``launch`` section that only ``fc2-launch``
    reads. ``import_builtin_trainers`` registers the
    built-ins; any plugin trainers loaded via a config's ``imports`` (see ``run``)
    are already in the registry and get a schema too. Importing a config class
    builds + caches its pydantic core schema, freezing the registry-backed unions,
    so plugins must be loaded before this.
    """
    from flow_control.data.pack import PackConfig
    from flow_control.fc2 import Runtime, register_builtins
    from flow_control.scripts.fc2_launch import LaunchConfig
    from flow_control.scripts.preprocess import PreprocessConfig
    from flow_control.scripts.reward_server import RewardServerConfig
    from flow_control.serving.config import ServeConfig
    from flow_control.training import import_builtin_trainers
    from flow_control.training.mixins import trainer_registry

    import_builtin_trainers()
    schemas = {
        tag: TypeAdapter(cls).json_schema()
        for tag, cls in sorted(trainer_registry.members().items())
    }
    schemas["preprocess"] = TypeAdapter(PreprocessConfig).json_schema()
    schemas["pack"] = TypeAdapter(PackConfig).json_schema()
    schemas["serve"] = TypeAdapter(ServeConfig).json_schema()
    schemas["reward-server"] = TypeAdapter(RewardServerConfig).json_schema()
    register_builtins()
    schemas["fc2"] = Runtime.model_json_schema()
    schemas["fc2"]["properties"]["launch"] = LaunchConfig.model_json_schema()
    return {name: _inject_schema_field(schema) for name, schema in schemas.items()}


def run(output_dir: str = DEFAULT_OUTPUT_DIR, config_path: str | None = None) -> None:
    """Generate schemas and write them to the output directory.

    If ``config_path`` is given, its ``imports`` plugin modules are loaded
    before the config classes are imported/schema-built, so the emitted schemas
    include that config's plugin members. With no config the core-only schemas
    are emitted.
    """
    if config_path is not None:
        from flow_control.utils.config import load_config_file
        from flow_control.utils.registry import load_plugins

        config = load_config_file(config_path)
        load_plugins(config.get("imports", []))

    schemas = generate_schemas()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, schema in schemas.items():
        path = out / f"{name}.schema.json"
        path.write_text(json.dumps(schema, indent=2) + "\n")
        print(f"Wrote {path}")
    print(
        "\n[red]If your IDE caches JSON schemas (e.g. VSCode), "
        "reload the window to pick up the updated schemas.[/red]"
    )

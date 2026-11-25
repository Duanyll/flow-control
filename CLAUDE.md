# Instructions for agents working on the `flow_control` module

This is the `flow_control` module, which provides training utilities for flow-matching Diffusion Transformers (DiTs).

## Package management

Use `uv` for package management. Rules to follow:

1. Use `uv add`, `uv remove` commands to manage dependencies, never edit `pyproject.toml` directly.
2. To run python scripts, use `uv run <script>` or `uv run -m <module>`, never directly call `python <script>` or `python -m <module>`.
3. Before adding a dependency, read `docs/overview/dependencies.md`: one environment, version floors only, and how to judge a deep-learning package.

## Type hints and linting

Use `ty` for type checking, and `ruff` for linting and formatting, with commands:

```bash
uv run ty check <path_to_check>
uv run ruff format <path_to_format>
uv run ruff check --fix <path_to_check>
```

1. Maintain type hints in the code. We use Python 3.12, so prefer using `dict`, `list`, `|`, etc. over `Dict`, `List`, `Union` from `typing`.
2. Use Ruff to check and fix style issues by first running `uv run ruff format <file>` and then `uv run ruff check --fix <file>`, then manually fix remaining issues if any. Fix the underlying issue rather than adding `# noqa`.
3. The automated diagnostics from IDE after you edit the code may be stale or incorrect. Call above CLI commands to get accurate diagnostics.
4. Silence a diagnostic only when the code is right and ty cannot see why, and say why in a comment. Use `# ty: ignore[rule]`, never a bare `# type: ignore` — ty reports suppressions that no longer suppress anything, and only its own spelling names the rule.

## Code structure

1. The main code for the `flow_control` module is located in the `flow_control` directory.
2. The entrypoint scripts facing users are located in the `flow_control/scripts` directory.
3. Batched inference and evaluation is in `flow_control/training/inference.py`.

## Coding conventions

### Pydantic patterns

We prefer to: **Pass data through function arguments, and store configuration in Pydantic models.**

1. We extend `pydantic.BaseModel` to define classes for configuration, avoid spread untyped kwargs and dicts in the code.
2. Behaviours are preferred to be methods of the config class.
3. To regenerate jsonc config schmema after editing the Pydantic models, run `uv run flow-control schema`.

### Logging and printing

1. Avoid using `print()` directly in library code. We use `rich` for fancy logging and printing. Import      `get_logger` for logging messages, and explicitly pass the `console` instance for any rich printing:
   ```python
   from flow_control.utils.logging import get_logger, console
   logger = get_logger(__name__)
   logger.info("This is an info message")             # logger is a `logging.Logger` instance 
   console.print("This is a message to the console")  # console is a `rich.console.Console` instance
   ```
   They have been configured to work correctly in multiprocessing and distributed training.
2. To print something in `if __name__ == "__main__":` block for quick testing and debugging, use `from rich import print` ONLY in that block.

### Batch processing and Tensor operations

1. Prefer `einops` for tensor operations, instead of directly using `view()`, `reshape()`, `permute()`, etc. 
2. Prefer to pass images as `torch.Tensor` in `BCHW` format and in `[0, 1]` range. You may find `pil_to_tensor` and `tensor_to_pil` functions in `flow_control.utils.tensor` useful.
3. True micro-batching is optionally implemented at `ModelAdapter` level, outer code could make use of it for throughput. Non-batched sequential operations are acceptable in non-performance-critical code.

## Output layout

Only `examples/` is tracked; `local/` (machine-specific launchers + in-progress
experiment configs), `data/`, `demo/`, `draft/` are gitignored. Read docs/README.md and docs/overview/repo-layout.md
for details.

## Workflow

1. Read related existing code if you want to add a new feature, and follow the existing patterns.
2. Write self-contained, minimal test code in `if __name__ == "__main__":` block to verify your code works as expected, and to provide usage examples. 
3. Make sure you fix all linting and type errors.
4. Review your changes against the following criteria with subagents:
   - Is it correct?
   - Is it minimal? Is all repeated code removed?
   - Is it consistent with other parts of the codebase?
   - We need clear and useful warning/error messages, but do not guard against untriggerable corner cases.
   - Are the tests non-trival and useful? If not, remove it.
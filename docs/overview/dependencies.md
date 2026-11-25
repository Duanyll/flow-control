# Dependencies

Everything in the repo runs in one environment, the one `pyproject.toml` and `uv.lock` define. A model, metric or baseline adapts to that environment, never the other way round.

## The Environment

- `uv` manages it: `uv add` / `uv remove` change dependencies, `uv run` runs code. Dependencies in `pyproject.toml` are never edited by hand.
- Every algorithm in `flow_control/` runs in this environment: no second venv, conda env or container for one implementation, and `requires-python` is never lowered for one.
- Version specifiers are floors (`>=`), never `==` pins or upper caps, dev tools included. `uv.lock` already makes an install reproducible, so a cap only blocks `uv lock --upgrade`. Environment markers restrict platforms only (`sys_platform == 'linux' or sys_platform == 'win32'` for packages without macOS wheels).
- torch, diffusers and transformers follow the latest release; diffusers comes from a pinned `main` revision in `[tool.uv.sources]` when a model needs unreleased code. When an upgrade breaks a model, fix the model code.

## Choosing a Dependency

What to check depends on who wrote the package.

- **General software** (HTTP, serialization, file formats, CLI): prefer the mainstream, actively maintained package.
- **Deep-learning community code** (a paper's reference implementation, a model or metric zoo): check the packaging before adding it. Accept it only if it is
  - well packaged and actively maintained: it declares what inference needs, pins nothing with `==`, caps nothing, and pulls in no training-only stack (deepspeed, trl, fairscale, mmcv, pytorch-lightning); or
  - simple enough to keep working unmaintained: a few modules on top of torch and numpy.

  Otherwise take only the inference path: reimplement it on the mainline transformers / diffusers classes when the architecture is there, or vendor it into `flow_control/third_party/`.
- No shadow dependencies: every package that code under `flow_control/` imports, `third_party/` included, is declared directly in `pyproject.toml`, not reached through another package's requirements. `uv run --with deptry deptry flow_control` lists violations as `DEP003`.

## Optional Backends

A heavy backend that a single scorer needs goes into a dependency group (`iqa`: pyiqa; `ocr`: rapidocr and onnxruntime-gpu). The scorer imports it lazily, and on a missing module raises an error that names the group (`_import_pyiqa` in `rewards/scorers/iqa.py`). `[tool.uv] default-groups` lists the groups a plain `uv sync` installs; it removes the others.

## Vendored Code

`flow_control/third_party/` holds inference code from upstream projects whose packages fail the checks above. Each file names its source and license and changes the original as little as possible; vendored code imports nothing from the rest of `flow_control` ([third_party/CLAUDE.md](../../flow_control/third_party/CLAUDE.md)). ty does not check the directory.

| Directory | Upstream | Why vendored |
|---|---|---|
| `imagereward/` | THUDM/ImageReward | The package pins `timm==0.6.13` and `fairscale==0.4.13` |
| `clip_benchmark_zeroshot.py` | LAION-AI/CLIP_benchmark | Two functions; the package caps scikit-learn and pulls pycocoevalcap and webdataset |
| `mask2former/` | open-mmlab mmdetection / mmcv | The mmcv / mmdet / mmengine stack |
| `taming/` | CompVis/taming-transformers | One 2021 release that requires pytorch-lightning |
| `hidream_o1/` | HiDream-ai/HiDream-O1-Image | Not packaged; the model is in neither diffusers nor transformers |

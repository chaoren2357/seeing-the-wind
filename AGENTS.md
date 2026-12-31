# Agent guide

Run commands from the repository root. Keep dependency versions pinned.

## Setup and smoke test

Check `uname -sm` (Linux x86_64), `nvidia-smi` (driver ≥525, 4 GB free), `df -h .` (8 GB free), and `uv --version`.
There is no CPU mode. Stop and report any unmet requirement.
If example inputs are missing, follow the [Quick start](README.md#quick-start) download step.

```bash
uv sync && source .venv/bin/activate
python -m seeingthewind.train configs/leaf.yaml --frames 2 output=outputs/check
python -m seeingthewind.render outputs/check
```

Expect mean position error below 0.6 mm.
The Young's modulus cap is expected. Inspect `outputs/check/video.mp4`, then delete `outputs/check`.

## Examples

- Train directly on the supplied scenes. Use `data/rebuild/` for the optional preparation examples.
- Run one case per GPU. Run `train` in the background and log its output.
- Compare position errors with the [case table](docs/details.md#examples). For `ficus`, expect 20–25% magnitude
  error and 7–11° direction error.
- Show the user `outputs/<case>/video.mp4`. Keep the original scene data for rendering and transfer.

## New videos

Use the [README checklist and config](README.md#use-your-own-video). Install each preprocessing model in a separate
environment. Smooth depth within each part and remove border outliers. Check the capture interval, since acceleration
from rest scales with `1 / frame_dt²` for a fixed displacement.

Inspect each step. If `prepare` reports over 2 px reprojection error or over 2% stretch, check tracks and depth first.

If the user's preferred method for estimating material properties is unclear, ask first.

- Get permission before running `seeingthewind.material`. It sends the first frame and an isolated view of each part
  to the paid OpenAI API. The user sets `OPENAI_API_KEY`. Never print it or write it to a file.
- For manual estimates, use `PROMPT` in `seeingthewind/material.py` with the first frame. Record the model name in `model`.

Check density and Young's modulus. Rough values are 800 kg/m³ and 2 × 10⁹ Pa for paper,
500 kg/m³ and 10⁸–10¹⁰ Pa for leaves.

Preview before fitting the full sequence. `--frames N` counts intervals, from 1 to the last tracked frame index.

```bash
python -m seeingthewind.train configs/my_video.yaml --frames 10 output=outputs/test
python -m seeingthewind.render outputs/test
```

Inspect the video and aim for position error below 2% of the object's size. Test overrides on the preview first.

| Problem | Try |
| --- | --- |
| Unstable simulation | Decrease `simulation.substep_dt` |
| Too little motion | Decrease `training.small_force` or increase `training.lr` |
| Strong or flickering forces at rest | Increase `training.small_force` or `training.noise_fraction` |
| Rough edges | `scene.neighbors=48`, `simulation.normal_stiffness=1.0` |
| Parts stick together | Increase `scene.part_spacing` |
| Object reaches the boundary | Increase `scene.margin` |
| GPU out of memory | Decrease `scene.free_fraction` |

## Code changes

- Keep one step or component per module. Document new settings in `configs/base.yaml`.
- Run `uvx ruff check . && uvx ruff format --check .` before finishing.
- For field, simulator, or training changes, run `ficus` and compare metrics.
- For rendering changes, run `leaf` and inspect the video.
- For preparation changes, rebuild `leaf` as in the README, train on the rebuilt scene and inspect the render.
  Expect about 1.12 px reprojection error and 0.7% stretch.
- Never commit `data/` or `outputs/`.

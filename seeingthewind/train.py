"""Recovers the force field that explains the motion of an object in a video.

Usage: python -m seeingthewind.train configs/leaf.yaml [--frames N] [key=value ...]

The script fits one force for each interval between two video frames, in the order of the video. Each fit starts from
the simulated state at the end of the interval before, and from zero force. It searches for the force that moves the
free particles to their tracked positions in the next video frame. Clamped particles, which a hand or a clip holds,
follow their tracked motion.

Reads gaussians.ply, parts.npy, clamped.npy, tracks.npy, and material.json from the data folder of the case.
Writes to the `output` folder of the config, for T intervals and n simulated particles:
  config.yaml  the settings of this run
  motion.npz   gaussians [n]: index of each particle in gaussians.ply
               positions [T + 1, n, 3]: tracked start positions, then the simulated ones after each interval, in m
               deformations [T + 1, n, 3, 3]: deformation gradient of each particle at the same times
               forces [T, n, 3]: force per unit volume on each particle during the pulse, in N/m^3
               field [T, 24, 24, 24, 3]: the same force on a grid over the simulated cube, indexed by x, y, z
               errors [T]: mean distance of the free particles from their tracked positions, in m
"""

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from .config import argument_parser, load_config
from .field import CausalTriplane
from .scene import Scene


def fit_frame(t, simulator, field, scene, cfg):
    """Fits the force of interval t, from video frame t to t + 1.

    Leaves the field with the best weights, and the simulator at the end of the interval, moved by the best force.

    Returns a dict of the best epoch: its score, mean position error in m, force [n, 3], weights, and simulator state.
    """
    clamped = scene.simulated_clamped
    now, target = scene.observed(t), scene.observed(t + 1)
    noise = max(cfg.noise_floor, cfg.noise_fraction * (target - now)[~clamped].norm(dim=1).mean().item())

    start = simulator.snapshot()
    field.start_frame(t)
    optimizer = torch.optim.Adam(field.parameters(), lr=cfg.lr, eps=cfg.adam_eps)
    best, stale = {"score": math.inf}, 0
    for epoch in range(cfg.epochs):
        simulator.restore(start)
        force = field(scene.to_world(start["x"]), t)
        x = simulator.step_frame(force, now[clamped], target[clamped])
        distance = (x - target)[~clamped].norm(dim=1)
        # Each fit starts at zero force. The small constant keeps the gradient of the square root finite there
        acceleration = (force / scene.density[:, None])[~clamped]
        strength = (acceleration.square().sum(1) + 1e-4).sqrt().mean()
        score = (distance * (distance > noise)).mean() + cfg.small_force * simulator.free_motion * strength
        loss = (
            score
            + cfg.spatial_smoothness * field.spatial_smoothness()
            + cfg.temporal_smoothness * field.temporal_smoothness(t)
        )

        stale += 1
        if score.item() < best["score"]:
            weights = {name: value.clone() for name, value in field.state_dict().items()}
            best = {
                "score": score.item(),
                "error": distance.mean().item(),
                "force": force.detach(),
                "weights": weights,
                "state": simulator.snapshot(),
            }
            stale = 0
        if stale >= cfg.patience or (epoch >= cfg.min_epochs and best["error"] < cfg.tolerance):
            break
        if stale and stale % cfg.lr_patience == 0:  # Go back to the best weights and take smaller steps
            field.load_state_dict(best["weights"])
            for group in optimizer.param_groups:
                group["lr"] *= cfg.lr_decay
            continue
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    field.load_state_dict(best["weights"])
    simulator.restore(best["state"])
    return best


def save_run(output, cfg, **motion):
    """Keep the last completed fit until both new files have been written."""
    config = output / "config.yaml"
    archive = output / "motion.npz"
    with tempfile.TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        np.savez(stage / archive.name, **motion)
        OmegaConf.save(cfg, stage / config.name)

        # Readers open the config first. Take it out of view until the new motion is in place.
        previous = stage / "previous"
        previous.mkdir()
        try:
            for path in (config, archive):
                if path.is_file():
                    path.replace(previous / path.name)
            for path in (archive, config):
                (stage / path.name).replace(path)
        except BaseException:
            for path in (archive, config):
                if (previous / path.name).exists():
                    (previous / path.name).replace(path)
                elif not (stage / path.name).exists():
                    path.unlink(missing_ok=True)
            raise


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--frames", type=int, help="fit the first N intervals between consecutive frames")
    args = parser.parse_intermixed_args()  # Allows options between the overrides
    cfg = load_config(args)
    torch.manual_seed(cfg.training.seed)
    scene = Scene(cfg.scene)
    available = scene.track_frames[-1]
    n_frames = available if args.frames is None else args.frames
    if not 1 <= n_frames <= available:
        parser.error(f"--frames must be between 1 and {available} for this scene")

    simulator = scene.simulator(cfg.simulation)
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    field = CausalTriplane(n_frames, scene.corner, scene.size, scene.density.mean().item(), cfg.field).to(scene.device)

    positions, deformations = [scene.to_world(scene.observed(0))], [simulator.snapshot()["F"]]
    forces, grids, errors = [], [], []
    for t in (progress := tqdm(range(n_frames), desc="Frames")):
        best = fit_frame(t, simulator, field, scene, cfg.training)
        positions.append(scene.to_world(best["state"]["x"]))
        deformations.append(best["state"]["F"])
        forces.append(best["force"])
        grids.append(field.sample_grid(t))  # Now, because the next fit also changes the weights that all t share
        errors.append(best["error"])
        progress.write(f"frame {t:3d}  position error {1000 * best['error']:.2f} mm", file=sys.stderr)

    save_run(
        output,
        cfg,
        gaussians=scene.simulated.cpu().numpy(),
        positions=torch.stack(positions).cpu().numpy(),
        deformations=torch.stack(deformations).cpu().numpy(),
        forces=torch.stack(forces).cpu().numpy(),
        field=torch.stack(grids).cpu().numpy(),
        errors=np.array(errors),
    )
    print(f"Mean position error: {1000 * np.mean(errors):.2f} mm. Saved {output}/motion.npz")


if __name__ == "__main__":
    main()

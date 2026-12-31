"""Makes a test case with known forces: an object in a simulated wind.

Usage: python -m seeingthewind.synthesize configs/ficus.yaml scene.path=data/rebuild/ficus [key=value ...]

Reads object.ply, the object as 3D Gaussians, from the data folder of the case (`scene.path` in the config).
Writes to the same folder:
  gaussians.ply, parts.npy, clamped.npy, material.json  the object and what holds it
  tracks.npy  3D positions of the Gaussians in each frame, in meters
  truth/      motion.npz with the true motion and forces for seeingthewind.evaluate, and video.mp4 with their arrows
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from .config import argument_parser, load_config
from .field import cube_grid
from .render import render_video
from .scene import Gaussians, Scene


def wind(x, t, cfg):
    """Returns the force per unit volume [..., 3] in N/m^3 at the world positions x [..., 3] in interval t.

    The wind comes in gusts and swings to both sides of the x axis. Its strength also changes with the height z.

    cfg: the `wind` section of the config
    """
    phase = 2 * math.pi * t / cfg.frames
    angle = cfg.turn * math.sin(phase)
    direction = torch.tensor([math.cos(angle), math.sin(angle), 0.2], device=x.device)
    gust = (1 - math.cos(cfg.gusts * phase)) / 2
    side = 1 + cfg.variation * torch.sin(math.pi * x[..., 2:] / cfg.wavelength + phase)
    return cfg.strength * gust * side * direction


def simulate(scene, cfg, force, n_frames, folder):
    """Moves the object of a scene by known forces, and writes motion.npz to a folder. See train.py for its content.

    The clamped part of the object stays where it is.

    Args:
        scene: the `Scene` of the object
        cfg: the whole config
        force: function that returns the force per unit volume [..., 3] for world positions [..., 3] and an interval t
        n_frames: number of intervals
        folder: path of the folder. This function creates it if it is missing
    """
    simulator = scene.simulator(cfg.simulation)
    held = scene.observed(0)[scene.simulated_clamped]
    grid = cube_grid(scene.corner, scene.size)
    positions, deformations = [scene.to_world(scene.observed(0))], [simulator.snapshot()["F"]]
    forces, field = [], []
    for t in tqdm(range(n_frames), desc="Frames"):
        forces.append(force(positions[-1], t))
        field.append(force(grid, t))
        positions.append(scene.to_world(simulator.step_frame(forces[-1], held, held)))
        deformations.append(simulator.snapshot()["F"])
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(
        folder / "motion.npz",
        gaussians=scene.simulated.cpu().numpy(),
        positions=torch.stack(positions).cpu().numpy(),
        deformations=torch.stack(deformations).cpu().numpy(),
        forces=torch.stack(forces).cpu().numpy(),
        field=torch.stack(field).cpu().numpy(),
    )


def main():
    cfg = load_config(argument_parser(__doc__).parse_args())
    folder = Path(cfg.scene.path)

    gaussians = Gaussians.load(folder / "object.ply", "cuda")
    gaussians = gaussians[gaussians.opacities > 0.02]  # The simulation would treat invisible ones as solid
    gaussians.save(folder / "gaussians.ply")
    means = gaussians.means.cpu().numpy()
    np.save(folder / "parts.npy", np.ones(len(means), np.uint8))
    np.save(folder / "clamped.npy", means[:, 2] < cfg.wind.clamped_below)
    np.save(folder / "tracks.npy", np.stack([means] * (cfg.wind.frames + 1)))  # At rest, until the motion is known
    (folder / "material.json").write_text(json.dumps([OmegaConf.to_container(cfg.material)]))

    scene, truth = Scene(cfg.scene), folder / "truth"
    simulate(scene, cfg, lambda x, t: wind(x, t, cfg.wind), cfg.wind.frames, truth)
    (positions,) = scene.load_motion(truth, "positions")
    np.save(folder / "tracks.npy", np.stack([scene.all_positions(x, t).cpu().numpy() for t, x in enumerate(positions)]))
    render_video(cfg, truth)


if __name__ == "__main__":
    main()

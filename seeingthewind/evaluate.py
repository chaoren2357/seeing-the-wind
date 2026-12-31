"""Compares the recovered forces of a synthetic case with the true ones.

Usage: python -m seeingthewind.evaluate outputs/ficus

Run it after the training of a case from seeingthewind.synthesize. It prints:
  Force  mean relative error of the magnitude, and mean angle to the true force, over the free particles
  PSNR   similarity of the rendered images to the true ones, in dB. Higher is better
The force errors use only windy intervals, whose mean true force is above 10 percent of the largest one. The PSNR is
printed for all intervals and for the windy ones.
"""

import argparse
import math
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .camera import Camera
from .scene import Scene


def psnr(frame_mse):
    """Returns the PSNR in dB, as text, for the mean squared errors [T] of images with values from 0 to 1.

    Averages the errors before the logarithm, because an exact image alone has an infinite PSNR.
    """
    mse = frame_mse.mean().item()
    return "identical images" if mse == 0 else f"{-10 * math.log10(mse):.2f} dB"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="output folder of the training")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.run / "config.yaml")
    scene, camera = Scene(cfg.scene), Camera(cfg.camera)

    names = "positions", "deformations", "forces"
    *motion, forces = scene.load_motion(args.run, *names)
    *true_motion, true_forces = scene.load_motion(Path(cfg.scene.path) / "truth", *names)
    if not 0 < len(forces) <= len(true_forces):
        raise ValueError("The fitted sequence must cover at least one interval and fit within the ground truth")
    free = ~scene.simulated_clamped
    force, truth = forces[:, free], true_forces[: len(forces), free]
    # Without wind, the direction and the relative error of the force have no meaning
    strength = truth.norm(dim=2)
    mean_strength = strength.mean(1)
    windy = mean_strength > 0.1 * mean_strength.max()

    squares = []
    for t in range(1, len(forces) + 1):
        image, target = (
            camera.render(scene.gaussians, scene.all_positions(x[t], t), deformations=scene.all_deformations(D[t]))
            for x, D in (motion, true_motion)
        )
        squares.append((image - target).square().mean())
    mse = torch.stack(squares)
    print(f"PSNR (all intervals, n={len(forces)}): {psnr(mse)}")
    if not windy.any():
        print("Force errors and PSNR for windy intervals: N/A (no wind in the evaluated intervals)")
        return
    print(f"PSNR (windy intervals, n={windy.sum().item()}): {psnr(mse[windy])}")
    valid = windy[:, None] & (strength > 0)
    magnitude = (force[valid].norm(dim=1) - strength[valid]).abs() / strength[valid]
    direction = torch.cosine_similarity(force[valid], truth[valid], dim=1).clamp(-1, 1).acos().rad2deg()
    print(f"Force: magnitude error {100 * magnitude.mean():.1f} %, direction error {direction.mean():.1f} degrees")


if __name__ == "__main__":
    main()

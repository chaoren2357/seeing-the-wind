"""Replaces the object in a video by a picture that moves in the recovered force field.

Usage: python -m seeingthewind.transfer outputs/leaf data/transfer/note [--strength 50] [key=value ...]

Reads config.yaml and motion.npz from the output folder of seeingthewind.train, and from the folder of the picture:
  picture.png    RGBA, as large as the video, transparent around the new object
  clamped.png    [H, W], not 0 where something holds the new object
  material.json  the material of the new object
Saves video.mp4 and motion.npz under <run>/transfer/<picture folder name>/.
Writes gaussians.ply, parts.npy, clamped.npy, and tracks.npy in the picture folder.
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from .camera import Camera
from .prepare import fit_gaussians
from .render import render_video
from .scene import Scene
from .synthesize import simulate


def make_sheet(folder, depth, camera, n_frames):
    """Writes the files of a `Scene` to the folder of the picture: the picture as a flat sheet that faces the camera.

    depth: distance from the camera, in m
    n_frames: number of intervals that the sheet will move
    """
    picture = torch.tensor(imageio.imread(folder / "picture.png"), device="cuda") / 255
    mask = picture[..., 3] > 0.5
    gaussians = fit_gaussians(picture[..., :3], mask, torch.full_like(picture[..., 0], depth), camera)
    gaussians.save(folder / "gaussians.ply")
    np.save(folder / "parts.npy", np.zeros(len(gaussians.means), np.uint8))
    np.save(folder / "clamped.npy", imageio.imread(folder / "clamped.png")[mask.cpu().numpy()] > 0)
    np.save(folder / "tracks.npy", np.stack([gaussians.means.cpu().numpy()] * (n_frames + 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="output folder of the training with the recovered force field")
    parser.add_argument("picture", type=Path, help="folder of the picture")
    parser.add_argument("overrides", nargs="*", help="config values to change, e.g. simulation.normal_stiffness=1.0")
    parser.add_argument("--strength", type=float, default=1.0, help="makes the forces stronger or weaker")
    args = parser.parse_intermixed_args()  # Allows options between the overrides
    cfg = OmegaConf.load(args.run / "config.yaml")
    video = Path(cfg.scene.path) / "video.mp4"

    filmed = Scene(cfg.scene)
    field = args.strength * torch.tensor(np.load(args.run / "motion.npz")["field"], device=filmed.device)

    def recovered_force(x, t):
        """Returns the recovered force [..., 3] at the world positions x [..., 3] in interval t.

        Outside of the cube of the training, it is the force at the border of the cube.
        """
        grid = 2 * (x - filmed.corner) / filmed.size - 1
        values = field[t].permute(3, 2, 1, 0)[None]  # [1, 3, z, y, x], as grid_sample needs it
        force = F.grid_sample(values, grid.view(1, 1, 1, -1, 3), padding_mode="border", align_corners=True)
        return force.view(3, -1).T.reshape(x.shape)

    depth = filmed.gaussians.means[:, 2].median().item()
    make_sheet(args.picture, depth, Camera(cfg.camera), len(field))
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    cfg.scene.path, cfg.scene.track_frames = str(args.picture), None
    scene = Scene(cfg.scene)
    output = args.run / "transfer" / args.picture.resolve().name
    simulate(scene, cfg, recovered_force, len(field), output)
    render_video(cfg, output, video, replaced=filmed)


if __name__ == "__main__":
    main()

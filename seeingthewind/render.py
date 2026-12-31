"""Makes a video of a finished training: on the left the input video, on the right the simulation with force arrows.

For a synthetic case, the left side also shows arrows, of the true force.

Usage: python -m seeingthewind.render outputs/leaf [--arrows N] [--fps N]

Reads config.yaml and motion.npz from the output folder of seeingthewind.train, and the data folder of the case.
Writes video.mp4 to the output folder.
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from .camera import Camera
from .scene import Gaussians, Scene, rgb_to_sh

COLORS = [[0.35, 0.75, 1.00], [0.45, 0.95, 0.95], [0.95, 0.98, 0.75], [1.00, 0.75, 0.25], [1.00, 0.30, 0.15]]
NIGHT = [0.035, 0.05, 0.10]  # Background if `render.in_video` is false


def colormap(value):
    """Returns colors [N, 3] from blue to red for the values [N] from 0 to 1."""
    colors = torch.tensor(COLORS, device=value.device)
    position = value.clamp(0, 1) * (len(colors) - 1)
    index = position.long().clamp(max=len(colors) - 2)
    return torch.lerp(colors[index], colors[index + 1], (position - index)[:, None])


def make_arrows(tips, vectors, strength, opacity, radius, n=200):
    """Builds N arrows from n small Gaussians each. The shaft fades out at its tail, and the head is a cone.

    Args:
        tips: [N, 3] positions of the tips
        vectors: [N, 3] from the tail to the tip
        strength: [N] from 0 to 1, sets the color
        opacity: [N] from 0 to 1
        radius: of the shaft, in m
    """
    length = vectors.norm(dim=1, keepdim=True)
    s = torch.linspace(0, 1, n, device=tips.device).square()[None] * length  # Distance from the tip
    head = (0.4 * length).clamp(max=9 * radius)
    is_head = s < head
    means = tips[:, None] - s[..., None] * (vectors / length.clamp(min=1e-9))[:, None]
    scales = torch.where(is_head, 0.02 * radius + 0.22 * s, 0.7 * radius)
    fade = torch.where(is_head, 1.0, 1 - (s - head) / (length - head).clamp(min=1e-9))
    shade = torch.where(is_head, 1.0, 0.85)
    colors = colormap(strength)[:, None] * shade[..., None]
    count = means.shape[0] * n
    return Gaussians(
        means=means.reshape(-1, 3),
        quats=torch.tensor([1.0, 0, 0, 0], device=tips.device).expand(count, 4),
        scales=scales.reshape(-1, 1).expand(count, 3),
        opacities=(0.9 * fade * opacity[:, None]).reshape(-1),
        sh=rgb_to_sh(colors).reshape(-1, 1, 3),
    )


class ForceField:
    """Draws a force field as arrows that drift with the force. Call `render` once for each t, in order.

    To avoid flicker, the arrows show a weighted average of the force over five intervals. The color shows the strength,
    from blue for no force to red for the 95th percentile of the whole video. The length grows only with the square root
    of the strength, to keep weak forces visible.
    """

    def __init__(self, forces, scene, camera, n_arrows):
        """
        Args:
            forces: [T, n, n, n, 3] at the points of `cube_grid` over the simulated cube
            scene: gives the place and size of the cube
            camera: the `Camera` of the video
            n_arrows: number of arrows, at random places in the cube
        """
        kernel = torch.tensor([1.0, 2, 3, 2, 1], device=forces.device)[None, None] / 9
        smooth = F.conv1d(F.pad(forces.flatten(1).T[:, None], (2, 2), mode="replicate"), kernel)[:, 0].T.view_as(forces)
        self.forces = smooth.permute(0, 4, 3, 2, 1)  # [T, 3, z, y, x], as grid_sample needs it
        magnitudes = smooth.norm(dim=-1)
        self.strongest = magnitudes.quantile(0.95).item() or magnitudes.max().item()
        self.corner, self.size, self.camera = scene.corner, scene.size, camera
        generator = torch.Generator(scene.device).manual_seed(0)
        self.tips = torch.rand(n_arrows, 3, device=scene.device, generator=generator)  # In the cube, from 0 to 1

    def render(self, t, background):
        """Draws the arrows of interval t on the background. Returns an [H, W, 3] image, and moves the arrows on."""
        if self.strongest == 0 or len(self.tips) == 0:
            return background
        grid = (2 * self.tips - 1)[None, None, None]
        force = F.grid_sample(self.forces[t][None], grid, align_corners=True)[0, :, 0, 0].T
        strength = (force.norm(dim=1) / self.strongest).clamp(max=1)
        force = F.normalize(force) * strength.sqrt()[:, None]
        # Weak arrows and the arrows near the border of the cube fade out
        opacity = (self.tips.minimum(1 - self.tips).amin(1) / 0.08).clamp(max=1) * (strength / 0.1).clamp(max=1)
        tips = self.corner + self.size * self.tips
        arrows = make_arrows(tips, 0.2 * self.size * force, strength, opacity, radius=0.0012 * self.size)
        self.tips = (self.tips + 0.02 * force) % 1
        return self.camera.render(arrows, arrows.means, background)


def dark_scene(frame, transparency):
    """Darkens a video frame [H, W, 3] and removes the object. Its pixels get the colors around it.

    transparency: [H, W, 3] from 0 to 1, where 0 is covered by the object
    """
    cell = len(frame) // 60
    hidden = (transparency < 0.95).any(-1).float()[None]
    seen = 1 - F.max_pool2d(hidden, 2 * cell + 1, stride=1, padding=cell)  # Also leaves out a margin around the object
    layers = torch.cat([frame.permute(2, 0, 1) * seen, seen])[:, None]  # Red, green, blue, weight
    small = F.avg_pool2d(layers, cell)
    y, x = (torch.arange(-n, n + 1.0, device=frame.device) for n in small.shape[2:])
    kernel = 1 / (y[:, None] ** 2 + x**2 + 0.1) ** 2  # The near colors count the most
    small = F.conv2d(small, kernel[None, None], padding=small.shape[2:])
    around = F.interpolate(small[:3] / small[3:], frame.shape[:2], mode="bilinear")[:, 0]
    scene = (layers[:3, 0] + (1 - seen) * around).permute(1, 2, 0)
    return 0.45 * torch.lerp(scene.mean(-1, keepdim=True), scene, 0.6)


def render_video(cfg, folder, input_video=None, n_arrows=700, fps=15, replaced=None):
    """Writes video.mp4 to a folder that has a motion.npz.

    Args:
        cfg: the config of the case
        folder: folder of motion.npz
        input_video: path of the video for the left side, or None. `render.in_video` needs it
        n_arrows: number of force arrows
        fps: frames per second of the new video
        replaced: the `Scene` of the object in the input video, if the simulated object is a different one
    """
    scene, camera = Scene(cfg.scene), Camera(cfg.camera)
    filmed = replaced or scene
    gaussians = scene.gaussians
    positions, deformations, grid = scene.load_motion(folder, "positions", "deformations", "field")
    field = ForceField(grid, scene, camera, n_arrows)
    background = torch.tensor(NIGHT, device=scene.device)
    frames = imageio.get_reader(input_video) if input_video else None
    with imageio.get_writer(folder / "video.mp4", fps=fps, quality=9, macro_block_size=None) as writer:
        for t in range(len(grid)):
            if cfg.render.in_video:
                frame = torch.tensor(np.asarray(frames.get_data(t)), device=scene.device) / 255
                # The object looks the same on white and on black. So the difference shows where it is transparent
                white, black = (camera.render(filmed.gaussians, filmed.tracked(t), color) for color in (1.0, 0.0))
                background = dark_scene(frame, transparency=white - black)
            # The arrows are in the background, so the object also covers those in front of it
            image = camera.render(
                gaussians,
                scene.all_positions(positions[t], t),
                field.render(t, background),
                scene.all_deformations(deformations[t]),
            )
            image = (image * 255).round().byte().cpu().numpy()
            if frames:
                image = np.concatenate([frames.get_data(t), image], axis=1)
            writer.append_data(image)
    print(f"Saved {folder}/video.mp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="output folder of the training")
    parser.add_argument("--arrows", type=int, default=700, help="number of force arrows")
    parser.add_argument("--fps", type=int, default=15, help="frames per second of the video")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.run / "config.yaml")
    folder = Path(cfg.scene.path)
    truth = folder / "truth" / "video.mp4"  # Shows the true forces of a synthetic case
    render_video(cfg, args.run, truth if truth.exists() else folder / "video.mp4", args.arrows, args.fps)


if __name__ == "__main__":
    main()

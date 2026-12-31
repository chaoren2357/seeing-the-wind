"""Reconstructs the object in a video as 3D Gaussians, and their motion (Sec. 3.1 and 3.4 of the paper).

Usage: python -m seeingthewind.prepare configs/leaf.yaml scene.path=data/rebuild/leaf [key=value ...]

Reads from the data folder of the case (`scene.path` in the config):
  video.mp4
  mask.png     [H, W], first frame: 0 is the background, every other value is one part of the object. Number the parts
               in the order of their position, because `scene.part_spacing` separates parts with successive numbers
  clamped.png  [H, W], first frame: not 0 where something holds the object, such as a hand or a clip
  depth.npy    [H, W], first frame: depth in m, for example from the model UniDepth
  points.npz   points that a tracker such as CoTracker followed: tracks [P, T, 2] in pixels in the order x, y,
               visible [P, T] bool, and part [P], the value of mask.png at each point

Writes to the same folder, for N Gaussians and T frames:
  gaussians.ply  the Gaussians in the first frame, one for each pixel of the object
  parts.npy      [N], the value of mask.png
  clamped.npy    [N] bool
  tracks.npy     [T, N, 3], positions in m
"""

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F

from .camera import Camera
from .config import argument_parser, load_config
from .scene import Gaussians, rgb_to_sh


def fit_gaussians(image, mask, depth, camera, steps=300):
    """Fits one 3D Gaussian for each pixel of an object. The depth fixes the positions. The image gives the rest.

    image: [H, W, 3] with values from 0 to 1, mask: [H, W] bool, depth: [H, W] in m
    """
    v, u = mask.nonzero(as_tuple=True)
    means = camera.unproject(torch.stack([u, v], dim=1).float(), depth[v, u])
    n, device = len(means), means.device
    alpha = mask * F.avg_pool2d(mask[None].float(), 3, stride=1, padding=1)[0]  # Smooth border, to avoid jagged edges
    target = 1 - alpha[..., None] * (1 - image)
    pixel_size = (depth[v, u] / camera.intrinsics[0, 0].item())[:, None].expand(n, 3)
    log_scales = (0.6 * pixel_size).log().clone().requires_grad_()
    logits = torch.full((n,), 2.0, device=device, requires_grad=True)
    sh = rgb_to_sh(image[v, u])[:, None].requires_grad_()
    quats = torch.tensor([1.0, 0, 0, 0], device=device).expand(n, 4)

    def gaussians():
        return Gaussians(means, quats, log_scales.exp(), logits.sigmoid(), sh)

    optimizer = torch.optim.Adam([{"params": [log_scales, sh], "lr": 0.005}, {"params": [logits], "lr": 0.05}])
    for _ in range(steps):
        optimizer.zero_grad()
        (camera.render(gaussians(), means) - target).abs().mean().backward()
        optimizer.step()
        log_scales.data.clamp_(max=pixel_size.log())  # In m. Without this limit, holes open when the object moves
    return gaussians()


def lift_points(start, tracks, visible, part, camera, cfg):
    """Finds the 3D positions [T, P, 3] of P tracked points in T video frames, in world space.

    The projected points follow the 2D tracks. The depth is only known in the first frame. After it, two penalties
    replace the depth: the distances between the points of a part stay the same, and the points move smoothly.

    Args:
        start: [P, 3] positions in the first frame, also the first guess for all other frames
        tracks: [T, P, 2] in pixels
        visible: [T, P] bool
        part: [P] number of the part of each point
        camera: the `Camera` of the video
        cfg: the `tracking` section of the config
    """
    observations = visible.nonzero(as_tuple=True)
    if len(observations[0]) == 0:
        raise ValueError("At least one tracked point must be visible")
    observed = tracks[observations]
    points = start.repeat(len(tracks), 1, 1).requires_grad_()
    i, j = (part[:, None] == part).triu(1).nonzero(as_tuple=True)
    length = (start[i] - start[j]).norm(dim=1)
    optimizer = torch.optim.Adam([points], lr=cfg.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.steps)
    for _ in range(cfg.steps):
        reprojection = (camera.project(points[observations]) - observed).norm(dim=1).mean()
        stretch = (points[:, i] - points[:, j]).norm(dim=2) / length - 1
        acceleration = (points[2:] - 2 * points[1:-1] + points[:-2]).norm(dim=2) / length.mean()
        loss = reprojection + cfg.rigidity * stretch.abs().mean() + cfg.smoothness * acceleration.mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    print(f"Tracked points: {reprojection:.2f} pixels from the tracks, {100 * stretch.abs().mean():.1f} % stretch")
    return points.detach()


def interpolation_weights(centers, pixels, smoothing=1e-3):
    """Returns the weights [N, P] that interpolate values from P centers [P, 2] to N pixels [N, 2].

    The interpolation is a thin-plate spline: it bends as little as possible between the centers. With a smoothing
    above 0, it does not have to match the values at the centers exactly.
    """

    def basis(a):
        r2 = torch.cdist(a, centers).square()
        return r2 * (r2 + 1e-12).log(), torch.cat([torch.ones_like(a[:, :1]), a], dim=1)

    n = len(centers)
    kernel, linear = basis(centers)
    system = torch.zeros(n + 3, n + 3, device=centers.device, dtype=centers.dtype)
    system[:n, :n] = kernel + smoothing * torch.eye(n, device=centers.device)
    system[:n, n:], system[n:, :n] = linear, linear.T
    return torch.cat(basis(pixels), dim=1) @ torch.linalg.inv(system)[:, :n]


def main():
    cfg = load_config(argument_parser(__doc__).parse_args())
    folder, device = Path(cfg.scene.path), "cuda"
    camera = Camera(cfg.camera, device)

    mask = torch.tensor(imageio.imread(folder / "mask.png"), device=device)
    depth = torch.tensor(np.load(folder / "depth.npy").astype(np.float32), device=device)
    image = torch.tensor(imageio.get_reader(folder / "video.mp4").get_data(0), device=device) / 255
    clamped = imageio.imread(folder / "clamped.png")[mask.cpu().numpy() > 0] > 0
    points = np.load(folder / "points.npz")
    tracks, visible, part = (torch.tensor(points[name], device=device) for name in ("tracks", "visible", "part"))
    tracks, visible = tracks.transpose(0, 1), visible.T

    gaussians = fit_gaussians(image, mask > 0, depth, camera)

    # Each tracked point starts at the depth of the nearest pixel of its part. A Gaussian follows the points of its part
    pixels, labels = (mask > 0).nonzero().flip(1).float(), mask[mask > 0]
    start = torch.zeros(len(part), 3, device=device)
    weights = torch.zeros(len(pixels), len(part), device=device)
    for label in part.unique():
        rows, columns = (labels == label).nonzero()[:, 0], (part == label).nonzero()[:, 0]
        ours, centers = pixels[rows], tracks[0, columns]
        nearest = torch.cdist(centers, ours).argmin(1)
        start[columns] = camera.unproject(centers, gaussians.means[rows[nearest], 2])
        size = ours.std()
        weights[rows[:, None], columns] = interpolation_weights(centers.double() / size, ours.double() / size).float()
    motion = lift_points(start, tracks, visible, part, camera, cfg.tracking) - start

    gaussians.save(folder / "gaussians.ply")
    np.save(folder / "parts.npy", labels.cpu().numpy())
    np.save(folder / "clamped.npy", clamped)
    # Without the motion in frame 0, the tracks start exactly at the Gaussians
    np.save(folder / "tracks.npy", (gaussians.means + weights @ (motion - motion[:1])).cpu().numpy())
    print(f"Saved the motion of {len(pixels)} Gaussians in {len(tracks)} frames to {folder}")


if __name__ == "__main__":
    main()

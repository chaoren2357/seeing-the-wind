"""Pinhole camera that renders 3D Gaussians and converts between pixels and 3D points.

In camera space, x points right, y points down, and z points away from the camera.
"""

import torch
import torch.nn.functional as F
from gsplat import rasterization


class Camera:
    """A camera at the origin that looks along +z, or a camera at `cfg.position` that looks at `cfg.target`.

    cfg: the `camera` section of the config. fx, fy, cx, and cy are in pixels
    """

    def __init__(self, cfg, device="cuda"):
        self.width, self.height = cfg.width, cfg.height
        self.intrinsics = torch.tensor([[cfg.fx, 0, cfg.cx], [0, cfg.fy, cfg.cy], [0, 0, 1.0]], device=device)
        self.view = torch.eye(4, device=device)  # From world space to camera space
        if "position" in cfg:  # In this case, z points up in world space
            position, target = torch.tensor(cfg.position), torch.tensor(cfg.target)
            forward = F.normalize(target - position, dim=0)
            right = F.normalize(torch.linalg.cross(forward, torch.tensor([0.0, 0, 1])), dim=0)
            rotation = torch.stack([right, torch.linalg.cross(forward, right), forward])
            self.view[:3, :3], self.view[:3, 3] = rotation, -rotation @ position

    def render(self, gaussians, positions, background=1.0, deformations=None):
        """Renders the Gaussians as an [H, W, 3] image with values from 0 to 1.

        positions: [N, 3] in world space, used instead of `gaussians.means`
        background: a gray value (1.0 is white), a color [3], or an image [H, W, 3]
        deformations: [N, 3, 3] deformation gradients, which turn and stretch the Gaussians. None = no deformation
        """
        covariances = None if deformations is None else gaussians.covariances(deformations)
        color, alpha, _ = rasterization(
            positions,
            gaussians.quats,
            gaussians.scales,
            gaussians.opacities,
            gaussians.sh,
            viewmats=self.view[None],
            Ks=self.intrinsics[None],
            width=self.width,
            height=self.height,
            sh_degree=int(gaussians.sh.shape[1] ** 0.5) - 1,
            covars=covariances,
        )
        return (color[0] + (1 - alpha[0]) * background).clamp(0, 1)

    def project(self, points):
        """Projects points [..., 3] in world space to pixel coordinates [..., 2] in the order x, y."""
        pixels = (points @ self.view[:3, :3].T + self.view[:3, 3]) @ self.intrinsics.T
        return pixels[..., :2] / pixels[..., 2:]

    def unproject(self, pixels, depth):
        """Returns the points [N, 3] in world space that the pixels [N, 2] show at the given depths [N]."""
        rays = torch.cat([pixels, torch.ones_like(pixels[:, :1])], dim=1) @ self.intrinsics.inverse().T
        return (rays * depth[:, None] - self.view[:3, 3]) @ self.view[:3, :3]

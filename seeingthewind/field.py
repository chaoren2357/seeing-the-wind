"""Neural network for a force field that changes over space and time (Sec. 3.2 of the paper).

Input: positions, and the number t of an interval between two video frames. Output: the force per unit volume there.
"""

from itertools import pairwise

import torch
import torch.nn.functional as F
from torch import nn


def mlp(in_dim, hidden_dim, out_dim, n_layers):
    dims = [in_dim] + [hidden_dim] * (n_layers - 1)
    layers = []
    for a, b in pairwise(dims):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(dims[-1], out_dim))


def cube_grid(corner, size, n=24):
    """Returns the points [n, n, n, 3] of a regular grid over a cube. The first index is x, then y, then z."""
    axis = torch.linspace(0, size, n, device=corner.device)
    return corner + torch.cartesian_prod(axis, axis, axis).unflatten(0, (n, n, n))


class CausalTriplane(nn.Module):
    """Computes the force field f(x, t) = D(g(x) + phi_t(g(x))).

    g: features of the position. A tri-plane stores them: three 2D grids of features, for the planes xy, xz, and yz
    phi_t: small MLP that adds the change over time. "Causal" means that phi_t starts from the weights of phi_{t-1}
    D: MLP that decodes the features to a force. Its last layer is different for each t and starts at zero force

    g and the other layers of D are the same for all t.
    """

    def __init__(self, n_frames, corner, size, density, cfg):
        """
        Args:
            n_frames: number of intervals between video frames, each with its own force
            corner, size: lowest corner [3] and edge length of the cube that the planes cover, in world space
            density: mean density of the object in kg/m^3. A heavier object needs a larger force for the same motion
            cfg: the `field` section of the config
        """
        super().__init__()
        self.corner, self.size = corner, size
        self.scale = cfg.scale * density
        channels = 3 * cfg.channels
        self.planes = nn.Parameter(torch.empty(3, cfg.channels, cfg.resolution, cfg.resolution))
        nn.init.normal_(self.planes, std=0.5)
        self.temporal = nn.ModuleList(mlp(channels, cfg.temporal_hidden, channels, n_layers=2) for _ in range(n_frames))
        hidden = cfg.decoder_hidden
        self.decoder = nn.Sequential(mlp(channels, hidden, hidden, cfg.decoder_layers - 1), nn.ReLU())
        self.output = nn.ModuleList(nn.Linear(hidden, 3) for _ in range(n_frames))
        for layer in self.decoder.modules():  # The default weights are smaller, which makes the fit slower
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        for layer in (self.temporal[0][-1], *self.output):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, t):
        """Returns the force per unit volume [N, 3] in N/m^3 at the world positions x [N, 3] in interval t."""
        x = 2 * (x - self.corner) / self.size - 1
        uv = torch.stack([x[:, [0, 1]], x[:, [0, 2]], x[:, [1, 2]]])[:, None]
        features = F.grid_sample(self.planes, uv, align_corners=True, padding_mode="border")
        features = features[:, :, 0].flatten(0, 1).T
        return self.scale * self.output[t](self.decoder(features + self.temporal[t](features)))

    @torch.no_grad()
    def sample_grid(self, t):
        """Returns the forces [n, n, n, 3] of interval t at the points of `cube_grid`."""
        grid = cube_grid(self.corner, self.size)
        return self(grid.flatten(0, 2), t).view_as(grid)

    @torch.no_grad()
    def start_frame(self, t):
        """Copies the weights of phi_{t-1} to phi_t. Call it before the fit of interval t."""
        if t > 0:
            self.temporal[t].load_state_dict(self.temporal[t - 1].state_dict())

    def spatial_smoothness(self):
        """Returns the mean squared difference between neighboring points of a plane, summed over the three planes."""
        dv = (self.planes[:, :, 1:] - self.planes[:, :, :-1]).square().mean()
        du = (self.planes[:, :, :, 1:] - self.planes[:, :, :, :-1]).square().mean()
        return 3 * (dv + du)

    def temporal_smoothness(self, t, window=2):
        """Returns the squared difference between the weights of phi_t and of the `window` MLPs before it."""
        loss = 0.0
        for offset in range(1, min(window, t) + 1):
            for new, old in zip(self.temporal[t].parameters(), self.temporal[t - offset].parameters()):
                loss = loss + (new - old.detach()).square().mean() / offset
        return loss

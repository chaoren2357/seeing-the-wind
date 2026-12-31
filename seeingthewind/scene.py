"""Loads the observed object: its 3D Gaussians, their tracked motion, and their material.

3D Gaussians are soft, colored ellipsoids. Many of them together render as an image of the object.
"""

import json
import math
from bisect import bisect_left
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement

from .simulator import Simulator


def rgb_to_sh(rgb):
    """Converts RGB from 0 to 1 to the spherical harmonics coefficient of degree 0: the same color from all sides."""
    return (rgb - 0.5) / 0.28209479


def load_materials(path):
    """Reads material.json, which has one entry for each of the M parts of the object.

    Returns [M, 5]: density, Young's modulus, Poisson's ratio, yield stress, and viscosity, all in SI units. The yield
    stress is infinite for elastic parts. The viscosity is 0 for all but viscoplastic parts.
    """
    materials = []
    for m in json.loads(path.read_text()):
        yield_stress = math.inf if m["type"] == "elastic" else m["yield_stress"]
        viscosity = m["viscosity"] if m["type"] == "viscoplastic" else 0.0
        materials.append([m["density"], m["youngs_modulus"], m["poisson_ratio"], yield_stress, viscosity])
    return torch.tensor(materials)


@dataclass
class Gaussians:
    means: torch.Tensor  # [N, 3]
    quats: torch.Tensor  # [N, 4], wxyz
    scales: torch.Tensor  # [N, 3], standard deviations in m
    opacities: torch.Tensor  # [N], 0 to 1
    sh: torch.Tensor  # [N, K, 3], color as K spherical harmonics coefficients

    @classmethod
    def load(cls, path, device):
        """Reads a PLY file in the format of the original 3D Gaussian Splatting code."""
        vertices = PlyData.read(path)["vertex"]

        def read(prefix):
            names = [p.name for p in vertices.properties if p.name.startswith(prefix)]
            names.sort(key=lambda name: int(name.rsplit("_", 1)[1]))
            columns = np.array([vertices[n] for n in names], dtype=np.float32).reshape(len(names), len(vertices.data))
            return torch.tensor(columns.T, device=device)

        means = np.stack([vertices[n] for n in "xyz"], axis=1)
        sh_dc = read("f_dc_")[:, None]
        sh_rest = read("f_rest_")  # Has no columns if the colors do not depend on the view
        sh_rest = sh_rest.reshape(len(sh_rest), 3, sh_rest.shape[1] // 3).transpose(1, 2)
        return cls(
            means=torch.tensor(means, dtype=torch.float32, device=device),
            quats=torch.nn.functional.normalize(read("rot_")),
            scales=read("scale_").exp(),
            opacities=torch.tensor(vertices["opacity"], dtype=torch.float32, device=device).sigmoid(),
            sh=torch.cat([sh_dc, sh_rest], dim=1),
        )

    def __getitem__(self, index):
        return Gaussians(*(getattr(self, field.name)[index] for field in fields(self)))

    def covariances(self, deformations):
        """Returns the covariance matrices D S D^T [N, 3, 3] after the deformations D [N, 3, 3] (Eq. 8 of the paper).

        S is the covariance matrix of the undeformed Gaussian, from its rotation and its scales.
        """
        w, x, y, z = self.quats.T
        rotation = torch.stack(
            [
                *(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
                *(2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
                *(2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
            ],
            dim=1,
        ).view(-1, 3, 3)
        axes = deformations @ rotation * self.scales[:, None]
        return axes @ axes.mT

    @torch.no_grad()
    def save(self, path):
        """Writes the PLY file that `load` reads."""
        columns = {name: self.means[:, i] for i, name in enumerate("xyz")}
        columns |= {f"f_dc_{i}": self.sh[:, 0, i] for i in range(3)}
        columns |= {f"f_rest_{i}": value for i, value in enumerate(self.sh[:, 1:].transpose(1, 2).flatten(1).T)}
        columns |= {"opacity": self.opacities.logit()}
        columns |= {f"scale_{i}": self.scales[:, i].log() for i in range(3)}
        columns |= {f"rot_{i}": self.quats[:, i] for i in range(4)}
        columns = {name: value.cpu().numpy() for name, value in columns.items()}
        vertices = np.rec.fromarrays(columns.values(), names=list(columns))
        PlyData([PlyElement.describe(np.asarray(vertices), "vertex")]).write(path)


class Scene:
    """Holds the N Gaussians of the object, their tracks, and the choice of the n Gaussians that are simulated.

    The tracks are in world space. The simulation runs in the cube [0, size]^3 with the object at its center:
    simulation = world + offset. In the simulation, parts that are close to each other stick together. So the offset
    also moves every second part back along z, by the edge length of the cube times `part_spacing`.
    """

    def __init__(self, cfg, device="cuda"):
        folder = Path(cfg.path)
        self.gaussians = Gaussians.load(folder / "gaussians.ply", device)
        self.tracks = torch.tensor(np.load(folder / "tracks.npy"), device=device)  # [K, N, 3]
        self.track_frames = list(cfg.track_frames or range(len(self.tracks)))  # Video frame of each of the K entries
        self.clamped = torch.tensor(np.load(folder / "clamped.npy"), device=device)  # [N] bool, held by something
        part = torch.tensor(np.load(folder / "parts.npy"), device=device).unique(return_inverse=True)[1]  # [N], from 0
        self.material = load_materials(folder / "material.json").to(device)[part]  # [N, 5]
        self.device = device

        means = self.gaussians.means
        low, high = means.amin(0), means.amax(0)
        self.size = (high - low).max().item() * cfg.margin
        self.corner = (low + high - self.size) / 2  # Lowest corner of the cube, in world space
        self.offset = (-self.corner).repeat(len(means), 1)  # [N, 3]
        self.offset[:, 2] += cfg.part_spacing * self.size * (part % 2 - 0.5)

        self.simulated = self._select(cfg)
        self.simulated_clamped = self.clamped[self.simulated]
        self.density = self.material[self.simulated, 0]  # [n], in kg/m^3
        self.normal = torch.pca_lowrank(means[~self.clamped], q=3)[2][:, 2]  # Of the sheet in the first frame
        self.neighbors, self.weights = self._nearest_simulated(k=cfg.neighbors)

    def _select(self, cfg):
        """Picks a random part of the clamped and of the free Gaussians for the simulation. Returns their indices."""
        random = np.random.RandomState(cfg.seed)
        clamped = self.clamped.cpu().numpy()
        parts = []
        for mask, fraction in ((clamped, cfg.clamped_fraction), (~clamped, cfg.free_fraction)):
            ids = mask.nonzero()[0]
            parts.append(ids[random.permutation(len(ids))[: int(len(ids) * fraction)]])
        return torch.tensor(np.sort(np.concatenate(parts)), device=self.device)

    def _nearest_simulated(self, k, chunk=2048):
        """Finds the k nearest simulated Gaussians of each Gaussian.

        Returns their places [N, k] in `simulated`, and weights [N, k] that decrease with the distance.
        """
        means = self.gaussians.means + self.offset  # The offset keeps a Gaussian from following another part
        neighbors, weights = [], []
        for points in means.split(chunk):
            # The default mode of cdist has large errors at distances as small as these
            distance = torch.cdist(points, means[self.simulated], compute_mode="donot_use_mm_for_euclid_dist")
            distance, index = distance.topk(k, largest=False)
            weight = 1 / distance.clamp(min=1e-8)
            neighbors.append(index)
            weights.append(weight / weight.sum(1, keepdim=True))
        return torch.cat(neighbors), torch.cat(weights)

    def simulator(self, cfg):
        """Creates a simulator with the simulated Gaussians as particles, at their positions in the first frame."""
        start, material = self.observed(0), self.material[self.simulated]
        cell = self.size / cfg.n_grid
        # All particles have the same volume. Together, they fill the grid cells that they occupy
        volume = len((start / cell).floor().unique(dim=0)) * cell**3 / len(start)
        return Simulator(start, self.simulated_clamped, material, self.normal, self.size, volume, cfg)

    def load_motion(self, folder, *arrays):
        """Loads the given arrays of motion.npz in a folder. See train.py for their content.

        Raises ValueError if the file has other particles than this scene, or the same ones in another order.
        """
        path = Path(folder) / "motion.npz"
        with np.load(path) as motion:
            if not np.array_equal(motion["gaussians"], self.simulated.cpu().numpy()):
                raise ValueError(f"Particle indices in {path} do not match. Check the sampling fractions and seed.")
            return tuple(torch.as_tensor(motion[name], device=self.device) for name in arrays)

    def _track_velocity(self, k):
        """Returns the velocity [N, 3] at the tracked position k, in m per video frame."""
        before, after = max(k - 1, 0), min(k + 1, len(self.tracks) - 1)
        return (self.tracks[after] - self.tracks[before]) / (self.track_frames[after] - self.track_frames[before])

    def tracked(self, frame):
        """Returns the tracked positions [N, 3] of all Gaussians in a video frame, in world space.

        For a frame without tracks, a smooth curve (cubic Hermite spline) connects the tracked frames around it.
        """
        k = max(bisect_left(self.track_frames, frame), 1)
        start, end = self.track_frames[k - 1 : k + 1]
        u = (frame - start) / (end - start)
        return (
            (2 * u**3 - 3 * u**2 + 1) * self.tracks[k - 1]
            + (3 * u**2 - 2 * u**3) * self.tracks[k]
            + (u**3 - 2 * u**2 + u) * (end - start) * self._track_velocity(k - 1)
            + (u**3 - u**2) * (end - start) * self._track_velocity(k)
        )

    def observed(self, frame):
        """Returns the tracked positions [n, 3] of the simulated Gaussians in a video frame, in simulation space."""
        return (self.tracked(frame) + self.offset)[self.simulated]

    def to_world(self, simulated_positions):
        """Converts positions [n, 3] of the simulated Gaussians from simulation space to world space."""
        return simulated_positions - self.offset[self.simulated]

    def all_positions(self, simulated_positions, frame):
        """Returns the positions [N, 3] of all Gaussians in world space, for the rendering.

        Free Gaussians move like the simulated ones next to them. Clamped ones are at their tracked positions.

        simulated_positions: [n, 3] in world space
        frame: the video frame of these positions
        """
        motion = simulated_positions - self.gaussians.means[self.simulated]
        positions = self.gaussians.means + (motion[self.neighbors] * self.weights[..., None]).sum(1)
        return torch.where(self.clamped[:, None], self.tracked(frame), positions)

    def all_deformations(self, simulated_deformations):
        """Returns the deformation gradients [N, 3, 3] of all Gaussians: the mean of the simulated ones next to them.

        simulated_deformations: [n, 3, 3]
        """
        return (simulated_deformations[self.neighbors] * self.weights[..., None, None]).sum(1)

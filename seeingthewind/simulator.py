"""Differentiable simulation of a deformable object with the material point method (MPM), written in NVIDIA Warp.

In MPM, particles carry the material. In each substep, gravity and the external force change their velocity. Then they
pass their momentum and their elastic forces to a grid. The grid stops them at the walls and returns the new velocity.

`Simulator.step_frame` advances the particles by one interval between two video frames, which has hundreds or thousands
of substeps. The force acts as a pulse, only in the first part of the interval.

The gradient of `step_frame` is approximate. To save memory, Warp records only the first and the last substep. The
backward pass evaluates both at the final state, because each substep overwrites the state. Then it scales the gradient
to the right size for a free particle, which is one without elastic forces.
"""

import torch
import warp as wp

SUBSTEPS_PER_GRAPH = 100  # Substeps in one recorded CUDA graph, which runs faster than separate kernel launches
WALL = 3  # Number of grid nodes at each side of the cube where nothing can move outward
CFL = 0.6  # An elastic wave crosses at most this part of a grid cell in one substep. Limits the stiffness


@wp.struct
class Params:
    dt: float  # Length of a substep, in s
    dx: float  # Size of a grid cell, in m
    inv_dx: float
    n_grid: int
    gravity: wp.vec3  # In m/s^2
    support: wp.vec3  # What carries the weight in the first frame, in m/s^2. See `apply_force`
    volume: float  # Of one particle, in m^3
    normal: wp.vec3  # Of the undeformed sheet
    normal_stiffness: float  # See `kirchhoff_stress`


@wp.struct
class State:
    # Particles: position, velocity, deformation gradient, affine velocity
    x: wp.array(dtype=wp.vec3)
    v: wp.array(dtype=wp.vec3)
    F: wp.array(dtype=wp.mat33)
    C: wp.array(dtype=wp.mat33)
    # Material of the particles: mass, Lame parameters of the elasticity, yield stress, viscosity
    mass: wp.array(dtype=float)
    mu: wp.array(dtype=float)
    lam: wp.array(dtype=float)
    yield_stress: wp.array(dtype=float)
    viscosity: wp.array(dtype=float)
    # Grid: mass, momentum, velocity
    grid_m: wp.array(dtype=float, ndim=3)
    grid_p: wp.array(dtype=wp.vec3, ndim=3)
    grid_v: wp.array(dtype=wp.vec3, ndim=3)


@wp.func
def base_node(x: wp.vec3, params: Params):
    """Returns the first of the 3 x 3 x 3 grid nodes around a particle."""
    last = params.n_grid - 3
    return wp.vec3i(
        wp.clamp(int(x[0] * params.inv_dx - 0.5), 0, last),
        wp.clamp(int(x[1] * params.inv_dx - 0.5), 0, last),
        wp.clamp(int(x[2] * params.inv_dx - 0.5), 0, last),
    )


@wp.func
def spline_weights(fx: wp.vec3):
    """Returns the quadratic B-spline weights of the grid nodes around a particle.

    fx: position of the particle relative to its `base_node`, in grid cells
    The rows of the result are the axes, the columns are the three nodes.
    """
    a = wp.vec3(1.5) - fx
    b = fx - wp.vec3(1.0)
    c = fx - wp.vec3(0.5)
    return wp.matrix_from_cols(0.5 * wp.cw_mul(a, a), wp.vec3(0.75) - wp.cw_mul(b, b), 0.5 * wp.cw_mul(c, c))


@wp.func
def spline_gradients(fx: wp.vec3):
    """Returns the derivatives of the `spline_weights` with respect to fx, in the same order."""
    return wp.matrix_from_cols(fx - wp.vec3(1.5), -2.0 * (fx - wp.vec3(1.0)), fx - wp.vec3(0.5))


@wp.func
def node_gradient(w: wp.mat33, dw: wp.mat33, i: int, j: int, k: int, inv_dx: float):
    """Returns the gradient of the weight of node (i, j, k) with respect to the particle position, in 1/m."""
    return inv_dx * wp.vec3(dw[0, i] * w[1, j] * w[2, k], w[0, i] * dw[1, j] * w[2, k], w[0, i] * w[1, j] * dw[2, k])


@wp.kernel
def clear_grid(state: State):
    i, j, k = wp.tid()
    state.grid_m[i, j, k] = 0.0
    state.grid_p[i, j, k] = wp.vec3(0.0)
    state.grid_v[i, j, k] = wp.vec3(0.0)


@wp.kernel
def apply_force(state: State, params: Params, force: wp.array(dtype=wp.vec3)):
    """Adds the external force, the gravity, and what carries the weight of a held object to the velocity.

    The first frame shows an object that is at rest although it has a weight. So its elastic forces carry the weight, but
    the simulation starts without elastic forces. The support replaces them: it cancels gravity in the first frame, and
    then turns with the material. When the wind turns the object, gravity pulls it back.
    """
    p = wp.tid()
    U = wp.mat33(0.0)
    V = wp.mat33(0.0)
    sigma = wp.vec3(0.0)
    wp.svd3(state.F[p], U, sigma, V)
    support = U * wp.transpose(V) * params.support
    acceleration = params.volume * force[p] / state.mass[p] + params.gravity - support
    state.v[p] = state.v[p] + params.dt * acceleration


@wp.func
def kirchhoff_stress(F: wp.mat33, mu: float, lam: float, params: Params):
    """Returns the Kirchhoff stress of fixed corotated elasticity.

    F is the deformation gradient, mu and lam are the Lame parameters. `normal_stiffness` scales the mu term along the
    normal of the sheet. The lam term, which resists changes of the volume, stays the same in all directions.
    """
    U = wp.mat33(0.0)
    V = wp.mat33(0.0)
    sigma = wp.vec3(0.0)
    wp.svd3(F, U, sigma, V)
    R = U * wp.transpose(V)
    J = wp.determinant(F)
    n = wp.normalize(R * params.normal)  # Normal of the deformed sheet

    eye = wp.identity(n=3, dtype=float)
    stiffness = eye - (1.0 - params.normal_stiffness) * wp.outer(n, n)
    stress = 2.0 * mu * stiffness * (F - R) * wp.transpose(F) + lam * J * (J - 1.0) * eye
    return 0.5 * (stress + wp.transpose(stress))  # An asymmetric stress would make the particle spin


@wp.func
def plastic_flow(F: wp.mat33, mu: float, yield_stress: float, viscosity: float, dt: float):
    """Returns the elastic part of the deformation gradient F after plastic flow.

    The material flows while its shear stress is above the yield stress (von Mises criterion). A viscosity slows the
    flow. Without one, the stress drops to the yield stress at once. An infinite yield stress means no flow.
    """
    if wp.isinf(yield_stress):
        return F
    U = wp.mat33(0.0)
    V = wp.mat33(0.0)
    sigma = wp.vec3(0.0)
    wp.svd3(F, U, sigma, V)
    strain = wp.vec3(wp.log(wp.max(sigma[0], 0.01)), wp.log(wp.max(sigma[1], 0.01)), wp.log(wp.max(sigma[2], 0.01)))
    shear = strain - wp.vec3((strain[0] + strain[1] + strain[2]) / 3.0)
    excess = wp.length(shear) - wp.sqrt(2.0 / 3.0) * yield_stress / (2.0 * mu)
    if excess <= 0.0:
        return F
    strain = strain - excess / (1.0 + viscosity / (2.0 * mu * dt)) * wp.normalize(shear)
    return U * wp.diag(wp.vec3(wp.exp(strain[0]), wp.exp(strain[1]), wp.exp(strain[2]))) * wp.transpose(V)


@wp.kernel
def particles_to_grid(state: State, params: Params):
    p = wp.tid()
    stress = kirchhoff_stress(state.F[p], state.mu[p], state.lam[p], params)
    base = base_node(state.x[p], params)
    fx = state.x[p] * params.inv_dx - wp.vec3(float(base[0]), float(base[1]), float(base[2]))
    w = spline_weights(fx)
    dw = spline_gradients(fx)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                offset = (wp.vec3(float(i), float(j), float(k)) - fx) * params.dx
                m = w[0, i] * w[1, j] * w[2, k] * state.mass[p]
                elastic_force = -params.volume * stress * node_gradient(w, dw, i, j, k, params.inv_dx)
                momentum = m * (state.v[p] + state.C[p] * offset) + params.dt * elastic_force
                wp.atomic_add(state.grid_m, base[0] + i, base[1] + j, base[2] + k, m)
                wp.atomic_add(state.grid_p, base[0] + i, base[1] + j, base[2] + k, momentum)


@wp.func
def stop_at_wall(v: float, i: int, n_grid: int):
    if (i < WALL and v < 0.0) or (i >= n_grid - WALL and v > 0.0):
        return 0.0
    return v


@wp.kernel
def update_grid(state: State, params: Params):
    i, j, k = wp.tid()
    m = state.grid_m[i, j, k]
    if m > 1e-15:
        v = state.grid_p[i, j, k] / m
        n = params.n_grid
        state.grid_v[i, j, k] = wp.vec3(stop_at_wall(v[0], i, n), stop_at_wall(v[1], j, n), stop_at_wall(v[2], k, n))


@wp.kernel
def grid_to_particles(state: State, params: Params):
    p = wp.tid()
    base = base_node(state.x[p], params)
    fx = state.x[p] * params.inv_dx - wp.vec3(float(base[0]), float(base[1]), float(base[2]))
    w = spline_weights(fx)
    dw = spline_gradients(fx)
    v = wp.vec3(0.0)
    C = wp.mat33(0.0)
    grad_v = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                node_v = state.grid_v[base[0] + i, base[1] + j, base[2] + k]
                weight = w[0, i] * w[1, j] * w[2, k]
                offset = wp.vec3(float(i), float(j), float(k)) - fx
                v = v + weight * node_v
                C = C + 4.0 * params.inv_dx * weight * wp.outer(node_v, offset)
                grad_v = grad_v + wp.outer(node_v, node_gradient(w, dw, i, j, k, params.inv_dx))
    state.v[p] = v
    state.x[p] = state.x[p] + params.dt * v
    state.C[p] = C
    F = (wp.identity(n=3, dtype=float) + params.dt * grad_v) * state.F[p]
    state.F[p] = plastic_flow(F, state.mu[p], state.yield_stress[p], state.viscosity[p], params.dt)


@wp.struct
class Clamp:
    """Particles that follow a given motion, because a hand or a clip holds them."""

    ids: wp.array(dtype=int)
    start: wp.array(dtype=wp.vec3)  # Position at the start of the interval
    velocity: wp.array(dtype=wp.vec3)
    substep: wp.array(dtype=int)  # Current substep, from 1. An array, so that a recorded CUDA graph can count it


@wp.kernel
def clamp_velocity(state: State, clamp: Clamp):
    i = wp.tid()
    state.v[clamp.ids[i]] = clamp.velocity[i]
    if i == 0:
        clamp.substep[0] = clamp.substep[0] + 1


@wp.kernel
def clamp_position(state: State, params: Params, clamp: Clamp):
    i = wp.tid()
    time = float(clamp.substep[0]) * params.dt
    state.x[clamp.ids[i]] = clamp.start[i] + time * clamp.velocity[i]


class Simulator:
    """Holds the state of the particles in the cube [0, size]^3 and advances it."""

    def __init__(self, positions, clamped, material, normal, size, volume, cfg):
        """
        Args:
            positions: [N, 3] start positions, in m
            clamped: [N] bool, the particles with a given motion
            material: [N, 5] material of each particle, with the columns of `load_materials` in scene.py
            normal: [3] normal of the undeformed sheet
            size: edge length of the simulated cube, in m
            volume: volume of one particle, in m^3
            cfg: the `simulation` section of the config
        """
        wp.init()
        self.device = str(positions.device)
        self.n = len(positions)
        self.grid_shape = (cfg.n_grid,) * 3
        if cfg.frame_dt <= 0 or cfg.substep_dt <= 0:
            raise ValueError("frame_dt and substep_dt must be positive")
        if not 0 <= cfg.pulse <= 1:
            raise ValueError("pulse must be between 0 and 1")
        self.frame_dt = cfg.frame_dt
        self.n_substeps = round(cfg.frame_dt / cfg.substep_dt)
        if self.n_substeps < 2:
            raise ValueError("Each frame needs at least two substeps for the first and last recorded steps")
        self.n_pulse = round(cfg.pulse * self.n_substeps)  # Substeps with a force
        # Distance in m that a pulse of 1 m/s^2 moves a free particle from rest: p * (T - p / 2) for a pulse of
        # length p in an interval of length T
        self.free_motion = self.n_pulse * (self.n_substeps - self.n_pulse / 2) * cfg.substep_dt**2

        self.params = Params()
        self.params.dt = cfg.substep_dt
        self.params.dx = size / cfg.n_grid
        self.params.inv_dx = cfg.n_grid / size
        self.params.n_grid = cfg.n_grid
        self.params.gravity = wp.vec3(*cfg.gravity)
        # Without a clamp, nothing carries the weight, and the object falls
        self.params.support = self.params.gravity if clamped.any() else wp.vec3(0.0)
        self.params.volume = volume
        self.params.normal = wp.vec3(*normal.tolist())
        self.params.normal_stiffness = cfg.normal_stiffness

        self.state = State()
        for name in ("x", "v"):
            setattr(self.state, name, self._zeros(self.n, wp.vec3))
        for name in ("F", "C"):
            setattr(self.state, name, self._zeros(self.n, wp.mat33))
        density, E, nu, yield_stress, viscosity = material.T.contiguous()
        stiffest = self._stiffest(density, nu)
        if (E > stiffest).any():
            print(f"Limits the Young's modulus of {E.max():.1e} Pa to {stiffest.max():.1e} Pa because of substep_dt")
        E = E.minimum(stiffest)
        mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        names = "mass", "mu", "lam", "yield_stress", "viscosity"
        for name, value in zip(names, (density * volume, mu, lam, yield_stress, viscosity)):
            setattr(self.state, name, wp.clone(wp.from_torch(value)))
        self.state.grid_m = self._zeros(self.grid_shape, float)
        self.state.grid_p = self._zeros(self.grid_shape, wp.vec3)
        self.state.grid_v = self._zeros(self.grid_shape, wp.vec3)
        self.force = self._zeros(self.n, wp.vec3)

        ids = clamped.nonzero()[:, 0].int()
        self.clamp = Clamp()
        self.clamp.ids = wp.clone(wp.from_torch(ids))
        self.clamp.start = wp.zeros(len(ids), dtype=wp.vec3, device=self.device)
        self.clamp.velocity = wp.zeros(len(ids), dtype=wp.vec3, device=self.device)
        self.clamp.substep = wp.zeros(1, dtype=int, device=self.device)

        with wp.ScopedCapture(device=self.device) as capture:
            for _ in range(SUBSTEPS_PER_GRAPH):
                self._substep()
        self.graph = capture.graph

        identity = torch.eye(3, device=positions.device).expand(self.n, 3, 3)
        zeros = torch.zeros_like(identity)
        self.restore({"x": positions, "v": torch.zeros_like(positions), "F": identity, "C": zeros})

    def _zeros(self, shape, dtype):
        return wp.zeros(shape, dtype=dtype, device=self.device, requires_grad=True)

    def _stiffest(self, density, nu):
        """Returns the largest Young's modulus [N] in Pa that is stable with this substep.

        Real paper and leaves are stiffer. The simulation uses this value for them.
        """
        wave_speed = CFL * self.params.dx / self.params.dt
        return density * wave_speed**2 * (1 + nu) * (1 - 2 * nu) / (1 - nu)

    def _launch(self, kernel, dim, *inputs, record=True):
        """Runs a kernel. With record=False, the backward pass skips it."""
        wp.launch(kernel, dim=dim, inputs=inputs, device=self.device, record_tape=record)

    def snapshot(self):
        """Returns a copy of the particle state, for `restore`."""
        return {name: wp.to_torch(getattr(self.state, name)).detach().clone() for name in ("x", "v", "F", "C")}

    def restore(self, snapshot):
        for name, value in snapshot.items():
            wp.to_torch(getattr(self.state, name), requires_grad=False).copy_(value)

    def _substep(self, tape=None):
        ids = self.clamp.ids
        self._launch(clear_grid, self.grid_shape, self.state)
        self._launch(apply_force, self.n, self.state, self.params, self.force)
        self._launch(clamp_velocity, len(ids), self.state, self.clamp, record=False)
        # Prescribed velocities and positions do not depend on the values they replace.
        if tape is not None and len(ids):
            tape.record_func(self.state.v.grad[ids].zero_, [self.state.v])
        self._launch(particles_to_grid, self.n, self.state, self.params)
        self._launch(update_grid, self.grid_shape, self.state, self.params)
        self._launch(grid_to_particles, self.n, self.state, self.params)
        self._launch(clamp_position, len(ids), self.state, self.params, self.clamp, record=False)
        if tape is not None and len(ids):
            tape.record_func(self.state.x.grad[ids].zero_, [self.state.x])

    def step_frame(self, force, clamp_start, clamp_end):
        """Advances the state by one interval between two video frames. Only the force gets a gradient.

        Args:
            force: [N, 3] force per unit volume on each particle during the pulse, in N/m^3
            clamp_start, clamp_end: [M, 3] positions of the clamped particles at the start and the end of the interval.
                Between them, the particles move at a constant speed

        Returns:
            [N, 3] positions at the end of the interval
        """
        wp.to_torch(self.clamp.start).copy_(clamp_start)
        wp.to_torch(self.clamp.velocity).copy_((clamp_end - clamp_start) / self.frame_dt)
        self.clamp.substep.zero_()
        return _StepFrame.apply(force, self)

    def _run(self, n_substeps):
        """Runs substeps that the backward pass skips."""
        graphs, rest = divmod(n_substeps, SUBSTEPS_PER_GRAPH)
        for _ in range(graphs):
            wp.capture_launch(self.graph)
        for _ in range(rest):
            self._substep()

    def _forward(self, force):
        if self.n_pulse:
            wp.to_torch(self.force, requires_grad=False).copy_(force)
        else:
            self.force.zero_()
        self.tape = wp.Tape()
        with self.tape as tape:
            self._substep(tape)
        # The tape has the first and the last substep, also if the pulse covers all or none of the interval
        middle = self.n_substeps - 2
        forced = min(middle, max(0, self.n_pulse - 1))
        self._run(forced)
        if self.n_pulse < self.n_substeps:
            self.force.zero_()
        self._run(middle - forced)
        with self.tape as tape:
            self._substep(tape)
        wp.synchronize_device(self.device)

        x, v = self.snapshot()["x"], wp.to_torch(self.state.v)
        speed_limit = self.params.dx / self.params.dt
        if not (x.isfinite().all() and v.abs().max() < speed_limit):
            raise FloatingPointError("The simulation is unstable. Decrease substep_dt or the learning rate.")
        return x

    def _backward(self, grad_x):
        if self.n_pulse == 0:
            return torch.zeros_like(grad_x)
        self.tape.backward(grads={self.state.x: wp.from_torch(grad_x.contiguous(), dtype=wp.vec3)})
        wp.synchronize_device(self.device)
        # For a free particle, the two recorded substeps give a gradient of 9 * dt^2. The distance that it really moves
        # per m/s^2 is `free_motion`
        grad_force = self.free_motion / (9 * self.params.dt**2) * wp.to_torch(self.force.grad)
        self.tape.zero()
        return grad_force


class _StepFrame(torch.autograd.Function):
    """Makes `Simulator.step_frame` an operation that PyTorch can differentiate."""

    @staticmethod
    def forward(ctx, force, simulator):
        ctx.simulator = simulator
        return simulator._forward(force)

    @staticmethod
    def backward(ctx, grad_x):
        return ctx.simulator._backward(grad_x), None

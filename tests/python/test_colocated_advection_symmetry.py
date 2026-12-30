#!/usr/bin/env python
"""Momentum advection on the collocated grid: the mirror image of a flow gives the mirror image of the result.

Two mistakes broke it.
- Advection reads the projected face velocity, closed faces included. Such a face is not in the pressure operator,
  and the pressure increment of a cell with closed faces only is whatever the solve left there; the projection
  took it for a gradient. The flow past a cylinder varied along the cylinder (up to 0.3 of the largest velocity).
- With variable density and implicit advection (always on with walls) the upwind part of the operator carried the
  density of the face below the cell, the explicit part that of the cell.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_colocated_advection_symmetry.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys
import warnings

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)
try:
    from mpi4py import MPI

    COMM = MPI.COMM_WORLD
except ImportError:
    COMM = None

RANKS = COMM.size if COMM and hasattr(pf, "mpi_block") else 1


class Case:
    """Velocities of a flow, or (mirror) of its mirror image in y, mirrored back; split over the ranks if asked."""

    def __init__(self, shape, mirror, split, dt, mu):
        self.shape = shape
        self.mirror = mirror
        self.split = split
        origin, size = pf.mpi_block(*shape) if split else ((0, 0, 0), shape)
        self.block = tuple(slice(o, o + n) for o, n in zip(origin, size, strict=True))
        self.solver = s = pf.SolverColocated(*size)
        if split:
            s.init_mpi(*shape)
        s.set_rho(1.0)
        s.set_mu(mu)
        s.set_dt(dt)
        s.set_pressure_pcg(True, 800, 1e-13)
        s.diagnostics.set_velocity_solver("gauss_seidel")
        s.diagnostics.set_velocity_solver_params(4000)
        s.set_velocity_residual_tolerance(1e-13)
        x, y, _ = np.meshgrid(*(np.arange(n) + 0.5 for n in shape), indexing="ij")
        self.x, self.y = x, shape[1] - y if mirror else y
        self.sign = np.array([1.0, -1.0 if mirror else 1.0, 1.0])

    def local(self, a):
        return np.asfortranarray(a[self.block])

    def walls(self):
        self.solver.set_domain_bc("-y", "wall")
        self.solver.set_domain_bc("+y", "wall")

    def force(self, fx, fy):
        self.solver.set_body_force((fx, self.sign[1] * fy, 0.0))

    def run(self, steps):
        s = self.solver
        for _ in range(steps):
            s.step()
        parts = [(self.block, np.stack([np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)]))]
        if self.split:
            parts = COMM.allgather(parts[0])
        out = np.zeros((3, *self.shape))
        for block, a in parts:
            out[(slice(None), *block)] = a
        return (out[:, :, ::-1] if self.mirror else out) * self.sign[:, None, None, None]


def cylinder(mirror, split, scheme="", walls=True, open_ends=False):
    c = Case((24, 16, 6), mirror, split, 0.5, 0.05)
    s = c.solver
    s.set_advection(True)
    if walls:
        c.walls()
    if open_ends:
        s.set_domain_bc("-x", "inflow", (1.0, 0.0, 0.0))
        s.set_domain_bc("+x", "outflow")
    else:
        c.force(0.02, 0.0)
    if scheme:
        s.set_collocated_scheme(scheme)
    s.set_solid(c.local(np.hypot(c.x - 9.7, c.y - 7.1) - 3.2), cutcell_pressure=True)
    return c.run(5)


def drop(mirror, split, walls=True, implicit=False):
    c = Case((24, 12, 4), mirror, split, 0.1, 0.2)
    s = c.solver
    s.set_advection(True)
    s.set_implicit_advection(implicit)
    if walls:
        c.walls()
    c.force(0.3, 0.05)
    s.set_pressure_geometry(c.local(np.full(c.shape, 100.0)))
    s.enable_vof()
    s.set_vof(c.local(np.clip(3.5 - np.hypot(c.x - 8.1, c.y - 5.4), 0.0, 1.0)))
    s.set_property_model("rho", "linear", "C", [1.0, -0.8])
    s.set_pressure_pcg(True, 800, 1e-13)
    return c.run(5)


CASES = [
    ("cylinder between walls", cylinder, {}),
    ("cylinder, periodic, gauge-exact scheme", cylinder, {"walls": False, "scheme": "gauge-exact"}),
    ("cylinder, periodic, ghost scheme", cylinder, {"walls": False, "scheme": "ghost"}),
    ("cylinder, inflow and outflow", cylinder, {"open_ends": True}),
    ("light drop between walls", drop, {}),
    ("light drop, periodic, implicit advection", drop, {"walls": False, "implicit": True}),
]


def main():
    warnings.simplefilter("ignore")
    failed = 0
    for name, flow, options in CASES:
        u, mirrored = (flow(mirror, False, **options) for mirror in (False, True))
        size = np.abs(u).max()
        worst = {"mirror image": np.abs(u - mirrored).max() / size, "along z": np.ptp(u, axis=3).max() / size}
        if RANKS > 1:
            worst[f"{RANKS} ranks against one"] = np.abs(flow(False, True, **options) - u).max() / size
        ok = max(worst.values()) < 1e-8
        failed += not ok
        if not COMM or COMM.rank == 0:
            print(f"  {'ok  ' if ok else 'FAIL'} {name}: "
                  + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()), flush=True)
    if not COMM or COMM.rank == 0:
        print("PASS" if not failed else f"FAIL: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

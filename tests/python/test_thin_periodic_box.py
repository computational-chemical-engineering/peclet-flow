#!/usr/bin/env python
"""A flow that does not vary along a periodic axis does not depend on the number of cells along it.

A box with fewer cells than ghosts along a periodic axis (1 or 2 for the velocity, up to 2 for the VoF colour)
images a ghost on a ghost, or one cell on both ghosts. The fill of the momentum sweeps left the low ghost
unwritten there: with 1 or 2 cells the flow past a cylinder came out up to 50 times too slow, at a momentum
residual of 1e-11. The other fills left the outer ghosts one fill behind.

Every case runs with 1, 2 and 3 cells along the axis against 4: a cylinder in a periodic box, Stokes with each
momentum solver and with advection (which reads two ghosts), and a two-phase disc (three ghosts), on both grids
and on every axis. Under MPI the box is split across the plane of the flow.

With 1 cell a cell is its own neighbor. With that coupling lagged in the ghosts, the residual of the first
sweeps from rest rose at mu dt / (rho h^2) >= 20, and the stagnation guard ended the solve: the first step was off
by 0.2 to 1 of the final velocity. The transient cases compare 1 cell with 4 after every step there. The
Chebyshev solve ends at its cap of 400 in the cases at dt 100 and 500, but on data that is constant along the axis
its iterates do not depend on the number of cells: 1 and 4 agree there, also unconverged.

The pressure operator has the same coupling of a cell to itself, c (p - p) = 0. Lagged in the ghosts of the
smoother it spoiled the preconditioner: with variable density, two phases or porous gas, whose default pressure
solver is the Chebyshev iteration, 1 cell gave NaN without a message. Those modes run with that solver, untouched.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_thin_periodic_box.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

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

N = 16
RANKS = COMM.size if COMM and hasattr(pf, "mpi_block") else 1


class ThinBox:
    """N x N cells in the plane normal to `axis` and `cells` along it; fields come from f(P, Q)."""

    def __init__(self, cls, axis, cells):
        self.axis, self.cells = axis, cells
        self.plane = [a for a in range(3) if a != axis]
        self.shape = tuple(cells if a == axis else N for a in range(3))
        self.origin, size = pf.mpi_block(*self.shape) if RANKS > 1 else ((0, 0, 0), self.shape)
        self.block = tuple(slice(o, o + n) for o, n in zip(self.origin, size, strict=True))
        self.solver = cls(*size)
        if RANKS > 1:
            self.solver.init_mpi(*self.shape)

    def field(self, f):
        x = np.arange(N) + 0.5
        plane = np.expand_dims(f(*np.meshgrid(x, x, indexing="ij")), self.axis)
        return np.asfortranarray(np.repeat(plane, self.cells, self.axis)[self.block])

    def vector(self, p, q, along):
        v = [along] * 3
        v[self.plane[0]], v[self.plane[1]] = p, q
        return tuple(v)

    def velocity(self):
        """The three components of the whole box on rank 0 (0 elsewhere)."""
        parts = [(self.origin, [np.array(get()) for get in (self.solver.get_u, self.solver.get_v,
                                                            self.solver.get_w)])]
        if RANKS > 1:
            parts = COMM.gather(parts[0]) or []
        whole = np.zeros((3, *self.shape))
        for origin, u in parts:
            whole[(slice(None), *(slice(o, o + n) for o, n in zip(origin, u[0].shape, strict=True)))] = u
        return whole


def tighten(s, momentum, default_pressure=False):
    if not default_pressure:
        s.set_pressure_pcg(True, 800, 1e-13)
    if momentum == "multigrid":
        s.set_velocity_multigrid(True, levels=3, vcycles=200)
    else:
        s.diagnostics.set_velocity_solver(momentum)
        s.diagnostics.set_velocity_solver_params(4000)
    s.set_velocity_residual_tolerance(1e-13)


def cylinder(box, momentum, advection=False, solid=True):
    s = box.solver
    s.set_rho(1.0)
    s.set_mu(0.3 if advection else 1.0)
    s.set_dt(0.5 if advection else 5.0)
    s.set_advection(advection)
    s.set_implicit_advection(advection)
    s.set_body_force(box.vector(0.3, 1.0, 0.2))
    tighten(s, momentum)
    if solid:
        s.set_solid(box.field(lambda P, Q: np.hypot(P - 8.1, Q - 8.0) - 4.2), cutcell_pressure=True)
    else:
        s.set_pressure_geometry(box.field(lambda P, Q: 0 * P + 100.0))


def disc(P, Q):
    at = (np.arange(16) + 0.5) / 16 - 0.5
    return sum(np.hypot(P + a - 8.13, Q + b - 8.27) < 4.5 for a in at for b in at) / 256.0


def two_phase(box, momentum, default_pressure=False):
    s = box.solver
    s.set_rho(1.0)
    s.set_mu(0.05)
    s.set_dt(0.02)
    s.set_advection(False)
    s.set_pressure_geometry(box.field(lambda P, Q: 0 * P + 100.0))
    s.enable_vof()
    s.set_vof(box.field(disc))
    s.set_property_model("rho", "linear", "C", [0.1, 0.9])
    s.set_property_model("mu", "linear", "C", [0.005, 0.045])
    s.set_surface_tension(0.5)
    tighten(s, momentum, default_pressure)
    wave = 2 * np.pi / N
    start = box.vector(lambda P, Q: 0.5 * np.sin(wave * Q), lambda P, Q: 0.5 * np.sin(wave * P),
                       lambda P, Q: 0 * P + 0.1)
    s.set_state(*(box.field(f) for f in start))


def variable_density(box, porous=False, walls=False):
    """A cylinder in a gas of variable density, or in a porous one; the default pressure solver."""
    s = box.solver
    s.set_rho(1.0)
    s.set_mu(1.0)
    s.set_dt(2.0)
    s.set_advection(False)
    s.set_body_force(box.vector(0.3, 1.0, 0.2))
    tighten(s, "gauss_seidel", default_pressure=True)
    if walls:
        for side in "-+":
            s.set_domain_bc(side + "xyz"[box.plane[1]], "wall")
    s.set_solid(box.field(lambda P, Q: np.hypot(P - 8.1, Q - 8.0) - 4.2), cutcell_pressure=True)
    wave = 2 * np.pi / N
    ramp = box.field(lambda P, Q: 0.5 + 0.4 * np.sin(wave * P) * np.cos(wave * Q))
    if porous:
        s.set_porous_continuity(True)
        s.set_field("eps", np.asfortranarray(1.0 - 0.5 * ramp))
        s.diagnostics.exchange_field("eps")
        s.sync_porous_prev()
    else:
        s.diagnostics.set_density_mode("variable")
        s.set_field("rho", np.asfortranarray(0.5 + ramp))


CASES = [(f"{momentum}, Stokes", cylinder, (momentum,)) for momentum in ("gauss_seidel", "chebyshev", "multigrid")]
CASES += [("gauss_seidel, advection", cylinder, ("gauss_seidel", True)), ("two phases", two_phase, ("gauss_seidel",))]
# with the pressure solver these modes select, at its own tolerance; a solid on the staggered grid only
DEFAULT_PRESSURE = [(cls, "two phases", two_phase, ("gauss_seidel", True)) for cls in (pf.Solver, pf.SolverColocated)]
DEFAULT_PRESSURE += [(pf.Solver, name + (", walls" if walls else ""), variable_density, (porous, walls))
                     for name, porous in (("variable density", False), ("porous gas", True)) for walls in (False, True)]


def velocity(cls, axis, cells, setup, args):
    box = ThinBox(cls, axis, cells)
    setup(box, *args)
    for _ in range(4):
        box.solver.step()
    return box.velocity()


def deviations(cls, axis, setup, args):
    """max|u - u4| / max|u4| of 1, 2 and 3 cells along `axis`, u4 the solution with 4; inf for a NaN or a raise."""
    ref = velocity(cls, axis, 4, setup, args)
    layer = ref.take([0], axis=axis + 1)
    scale = max(np.abs(ref).max(), 1e-300)
    dev = []
    for n in (1, 2, 3):
        try:
            d = np.abs(velocity(cls, axis, n, setup, args) - layer).max() / scale
        except RuntimeError:  # the CFL cap of VoF, once the velocity is wrong
            d = np.inf
        dev.append(d if np.isfinite(d) else np.inf)
    return dev


def transient(cls, momentum, dt, along, walls):
    """Largest deviation of 1 cell from 4 along z over the first six steps from rest, and the stalled solves."""
    solvers = []
    for cells in (1, 4):
        box = ThinBox(cls, 2, cells)
        if walls:
            for face in ("-y", "+y"):
                box.solver.set_domain_bc(face, "wall")
        cylinder(box, momentum, solid=walls != "empty")
        box.solver.set_dt(dt)
        box.solver.set_body_force((0.3, 1.0 - bool(walls), along))
        solvers.append(box)
    steps = []
    for _ in range(6):
        for box in solvers:
            box.solver.step()
        one, four = (box.velocity()[..., :1] for box in solvers)
        steps.append((np.abs(one - four).max(), np.abs(four).max()))
    return max(d for d, _ in steps) / max(steps[-1][1], 1e-300), solvers[0].solver.diagnostics.num_momentum_stalled_solves


TRANSIENTS = [(cls, momentum, dt, along, "") for cls in (pf.Solver, pf.SolverColocated)
              for momentum in ("gauss_seidel", "chebyshev") for dt in (20.0, 100.0, 500.0) for along in (0.0, 0.2)]
TRANSIENTS += [(cls, "gauss_seidel", 100.0, 0.2, walls) for cls in (pf.Solver, pf.SolverColocated)
               for walls in ("cylinder", "empty")]


def main():
    failed = 0
    for cls, name, setup, args in DEFAULT_PRESSURE:
        for axis in range(3):
            dev = deviations(cls, axis, setup, args)
            ok = max(dev) < 1e-8
            failed += not ok
            if not COMM or COMM.rank == 0:
                print(f"  {'ok  ' if ok else 'FAIL'} {cls.__name__}, {name}, default pressure solver, along "
                      f"{'xyz'[axis]}: 1, 2, 3 cells " + ", ".join(f"{d:.1e}" for d in dev), flush=True)
    for case in TRANSIENTS:
        dev, stalled = transient(*case)
        ok = dev < 1e-9 and stalled == 0
        failed += not ok
        if not COMM or COMM.rank == 0:
            cls, momentum, dt, along, walls = case
            print(f"  {'ok  ' if ok else 'FAIL'} from rest, {cls.__name__}, {momentum}, dt {dt:g}, force along z "
                  f"{along}{', walls, ' + walls if walls else ''}: 1 cell {dev:.1e}, {stalled} stalled", flush=True)
    for cls in (pf.Solver, pf.SolverColocated):
        for name, setup, args in CASES:
            for axis in range(3):
                dev = deviations(cls, axis, setup, args)
                ok = max(dev) < 1e-9
                failed += not ok
                if not COMM or COMM.rank == 0:
                    print(f"  {'ok  ' if ok else 'FAIL'} {cls.__name__}, {name}, along {'xyz'[axis]}: 1, 2, 3 cells "
                          + ", ".join(f"{d:.1e}" for d in dev), flush=True)
    failed = COMM.bcast(failed) if RANKS > 1 else failed
    if not COMM or COMM.rank == 0:
        print("PASS" if not failed else f"FAIL: {failed} cases")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

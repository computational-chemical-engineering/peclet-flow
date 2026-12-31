#!/usr/bin/env python
"""`diagnostics.set_outer_iterations(n)`: every iteration reads fields that the one before it left current.

The projection updates the inner cells of the pressure only. Its ghost cells were filled once, at the head of the
step, so from the second iteration on the pressure gradient next to every block edge (a periodic edge, a wall, the
next rank) mixed two iterations. The porosity of the time level before was replaced after the first projection, and
the second one lost d(eps)/dt. With a tolerance, each rank decided alone when to stop, and a NaN lost the comparison for
the largest change, so that the change was 0 and the iteration "converged".

- a flow that does not depend on z stays independent of z;
- the converged iteration is the fully implicit step: a decaying vortex between walls shrinks by 1/(1 + lambda dt),
  with one lambda for every time step;
- porous continuity holds in a box with a moving porosity;
- several ranks give the result of one, and stop at the same iteration;
- with a tolerance, a velocity that is no longer finite is not taken for a converged one: the step warns;
- the step also warns if its iterations are used up before they reach the tolerance.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_outer_iterations.py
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
SHAPE = (16, 12, 6)
FAILED = []


def report(ok, text):
    FAILED.extend([] if ok else [text])
    if not COMM or COMM.rank == 0:
        print(f"  {'ok  ' if ok else 'FAIL'} {text}", flush=True)


class Case:
    """A solver on the whole box, or on this rank's block of it."""

    def __init__(self, cls, shape, dt, mu, split=False):
        self.shape = shape
        self.split = split
        origin, size = pf.mpi_block(*shape) if split else ((0, 0, 0), shape)
        self.block = tuple(slice(o, o + n) for o, n in zip(origin, size, strict=True))
        self.solver = s = cls(*size)
        if split:
            s.init_mpi(*shape)
        s.set_rho(1.0)
        s.set_mu(mu)
        s.set_dt(dt)
        s.set_pressure_pcg(True, 800, 1e-13)
        s.set_velocity_multigrid(False)
        s.diagnostics.set_velocity_solver("gauss_seidel")
        s.diagnostics.set_velocity_solver_params(8000)
        s.set_velocity_residual_tolerance(1e-13)

    def local(self, a):
        return np.asfortranarray(a[self.block])

    def velocity(self):
        """The whole box, on every rank."""
        s = self.solver
        parts = [(self.block, np.stack([np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)]))]
        if self.split:
            parts = COMM.allgather(parts[0])
        out = np.zeros((3, *self.shape))
        for block, a in parts:
            out[(slice(None), *block)] = a
        return out


def cylinder(cls, outer, walls=False, open_ends=False, advection=False, split=False, steps=5):
    c = Case(cls, SHAPE, 0.5 if open_ends else 2.0, 0.3, split)
    s = c.solver
    s.set_advection(advection)
    s.set_implicit_advection(advection)
    s.diagnostics.set_outer_iterations(outer)
    if walls:
        s.set_domain_bc("-y", "wall")
        s.set_domain_bc("+y", "wall")
    if open_ends:
        s.set_domain_bc("-x", "inflow", (1.0, 0.0, 0.0))
        s.set_domain_bc("+x", "outflow")
    else:
        s.set_body_force((0.3, 0.2, 0.0))
    x, y, _ = np.meshgrid(*(np.arange(n) + 0.5 for n in SHAPE), indexing="ij")
    s.set_solid(c.local(np.hypot(x - 7.7, y - 5.6) - 2.6), cutcell_pressure=True)
    for _ in range(steps):
        s.step()
    return c.velocity()


FLOWS = {
    "periodic": {},
    "periodic, advection": {"advection": True},
    "walls": {"walls": True},
    "walls, inflow, outflow": {"walls": True, "open_ends": True},
}


def uniform_along_z():
    for cls in (pf.Solver, pf.SolverColocated):
        for name, options in FLOWS.items():
            for outer in (1, 3):
                u = cylinder(cls, outer, **options)
                size = np.abs(u).max()
                varies = np.ptp(u, axis=3).max() / size
                text = f"{cls.__name__}, {name}, {outer} iterations: varies along z by {varies:.1e}"
                ok = varies < 1e-10
                if RANKS > 1:
                    differs = np.abs(cylinder(cls, outer, split=True, **options) - u).max() / size
                    text += f", {RANKS} ranks differ from one by {differs:.1e}"
                    ok = ok and differs < 1e-10
                report(ok, text)


def vortex(cls, dt):
    """Velocity of one Fourier mode along x between walls at rest, no pressure at the start."""
    shape = (12, 12, 4)
    c = Case(cls, shape, dt, 0.1, RANKS > 1)
    s = c.solver
    s.set_advection(False)
    s.set_domain_bc("-y", "wall")
    s.set_domain_bc("+y", "wall")
    s.set_pressure_geometry(c.local(np.full(shape, 100.0)))

    def stream(x, y):  # large, for the tolerance is absolute and the vortex decays
        return 1e4 * np.sin(np.pi * y / shape[1]) ** 2 * np.cos(2 * np.pi * x / shape[0])

    x, y, _ = np.meshgrid(*(np.arange(n, dtype=float) for n in shape), indexing="ij")
    h = 0.0 if cls is pf.Solver else 0.5
    s.set_field("u", c.local(stream(x + h, y + 1) - stream(x + h, y)))
    s.set_field("v", c.local(stream(x, y + h) - stream(x + 1, y + h)))
    s.diagnostics.set_outer_tolerance(1e-11)
    return c


def decay_rates(cls, time_steps):
    """The rate of the slowest mode, from the last of two converged steps with each time step."""
    c = vortex(cls, time_steps[0])
    s = c.solver
    s.diagnostics.set_outer_iterations(20)
    for _ in range(6):  # the other modes decay
        s.step()
    s.diagnostics.set_outer_iterations(100)
    rates = []
    for dt in time_steps:
        s.set_dt(dt)
        s.step()
        last = c.velocity()
        s.step()
        rates.append(((last * last).sum() / (last * c.velocity()).sum() - 1) / dt)
    return rates


def fully_implicit():
    # Collocated: 2e-7 (100 iterations reach the implicit step to that, not to round-off), and 3e-3 if only the ghost
    # cells of the pressure beyond the walls are of the iteration before.
    for cls, bar, steps in ((pf.Solver, 1e-7, (80.0, 20.0, 5.0)), (pf.SolverColocated, 1e-6, (80.0, 20.0))):
        rates = decay_rates(cls, steps)
        spread = np.ptp(rates) / rates[0]
        report(rates[0] > 0 and abs(spread) < bar, f"{cls.__name__}, decay rate at dt {steps}: "
               + ", ".join(f"{r:.10f}" for r in rates) + f", spread {spread:.1e}")


def moving_porosity(outer):
    shape = (16, 6, 6)
    c = Case(pf.Solver, shape, 1.0, 0.1, RANKS > 1)
    s = c.solver
    x = np.meshgrid(*(np.arange(n) + 0.5 for n in shape), indexing="ij")[0]

    def porosity(t):
        return 0.7 + 0.1 * np.sin(2 * np.pi * (x - 0.2 * t) / shape[0])

    s.set_advection(False)
    s.set_porous_continuity(True)
    s.set_pressure_geometry(c.local(np.full(shape, 100.0)))
    s.set_pressure_pcg(True, 500, 1e-12)
    s.diagnostics.set_outer_iterations(outer)
    s.set_field("eps", c.local(porosity(0.0)))
    s.sync_porous_prev()
    for t in (1.0, 2.0, 3.0):
        s.set_field("eps", c.local(porosity(t)))
        s.step()
    eps = porosity(3.0)
    flux = 0.5 * (eps + np.roll(eps, 1, axis=0)) * c.velocity()[0]
    source = eps - porosity(2.0)
    residual = np.abs(np.roll(flux, -1, axis=0) - flux + source).max() / np.abs(source).max()
    report(residual < 1e-9, f"Solver, moving porosity, {outer} iterations: continuity holds to {residual:.1e}")


def same_iteration_on_every_rank():
    """The cylinder lies in one block; the flow of the other one settles in fewer iterations."""
    c = Case(pf.Solver, (24, 8, 6), 1.0, 0.3, True)
    s = c.solver
    s.set_advection(False)
    s.set_body_force((0.1, 0.0, 0.0))
    s.set_domain_bc("-y", "wall")
    s.set_domain_bc("+y", "wall")
    x, y, _ = np.meshgrid(*(np.arange(n) + 0.5 for n in c.shape), indexing="ij")
    s.set_solid(c.local(np.hypot(x - 5.7, y - 3.6) - 2.6), cutcell_pressure=True)
    s.diagnostics.set_outer_iterations(50)
    s.diagnostics.set_outer_tolerance(1e-6)
    counts = []
    for _ in range(4):
        s.step()
        counts.append(COMM.allgather(s.diagnostics.last_outer_iterations()))
    report(all(len(set(n)) == 1 and 1 < n[0] < 50 for n in counts), f"iterations of the ranks per step: {counts}")


def warned(solver, text):
    """How often each of two steps warns with `text`."""
    said = []
    for _ in range(2):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            solver.step()
        said.append(sum(text in str(w.message) for w in caught))
    return said


def on_every_rank(seen):
    return COMM.allgather(seen) if RANKS > 1 else [seen]


def not_finite():
    """NaN in one cell, of one rank. The second step says nothing: once per solver."""
    for cls in (pf.Solver, pf.SolverColocated):
        c = Case(cls, (16, 8, 6), 1.0, 0.3, RANKS > 1)
        s = c.solver
        s.set_advection(False)
        s.set_body_force((0.1, 0.0, 0.0))
        s.set_pressure_geometry(c.local(np.full(c.shape, 100.0)))
        s.diagnostics.set_outer_iterations(20)
        s.diagnostics.set_outer_tolerance(1e-9)
        s.step()
        finite = s.diagnostics.last_outer_iterations()
        u = np.zeros(c.shape)
        u[3, 3, 3] = np.nan
        s.set_field("u", c.local(u))
        said = warned(s, "became NaN or infinite")
        seen = on_every_rank((finite, s.diagnostics.last_outer_iterations(), *said))
        ok = all(x == (seen[0][0], seen[0][1], 1, 0) and 1 < x[0] < 20 for x in seen)
        report(ok, f"{cls.__name__}, NaN in one cell: (iterations before, after, warnings of two steps) {seen}")


def used_up():
    """Iterations that end above the tolerance warn, once per solver; those that end below it, or without one, do not."""
    for cls in (pf.Solver, pf.SolverColocated):
        for outer, tolerance, expected in ((3, 1e-5, [1, 0]), (3, 0.0, [0, 0]), (3, 1e6, [0, 0])):
            s = vortex(cls, 5.0).solver
            s.diagnostics.set_outer_iterations(outer)
            s.diagnostics.set_outer_tolerance(tolerance)
            seen = on_every_rank(warned(s, "used up its outer iterations"))
            report(all(x == expected for x in seen),
                   f"{cls.__name__}, {outer} iterations, tolerance {tolerance:g}: warnings of two steps {seen}")


def main():
    warnings.simplefilter("ignore")
    uniform_along_z()
    fully_implicit()
    for outer in (1, 2):
        moving_porosity(outer)
    not_finite()
    used_up()
    if RANKS > 1:
        same_iteration_on_every_rank()  # last: ranks that stop at different iterations wait for each other forever
    if not COMM or COMM.rank == 0:
        print("PASS" if not FAILED else f"FAIL: {len(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())

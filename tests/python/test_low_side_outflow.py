#!/usr/bin/env python
"""An outflow on the low side of an axis gives the mirror image of one on the high side.

Staggered velocities sit on the low face of their cell, so the outflow face of the low side is a row of the
block (index 0) and that of the high side is not. The face is imposed (a copy of the next one), not solved; the
momentum solve counted its row in the residual, which then could not fall, and the stagnation guard ended every
solve of the normal component after a few sweeps, at a residual of 0.1 to 1 of the right-hand side. Without a
solid the ghost fill of the sweeps also set the face to 0 instead of the copy. The backflow stabilization acted
on the imposed row, that is, not at all, and collocated advection read the projected face instead of the copy.

A channel (inflow, outflow, two walls) with and without a cylinder, along every axis, with both momentum
solvers: the field with the outflow on the low side is the mirror image of the other one, no solve stalls, and
the momentum residual meets its tolerance.

On the collocated grid the plane at a low wall or inflow is a row of cells, solved as any other. Left out of the
residual there, it hid the inflow at the start (202 sweeps, counted as capped, where the mirror image took 70): at a
loose tolerance both directions of the flow must take the same sweeps.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_low_side_outflow.py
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
LENGTH, WIDTH, DEPTH = 24, 12, 4
TOL = 1e-10


class Channel:
    """Flow along `axis`, towards its low end if `low`; arrays are read and written as (length, width, depth)
    with the inflow at index 0 of the length for either direction."""

    def __init__(self, cls, axis, low):
        self.axes = (axis, (axis + 1) % 3, (axis + 2) % 3)
        self.low = low
        self.staggered = cls is pf.Solver
        shape = [0] * 3
        for a, n in zip(self.axes, (LENGTH, WIDTH, DEPTH), strict=True):
            shape[a] = n
        self.shape = tuple(shape)
        self.origin, size = pf.mpi_block(*shape) if RANKS > 1 else ((0, 0, 0), shape)
        self.block = tuple(slice(o, o + n) for o, n in zip(self.origin, size, strict=True))
        self.solver = cls(*size)
        if RANKS > 1:
            self.solver.init_mpi(*shape)

    def field(self, a):
        a = np.moveaxis(np.broadcast_to(a, (LENGTH, WIDTH, DEPTH)), (0, 1, 2), self.axes)
        return np.asfortranarray((np.flip(a, self.axes[0]) if self.low else a)[self.block])

    def bounds(self, speed):
        ends = ("+", "-") if self.low else ("-", "+")
        along, across = ("xyz"[a] for a in self.axes[:2])
        v = [0.0] * 3
        v[self.axes[0]] = -speed if self.low else speed
        self.solver.set_domain_bc(ends[0] + along, "inflow", tuple(v))
        self.solver.set_domain_bc(ends[1] + along, "outflow")
        for side in "-+":
            self.solver.set_domain_bc(side + across, "wall")

    def read(self, get):
        a = np.array(get())
        if RANKS > 1:
            parts, a = COMM.allgather((self.origin, a)), np.zeros(self.shape)
            for origin, p in parts:
                a[tuple(slice(o, o + n) for o, n in zip(origin, p.shape, strict=True))] = p
        a = np.moveaxis(a, self.axes, (0, 1, 2))
        return np.flip(a, 0) if self.low else a

    def state(self):
        """(velocity along the channel on the faces between its cells, across it)."""
        get = (self.solver.get_u, self.solver.get_v, self.solver.get_w)
        u = self.read(get[self.axes[0]]) * (-1 if self.low else 1)
        if self.staggered:
            u = u[:-1] if self.low else u[1:]
        return u, self.read(get[self.axes[1]])


def flow(cls, axis, low, momentum, solid, advection, backflow=0.0):
    c = Channel(cls, axis, low)
    s = c.solver
    s.set_rho(1.0)
    s.set_mu(0.02 if backflow else 0.2)
    s.set_dt(0.5)
    s.set_advection(advection)
    s.set_pressure_pcg(True, 800, 1e-13)
    if momentum == "multigrid":
        s.set_velocity_multigrid(True, levels=3, vcycles=200)
    else:
        s.diagnostics.set_velocity_solver_params(4000)
    s.set_velocity_residual_tolerance(TOL)
    c.bounds(1.0)
    if backflow:
        s.set_backflow_stabilization(backflow)
    x, y = np.arange(LENGTH)[:, None, None] + 0.5, np.arange(WIDTH)[None, :, None] + 0.5
    if solid:  # close to the outlet with the stabilization: its wake then reaches the face
        s.set_solid(c.field(np.hypot(x - (18.0 if backflow else 9.1), y - 5.4) - 2.6), cutcell_pressure=True)
    else:
        s.set_pressure_geometry(c.field(np.full((1, 1, 1), 100.0)))
    residual = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # counted below
        for _ in range(20 if backflow else 8):
            s.step()
            residual = max(residual, s.diagnostics.last_momentum_residual())
    return c.state(), residual, s.diagnostics.num_momentum_stalled_solves, s.diagnostics.outflow_backflow()


CASES = [("Solver", momentum, solid, advection) for momentum in ("gauss_seidel", "multigrid") for solid in (False, True)
         for advection in (False, True)]
# collocated advection past a solid is not mirror symmetric between two domain faces, with or without an outflow
CASES += [("SolverColocated", "gauss_seidel", solid, advection) for solid, advection in
          ((False, False), (True, False), (False, True))]


def compare(name, high, low):
    state, q, stalled, _ = low
    dev = max(np.abs(state[k] - high[0][k]).max() for k in (0, 1)) / np.abs(high[0][0]).max()
    ok = dev < 1e-8 and q <= TOL and stalled == 0 and high[2] == 0
    if not COMM or COMM.rank == 0:
        print(f"  {'ok  ' if ok else 'FAIL'} {name}: mirrored within {dev:.1e}, residual {q:.0e} (high side "
              f"{high[1]:.0e}), {stalled} stalled", flush=True)
    return ok


def sweeps(axis, low):
    """(sweeps of three collocated steps from rest at a tolerance of 1e-3, solves at their cap)"""
    c = Channel(pf.SolverColocated, axis, low)
    s = c.solver
    s.set_rho(1.0)
    s.set_mu(1.0)
    s.set_dt(20.0)
    s.set_advection(False)
    s.set_velocity_residual_tolerance(1e-3)
    c.bounds(1.0)
    s.set_pressure_geometry(c.field(np.full((1, 1, 1), 100.0)))
    used = []
    for _ in range(3):
        s.step()
        used.append(int(s.diagnostics.last_step_timers()["momentum_sweeps"]))
    return used, s.diagnostics.num_momentum_capped_solves


def main():
    failed = 0
    for axis in range(3):
        (high, high_capped), (low, low_capped) = sweeps(axis, False), sweeps(axis, True)
        ok = high == low and high_capped == low_capped == 0
        failed += not ok
        if not COMM or COMM.rank == 0:
            print(f"  {'ok  ' if ok else 'FAIL'} SolverColocated, sweeps along {'xyz'[axis]}: inflow on the low side {high}, "
                  f"{high_capped} capped; on the high side {low}, {low_capped} capped", flush=True)
    for cls, momentum, solid, advection in CASES:
        for axis in range(3) if solid else (0,):
            pair = [flow(getattr(pf, cls), axis, low, momentum, solid, advection) for low in (False, True)]
            failed += not compare(f"{cls}, {momentum}, {'cylinder' if solid else 'empty'}"
                                  f"{', advection' if advection else ''}, along {'xyz'[axis]}", *pair)
    pair = [flow(pf.Solver, 0, low, "gauss_seidel", True, True, backflow=1.0) for low in (False, True)]
    failed += not compare("Solver, backflow stabilization", *pair)
    plain = flow(pf.Solver, 0, False, "gauss_seidel", True, True, backflow=1e-300)
    acts, reversed_faces = np.abs(plain[0][0] - pair[0][0][0]).max(), pair[0][3]["reversed_faces"]
    failed += not (reversed_faces > 0 and acts > 1e-3)
    if not COMM or COMM.rank == 0:
        print(f"       (it acts on {reversed_faces} reversed faces and moves the velocity by {acts:.1e})")
    if not COMM or COMM.rank == 0:
        print("PASS" if not failed else f"FAIL: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

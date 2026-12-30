#!/usr/bin/env python
"""A rank with a single cell next to a wall: refused where the next rank would read a wrong velocity, else right.

Momentum advection reads two cells to each side. The rank next to a block of one cell at a domain face that is
not periodic would take the second one from behind the face, where no rank fills it. The step refuses that
partition on every rank, before it changes a field. On the staggered grid it also refuses one cell at a LOW wall
without advection: the only normal velocity of that rank lies on the wall, the sweeps change it, and the next rank
got it before the wall condition was set again (off by 3e-6 to 2e-2, every solve ended by the stagnation guard).
Else Stokes flow reads one solved cell, and across a periodic face the second cell is that of the next rank: these
are accepted and must give the velocity of one rank.

The partitioner makes such blocks by itself on small grids (6 x 6 x 3 cells on 8 ranks); here two ranks get
theirs from the weights of a rebalance: 1 and 7 cells along the axis.

Run: mpirun -np 2 python tests/python/test_one_cell_block_mpi.py   (PYTHONPATH = a build with MPI)
Exit 0 pass, 1 fail, 77 skipped (no module, no MPI, one rank).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
    from mpi4py import MPI
except ImportError:
    print("SKIP: peclet.flow or mpi4py not importable")
    sys.exit(77)
COMM = MPI.COMM_WORLD
if not hasattr(pf, "mpi_block") or COMM.size != 2:
    print("SKIP: needs the MPI module and two ranks")
    sys.exit(77)

STEPS = 4


def solver(cls, cells, axis, bc, advection, distributed, side="-"):
    """A sphere in a box with `bc` on both faces of `axis`; distributed: one rank holds one cell at `side` of it."""
    s = cls(*(pf.mpi_block(*cells)[1] if distributed else cells))
    if distributed:
        s.init_mpi(*cells)
    s.set_rho(1.0)
    s.set_mu(0.4)
    s.set_dt(0.5)
    s.set_advection(advection)
    s.set_body_force((0.3, 0.5, 0.2))
    s.set_pressure_pcg(True, 400, 1e-13)
    s.diagnostics.set_velocity_solver("gauss_seidel")
    s.diagnostics.set_velocity_solver_params(3000)
    s.set_velocity_residual_tolerance(1e-13)
    if bc == "wall":
        s.set_domain_bc("-" + "xyz"[axis], "wall")
        s.set_domain_bc("+" + "xyz"[axis], "wall")
    x = np.meshgrid(*(np.arange(n) + 0.5 for n in cells), indexing="ij")
    sdf = np.sqrt(sum((a - n / 2 - 0.1) ** 2 for a, n in zip(x, cells, strict=True))) - 1.4
    s.set_solid(np.asfortranarray(sdf[block(s)]), cutcell_pressure=True)
    if distributed:
        weights = np.ones(cells)
        weights[(slice(None),) * axis + (0 if side == "-" else -1,)] = cells[axis] - 1
        s.diagnostics.rebalance_by_weights(weights.ravel(order="F"))
    return s


def block(s):
    return tuple(slice(o, o + n) for o, n in zip(s.block_origin(), s.cells, strict=True))


def velocity(s):
    return np.stack([s.get_u(), s.get_v(), s.get_w()])


def deviation(cls, axis, bc, advection, side):
    """(max|u - u of one rank| / max|u|, thinnest block, the message if the step was refused)."""
    cells = tuple(8 if a == axis else 6 for a in range(3))
    s = solver(cls, cells, axis, bc, advection, True, side)
    thinnest = COMM.allreduce(s.cells[axis], MPI.MIN)
    before = velocity(s)
    try:
        for _ in range(STEPS):
            s.step()
    except RuntimeError as e:
        return np.inf, thinnest, str(e) if np.array_equal(before, velocity(s)) else "a field changed"
    one = solver(cls, cells, axis, bc, advection, False)
    for _ in range(STEPS):
        one.step()
    ref = velocity(one)
    dev = np.abs(velocity(s) - ref[(slice(None), *block(s))]).max() / np.abs(ref).max()
    return COMM.allreduce(dev, MPI.MAX), thinnest, ""


def check(cls, axis, bc, advection, side):
    dev, thinnest, message = deviation(cls, axis, bc, advection, side)
    if bc == "wall" and (advection or (cls is pf.Solver and side == "-")):
        ok = f"a single cell along {'xyz'[axis]}" in message and f"face {side}{'xyz'[axis]}" in message
    else:
        ok = dev < 1e-9
    ok = COMM.allreduce(ok and thinnest == 1, MPI.LAND)
    if COMM.rank == 0:
        print(f"  {'ok  ' if ok else 'FAIL'} {cls.__name__}, {bc}, one cell at {side}{'xyz'[axis]}, "
              f"{'advection' if advection else 'Stokes'}: "
              + (f"refused: {message}" if message else f"deviation {dev:.1e}"), flush=True)
    return ok


def main():
    cases = [(cls, axis, bc, advection, side) for cls in (pf.Solver, pf.SolverColocated) for axis in range(3)
             for bc in ("wall", "periodic") for advection in (True, False) for side in "-+"]
    failed = sum(not check(*case) for case in cases)
    if COMM.rank == 0:
        print("PASS" if not failed else f"FAIL: {failed} of {len(cases)} cases")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

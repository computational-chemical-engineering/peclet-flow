#!/usr/bin/env python
"""One step of the porous pressure loop removes a pressure disturbance, also at an immersed wall.

At rest and without a force a pressure P^n is an error. The predictor turns it into the velocity
-grad P^n / (rho/dt + beta), and the projection, whose coefficient holds the same factor, answers with
-P^n: without viscosity nothing is left after ONE step. That needs one and the same drag in the momentum
row and in the projection, in every cell. With the drag unscaled in a cut cell (beta / D, D the cut-cell
row scale) one step leaves 0.06 to 0.42 of the disturbance.

A sphere and a square duct (immersed walls off the grid planes), 16^3, mu = 1e-13, beta dt / rho = 1 and
100, the volume-averaged momentum equation in both forms (set_porous_conservative), eps and beta uniform
and uneven. The deviation of P from its mean over the fluid cells after one step, over that before it, is
at most 1e-9 (measured: 7e-12; the pressure solve is asked for 1e-12).

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_drag_pressure_loop.py
Exit 0 pass, 1 fail, 77 skipped (no module; more than one rank without MPI support).
"""
import itertools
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
RANKS = COMM.size if COMM else 1
if RANKS > 1 and not hasattr(pf, "mpi_block"):
    print("SKIP: peclet.flow without MPI")
    sys.exit(77)

N, BAR = 16, 1e-9


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def spread(p, fluid):
    """max |p - its mean| over the fluid cells of all ranks."""
    total, count = p[fluid].sum(), fluid.sum()
    if RANKS > 1:
        total, count = COMM.allreduce(total), COMM.allreduce(count)
    m = np.abs(p[fluid] - total / count).max(initial=0.0)
    return COMM.allreduce(m, MPI.MAX) if RANKS > 1 else m


def left(shape, ratio, conservative, uneven):
    """What one step leaves of the disturbance."""
    origin, cells = pf.mpi_block(N, N, N) if RANKS > 1 else ((0, 0, 0), (N, N, N))
    s = pf.Solver(*cells)
    if RANKS > 1:
        s.init_mpi(N, N, N)
    s.set_rho(1.0)
    s.set_mu(1e-13)
    s.set_dt(1.0)
    s.set_advection(False)
    x, y, z = np.meshgrid(*(np.arange(n) + 0.5 + o for n, o in zip(cells, origin)), indexing="ij")
    if shape == "sphere":
        dist = np.sqrt((x - 8.2) ** 2 + (y - 8.13) ** 2 + (z - 8.31) ** 2) - 4.3
    else:
        dist = 5.3 - np.maximum(np.abs(y - 8.21), np.abs(z - 8.21))
    s.set_solid(F(dist), True)
    s.enable_drag()
    s.set_porous_continuity(True)
    s.diagnostics.set_porous_conservative(conservative)
    k = 2 * np.pi / N
    s.set_field("eps", F(0.6 + 0.2 * np.sin(k * x) if uneven else np.full(cells, 0.5)))
    s.set_field("drag_beta", F(ratio * (1 + 0.5 * np.cos(k * y) if uneven else np.ones(cells))))
    p = np.sin(k * x + 0.3) * np.cos(k * y) + 0.5 * np.sin(2 * k * z)
    s.set_field("p", F(p))
    for name in ("eps", "drag_beta", "p"):
        s.diagnostics.exchange_field(name)
    s.sync_porous_prev()
    s.set_velocity_residual_tolerance(1e-13)
    s.set_pressure_pcg(True, 500, 1e-12)
    s.step()
    return spread(np.asarray(s.get_p()), dist > 0) / spread(p, dist > 0)


def main():
    fail = 0
    for shape, ratio, cons, uneven in itertools.product(("sphere", "duct"), (1.0, 100.0), (False, True),
                                                        (False, True)):
        q = left(shape, ratio, cons, uneven)
        fail += not q <= BAR  # NaN fails
        if not COMM or COMM.rank == 0:
            print(f"  {'ok  ' if q <= BAR else 'FAIL'} {shape}, beta dt/rho = {ratio:g}"
                  f"{', eps-conservative' if cons else ''}{', uneven eps and beta' if uneven else ''}: "
                  f"left after one step {q:.1e}", flush=True)
    if not COMM or COMM.rank == 0:
        print("PASS" if not fail else f"FAIL: {fail} of the checks")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())

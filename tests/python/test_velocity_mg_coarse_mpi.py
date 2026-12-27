#!/usr/bin/env python
"""diagnostics.set_velocity_mg_coarse on several ranks: when the option acts, a new geometry, a rebalance.
The velocity and the cycles against one rank: tests/kokkos_mpi/test_velocitymg_mpi.cpp.

  release    mu dt/(rho h^2) <= 16: bitwise the released staircase on the same ranks, two steps with projection
  geometry   set_solid after a step: bitwise a new solver with that geometry
  rebalance  a step on blocks of unequal size after rebalance_by_weights: the velocity of Gauss-Seidel within
             1e-9 (16^3, both to the residual 1e-12)
  refusal    ValueError on every rank

Run: OMP_NUM_THREADS=1 PYTHONPATH=<build> mpirun -np 2 python tests/python/test_velocity_mg_coarse_mpi.py
Exit 0 pass, 1 fail, 77 skipped (no module, or no MPI support).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
    from mpi4py import MPI
except ImportError as e:
    print(f"SKIP: {e}")
    sys.exit(77)
if not hasattr(pf, "mpi_block"):
    print("SKIP: serial module")
    sys.exit(77)

COMM = MPI.COMM_WORLD
MODES = {"cut-cell": dict(mode="cut_cell"), "staircase, recombined": dict(mode="staircase", recombine=True)}
failures = 0


def check(name, ok, detail=""):
    global failures
    ok = COMM.allreduce(bool(ok), MPI.LAND)
    failures += not ok
    if COMM.Get_rank() == 0:
        print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}", flush=True)


def spheres(N, radius):
    """Eight spheres on a simple cubic lattice; radius in cells. This rank's block."""
    origin, size = pf.mpi_block(N, N, N)
    d = [np.minimum(abs(x - 0.25 * N), abs(x - 0.75 * N))
         for x in (o + np.arange(n) + 0.5 for o, n in zip(origin, size, strict=True))]
    return np.asfortranarray(np.sqrt(d[0][:, None, None] ** 2 + d[1][None, :, None] ** 2
                                     + d[2][None, None, :] ** 2) - radius)


def solver(N, sdf, beta, option=None, project=True, tol=1e-10):
    s = pf.Solver(*sdf.shape)
    s.init_mpi(N, N, N)
    s.set_rho(1.0)
    s.set_mu(1.0)
    s.set_dt(beta)
    s.set_body_force((1.0, 0.2, 0.0))
    s.set_advection(False)
    s.set_velocity_multigrid(True, levels=3, vcycles=60)
    s.set_velocity_residual_tolerance(tol)
    if project:
        s.set_pressure_pcg(True, 200, 1e-9)
    s.set_solid(sdf, cutcell_pressure=project)
    if option:
        s.diagnostics.set_velocity_mg_coarse(**option)
    return s


def state(s):
    return [np.array(f()) for f in (s.get_u, s.get_v, s.get_w, s.get_p)]


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(state(a), state(b), strict=True))


def levels(s):
    return list(s.diagnostics.velocity_multigrid_levels())


def gmax(a):
    return COMM.allreduce(float(abs(a).max()), MPI.MAX)


def rebalanced(option):
    s = solver(16, spheres(16, 2.9), 1e4, option, project=False, tol=1e-12)
    if not option:
        s.diagnostics.set_velocity_solver("gauss_seidel")
        s.diagnostics.set_velocity_solver_params(100000)
    s.step()
    before = np.asarray(s.get_u()).shape
    w = np.ones((16, 16, 16))
    w[:5] = 3.0
    s.diagnostics.rebalance_by_weights(w.ravel(order="F"))
    s.step()
    return s, COMM.allreduce(before != np.asarray(s.get_u()).shape, MPI.LOR)


def main():
    # No solver may live until the interpreter exits: their shared windows are then freed in an order that
    # differs between the ranks, and MPI_Win_free is collective, so the ranks wait for each other for ever.
    A, B = spheres(32, 5.8), spheres(32, 5.0)
    for beta in (10.0, 16.0):
        ref = solver(32, A, beta)
        ref.step(), ref.step()
        for name, option in MODES.items():
            s = solver(32, A, beta, option)
            s.step(), s.step()
            check(f"release beta {beta:g} {name}", same(s, ref) and levels(s) == [3, 3, 3], levels(s))

    for name, option in MODES.items():
        s = solver(32, A, 1e4, option)
        s.step()
        s.set_solid(B, cutcell_pressure=True)
        fresh = solver(32, B, 1e4, option)
        s.step(), fresh.step()
        check(f"geometry {name}", same(s, fresh) and levels(s) == [4, 4, 4], levels(s))

    gs, _ = rebalanced(None)
    for name, option in MODES.items():
        s, moved = rebalanced(option)
        difference = max(gmax(a - b) for a, b in zip(state(s)[:3], state(gs)[:3], strict=True)) / gmax(state(gs)[0])
        check(f"rebalance {name}", difference <= 1e-9 and moved,
              f"difference {difference:.1e}, blocks changed: {moved}, levels {levels(s)}, "
              f"cycles {s.diagnostics.last_step_timers()['momentum_sweeps']}, "
              f"residual {s.diagnostics.last_momentum_residual():.1e}")

    s = solver(32, A, 1e4, MODES["cut-cell"], project=False)
    s.diagnostics.set_velocity_mg_smoother("chebyshev")
    try:
        s.step()
        check("refusal", False, "no error")
    except ValueError as e:
        check("refusal", True, str(e))


main()
if COMM.Get_rank() == 0:
    print("FAIL" if failures else "PASS")
sys.exit(failures > 0)

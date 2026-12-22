#!/usr/bin/env python
"""The velocity multigrid follows a change of solver, geometry or decomposition after the first step.

The hierarchy (levels, fields, block shapes) used to be decided and built once, at the first step:
  set_velocity_solver('multigrid') after it, also after a variable viscosity went off: crash (no
      levels);
  an all-fluid geometry with walls, a step, then set_solid: crash (no volume-fraction fields);
  a rebalance at np 2, with 'multigrid' and with the default solver: extent mismatch.

Each case runs solver A through the change and compares it with solver R, 16^3 (48^3 for the default
solver at np 2, which selects the multigrid there: 1 + 12 mu dt / (rho h^2) = 25 >= 13).
  bitwise  one rank: R is new, has the final settings from the start and takes A's u, v, w, p after the
           change (set_solid zeroes them: nothing to take). Same hierarchy, same kernels.
  1e-8     np 2: R makes the same rebalance with 'gauss_seidel'. Two solvers of the same equation, each
           to the residual tolerance 1e-10; velocity relative to max|u|.

One-rank cases run in a child process each, because the failure is a segmentation fault.
Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_velocity_mg_rebuild.py
Exit 0 pass, 1 fail, 77 skipped (no module, or a multi-rank run without MPI support).
"""
import os
import subprocess
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

COMM = None
if int(os.environ.get("OMPI_COMM_WORLD_SIZE", os.environ.get("PMI_SIZE", "1"))) > 1:
    try:
        from mpi4py import MPI
    except ImportError:
        print("SKIP: no mpi4py")
        sys.exit(77)
    if not hasattr(pf, "mpi_block"):
        print("SKIP: serial module")
        sys.exit(77)
    COMM = MPI.COMM_WORLD

STEPS, BAR = 10, 1e-8


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def gmax(a):
    m = float(np.max(np.abs(a)))
    return m if COMM is None else COMM.allreduce(m, MPI.MAX)


def sphere(origin, local, n):
    x, y, z = np.meshgrid(*(o + np.arange(m) + 0.5 for o, m in zip(origin, local, strict=True)),
                          indexing="ij")
    c = 0.5 * n
    return np.sqrt((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2) - 0.27 * n


def build(n=16, dt=2.0, walls=False, advection=False, solid=True):
    origin, local = (0, 0, 0), (n, n, n)
    if COMM is not None:
        origin, local = (tuple(int(k) for k in b) for b in pf.mpi_block(n, n, n))
    s = pf.Solver(*local)
    if COMM is not None:
        s.init_mpi(n, n, n)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(dt)
    s.set_advection(advection)
    if walls:
        s.set_domain_bc("-y", "wall", (0, 0, 0))
        s.set_domain_bc("+y", "wall", (0, 0, 0))
    s.set_body_force((1e-3, 0.0, 0.0))
    if solid:
        s.set_solid(F(sphere(origin, local, n)), cutcell_pressure=True)
    else:
        s.set_pressure_geometry(F(np.full(local, 10.0)))
    s.set_pressure_pcg(True, 200, 1e-10)
    return s


def state(s):
    return [np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)] + [np.asarray(s.get_field("p"))]


def steps(s, n=STEPS):
    for _ in range(n):
        s.step()
    return s


def against_new(a, **args):
    """A after the change, against a new solver with the multigrid and A's state. Bitwise."""
    a.diagnostics.set_velocity_solver("multigrid")
    r = build(**args)
    r.diagnostics.set_velocity_solver("multigrid")
    q = state(a)
    r.set_state(*(F(x) for x in q[:3]))
    r.set_field("p", F(q[3]))
    return steps(a), steps(r)


def late(first, **args):
    a = build(**args)
    a.diagnostics.set_velocity_solver(first)
    return against_new(steps(a, 2), **args)


def after_variable_mu():
    a = build()
    a.diagnostics.set_property_mode("variable")
    a.set_field("mu", F(np.full((16,) * 3, 0.2)))
    steps(a, 2)
    a.diagnostics.set_property_mode("constant")
    return against_new(a)


def other_levels():
    a = build()
    a.set_velocity_multigrid(True, levels=1, vcycles=40)
    return against_new(steps(a, 2))


def solid_after_fluid():
    out = []
    for fluid_first in (True, False):
        s = build(walls=True, solid=not fluid_first)
        s.diagnostics.set_velocity_solver("multigrid")
        if fluid_first:
            steps(s, 2)
            s.set_solid(F(sphere((0, 0, 0), (16,) * 3, 16)), cutcell_pressure=True)
        out.append(steps(s))
    return out


SERIAL = {
    "multigrid after gauss_seidel": lambda: late("gauss_seidel"),
    "multigrid after chebyshev": lambda: late("chebyshev"),
    "multigrid after gauss_seidel, walls": lambda: late("gauss_seidel", walls=True, advection=True),
    "multigrid after a variable viscosity": after_variable_mu,
    "multigrid, 1 level -> 3 levels": other_levels,
    "walls, multigrid: all-fluid, then set_solid": solid_after_fluid,
}


def rebalanced(solver, n, dt):
    w = np.ones((n,) * 3)
    w[: n // 3] = 6.0 if n == 16 else 1.5
    s = build(n, dt)
    if solver:
        s.diagnostics.set_velocity_solver(solver)
    steps(s, 3)
    before = np.asarray(s.get_u()).shape
    s.diagnostics.rebalance_by_weights(w.ravel(order="F"))
    steps(s)
    return s, before, s.diagnostics.velocity_solver()


def verdict(name, a, r, bitwise, extra=""):
    sa, sr = state(a), state(r)
    vel = max(gmax(x) for x in sr[:3])
    d = max(gmax(x - y) for x, y in zip(sa[:3], sr[:3], strict=True)) / vel
    good = all(np.array_equal(x, y) for x, y in zip(sa, sr, strict=True)) if bitwise else d <= BAR
    if COMM is None or COMM.Get_rank() == 0:
        print(f"{name:46s} max rel dU {d:.1e} {'(bitwise)' if bitwise else f'(<= {BAR:.0e})'}"
              f"{extra}  {'ok' if good and vel > 0 else 'FAIL'}", flush=True)
    return good and vel > 0


def main_serial():
    ok = True
    for name in SERIAL:
        p = subprocess.run([sys.executable, __file__, name], capture_output=True, text=True)
        ok &= p.returncode == 0
        print(p.stdout.strip() or f"{name:46s} exit {p.returncode}  FAIL", flush=True)
    return ok


def main_mpi():
    ok, root = True, COMM.Get_rank() == 0
    for solver, n, dt in (("multigrid", 16, 2.0), (None, 48, 20.0)):
        name = f"np {COMM.Get_size()} rebalance, {solver or 'default solver'}, {n}^3"
        try:
            a, before, ran = rebalanced(solver, n, dt)
        except RuntimeError as e:  # raised on every rank: the block shapes changed on both
            ok = False
            if root:
                print(f"{name:46s} {str(e).splitlines()[0][:90]}  FAIL", flush=True)
            continue
        r = rebalanced("gauss_seidel", n, dt)[0]
        moved = COMM.allreduce(before != np.asarray(a.get_u()).shape, MPI.LOR)
        ok &= verdict(name, a, r, False, f"  solver {ran}, blocks moved: {moved}")
        ok &= moved and ran == "multigrid"
    return ok


def main():
    if len(sys.argv) > 1:
        return 0 if verdict(sys.argv[1], *SERIAL[sys.argv[1]](), True) else 1
    ok = main_serial() if COMM is None else main_mpi()
    if COMM is None or COMM.Get_rank() == 0:
        print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

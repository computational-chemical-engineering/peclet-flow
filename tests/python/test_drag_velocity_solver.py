#!/usr/bin/env python
"""The implicit drag enters the momentum equation whichever velocity solver is selected.

enable_drag adds drag_beta to the momentum diagonal. With domain walls, a solid, advection and an
explicit set_velocity_solver('multigrid') neither rebuild of the stencil ran, so the red-black sweeps
that this combination uses solved without the drag and without the implicit advection
(mean u 5.4e-2 instead of 1.7e-4). In a periodic box the multigrid does run with the drag, and its coarse
operators held none: at a large time step (beta well above rho/dt + mu k^2) the solve diverged without a
message, to 1e128 in 60 steps.

16^3, walls in y, sphere, body force, drag_beta = 5, 200 steps: 'multigrid' against 'gauss_seidel'.
Bar 1e-8 of max|u| (the momentum tolerance is 1e-10 and the flow is steady). Each case also requires
the drag to act: mean u at least 10 times lower than without it.

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_drag_velocity_solver.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

N, STEPS, BAR = 16, 200, 1e-8
X, Y, Z = np.meshgrid(*(np.arange(N) + 0.5,) * 3, indexing="ij")


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def run(solver, drag=True, walls=True, advection=True, collocated=False, implicit=False, dt=2.0, mu=0.1,
        beta=5.0):
    s = (pf.SolverColocated if collocated else pf.Solver)(N, N, N)
    s.set_rho(1.0)
    s.set_mu(mu)
    s.set_dt(dt)
    s.set_advection(advection)
    s.set_implicit_advection(implicit)
    if collocated:
        s.set_collocated_scheme("gauge-exact")
    if walls:
        s.set_domain_bc("-y", "wall", (0, 0, 0))
        s.set_domain_bc("+y", "wall", (0, 0, 0))
    sdf = np.sqrt((X - 8) ** 2 + (Y - 8) ** 2 + (Z - 8) ** 2) - 4.3
    s.set_solid(F(sdf), cutcell_pressure=True)
    s.enable_cell_force()
    s.set_body_force((1e-3, 0.0, 0.0))
    if drag:
        s.enable_drag()
        s.set_field("drag_beta", F(np.full((N, N, N), beta)))
        s.diagnostics.exchange_field("drag_beta")
    s.diagnostics.set_velocity_solver(solver)
    s.set_pressure_pcg(True, 200, 1e-10)
    for _ in range(STEPS):
        s.step()
    return [np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)]


LARGE = dict(dt=1e3, mu=1.0, beta=1.0)
CASES = [
    ("walls + solid, advection", {}),
    ("walls + solid, advection, collocated", dict(collocated=True)),
    ("walls + solid, Stokes", dict(advection=False)),
    ("periodic + solid, advection", dict(walls=False)),
    ("periodic + solid, Stokes", dict(walls=False, advection=False)),
    ("periodic, Stokes, dt = 1e3", dict(walls=False, advection=False, **LARGE)),
    ("periodic, Stokes, dt = 1e3, collocated", dict(walls=False, advection=False, collocated=True, **LARGE)),
    ("periodic, implicit advection, dt = 1e3", dict(walls=False, implicit=True, **LARGE)),
]


def main():
    ok = True
    for name, args in CASES:
        a, r = run("multigrid", **args), run("gauss_seidel", **args)
        free = run("gauss_seidel", drag=False, **args)
        d = max(np.max(np.abs(x - y)) for x, y in zip(a, r, strict=True)) / np.max(np.abs(r[0]))
        good = d <= BAR and np.mean(r[0]) < 0.1 * np.mean(free[0])
        ok &= good
        print(f"{name:36s} mean u multigrid {np.mean(a[0]):.4e}  gauss_seidel {np.mean(r[0]):.4e}  "
              f"without drag {np.mean(free[0]):.4e}  max rel dU {d:.1e} (<= {BAR:.0e})  "
              f"{'ok' if good else 'FAIL'}", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

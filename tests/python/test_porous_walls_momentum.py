#!/usr/bin/env python
"""Porous continuity with walls, no solid and no drag: the momentum operator holds the porosity.

The eps-weighted porous momentum (set_porous_continuity, the default form) has rho * eps in the right-hand side.
Without a solid and without drag the solve ran on the constant-density operator with walls, which has no
porosity: mean u 4.3e-3 instead of 1.07e-1 in Stokes flow with every solver, and 4.3e-3 instead of
1.15e-1 with advection and 'multigrid'.

16^3, walls in y, eps = 0.6 + 0.2 cos(2 pi x / N), body force along x plus a force_y(x), 50 steps. Reference: the
same run with a drag field of zero and 'gauss_seidel', which always took the assembled operator.
Bar: 1e-12 of max|u| (round-off; the zero drag adds operations). Each case also requires that the porosity
matters: the run without it gives another velocity.

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_porous_walls_momentum.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

N, STEPS, BAR = 16, 50, 1e-12
X, Y, Z = np.meshgrid(*(np.arange(N) + 0.5,) * 3, indexing="ij")


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def run(solver, advection, porous=True, zero_drag=False):
    s = pf.Solver(N, N, N)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(2.0)
    s.set_advection(advection)
    s.set_domain_bc("-y", "wall", (0, 0, 0))
    s.set_domain_bc("+y", "wall", (0, 0, 0))
    s.set_pressure_geometry(F(np.full((N,) * 3, 10.0)))
    s.enable_cell_force()
    s.set_body_force((1e-3, 0.0, 0.0))
    s.set_field("force_y", F(1e-2 * np.sin(2 * np.pi * X / N)))
    s.diagnostics.exchange_field("force_y")
    if porous:
        s.set_porous_continuity(True)
        s.set_field("eps", F(0.6 + 0.2 * np.cos(2 * np.pi * X / N)))
        s.diagnostics.exchange_field("eps")
        s.sync_porous_prev()
    if zero_drag:
        s.enable_drag()
        s.set_field("drag_beta", F(np.zeros((N,) * 3)))
        s.diagnostics.exchange_field("drag_beta")
    if solver:
        s.diagnostics.set_velocity_solver(solver)
    s.set_pressure_pcg(True, 300, 1e-10)
    for _ in range(STEPS):
        s.step()
    return [np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)]


def main():
    ok = True
    for advection in (False, True):
        ref = run("gauss_seidel", advection, zero_drag=True)
        scale = max(np.max(np.abs(x)) for x in ref)
        plain = run("gauss_seidel", advection, porous=False)
        effect = max(np.max(np.abs(x - y)) for x, y in zip(plain, ref, strict=True)) / scale
        for solver in (None, "gauss_seidel", "multigrid"):
            a = run(solver, advection)
            d = max(np.max(np.abs(x - y)) for x, y in zip(a, ref, strict=True)) / scale
            good = d <= BAR and effect > 1e-3
            ok &= good
            name = f"{'advection' if advection else 'Stokes'}, {solver or 'default solver'}"
            print(f"{name:28s} mean u {np.mean(a[0]):.4e} (reference {np.mean(ref[0]):.4e})  max rel dU "
                  f"{d:.1e} (<= {BAR:.0e})  porosity matters {effect:.1e}  {'ok' if good else 'FAIL'}",
                  flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

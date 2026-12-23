#!/usr/bin/env python
"""Walls without a solid: the velocity multigrid gives way where its operator lacks a term.

The all-fluid domain-BC velocity multigrid solves the folded constant-coefficient diffusion operator. With
set_velocity_solver('multigrid') the implicit drag, a variable density and set_implicit_advection(True)
were left out of that solve while the right-hand side counted on them: drag without effect (mean u
0.13 instead of 2.0e-4), density and implicit advection growing without bound (8e35, 3e32 after 100
steps). These combinations now run the 'gauss_seidel' sweeps on the assembled stencil, as with a solid.
The collocated grid always runs those sweeps with walls; there the setting only made the advection explicit
(2.8e-2 of max|u| off after 50 steps, NaN at 7 cells per step).

16^3, walls in y, body force along x plus a force_y(x), 50 steps: 'multigrid' against 'gauss_seidel',
bitwise in u, v, w, p (the same kernels run). In the 'default' cases the default solver picks the
multigrid (1 + 12 mu dt / (rho h^2) = 25 >= 13), takes 3 steps, and then the term is switched on;
the reference is 'gauss_seidel' with the term, from the same u, v, w, p. Each case also requires that
the term matters: 'gauss_seidel' without it gives another velocity (without advection where the term
is the advection itself or its implicit form, which 'gauss_seidel' applies with walls anyway).

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_velocity_mg_walls_fallback.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

N, STEPS = 16, 50
X, Y, Z = np.meshgrid(*(np.arange(N) + 0.5,) * 3, indexing="ij")


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def drag(s):
    s.enable_drag()
    s.set_field("drag_beta", F(np.full((N,) * 3, 5.0)))
    s.diagnostics.exchange_field("drag_beta")


def density(s):
    s.diagnostics.set_density_mode("variable")
    s.set_field("rho", F(2.0 + np.cos(2 * np.pi * Y / N)))


def advection(s):
    """No further term: the advection, on in every case unless it says Stokes."""


def implicit(s):
    s.set_implicit_advection(True)


def implicit_drag(s):
    implicit(s)
    drag(s)


def build(term, solver, advection=True, collocated=False, dt=2.0, force=1e-3):
    s = (pf.SolverColocated if collocated else pf.Solver)(N, N, N)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(dt)
    s.set_advection(advection)
    if collocated:
        s.set_collocated_scheme("gauge-exact")
    s.set_domain_bc("-y", "wall", (0, 0, 0))
    s.set_domain_bc("+y", "wall", (0, 0, 0))
    s.set_pressure_geometry(F(np.full((N,) * 3, 10.0)))
    s.enable_cell_force()
    s.set_body_force((force, 0.0, 0.0))
    s.set_field("force_y", F(1e-2 * np.sin(2 * np.pi * X / N)))
    s.diagnostics.exchange_field("force_y")
    if term:
        term(s)
    select(s, solver)
    return s


def select(s, solver):
    """After the term: set_density_mode selects its own momentum solver and pressure driver."""
    if solver:
        s.diagnostics.set_velocity_solver(solver)
    s.set_pressure_pcg(True, 200, 1e-10)


def state(s):
    return [np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)] + [np.asarray(s.get_field("p"))]


def advance(s, n=STEPS):
    for _ in range(n):
        s.step()
    return state(s)


CASES = [  # name, term, build arguments, the default solver first
    ("drag", drag, {}, False),
    ("drag, Stokes", drag, dict(advection=False), False),
    ("density", density, {}, False),
    ("density, Stokes", density, dict(advection=False), False),
    ("implicit advection", implicit, {}, False),
    ("implicit advection, collocated", implicit, dict(collocated=True), False),
    ("implicit advection + drag, collocated", implicit_drag, dict(collocated=True), False),
    ("advection, collocated", advection, dict(collocated=True), False),
    ("advection, collocated, 7 cells per step", advection, dict(collocated=True, force=5e-2), False),
    ("drag, collocated", drag, dict(collocated=True), False),
    ("density, collocated", density, dict(collocated=True), False),
    ("default solver, then implicit advection", implicit, dict(dt=20.0), True),
    ("default solver, then drag", drag, dict(dt=20.0), True),
]


def run(term, args, late):
    plain = dict(args, advection=False) if term in (advection, implicit, implicit_drag) else args
    if not late:
        return [advance(build(term, "multigrid", **args)), advance(build(term, "gauss_seidel", **args)),
                advance(build(None, "gauss_seidel", **plain))]
    a = build(None, None, **args)
    q = advance(a, 3)
    if a.diagnostics.velocity_solver() != "multigrid":
        raise SystemExit("the default solver is not the multigrid here: the case tests nothing")
    term(a)
    out = [advance(a)]
    for t, k in ((term, args), (None, plain)):
        r = build(t, "gauss_seidel", **k)
        r.set_state(*(F(x) for x in q[:3]))
        r.set_field("p", F(q[3]))
        out.append(advance(r))
    return out


def main():
    ok = True
    for name, term, args, late in CASES:
        a, r, without = run(term, args, late)
        scale = max(np.max(np.abs(x)) for x in r[:3])
        d, effect = (max(np.max(np.abs(x - y)) for x, y in zip(q[:3], r[:3], strict=True)) / scale
                     for q in (a, without))
        same = all(np.array_equal(x, y) for x, y in zip(a, r, strict=True))
        good = same and np.isfinite(scale) and effect > 1e-6
        ok &= good
        print(f"{name:42s} mean u {np.mean(a[0]):.4e} (gauss_seidel {np.mean(r[0]):.4e})  max rel dU "
              f"{d:.1e} (bitwise)  term matters {effect:.1e}  {'ok' if good else 'FAIL'}", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

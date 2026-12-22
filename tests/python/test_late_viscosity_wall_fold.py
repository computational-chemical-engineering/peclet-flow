#!/usr/bin/env python
"""set_mu after the geometry reaches the implicit wall fold of the momentum operator.

Domain walls without an immersed solid use the constant-coefficient diffusion operator; the wall's
ghost value is folded into its diagonal (+mu) and, for a moving wall, into the right-hand side
(2 mu u_wall). That fold is stored. It used to be built with the geometry only, so a later set_mu
left the wall friction at the old viscosity (channel with one moving wall, mu 0.1 -> 0.4: mean u
0.0080 instead of 0.0104). In a physical domain the first set_dt after the geometry does the same:
it fixes the reference time, and the internal viscosity and wall velocity scale with it.

Each case compares two solvers on 16^3 over 20 steps, bitwise in u, v, w, p: one that has the final
parameters before the geometry, one that gets them after it (or in mid-run, the reference then takes
its state). Same operator, same kernels, same inputs, so nothing but bitwise equality is right.
Each case also requires that the late setting matters: a solver that keeps the old value differs.

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_late_viscosity_wall_fold.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

N, STEPS = 16, 20
X, Y, Z = np.meshgrid(*(np.arange(N) + 0.5,) * 3, indexing="ij")
OLD, NEW = dict(rho=1.0, mu=0.1, dt=2.0), dict(rho=1.0, mu=0.4, dt=2.0)


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def setp(s, p):
    s.set_rho(p["rho"])
    s.set_mu(p["mu"])
    s.set_dt(p["dt"])


def build(early, late=None, solver="gauss_seidel", open_faces=False, physical=False,
          collocated=False):
    cls = pf.SolverColocated if collocated else pf.Solver
    s = cls(cells=(N, N, N), extent=(0.5,) * 3) if physical else cls(N, N, N)
    setp(s, early)
    s.set_advection(False)
    s.set_domain_bc("-y", "wall", (0, 0, 0))
    s.set_domain_bc("+y", "wall", (0.01, 0, 0.005))
    if open_faces:
        s.set_domain_bc("-x", "inflow", (0.01, 0, 0))
        s.set_domain_bc("+x", "outflow")
    s.set_pressure_geometry(F(np.full((N, N, N), 10.0)))
    if late:
        setp(s, late)
    s.diagnostics.set_velocity_solver(solver)
    s.set_pressure_pcg(True, 200, 1e-10)
    s.set_body_force((1e-4, 0, 0))
    return s


def state(s):
    return [np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)] + [np.asarray(s.get_field("p"))]


def advance(s, n=STEPS):
    for _ in range(n):
        s.step()
    return state(s)


def late_dt():
    """Physical domain: rho and mu before the geometry, the first set_dt after it."""
    def solver(dt_first):
        s = pf.Solver(cells=(N, N, N), extent=(0.5,) * 3)
        s.set_rho(1.0)
        s.set_mu(1e-3)
        if dt_first:
            s.set_dt(0.05)
        s.set_advection(False)
        s.set_domain_bc("-y", "wall", (0, 0, 0))
        s.set_domain_bc("+y", "wall", (0.01, 0, 0))
        s.set_pressure_geometry(F(np.full((N, N, N), 10.0)))
        s.set_dt(0.05)
        s.diagnostics.set_velocity_solver("gauss_seidel")
        s.set_pressure_pcg(True, 200, 1e-10)
        return advance(s)
    return solver(False), solver(True), None


def late(**args):
    return advance(build(OLD, NEW, **args)), advance(build(NEW, **args)), advance(build(OLD, **args))


def mid_run():
    a, old = build(OLD), build(OLD)
    advance(a, 5)
    advance(old, 5)
    a.set_mu(NEW["mu"])
    r = build(NEW)
    u, v, w, p = state(a)
    r.set_state(F(u), F(v), F(w))
    r.set_field("p", F(p))
    return advance(a), advance(r), advance(old)


CASES = [
    ("set_mu after the geometry", late),
    ("set_mu after the geometry, velocity multigrid", lambda: late(solver="multigrid")),
    ("set_mu after the geometry, inflow / outflow", lambda: late(open_faces=True)),
    ("set_mu in mid-run", mid_run),
    ("first set_dt after the geometry, physical domain", late_dt),
    ("set_mu after the geometry, collocated (no fold: control)", lambda: late(collocated=True)),
]


def main():
    ok = True
    for name, case in CASES:
        a, r, old = case()
        vel = max(np.max(np.abs(x)) for x in r[:3])
        d = max(np.max(np.abs(x - y)) for x, y in zip(a[:3], r[:3], strict=True)) / vel
        same = all(np.array_equal(x, y) for x, y in zip(a, r, strict=True))
        matters = old is None or np.max(np.abs(old[0] - r[0])) / vel > 1e-3
        ok &= same and matters
        print(f"{name:58s} mean u {np.mean(a[0]):.6f} (reference {np.mean(r[0]):.6f})  max rel dU "
              f"{d:.1e} (bitwise)  {'ok' if same and matters else 'FAIL'}", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

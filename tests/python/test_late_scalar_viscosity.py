#!/usr/bin/env python
"""set_mu after set_property_mode('variable') reaches the default viscosity field, and only that one.

The field that set_property_mode('variable') creates holds the scalar viscosity until the user or a closure
writes it. A later set_mu used to leave it at the old value once the unit scales were fixed (and in cell
units always): 29 % of max|u| off in the reviewed case.

16^3 Stokes flow past a sphere, body force, 20 steps, on the cell-unit and the physical (h = 1/16) domain:
  the default field, set_mu(0.5) after the mode, before the first step or after 5 steps
      = mu 0.5 from the start (of that stretch), bitwise in u, v, w, p;
  a field written by set_field, through field_view, or by a closure keeps its values, bitwise.

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_late_scalar_viscosity.py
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


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def solver(mu, physical):
    """mu dt / (rho h^2) = 2 mu on both domains; the scales are fixed before the mode is chosen."""
    h = 1.0 / N if physical else 1.0
    s = pf.Solver((N, N, N), extent=(1.0,) * 3) if physical else pf.Solver(N, N, N)
    s.set_rho(1.0)
    s.set_dt(2.0 * h**2)
    s.set_mu(mu)
    s.set_advection(False)
    s.diagnostics.set_property_mode("variable")
    s.set_solid(F((np.sqrt((X - 8) ** 2 + (Y - 8) ** 2 + (Z - 8) ** 2) - 4.3) * h), cutcell_pressure=True)
    s.set_body_force((1e-3 / h**3, 0.0, 0.0))
    s.diagnostics.set_velocity_solver("gauss_seidel")
    s.set_pressure_pcg(True, 200, 1e-10)
    return s


def state(s):
    return [np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)] + [np.asarray(s.get_field("p"))]


def advance(s, n=STEPS):
    for _ in range(n):
        s.step()
    return state(s)


def default_field(physical, before):
    a = solver(1.0, physical)
    q = advance(a, before) if before else None
    a.set_mu(0.5)
    r = solver(0.5, physical)
    if before:
        r.set_state(*(F(x) for x in q[:3]))
        r.set_field("p", F(q[3]))
    return advance(a), advance(r)


def written_field(how):
    """The field after set_mu against the same field without it."""
    out = []
    for late in (True, False):
        s = solver(1.0, True)
        if how == "set_field":
            s.set_field("mu", F(np.full((N,) * 3, 0.25)))
        elif how == "field_view":
            s.diagnostics.field_view("mu")
        else:  # a closure: linear in a user field
            s.add_field("T")
            s.set_field("T", F(X / N))
            s.set_property_model("mu", "linear", "T", [0.2, 0.3])
            s.step()
        if late:
            s.set_mu(0.5)
        out.append(np.asarray(s.get_field("mu")))
    return bool(np.array_equal(*out)) and bool(np.all(out[1] > 0))


def main():
    ok = True
    for physical in (False, True):
        for before in (0, 5):
            a, r = default_field(physical, before)
            scale = max(np.max(np.abs(x)) for x in r[:3])
            d = max(np.max(np.abs(x - y)) for x, y in zip(a[:3], r[:3], strict=True)) / scale
            good = all(np.array_equal(x, y) for x, y in zip(a, r, strict=True)) and scale > 0
            ok &= good
            name = f"{'physical' if physical else 'cell'} units, set_mu after {before} steps"
            print(f"{name:42s} max rel dU {d:.1e} (bitwise)  {'ok' if good else 'FAIL'}", flush=True)
    for how in ("set_field", "field_view", "closure"):
        good = written_field(how)
        ok &= good
        print(f"{'field written by ' + how + ' is kept':42s} {'ok' if good else 'FAIL'}", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

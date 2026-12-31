#!/usr/bin/env python
"""A momentum solve that stops short of its tolerance says so.

The momentum solvers stop when the residual no longer falls between two checks. That guard is there for
round-off, but it also ends a velocity multigrid whose first cycles do not reduce the residual: the solve
returned with a residual larger than the right-hand side, and nothing said so.

1. One sphere (solid fraction 0.216) on 32^3 with four levels at mu dt / (rho h^2) = 640: the first V-cycles
   raise the residual and the solve stops above its tolerance. step() warns once (RuntimeWarning), and
   diagnostics.num_momentum_stalled_solves counts each such solve.
2. The message names the solve that stopped and its own residual, not the largest of the step: the first
   component uses up its V-cycles at a larger residual (a warning of its own, in the same step), the second
   one stops short.
3. No warning and no count where the solve is good: the same case with two and three levels at a moderate
   time step, the default solver, and a hydrostatic column at a tolerance of 1e-16 (its right-hand side is
   round-off, and the guard ends every solve), in a periodic box and between walls, on both grids.

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_momentum_stall_warning.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import re
import sys
import warnings

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

FAIL = []


def check(name, ok, text):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)
    if not ok:
        FAIL.append(name)


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def march(s, steps):
    """The stall warnings of `steps` steps."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for _ in range(steps):
            s.step()
    return [w for w in seen if issubclass(w.category, RuntimeWarning) and stalled(w)]


def stalled(w):
    """The line of a warning about a solve that stopped short; one at its cap may stand before it."""
    return next((line for line in str(w.message).splitlines() if "no longer decreased" in line), "")


def sphere(n, dt, levels=None, cls=pf.Solver):
    s = cls(n, n, n)
    s.set_rho(1.0)
    s.set_mu(1.0)
    s.set_dt(dt)
    s.set_advection(False)
    s.set_body_force((1.0, 0.0, 0.0))
    x = np.arange(n) + 0.5 - n / 2
    r = np.sqrt(x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2)
    s.set_solid(F(r - n * (3 * 0.216 / (4 * np.pi)) ** (1 / 3)), cutcell_pressure=False)
    if levels:
        s.set_velocity_multigrid(True, levels=levels, vcycles=200)
        s.set_velocity_residual_tolerance(1e-10)
    return s


def column(cls, walls, solid=True):
    """A fluid at rest under gravity, grad p = f, at a tolerance below round-off."""
    n = 16
    s = cls(n, n, n)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(5.0)
    s.set_advection(False)
    s.set_velocity_residual_tolerance(1e-16)
    for side in ("-y", "+y") if walls else ():
        s.set_domain_bc(side, "wall", (0.0, 0.0, 0.0))
    y = np.arange(n) + 0.5 - n / 2
    if solid:
        s.set_solid(F(np.ones((n, n, n)) * (5.3 - np.abs(y))[None, :, None]), cutcell_pressure=True)
    else:
        s.set_pressure_geometry(F(np.full((n, n, n), 100.0)))
    s.set_body_force((0.0, -1.0, 0.0))
    s.set_pressure_pcg(True, 200, 1e-12)
    return s


def two_components(force, start):
    """The first step with the velocity `start` and the x-force `force`; components do not interact."""
    s = sphere(32, 1e4, levels=4)
    s.set_velocity_multigrid(True, levels=4, vcycles=3)
    s.set_velocity_residual_tolerance(1e-10)
    s.set_body_force((force, 0.0, 0.0))
    for c, u in enumerate(start):
        s.set_velocity(c, F(np.full((32, 32, 32), u)))
    seen = march(s, 1)
    return stalled(seen[0]) if seen else "", s.diagnostics.last_momentum_residual()


def main():
    print("1. a solve that the guard ends too early")
    s = sphere(32, 640.0, levels=4)
    seen = march(s, 1)
    q, count = s.diagnostics.last_momentum_residual(), s.diagnostics.num_momentum_stalled_solves
    check("warns", len(seen) == 1 and count == 1 and q > 0.1,
          f"{len(seen)} warning(s), {count} solve(s) counted, residual {q:.2f}")
    if seen:
        print(f"       {seen[0].message}")
    seen = march(s, 2)
    now = s.diagnostics.num_momentum_stalled_solves
    check("once per solver", not seen and now >= count, f"{len(seen)} more, {now} counted")
    print("2. the message gives the residual of the solve that stopped")
    message, largest = two_components(-0.03, (1.0, 1.0))
    _, alone = two_components(0.0, (0.0, 1.0))
    found = re.search(r"component (\d).*max\|r\|/max\|b\| = (\S+) where", message)
    comp, q = (int(found[1]), float(found[2])) if found else (-1, np.nan)
    check("its own residual", comp == 1 and abs(q / alone - 1) < 0.01 and largest > 1.5 * alone,
          f"component {comp}, message {q}, that component alone {alone:.3g}, largest of the step {largest:.3g}")
    print("3. solves without a fault")
    cases = [("two levels, dt = 10", lambda: sphere(64, 10.0, levels=2)),
             ("three levels, dt = 100", lambda: sphere(64, 100.0, levels=3)),
             ("default solver", lambda: sphere(32, 2.0)),
             ("default solver, collocated", lambda: sphere(32, 2.0, cls=pf.SolverColocated))]
    cases += [(f"hydrostatic column, {cls.__name__}{', walls' if w else ''}",
               lambda cls=cls, w=w: column(cls, w)) for cls in (pf.Solver, pf.SolverColocated) for w in (0, 1)]
    cases += [(f"hydrostatic column, {cls.__name__}, walls only", lambda cls=cls: column(cls, 1, solid=False))
              for cls in (pf.Solver, pf.SolverColocated)]
    for name, build in cases:
        s = build()
        seen = march(s, 20)
        d = s.diagnostics
        check(name, not seen and d.num_momentum_stalled_solves == 0,
              f"{len(seen)} warnings, {d.num_momentum_stalled_solves} counted, last residual "
              f"{d.last_momentum_residual():.1e}")
    print("PASS" if not FAIL else f"FAIL: {len(FAIL)} of the checks")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())

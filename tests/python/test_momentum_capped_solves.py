#!/usr/bin/env python
"""A momentum solve that uses up its iterations above the tolerance is counted and leaves its residual.

diagnostics.num_momentum_capped_solves counts, per velocity component, the solves that ended at their cap; the first
one with max|r|/max|b| above 1e-2 warns, once per solver. diagnostics.last_momentum_residual() is set by every solver, also at the cap: the Chebyshev
solve left it at -1 there. A sphere in a periodic box, on both grids:

1. at a cap that is too small every solve counts, the residual is above the tolerance, and one warning comes if it is
   above 1e-2 in one of the steps, none if it is not; it advises more sweeps to 'gauss_seidel' only,
   more cycles to the multigrid;
2. at a cap that is large enough none counts, and the residual is below the tolerance;
3. the Chebyshev solve, whose interval is empty in an all-solid box, runs the red-black sweeps there (it called
   itself without end), and always with implicit advection: on upwind rows it diverged, also with an interval
   (a velocity of 4090 instead of 4.67 in the second step past the cylinder below).

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_momentum_capped_solves.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys
import warnings

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

N = 16
TOL = 1e-10
FAIL = []


def check(name, ok, text):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)
    if not ok:
        FAIL.append(name)


def sphere(cls, name, dt, cap):
    """The solver `name` with at most `cap` sweeps or V-cycles (the Chebyshev solve has a cap of 400)."""
    s = cls(N, N, N)
    s.set_rho(1.0)
    s.set_mu(1.0)
    s.set_dt(dt)
    s.set_advection(False)
    s.set_body_force((1.0, 0.7, 0.3))
    if name == "multigrid":
        s.set_velocity_multigrid(True, levels=2, vcycles=cap)
    else:
        s.diagnostics.set_velocity_solver(name)
        s.diagnostics.set_velocity_solver_params(cap)
    s.set_velocity_residual_tolerance(TOL)
    x = np.meshgrid(*[np.arange(N) + 0.5] * 3, indexing="ij")
    s.set_solid(np.asfortranarray(np.sqrt(sum((a - 8.1) ** 2 for a in x)) - 4.3), cutcell_pressure=True)
    return s


def capped(cls, name, dt, cap, expected):
    s = sphere(cls, name, dt, cap)
    d, ratios = s.diagnostics, []
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for _ in range(2):
            s.step()
            ratios.append(d.last_momentum_residual())
    n, q = d.num_momentum_capped_solves, ratios[-1]
    texts = [str(w.message) for w in seen if "used up its iterations" in str(w.message)]
    ok = n == expected and (q > TOL if expected else 0.0 <= q <= TOL)
    ok = ok and len(texts) == len(seen) == int(expected > 0 and max(ratios) > 1e-2)
    advice = {"multigrid": "vcycles=", "chebyshev": "or the velocity multigrid"}.get(name, "set_velocity_solver_params")
    ok = ok and all(advice in t and (name == "gauss_seidel") == ("set_velocity_solver_params" in t) for t in texts)
    check(f"{cls.__name__}, {name}, dt {dt:g}, cap {cap}", ok,
          f"{n} of 6 solves counted, residuals {ratios[0]:.1e} {ratios[1]:.1e}, {len(seen)} warnings")


def fallback(name, build):
    """The velocity of 4 steps with 'chebyshev' where it cannot run is that of 'gauss_seidel', bit for bit."""
    u = []
    for solver in ("chebyshev", "gauss_seidel"):
        s = build()
        s.diagnostics.set_velocity_solver(solver)
        for _ in range(4):
            s.step()
        u.append(np.stack([s.get_u(), s.get_v(), s.get_w()]))
    check(name, np.array_equal(*u) and np.isfinite(u[0]).all(), f"largest velocity {np.abs(u[0]).max():.3g}")


def all_solid():
    s = pf.Solver(8, 8, 8)
    s.set_rho(1.0)
    s.set_mu(1.0)
    s.set_dt(1.0)
    s.set_body_force((1.0, 0.0, 0.0))
    s.set_advection(False)
    s.set_solid(np.full((8, 8, 8), -3.0, order="F"))
    return s


def cylinder(cls, dt):
    s = cls(N, N, 4)
    s.set_rho(1.0)
    s.set_mu(0.3)
    s.set_dt(dt)
    s.set_implicit_advection(True)
    s.set_body_force((0.3, 1.0, 0.2))
    x, y, _ = np.meshgrid(np.arange(N) + 0.5, np.arange(N) + 0.5, np.arange(4), indexing="ij")
    s.set_solid(np.asfortranarray(np.hypot(x - 8.1, y - 8.0) - 4.2), cutcell_pressure=True)
    return s


def strong_upwind(cls):
    s = cls(8, 8, 8)
    s.set_rho(1.0)
    s.set_mu(1.0)
    s.set_dt(1.0)
    s.set_implicit_advection(True)
    s.set_pressure_geometry(np.full((8, 8, 8), 100.0, order="F"))
    x, y, _ = np.meshgrid(*[np.arange(8) + 0.5] * 3, indexing="ij")
    u = 60.0 * np.sin(np.pi * (x - 0.5) / 4) * np.cos(np.pi * y / 4)
    s.set_state(np.asfortranarray(u), np.zeros((8, 8, 8), order="F"), np.zeros((8, 8, 8), order="F"))
    return s


def main():
    for cls in (pf.Solver, pf.SolverColocated):
        for name, dt, cap in (("gauss_seidel", 100.0, 20), ("chebyshev", 2000.0, 1), ("multigrid", 100.0, 2)):
            capped(cls, name, dt, cap, 6)
        for name, cap in (("gauss_seidel", 2000), ("chebyshev", 1), ("multigrid", 100)):
            capped(cls, name, 5.0, cap, 0)
    fallback("chebyshev in an all-solid box", all_solid)
    for cls in (pf.Solver, pf.SolverColocated):
        fallback(f"{cls.__name__}, chebyshev with strong upwind rows", lambda cls=cls: strong_upwind(cls))
        for dt in (0.5, 2.0):
            fallback(f"{cls.__name__}, chebyshev, implicit advection past a cylinder, dt {dt:g}",
                     lambda cls=cls, dt=dt: cylinder(cls, dt))
    print("PASS" if not FAIL else f"FAIL: {len(FAIL)} of the checks")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())

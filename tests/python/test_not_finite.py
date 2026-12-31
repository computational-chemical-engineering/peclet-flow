#!/usr/bin/env python
"""A NaN in the flow is reported by the solves that meet it, and by nothing else.

NaN loses every comparison, so the max norm of a residual that is NaN was 0, and the momentum and pressure solves of a
periodic box took it for converged: a run whose velocity is NaN said nothing. The norms are infinite now.

- a NaN in one cell of the velocity, the pressure or a body force field, on whatever rank: one RuntimeWarning per
  solver, "not finite", from the step that meets it, for every velocity and pressure solver;
- last_momentum_residual() is infinite, num_momentum_stalled_solves counts, pressure_solve_failed() is True and
  last_pressure_iterations() reads the cap; with set_pressure_strict(True) step() raises instead, on every rank;
- without a residual tolerance in the momentum solve the pressure solve says it;
- a NaN in a transported scalar does not touch the flow: no message, the same velocity to the last bit;
- a NaN inside the solid, where no equation is solved, is no fault: no message, a finite result.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_not_finite.py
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
try:
    from mpi4py import MPI

    COMM = MPI.COMM_WORLD
except ImportError:
    COMM = None

SPLIT = bool(COMM) and COMM.size > 1 and hasattr(pf, "mpi_block")
SHAPE = (16, 12, 10)
X, Y, Z = np.meshgrid(*(np.arange(n) + 0.5 for n in SHAPE), indexing="ij")
SPHERE = np.sqrt((X - 7.7) ** 2 + (Y - 5.6) ** 2 + (Z - 5.3) ** 2) - 2.6
IN_FLUID, IN_SOLID = (13, 6, 5), (7, 5, 5)  # one cell each; the first is on the last of two ranks
CAP = 300
FAILED = []


def report(ok, text):
    ok = COMM.allreduce(bool(ok), MPI.LAND) if SPLIT else ok
    FAILED.extend([] if ok else [text])
    if not COMM or COMM.rank == 0:
        print(f"  {'ok  ' if ok else 'FAIL'} {text}", flush=True)


ORIGIN, SIZE = pf.mpi_block(*SHAPE) if SPLIT else ((0, 0, 0), SHAPE)
BLOCK = tuple(slice(o, o + n) for o, n in zip(ORIGIN, SIZE, strict=True))


def local(a):
    return np.asfortranarray(np.asarray(a, dtype=float)[BLOCK])


def with_value(cell, value=np.nan, base=0.0):
    a = np.full(SHAPE, base)
    a[cell] = value
    return local(a)


def flow(cls=pf.Solver, scheme=None, walls=False, sdf=SPHERE, prepare=None):
    s = cls(*SIZE)
    if SPLIT:
        s.init_mpi(*SHAPE)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(0.5)
    s.set_advection(False)
    s.set_body_force((0.02, 0.0, 0.0))
    s.set_pressure_pcg(True, CAP, 1e-10)
    if walls:
        s.set_domain_bc("-z", "wall")
        s.set_domain_bc("+z", "wall")
    if scheme:
        s.set_collocated_scheme(scheme)
    if prepare:
        prepare(s)
    if sdf is None:
        s.set_pressure_geometry(local(np.full(SHAPE, 100.0)))
    else:
        s.set_solid(local(sdf), cutcell_pressure=True)
    return s


def force_field(s, cell=IN_FLUID):
    """A body force field that is NaN in one cell: a closure on a field that nothing else reads."""
    s.add_field("source")
    s.set_property_model("force_x", "linear", "source", [0.0, 1.0])
    s.set_field("source", with_value(cell))


def march(s, steps=2):
    """The messages of `steps` steps, and the exception that ended them."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            for _ in range(steps):
                s.step()
        except RuntimeError as e:
            return [str(w.message) for w in seen], str(e)
    return [str(w.message) for w in seen], ""


def told_once(s, by):
    seen, error = march(s)
    ok = len(seen) == 1 and not error and "not finite" in seen[0] and by in seen[0] and "converged" not in seen[0]
    return ok, seen or error


def where_it_arises():
    for name, spoil in (
        ("the velocity", lambda s: s.set_velocity(1, with_value(IN_FLUID))),
        ("the velocity, infinite", lambda s: s.set_velocity(1, with_value(IN_FLUID, np.inf))),
        ("the pressure", lambda s: s.set_field("p", with_value(IN_FLUID))),
        ("a body force field", force_field),
    ):
        for cls in (pf.Solver, pf.SolverColocated):
            s = flow(cls)
            s.step()
            spoil(s)
            ok, seen = told_once(s, "the momentum solve")
            d = s.diagnostics
            state = (d.last_momentum_residual(), d.num_momentum_stalled_solves, d.pressure_solve_failed())
            ok = ok and np.isinf(state[0]) and state[1] > 0 and state[2] and d.last_pressure_iterations() == CAP
            report(ok, f"NaN in {name}, {cls.__name__}: one warning in two steps {'' if ok else (seen, state)}")
            s = flow(cls)
            s.step()
            s.diagnostics.set_pressure_strict(True)
            spoil(s)
            _, error = march(s)
            report("not finite" in error, f"   with set_pressure_strict(True): raises {error[-70:]!r}")


def solvers():
    momentum = {n: (lambda s, n=n: s.diagnostics.set_velocity_solver(n)) for n in ("gauss_seidel", "multigrid", "chebyshev")}
    for walls in (False, True):
        for sdf in (SPHERE, None):
            for name, choose in momentum.items():
                if walls and name == "chebyshev":
                    continue  # it falls back to gauss_seidel
                s = flow(walls=walls, sdf=sdf, prepare=choose)
                s.step()
                s.set_velocity(2, with_value(IN_FLUID))
                ok, seen = told_once(s, "the momentum solve")
                box = f"{'walls' if walls else 'periodic'}, {'a sphere' if sdf is SPHERE else 'no solid'}"
                report(ok, f"momentum solver {name}, {box} {'' if ok else seen}")
    fixed = lambda s: s.set_velocity_residual_tolerance(0.0)
    for name, cls, kw, choose in (
        ("pcg", pf.Solver, {}, lambda s: None),
        ("fcg", pf.Solver, {}, lambda s: s.set_pressure_fcg(True, CAP, 1e-10)),
        ("chebyshev", pf.Solver, {}, lambda s: s.set_pressure_chebyshev(True, CAP, 1e-10)),
        ("ghost projection", pf.SolverColocated, {}, lambda s: None),
        ("gauge-exact", pf.SolverColocated, {"scheme": "gauge-exact"}, lambda s: None),
        ("projected first guess", pf.Solver, {}, lambda s: s.diagnostics.set_pressure_initial_guess("projected")),
    ):
        s = flow(cls, prepare=lambda s, c=choose: (c(s), fixed(s)), **kw)
        s.step()
        s.step()
        s.set_velocity(0, with_value(IN_FLUID))
        ok, seen = told_once(s, "the pressure solve")
        ok = ok and s.diagnostics.pressure_solve_failed()
        report(ok, f"pressure solver {name}, no tolerance in the momentum solve {'' if ok else seen}")


def velocity(s):
    return np.stack([np.asarray(a) for a in (s.get_u(), s.get_v(), s.get_w(), s.get_p())])


def no_fault():
    for cutcell in (False, True):
        result = []
        for value in (0.0, np.nan):
            s = flow(cls=pf.Solver)
            s.add_scalar("c", diffusivity=0.05, cutcell=cutcell)
            s.set_field("c", with_value(IN_FLUID, value))
            seen, error = march(s, 3)
            result.append(velocity(s))
        spoilt = np.isnan(np.asarray(s.get_field("c"))).sum()
        spoilt = COMM.allreduce(spoilt) if SPLIT else spoilt
        same = np.array_equal(*result)
        report(not seen and not error and same and spoilt > 0,
               f"NaN in a scalar, cutcell={cutcell}: the flow is the same, no message; {spoilt} cells of it are NaN")
    s = flow(prepare=lambda s: force_field(s, IN_SOLID))
    seen, error = march(s, 3)
    report(not seen and not error and np.isfinite(velocity(s)).all(), f"NaN force inside the solid: no message {seen}")
    s = flow()
    seen, error = march(s, 20)
    report(not seen and not error and s.diagnostics.num_momentum_stalled_solves == 0, "no NaN: no message")


if __name__ == "__main__":
    where_it_arises()
    solvers()
    no_fault()
    if not COMM or COMM.rank == 0:
        print("PASS" if not FAILED else f"FAIL: {len(FAILED)}")
    sys.exit(1 if FAILED else 0)

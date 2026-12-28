#!/usr/bin/env python
"""The outflow backflow term has its full weight in the cut cells of a solid that reaches the outlet.

set_backflow_stabilization adds beta rho |min(u.n, 0)| to the diagonal of the normal momentum in the cells
at an outflow face. The row of a cut cell is multiplied by its cut-cell scale D, the whole right-hand side
included; the term was added after that, unscaled, and acted as beta / D there.

The reference is the implicit drag, which carries D (test_drag_cut_cells.py). In the first step from the
uniform velocity (-a, 0, 0) at p = 0 the backflow term of a high-side outflow face is beta rho a at every
normal velocity of the last cell layer and zero elsewhere: a drag with that coefficient there gives the
same momentum equation for u, and v and w have a zero right-hand side in both. The two velocities after
the step agree to 1e-11 of a (both solves are asked for 1e-13).

Two plates along the flow at three offsets from the grid, a sphere cut by the outlet plane and, as the
control of the reference, a sphere away from it; both grids, Stokes and (MAC grid) implicit advection. Each
case also requires that the term changes the velocity by more than 1e-3 of a.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> python tests/python/test_backflow_cut_cells.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

N, A, BETA, BAR = 16, 0.8, 0.5, 1e-11
OFF = 1e-300  # no term, and no warning about reversed flow without one
X, Y, Z = np.meshgrid(*(np.arange(N) + 0.5,) * 3, indexing="ij")


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def first_step(cls, dist, advection, beta, coefficient):
    """The velocity after one step; `coefficient`: the drag at the normal velocities of the last layer."""
    s = cls(N, N, N)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(5.0)
    s.set_advection(advection)
    s.set_implicit_advection(advection)
    s.set_domain_bc("-x", "inflow", (-A, 0.0, 0.0))
    s.set_domain_bc("+x", "outflow")
    if cls is pf.SolverColocated:
        s.set_collocated_scheme("gauge-exact")
    s.set_solid(F(dist), True)
    s.set_backflow_stabilization(beta)
    s.diagnostics.set_velocity_solver("gauss_seidel")
    s.diagnostics.set_velocity_solver_params(5000)
    s.set_velocity_residual_tolerance(1e-13)
    s.set_pressure_pcg(True, 500, 1e-13)
    s.enable_drag()
    drag = np.zeros((N, N, N))
    # the MAC grid takes the mean of the two cells at the face
    drag[-1] = coefficient * (2.0 if cls is pf.Solver else 1.0)
    s.set_field("drag_beta", F(drag))
    s.set_state(F(np.full((N, N, N), -A)), F(0 * X), F(0 * X))
    s.step()
    return np.array([s.get_u(), s.get_v(), s.get_w()])


def main():
    shapes = [(f"plates, offset {o}", 5.3 - np.abs(Y - N / 2 - o)) for o in (0.13, 0.31, 0.49)]
    shapes += [(name, np.sqrt((X - x) ** 2 + (Y - 8.2) ** 2 + (Z - 7.9) ** 2) - 4.3)
               for name, x in (("sphere at the outlet", N - 0.3), ("sphere inside (control)", 8.1))]
    fail = 0
    for cls in (pf.Solver, pf.SolverColocated):
        for advection in (False, True) if cls is pf.Solver else (False,):
            for name, dist in shapes:
                term = first_step(cls, dist, advection, BETA, 0.0)
                drag = first_step(cls, dist, advection, OFF, BETA * A)
                none = first_step(cls, dist, advection, OFF, 0.0)
                diff, acts = np.abs(term - drag).max() / A, np.abs(term - none).max() / A
                ok = diff <= BAR and acts > 1e-3
                fail += not ok
                print(f"  {'ok  ' if ok else 'FAIL'} {cls.__name__}, {name}{', advection' if advection else ''}: "
                      f"difference to the drag {diff:.1e} of a, effect of the term {acts:.1e}", flush=True)
    print("PASS" if not fail else f"FAIL: {fail} of the checks")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())

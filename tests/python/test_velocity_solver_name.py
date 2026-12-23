#!/usr/bin/env python
"""diagnostics.velocity_solver() names the momentum solver that runs; a replaced multigrid is reported once.

Several configurations run the red-black sweeps ('gauss_seidel') also when 'multigrid' is selected: domain
boundaries with drag, variable density, porosity or (without a solid) implicit advection, and the
collocated grid with domain boundaries always. velocity_solver() answered 'multigrid' there, and nothing told the user. 'chebyshev' runs
only without domain boundaries.

16^3, 3 steps each. Checked: the name, before and after the steps; velocity_multigrid_active() agrees
with it; the number of notices on stderr that name the replaced multigrid: one per solver object that has
it selected by the user and does not run it, else none.
The runs tell the solver by its work: the sweeps count of a V-cycle solve differs from 'gauss_seidel', and
equals it where the multigrid is replaced.

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_velocity_solver_name.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import os
import sys
import tempfile

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

N = 16
X, Y, Z = np.meshgrid(*(np.arange(N) + 0.5,) * 3, indexing="ij")
NOTICE = "the selected velocity multigrid"


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def drag(s):
    s.enable_drag()
    s.set_field("drag_beta", F(np.full((N,) * 3, 0.01)))
    s.diagnostics.exchange_field("drag_beta")


def density(s):
    s.diagnostics.set_density_mode("variable")
    s.set_field("rho", F(2.0 + np.cos(2 * np.pi * Y / N)))


def porous(s):
    s.set_porous_continuity(True)
    s.set_field("eps", F(0.6 + 0.2 * np.cos(2 * np.pi * X / N)))
    s.diagnostics.exchange_field("eps")
    s.sync_porous_prev()


def implicit(s):
    s.set_implicit_advection(True)


def run(selected, term=None, walls=True, solid=False, collocated=False):
    s = (pf.SolverColocated if collocated else pf.Solver)(N, N, N)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(20.0)
    s.set_advection(True)
    if collocated:
        s.set_collocated_scheme("gauge-exact")
    if walls:
        s.set_domain_bc("-y", "wall", (0, 0, 0))
        s.set_domain_bc("+y", "wall", (0, 0, 0))
    if solid:
        sdf = np.sqrt((X - 8) ** 2 + (Y - 8) ** 2 + (Z - 8) ** 2) - 4.3
        s.set_solid(F(sdf), cutcell_pressure=True)
    else:
        s.set_pressure_geometry(F(np.full((N,) * 3, 10.0)))
    s.set_body_force((1e-5, 0.0, 0.0))
    if term:
        term(s)
    if selected:
        s.diagnostics.set_velocity_solver(selected)
    s.set_pressure_pcg(True, 200, 1e-10)
    d = s.diagnostics
    s.step()
    first = d.velocity_solver()
    s.step()
    s.step()
    agree = d.velocity_multigrid_active() == (first == "multigrid") and first == d.velocity_solver()
    return first, agree, d.last_step_timers()["momentum_sweeps"]


def captured(*args, **kw):
    """run() and what it wrote to file descriptor 2 (the notice comes from C++)."""
    sys.stderr.flush()
    keep = os.dup(2)
    with tempfile.TemporaryFile() as f:
        os.dup2(f.fileno(), 2)
        try:
            out = run(*args, **kw)
        finally:
            os.dup2(keep, 2)
            os.close(keep)
        f.seek(0)
        return out, f.read().decode().count(NOTICE)


MG, GS, CH = "multigrid", "gauss_seidel", "chebyshev"
CASES = [  # name, selected, arguments, the solver that runs, notices
    ("walls", MG, {}, MG, 0),
    ("walls, default solver", None, {}, MG, 0),
    ("walls, implicit advection", MG, dict(term=implicit), GS, 1),
    ("walls, drag", MG, dict(term=drag), GS, 1),
    ("walls, density", MG, dict(term=density), GS, 1),
    ("walls, porous", MG, dict(term=porous), GS, 1),
    ("walls, drag, default solver", None, dict(term=drag), GS, 0),
    ("walls, drag", GS, dict(term=drag), GS, 0),
    ("walls and solid", MG, dict(solid=True), MG, 0),
    ("walls and solid, drag", MG, dict(solid=True, term=drag), GS, 1),
    ("periodic, solid, drag", MG, dict(walls=False, solid=True, term=drag), MG, 0),
    ("periodic, solid", CH, dict(walls=False, solid=True), CH, 0),
    ("walls and solid", CH, dict(solid=True), GS, 0),
    ("collocated, walls", MG, dict(collocated=True), GS, 1),
    ("collocated, walls and solid", MG, dict(collocated=True, solid=True), GS, 1),
    ("collocated, periodic, solid", MG, dict(collocated=True, walls=False, solid=True), MG, 0),
    ("collocated, periodic, solid", CH, dict(collocated=True, walls=False, solid=True), CH, 0),
]


def main():
    ok = True
    for name, selected, args, runs, notices in CASES:
        (got, agree, sweeps), said = captured(selected, **args)
        same = sweeps == run(GS, **args)[2]
        good = got == runs and agree and said == notices and same == (runs == GS)
        ok &= good
        print(f"{name + ', ' + str(selected):44s} velocity_solver() {got:13s} (runs {runs})  notices {said} "
              f"({notices})  sweeps {sweeps}  {'ok' if good else 'FAIL'}", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

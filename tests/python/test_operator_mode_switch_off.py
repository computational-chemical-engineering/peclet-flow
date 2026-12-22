#!/usr/bin/env python
"""Switching an operator mode OFF leaves no trace of it in the momentum stencil.

The implicit momentum stencil is stored. A variable-coefficient mode (variable viscosity or density,
eps-conservative porous momentum) and implicit advection write their own operator into it, and the
constant-coefficient steps that follow must not solve with that operator. They used to: nothing
rebuilt the stencil until the next set_dt / set_mu (32^3 spheres after one step at 2 mu: mean u half
of the right value).

Per mode, on 16^3: solver A runs 3 steps with the mode on, then switches it off. Solver R never had
the mode; it takes A's u, v, w, p. Both then take 5 steps. Expected agreement:
  bitwise  viscosity, implicit advection: after the switch both solvers build the same
           constant-coefficient stencil from the same scalars and run the same kernels. The test pins
           what a mode changes for good (the momentum smoother, the pressure driver, the per-cell
           force field) by explicit calls on both solvers, and u + p is the whole state of a
           first-order step without scalars.
  1e-13    density, porous: these modes also write the pressure operator's face coefficients, whose
           restoration is test_pressure_operator_switch_off.py's subject. The flow below has
           div u = 0, so that operator sees round-off only; velocity relative to max|u|, pressure to
           rho U h / dt.
  1e-8     default momentum solver, not pinned: R runs the multigrid (1 + 12 mu dt / (rho h^2) = 25
           >= 13), A stays on 'gauss_seidel' after the mode; each solves to the residual 1e-10.
Each case also requires that the mode did act: A's velocity after its mode-on steps differs from that
of a solver without the mode.

Flows: 'spheres' = periodic Stokes / Navier-Stokes past a sphere, driven by a body force; 'shear' =
u(y, z) along x past a cylinder along x (or none), with rho and eps functions of (y, z) only. There
div u = div(eps u) = 0: the case tests the momentum stencil alone.

Not covered: enable_drag has no switch-off in the API; the porous continuity is staggered-only.

Under mpirun every solver is distributed; the bars are the same (A and R share the decomposition).
Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_operator_mode_switch_off.py
Exit 0 pass, 1 fail, 77 skipped (no module, or a multi-rank run without MPI support).
"""
import os
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

COMM = None
if int(os.environ.get("OMPI_COMM_WORLD_SIZE", os.environ.get("PMI_SIZE", "1"))) > 1:
    try:
        from mpi4py import MPI
    except ImportError:
        print("SKIP: no mpi4py")
        sys.exit(77)
    if not hasattr(pf, "mpi_block"):
        print("SKIP: serial module")
        sys.exit(77)
    COMM = MPI.COMM_WORLD

N, ON_STEPS, OFF_STEPS = 16, 3, 5
RHO, MU, DT = 1.0, 0.1, 2.0
ORIGIN, LOCAL = ((0, 0, 0), (N, N, N))
if COMM is not None:
    ORIGIN, LOCAL = (tuple(int(k) for k in b) for b in pf.mpi_block(N, N, N))
X, Y, Z = np.meshgrid(*(o + np.arange(m) + 0.5 for o, m in zip(ORIGIN, LOCAL, strict=True)),
                      indexing="ij")
WAVE = np.sin(2 * np.pi * Y / N) * np.cos(2 * np.pi * Z / N)


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def gmax(a):
    m = float(np.max(np.abs(a)))
    return m if COMM is None else COMM.allreduce(m, MPI.MAX)


def build(grid, flow, solid=True, walls=False, advection=False, solver="gauss_seidel", dt=DT):
    s = (pf.SolverColocated if grid == "collocated" else pf.Solver)(*LOCAL)
    if COMM is not None:
        s.init_mpi(N, N, N)
    s.set_rho(RHO)
    s.set_mu(MU)
    s.set_dt(dt)
    s.set_advection(advection)
    if walls:
        s.set_domain_bc("-y", "wall", (0, 0, 0))
        s.set_domain_bc("+y", "wall", (0, 0, 0))
    r2 = (Y - 8) ** 2 + (Z - 8) ** 2 + ((X - 8) ** 2 if flow == "spheres" else 0.0)
    sdf = np.sqrt(r2) - 4.3 if solid else np.full(LOCAL, 10.0)
    if solid:
        s.set_solid(F(sdf), cutcell_pressure=True)
    else:
        s.set_pressure_geometry(F(sdf))
    s.enable_cell_force()
    s.set_body_force((1e-3, 0.0, 0.0))
    fluid = sdf > 0
    zero = np.zeros(LOCAL)
    if flow == "shear":
        s.set_state(F(0.05 * WAVE * fluid), F(zero), F(zero))
    pin(s, solver)
    return s


def pin(s, solver):
    """The settings that switching a mode on changes and switching it off does not restore."""
    if solver:
        s.diagnostics.set_velocity_solver(solver)
    s.set_pressure_pcg(True, 200, 1e-10)


def state(s):
    return [np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)] + [np.asarray(s.get_field("p"))]


def property_on(s):
    s.diagnostics.set_property_mode("variable")
    s.set_field("mu", F(MU * (2.0 + 0.5 * WAVE)))


def property_off(s):
    s.diagnostics.set_property_mode("constant")


def density_on(s):
    s.diagnostics.set_density_mode("variable")
    s.set_field("rho", F(RHO * (0.5 + 0.2 * WAVE)))


def density_off(s):
    s.diagnostics.set_density_mode("constant")


def porous_on(s):
    s.set_porous_continuity(True)
    s.set_field("eps", F(0.6 + 0.2 * WAVE))
    s.diagnostics.exchange_field("eps")
    s.sync_porous_prev()


def porous_off(s):
    s.set_porous_continuity(False)


def implicit_on(s):
    s.set_implicit_advection(True)


def advection_off(s):
    s.set_advection(False)


def implicit_off(s):
    s.set_implicit_advection(False)



# name, grid, build arguments of the mode-on solver, of the reference, mode on, mode off, tolerance
STOKES, NS = dict(flow="spheres"), dict(flow="spheres", advection=True)
DEFAULT = dict(STOKES, solver=None, dt=20.0)
SHEAR = dict(flow="shear")
CASES = [
    ("variable viscosity", "staggered", STOKES, STOKES, property_on, property_off, 0.0),
    ("variable viscosity", "collocated", STOKES, STOKES, property_on, property_off, 0.0),
    ("variable viscosity, walls + solid", "staggered", dict(STOKES, walls=True),
     dict(STOKES, walls=True), property_on, property_off, 0.0),
    ("variable density", "staggered", SHEAR, SHEAR, density_on, density_off, 1e-13),
    ("variable density, no solid", "collocated", dict(SHEAR, solid=False),
     dict(SHEAR, solid=False), density_on, density_off, 1e-13),
    ("eps-conservative porous", "staggered", SHEAR, SHEAR, porous_on, porous_off, 1e-13),
    ("implicit advection -> Stokes", "staggered", NS, STOKES, implicit_on, advection_off, 0.0),
    ("implicit advection -> Stokes", "collocated", NS, STOKES, implicit_on, advection_off, 0.0),
    ("implicit advection -> explicit", "staggered", NS, NS, implicit_on, implicit_off, 0.0),
    ("implicit advection -> Stokes, walls + solid", "staggered", dict(NS, walls=True),
     dict(STOKES, walls=True), implicit_on, advection_off, 0.0),
    ("implicit advection -> Stokes, velocity multigrid", "staggered",
     dict(NS, solver="multigrid"), dict(STOKES, solver="multigrid"), implicit_on, advection_off, 0.0),
    ("variable viscosity, default momentum solver", "staggered", DEFAULT, DEFAULT, property_on,
     property_off, 1e-8),
]


def run(grid, on_args, ref_args, on, off):
    """(relative velocity change by the mode, max scaled |A - R| over u, v, w, p, bitwise)."""
    a, plain, ref = build(grid, **on_args), build(grid, **ref_args), build(grid, **ref_args)
    on(a)
    pin(a, on_args.get("solver", "gauss_seidel"))
    for _ in range(ON_STEPS):
        a.step()
        plain.step()
    off(a)
    pin(a, on_args.get("solver", "gauss_seidel"))
    u, v, w, p = state(a)
    acted = gmax(u - state(plain)[0]) / gmax(u)
    ref.set_state(F(u), F(v), F(w))
    ref.set_field("p", F(p))
    for _ in range(OFF_STEPS):
        a.step()
        ref.step()
    if ref_args is DEFAULT and ref.diagnostics.velocity_solver() != "multigrid":
        raise SystemExit("the default momentum solver is not the multigrid here: nothing tested")
    sa, sr = state(a), state(ref)
    vel = max(gmax(x) for x in sr[:3])
    prs = RHO * vel / ref_args.get("dt", DT)  # rho U h / dt, h = 1
    d = max(gmax(x - y) / (prs if i == 3 else vel)
            for i, (x, y) in enumerate(zip(sa, sr, strict=True)))
    same = all(np.array_equal(x, y) for x, y in zip(sa, sr, strict=True))
    return acted, d, same if COMM is None else COMM.allreduce(same, MPI.LAND)


def main():
    ok, root = True, COMM is None or COMM.Get_rank() == 0
    for name, grid, on_args, ref_args, on, off, tol in CASES:
        if COMM is not None and ref_args is DEFAULT:
            continue  # blocks of 8 cells: too short, the default solver is 'gauss_seidel'
        acted, d, same = run(grid, on_args, ref_args, on, off)
        good = (same if tol == 0.0 else d <= tol) and acted > 1e-4
        ok &= good
        bar = f"(<= {tol:.0e})" if tol else "(bitwise)"
        if root:
            print(f"{name + ' (' + grid + ')':62s} mode effect {acted:.1e}  "
                  f"after the switch: max rel diff {d:.1e} {bar}  {'ok' if good else 'FAIL'}")
    if root:
        print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Switching variable density or the porous continuity OFF restores the pressure operator.

Both modes write their own face coefficients into the cut-cell pressure operator (open_f rho0/rho_f,
open_f eps_f, with drag the relaxed forms). The geometry build is the other writer, so the constant
density steps that follow used to project with the coefficients of the mode's last step: the
correction then does not remove the divergence, and with rho = 3 rho_0 the velocity grew without
bound (1e9 after 20 steps past a sphere).

Per case, on 16^3 with a predictor whose divergence is not zero: solver A takes 3 steps with the mode
on, then switches it off. Solver R never had the mode; it takes A's u, v, w, p. Both then take 20
steps. Bars, over all 20 steps:
  max |u_A - u_R| <= 1e-10 max|u_R|: the pressure solver's rtol. Both solvers rebuild the same
      operator from the same openness and run the same driver, so the measured difference is 0 (host
      and CUDA, np 1 and 2); the bar leaves room for reductions that are not reproducible on a device.
  max|div u_A| <= 10 max|div u_R| + 1e-10 max|u_R| per cell width.
Each case also requires that the mode did act (A before the switch differs from a solver without it).
Settings that switching a mode on changes for good (momentum smoother, pressure driver and bottom,
collocated scheme) are pinned on both solvers.

The porous continuity is staggered-only; the ghost projection refuses both modes at step().

Under mpirun every solver is distributed (openness_override is single-rank only and is left out).
Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_pressure_operator_switch_off.py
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

N, ON_STEPS, OFF_STEPS = 16, 3, 20
RHO, MU, DT = 1.0, 0.1, 2.0
TOL_U = 1e-10
ORIGIN, LOCAL = ((0, 0, 0), (N, N, N))
if COMM is not None:
    ORIGIN, LOCAL = (tuple(int(k) for k in b) for b in pf.mpi_block(N, N, N))
X, Y, Z = np.meshgrid(*(o + np.arange(m) + 0.5 for o, m in zip(ORIGIN, LOCAL, strict=True)),
                      indexing="ij")
K = 2 * np.pi / N
WAVE = np.sin(K * X) * np.cos(K * Y) + 0.5 * np.sin(K * Z + 1.0)  # |WAVE| <= 1.5


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def gmax(a):
    m = float(np.max(np.abs(a)))
    return m if COMM is None else COMM.allreduce(m, MPI.MAX)


def build(collocated=False, solid=True, open_faces=False, override=False, drag=False,
          balanced=False, driver="pcg"):
    s = (pf.SolverColocated if collocated else pf.Solver)(*LOCAL)
    if COMM is not None:
        s.init_mpi(N, N, N)
    s.set_rho(RHO)
    s.set_mu(MU)
    s.set_dt(DT)
    s.set_advection(False)
    if collocated:
        s.set_collocated_scheme("gauge-exact")
    if open_faces:
        s.set_domain_bc("-x", "inflow", (0.01, 0, 0))
        s.set_domain_bc("+x", "outflow")
    sdf = np.sqrt((X - 8) ** 2 + (Y - 8) ** 2 + (Z - 8) ** 2) - 4.3 if solid else np.full(LOCAL, 10.0)
    if override:  # not what the SDF samples to: open or closed, by the sign at the low face
        low = [np.sqrt((X - 8 - 0.5 * (a == 0)) ** 2 + (Y - 8 - 0.5 * (a == 1)) ** 2
                       + (Z - 8 - 0.5 * (a == 2)) ** 2) - 4.3 for a in range(3)]
        s.diagnostics.set_openness_override(*((o > 0).astype(float).ravel(order="F") for o in low))
    if solid:
        s.set_solid(F(sdf), cutcell_pressure=True)
    else:
        s.set_pressure_geometry(F(sdf))
    s.enable_cell_force()
    s.set_body_force((1e-3, 0.0, 0.0))
    s.set_field("force_x", F(1e-3 * np.sin(K * X) * np.cos(K * Z)))  # not solenoidal
    s.diagnostics.exchange_field("force_x")
    if drag:
        s.enable_drag()
        s.set_field("drag_beta", F(0.3 + 0.1 * WAVE))
        s.diagnostics.exchange_field("drag_beta")
    if balanced:
        s.set_balanced_force_projection(True)
    pin(s, driver, drag)
    return s


def pin(s, driver, drag):
    """What switching a mode on changes and switching it off does not restore. Called after it."""
    s.diagnostics.set_velocity_solver("gauss_seidel")
    if drag:
        s.set_pressure_bottom("agglomerated")
    if driver == "chebyshev":
        s.set_pressure_chebyshev(True, 400, 1e-10)
    elif driver == "fcg":
        s.set_pressure_fcg(True, 200, 1e-10)
    else:
        s.set_pressure_pcg(True, 200, 1e-10)


def density_on(s):
    s.diagnostics.set_density_mode("variable")
    s.set_field("rho", F(RHO * (3.0 + WAVE)))


def density_off(s):
    s.diagnostics.set_density_mode("constant")


def density_off_new_geometry(s):
    """Off, then the geometry is rebuilt before the next step."""
    density_off(s)
    p = [np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)] + [np.asarray(s.get_field("p"))]
    s.set_solid(F(np.sqrt((X - 8) ** 2 + (Y - 8) ** 2 + (Z - 8) ** 2) - 4.3), cutcell_pressure=True)
    s.set_state(*(F(a) for a in p[:3]))
    s.set_field("p", F(p[3]))


def porous(conservative):
    def on(s):
        s.diagnostics.set_porous_conservative(conservative)
        s.set_porous_continuity(True)
        s.set_field("eps", F(0.6 + 0.2 * WAVE))
        s.diagnostics.exchange_field("eps")
        s.sync_porous_prev()
    return on


def porous_off(s):
    s.set_porous_continuity(False)


RHO_MODE = (density_on, density_off)
CASES = [
    ("density", {}, *RHO_MODE),
    ("density, inflow / outflow", dict(open_faces=True), *RHO_MODE),
    ("density, Chebyshev", dict(driver="chebyshev"), *RHO_MODE),
    ("density, flexible CG", dict(driver="fcg"), *RHO_MODE),
    ("density, balanced-force projection", dict(balanced=True), *RHO_MODE),
    ("density, balanced-force projection, Chebyshev", dict(balanced=True, driver="chebyshev"),
     *RHO_MODE),
    ("density, openness override", dict(override=True), *RHO_MODE),
    ("density, geometry rebuilt after the switch, Chebyshev", dict(driver="chebyshev"), density_on,
     density_off_new_geometry),
    ("density, collocated, no solid", dict(collocated=True, solid=False), *RHO_MODE),
    # Without drag the eps-conservative coefficient is open_f eps_f / eps_f = open_f: a control.
    ("porous", {}, porous(True), porous_off),
    ("porous, inflow / outflow", dict(open_faces=True), porous(True), porous_off),
    ("porous + drag", dict(drag=True), porous(True), porous_off),
    ("porous, not conservative", {}, porous(False), porous_off),
    ("porous + drag, not conservative", dict(drag=True), porous(False), porous_off),
]


def velocity(s):
    return [np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)]


def run(args, on, off):
    """(velocity change by the mode, max rel |u_A - u_R|, max rel div of A, of R, bitwise)."""
    a, plain, ref = build(**args), build(**args), build(**args)
    drv, drag = args.get("driver", "pcg"), args.get("drag", False)
    on(a)
    pin(a, drv, drag)
    for _ in range(ON_STEPS):
        a.step()
        plain.step()
    acted = gmax(velocity(a)[0] - velocity(plain)[0]) / gmax(velocity(a)[0])
    off(a)  # no pin(): a driver setter would drop the kept Chebyshev bounds and hide stale ones
    ref.set_state(*(F(x) for x in velocity(a)))
    for name in ("p", "p_balanced") if args.get("balanced") else ("p",):
        ref.set_field(name, F(np.asarray(a.get_field(name))))
    du = div_a = div_r = 0.0
    for _ in range(OFF_STEPS):
        a.step()
        ref.step()
        ua, ur = velocity(a), velocity(ref)
        scale = max(gmax(x) for x in ur)
        d = max(gmax(x - y) for x, y in zip(ua, ur, strict=True)) / scale
        du = max(du, d) if np.isfinite(d) else np.inf
        div_a = max(div_a, a.max_open_divergence_projected() / scale)
        div_r = max(div_r, ref.max_open_divergence_projected() / scale)
    return acted, du, div_a, div_r


def main():
    ok, root = True, COMM is None or COMM.Get_rank() == 0
    for name, args, on, off in CASES:
        if COMM is not None and args.get("override"):
            continue
        acted, du, div_a, div_r = run(args, on, off)
        good = du <= TOL_U and div_a <= 10 * div_r + 1e-10 and acted > 1e-4
        ok &= good
        if root:
            print(f"{name:54s} mode effect {acted:.1e}  max rel dU {du:.1e}  max div {div_a:.1e} "
                  f"(reference {div_r:.1e})  {'ok' if good else 'FAIL'}", flush=True)
    if root:
        print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

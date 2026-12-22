#!/usr/bin/env python
"""The AUTO scheme's fallback from the ghost projection leaves no trace of it in the pressure operator.

SolverColocated's AUTO scheme is the ghost projection, which puts its BINARY face openness on the
pressure multigrid. set_density_mode('variable') (and enable_vof) after the geometry falls back to
'gauge-exact', whose divergence and correction use the cut-cell openness. The operator kept the
binary one: with a solid, and the density mode switched off again (variable density with a solid is
refused at step()), max|div u| / max|u| was 3e-2 after 200 steps instead of 1.5e-12.

16^3 Stokes flow past a sphere, body force, 50 steps:
  the fallback, before the first step   = an explicit 'gauge-exact' solver, bitwise;
  the fallback after 3 ghost steps      = an explicit 'gauge-exact' solver that takes its u and p,
                                          to the pressure rtol 1e-10 (bitwise where measured).
Bar for the divergence: 10 times the reference's + 1e-10. Each case also requires that the ghost
scheme gives another velocity (the fallback happened).

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_ghost_fallback_openness.py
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


def pin(s):
    """What the density mode changes for good."""
    s.diagnostics.set_velocity_solver("gauss_seidel")
    s.set_pressure_pcg(True, 200, 1e-10)


def build(scheme=None):
    s = pf.SolverColocated(N, N, N)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(2.0)
    s.set_advection(False)
    if scheme:
        s.set_collocated_scheme(scheme)
    s.set_solid(F(np.sqrt((X - 8) ** 2 + (Y - 8) ** 2 + (Z - 8) ** 2) - 4.3), cutcell_pressure=True)
    s.enable_cell_force()
    s.set_body_force((1e-3, 0.0, 0.0))
    pin(s)
    return s


def velocity(s):
    return [np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)]


def run(ghost_steps):
    a, ref, ghost = build(), build("gauge-exact"), build("ghost")
    for _ in range(ghost_steps):
        a.step()
    a.diagnostics.set_density_mode("variable")
    a.diagnostics.set_density_mode("constant")
    pin(a)
    for s in (ref, ghost):
        s.set_state(*(F(x) for x in velocity(a)))
        s.set_field("p", F(np.asarray(a.get_field("p"))))
    for _ in range(STEPS):
        for s in (a, ref, ghost):
            s.step()
    ua, ur, ug = velocity(a), velocity(ref), velocity(ghost)
    scale = max(np.max(np.abs(x)) for x in ur)
    d, other = (max(np.max(np.abs(x - y)) for x, y in zip(u, ur, strict=True)) / scale for u in (ua, ug))
    return d, a.max_open_divergence_projected() / scale, ref.max_open_divergence_projected() / scale, other


def main():
    ok = True
    for ghost_steps, bar in ((0, 0.0), (3, 1e-10)):
        d, div_a, div_r, other = run(ghost_steps)
        good = d <= bar and div_a <= 10 * div_r + 1e-10 and other > 1e-4
        ok &= good
        print(f"fallback after {ghost_steps} ghost steps: max rel dU {d:.1e} (<= {bar:.0e})  max div "
              f"{div_a:.1e} (gauge-exact {div_r:.1e})  ghost scheme differs by {other:.1e}  "
              f"{'ok' if good else 'FAIL'}", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

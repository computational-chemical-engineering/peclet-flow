#!/usr/bin/env python
"""Leaving the ghost projection after the geometry leaves no trace of it in the pressure operator.

The ghost projection puts its BINARY face openness on the pressure multigrid when the geometry is
built. set_ghost_projection(False), or set_collocated_scheme with another scheme, after that used to
keep the binary openness, while the divergence and the correction use the cut-cell one: the staggered
velocity grew without bound (3e51 after 100 steps), collocated max|div u| / max|u| was 3e-2 instead of
1.5e-12.

16^3 Stokes flow past a sphere, body force, 50 steps, against a solver that never had the ghost
projection. Before the first step: bitwise (same operator, same kernels). After 3 ghost steps the
reference takes u and p; bar 1e-10, the pressure rtol. Divergence: 10 times the reference's + 1e-10.
Each case also requires that the ghost projection itself gives another velocity.

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_ghost_projection_off.py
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
SDF = np.sqrt((X - 8) ** 2 + (Y - 8) ** 2 + (Z - 8) ** 2) - 4.3


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def build(collocated, select):
    s = (pf.SolverColocated if collocated else pf.Solver)(N, N, N)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(2.0)
    s.set_advection(False)
    select(s)
    s.set_solid(F(SDF), cutcell_pressure=True)
    s.set_body_force((1e-3, 0.0, 0.0))
    s.diagnostics.set_velocity_solver("gauss_seidel")
    s.set_pressure_pcg(True, 200, 1e-10)
    return s


def scheme(name):
    return lambda s: s.set_collocated_scheme(name)


def ghost(on):
    return lambda s: s.diagnostics.set_ghost_projection(on)


CASES = [  # name, collocated, the ghost projection on, the call that leaves it, the reference's scheme
    ("staggered, set_ghost_projection(False)", False, ghost(True), ghost(False), ghost(False)),
    # The ghost projection selects the plain face map and leaves it selected.
    ("collocated, set_ghost_projection(False)", True, ghost(True), ghost(False), scheme("plain")),
    ("collocated, 'ghost' -> 'gauge-exact'", True, scheme("ghost"), scheme("gauge-exact"),
     scheme("gauge-exact")),
    ("collocated, 'ghost' -> 'plain'", True, scheme("ghost"), scheme("plain"),
     scheme("plain")),
    ("collocated, default -> 'gauge-exact'", True, lambda s: None, scheme("gauge-exact"),
     scheme("gauge-exact")),
]


def velocity(s):
    return [np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)]


def run(collocated, on, off, never, ghost_steps):
    a, ref, keep = build(collocated, on), build(collocated, never), build(collocated, on)
    for _ in range(ghost_steps):
        a.step()
    off(a)
    for s in (ref, keep):
        s.set_state(*(F(x) for x in velocity(a)))
        s.set_field("p", F(np.asarray(a.get_field("p"))))
    for _ in range(STEPS):
        for s in (a, ref, keep):
            s.step()
    ua, ur, uk = velocity(a), velocity(ref), velocity(keep)
    scale = max(np.max(np.abs(x)) for x in ur)
    d, other = (max(np.max(np.abs(x - y)) for x, y in zip(u, ur, strict=True)) / scale for u in (ua, uk))
    return d, a.max_open_divergence_projected() / scale, ref.max_open_divergence_projected() / scale, other


def main():
    ok = True
    for name, collocated, on, off, never in CASES:
        for ghost_steps, bar in ((0, 0.0), (3, 1e-10)):
            d, div_a, div_r, other = run(collocated, on, off, never, ghost_steps)
            good = d <= bar and div_a <= 10 * div_r + 1e-10 and other > 1e-4
            ok &= good
            print(f"{name:40s} after {ghost_steps} ghost steps: max rel dU {d:.1e} (<= {bar:.0e})  "
                  f"max div {div_a:.1e} (reference {div_r:.1e})  ghost differs by {other:.1e}  "
                  f"{'ok' if good else 'FAIL'}", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

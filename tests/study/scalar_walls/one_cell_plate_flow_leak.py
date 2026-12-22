"""The flow passes through a plate one cell thick (found with the cut-cell scalars, 2026-12-22; open, flow geometry).

A plate normal to x fills the whole cross-section of a periodic 16 x 16 x 4 box: with a body force along x the exact flow
is 0. Both plate walls are moved into the plate by `d` cells. No scalar. Printed: the mean velocity (superficial) relative
to that of the box without a plate after the same steps, and u at the two faces of the plate.
Run: PYTHONPATH=<build tree> python one_cell_plate_flow_leak.py
"""
import numpy as np
import peclet.flow as pf

n = 16


def run(kind, width, d, steps=20):
    s = (pf.Solver if kind == "staggered" else pf.SolverColocated)((n, n, 4), extent=(16.0, 16.0, 4.0))
    if kind != "staggered":
        s.set_collocated_scheme(kind)
    s.set_rho(1.0); s.set_mu(0.05); s.set_dt(0.2); s.set_body_force((1e-2, 0.0, 0.0))
    x = np.arange(n) + 0.5
    phi = np.maximum((8 - x) + d, (x - 8 - width) + d) if width else np.full(n, 99.0)
    s.set_solid(np.asfortranarray(np.broadcast_to(phi[:, None, None], (n, n, 4)).copy()), cutcell_pressure=True)
    for _ in range(steps):
        s.step()
    u = np.asarray(s.get_field("u"))
    return float(u.mean()), u[8, 8, 0], u[8 + width, 8, 0]


for kind in ("staggered", "ghost", "gauge-exact"):
    free = run(kind, 0, 0.0)[0]
    for width in (1, 2):
        for d in (-1e-10, 0.0, 2e-15, 1e-10, 1e-6, 1e-2, 0.2, 0.4):
            m, a, b = run(kind, width, d)
            print(f"{kind:11s} plate {width} cell, walls {d:+.0e} cell inside: mean u / open box {m / free:9.2e}, u {a:+.2e} {b:+.2e}")

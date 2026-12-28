#!/usr/bin/env python
"""The implicit drag has its full weight in the cut cells of an immersed solid.

The momentum row of a cut cell is multiplied by its cut-cell scale D (theta (1 + theta) next to one flat
wall, theta the distance to it in cells). The drag coefficient was added to the diagonal after that,
unscaled, while the right-hand side, the drag target included, was scaled: the drag acted as beta / D.
Next to a wall at theta = 0.17 it was five times too strong, and particles and walls that move together
did not carry the gas with them.

1. Brinkman flow between two immersed plates (mu u'' - beta u + f = 0), beta h^2/mu from 0.1 to 300, three
   wall positions, both grids: equal to the one-dimensional difference scheme with the full drag in the
   wall cells to 1e-9 of the peak velocity, and at least 100 times further from the scheme with beta / D.
2. An accuracy record, not a test of the drag's weight: the same flow at a fixed physical beta
   (beta H^2/mu = 100) on 16, 32 and 64 cells; the r.m.s. error of the flow rate over eight wall positions
   falls with order 1.8 or better. The scheme with beta / D passes it too, with smaller errors: its extra
   force acts on one cell, where u is of order h, and cancels part of the error of the wall closure.
3. A plate that moves along itself with a velocity U (both grids) or a sphere (MAC grid), and particles
   that move with U, no other force, with explicit and with implicit advection, with a variable
   viscosity and density on the MAC grid: the gas moves with U everywhere, to 1e-10 of it.

1 and 3 fail with beta / D, and so does the pressure loop of the porous mode, test_drag_pressure_loop.py.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> python tests/python/test_drag_cut_cells.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

SOLVERS = (pf.Solver, pf.SolverColocated)
FAIL = []


def check(name, ok, text):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {text}")
    if not ok:
        FAIL.append(name)


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


# ---- plates ------------------------------------------------------------------------------------------


def plates(cls, n, offset, half, beta, f=1.0):
    """u between plates at n/2 + offset -+ half (cells); mu = 1, spacing 1. Returns the fluid values."""
    cells = (4, n, 4)
    s = cls(*cells)
    s.set_rho(1.0)
    s.set_mu(1.0)
    s.set_dt(1e3)
    s.set_advection(False)
    y = np.arange(n) + 0.5
    dist = half - np.abs(y - n / 2 - offset)
    s.set_solid(F(np.broadcast_to(dist[None, :, None], cells)), True)
    s.set_body_force((f, 0.0, 0.0))
    s.enable_drag()
    s.set_field("drag_beta", F(np.full(cells, float(beta))))
    s.set_velocity_residual_tolerance(1e-13)
    for _ in range(60):
        s.step()
    return np.asarray(s.get_u())[1, dist > 0, 1]


def scheme(n, offset, half, beta, f=1.0, unscaled=False):
    """The flow solver's difference scheme for this flow; unscaled: the drag as beta / D."""
    y = np.arange(n) + 0.5
    lo, hi = n / 2 + offset - half, n / 2 + offset + half
    y = y[(y > lo) & (y < hi)]
    m = len(y)
    a = np.zeros((m, m))
    for k in range(m):
        tl, tr = min(1.0, y[k] - lo), min(1.0, hi - y[k])
        t = min(tl, tr)
        a[k, k] = 2 / (tl * tr) + beta / (t * (1 + t) if unscaled and t < 1 else 1.0)
        if k:
            a[k, k - 1] = -2 / (tl * (tl + tr))
        if k < m - 1:
            a[k, k + 1] = -2 / (tr * (tl + tr))
    return np.linalg.solve(a, np.full(m, f))


def test_scheme():
    print("1. Brinkman flow between immersed plates against the one-dimensional scheme")
    for cls in SOLVERS:
        for beta in (0.1, 1.0, 10.0, 300.0):
            worst, ratio = 0.0, np.inf
            for offset in (0.13, 0.31, 0.49):
                u = plates(cls, 32, offset, 10.3, beta)
                right, wrong = (scheme(32, offset, 10.3, beta, unscaled=w) for w in (False, True))
                e = np.abs(u - right).max() / right.max()
                worst = max(worst, e)
                ratio = min(ratio, np.abs(u - wrong).max() / right.max() / max(e, 1e-16))
            check(f"{cls.__name__} beta h^2/mu = {beta:g}", worst < 1e-9 and ratio > 100,
                  f"max error {worst:.1e} of the peak; error against the scheme with beta/D / this {ratio:.1e}")


def test_order():
    print("2. accuracy record: order of the flow rate at beta H^2/mu = 100")
    half, big = 0.31, 100.0
    lb = big**-0.5
    exact = 2 * (half - lb * np.tanh(half / lb)) / big
    for cls in SOLVERS:
        err = []
        for n in (16, 32, 64):
            e = [plates(cls, n, o, half * n, big / n**2, f=1.0 / n**2).sum() / n / exact - 1
                 for o in np.arange(8) / 8]
            err.append(np.sqrt(np.mean(np.square(e))))
        order = np.log2(err[0] / err[2]) / 2
        check(cls.__name__, order >= 1.8,
              f"errors {err[0]:.2e} {err[1]:.2e} {err[2]:.2e}, order {order:.2f}")


# ---- walls and particles that move together ------------------------------------------------------------


def co_moving(cls, shape="sphere", implicit=False, mu_field=False, rho_field=False):
    """max |u - U| / |U| over the fluid values of all three components."""
    n, vel = 16, np.array([0.02, 0.0, 0.0])
    centre = np.full(3, n / 2 + 0.2)  # in scene coordinates: the centre of cell i is at i
    s = cls(n, n, n)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(0.1)
    s.set_implicit_advection(implicit)
    s.set_velocity_residual_tolerance(1e-13)
    s.set_pressure_pcg(True, 200, 1e-13)
    node_reals = np.zeros(16)
    node_reals[14], node_reals[15] = 1.0, 1.0
    if shape == "sphere":
        kind, node_reals[0] = 1, 4.3
    else:  # a plate normal to y, wider than the periodic box
        kind, node_reals[0:3] = 3, (2.0 * n, 3.3, 2.0 * n)
    place = np.zeros(18)
    place[0:3], place[6], place[7] = centre, 1.0, 1.0
    s.set_scene(np.array([kind, -1, -1], dtype=np.int32), node_reals, np.array([0, -1], dtype=np.int32),
                place, periodic=True)
    s.set_instance_transform(0, list(centre), [0.0, 0.0, 0.0, 1.0])
    s.set_instance_motion(0, lin_vel=list(vel), ang_vel=[0.0, 0.0, 0.0])
    s.set_solid_from_scene(True)
    ramp = np.ones((n, n, n)) * (1.0 + 0.5 * np.sin(2 * np.pi * (np.arange(n) + 0.5) / n))
    if mu_field or rho_field:
        s.add_field("ramp")
        s.set_field("ramp", F(ramp))
    if mu_field:
        s.set_property_model("mu", "linear", "ramp", [0.0, 0.1])
    if rho_field:
        s.set_property_model("rho", "linear", "ramp", [0.0, 1.0])
    s.enable_drag()
    s.set_field("drag_beta", F(3.0 * ramp))
    s.set_field("force_x", F(3.0 * ramp * vel[0]))
    # Without the porous continuity a step leaves up to beta / (rho/dt + beta) of a pressure error, hence dt.
    for _ in range(300):
        s.step()
    err = []
    for c, get in enumerate((s.get_u, s.get_v, s.get_w)):
        x = [np.arange(n) - (0.5 if a == c and cls is pf.Solver else 0.0) - centre[a] for a in range(3)]
        x = np.meshgrid(*x, indexing="ij")
        fluid = np.sqrt(sum(g**2 for g in x)) > 4.3 if shape == "sphere" else np.abs(x[1]) > 3.3
        err.append(np.abs(np.asarray(get()) - vel[c])[fluid].max())
    return np.max(err) / vel[0]  # NaN if a component is


def test_co_moving():
    print("3. walls and particles that move with one velocity carry the gas with them")
    both = (False, True)
    cases = [(cls, dict(shape="plate", implicit=imp)) for cls in SOLVERS for imp in both]
    cases += [(pf.Solver, dict(implicit=imp)) for imp in both]
    cases += [(pf.Solver, dict(mu_field=True)), (pf.Solver, dict(rho_field=True)),
              (pf.Solver, dict(rho_field=True, mu_field=True, implicit=True))]
    for cls, kw in cases:
        name = ", ".join([kw.get("shape", "sphere")] + [k for k, on in kw.items() if on is True])
        err = co_moving(cls, **kw)
        check(f"{cls.__name__} ({name})", err < 1e-10, f"max |u - U| / U = {err:.1e}")


if __name__ == "__main__":
    test_scheme()
    test_order()
    test_co_moving()
    print("PASS" if not FAIL else f"FAIL: {len(FAIL)} of the checks")
    sys.exit(1 if FAIL else 0)

#!/usr/bin/env python
"""Gate: the limit on the axis sum of the interface Courant numbers, S <= 1/2, at the Solver level.

S of a cell is the sum over the axes of the larger Courant number of its two faces; S <= 1/2 near the
interface keeps 0 <= C <= 1 in every sweep of the colour advection (proof: src/vof/advect_wy.hpp; the
sweeps themselves are gated by the ctest vof_advect, gate H). The cap set_vof_cfl_limit on a single
face does not imply it in 3-D: 0.25 on every face gives S = 0.75.

The case: a drop in the velocity (u(y), v(z), w(x)), which is divergence-free on the grid and has equal
values on the two faces of a cell on each axis, so S is known in closed form for every cell and is
compared with a numpy loop over the interface cells. Variants: Solver in cell units, Solver in a
physical domain, Solver with momentum-consistent transport, SolverColocated.
Checked in each:
  1. vof_step_limits(): 'courant' and 'courant_sum' equal the numpy values, 'cfl_dt' and 'cfl_sum_dt'
     follow from them, 'binding' and 'capillary_binds' name the smallest of the three limits;
  2. a dt just above cfl_sum_dt, with every face under the cap, is refused at the head of step():
     RuntimeError naming the axis sum, all fields byte-identical; a dt just below it runs;
  3. raising set_vof_cfl_limit moves 'cfl_dt' and does not lift the limit on the sum;
  4. step_adaptive() at the defaults returns 0.4 * cfl_dt exactly, and 0.95 * cfl_sum_dt when the cap
     and the target are raised.
Also: the limits before the first set_dt are those after it, with both Courant numbers None.

Run:  OMP_NUM_THREADS=4 OMP_PROC_BIND=false PYTHONPATH=<build> python tests/python/test_vof_step_limits.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

N, WISP = 16, 1e-8
VARIANTS = ("cell units", "physical domain", "momentum-consistent", "collocated")


def build(pf, variant, sigma=0.0, timed=True):
    """The drop in the shear velocity; returns the solver, h and the three velocity arrays."""
    phys = variant == "physical domain"
    h, rho, u0, mu = (1e-3, 1000.0, 0.02, 1e-3) if phys else (1.0, 1.0, 0.1, 0.1)
    cls = pf.SolverColocated if variant == "collocated" else pf.Solver
    s = cls((N, N, N), extent=(N * h,) * 3) if phys else cls(N, N, N)
    s.set_rho(rho)
    s.set_mu(mu)
    s.set_pressure_geometry(np.full((N, N, N), 10.0 * h, order="F"))
    s.enable_vof()
    x = np.arange(N) + 0.5
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    r = np.sqrt((X - 7.1) ** 2 + (Y - 8.3) ** 2 + (Z - 7.7) ** 2)
    s.set_vof(np.asfortranarray(np.clip(4.2 - r + 0.5, 0.0, 1.0)))
    if variant == "momentum-consistent":
        s.set_property_model("rho", "linear", "C", [rho, 9.0 * rho])
        s.enable_vof_momentum(rho, 10.0 * rho)
    if sigma > 0.0:
        s.set_surface_tension(sigma)
    wave = np.sin(2.0 * np.pi * x / N)
    uvw = [np.broadcast_to(a, (N, N, N)) for a in (
        u0 * (1.0 + 0.3 * wave)[None, :, None], -u0 * (0.9 + 0.2 * wave)[None, None, :],
        u0 * (0.8 - 0.4 * wave)[:, None, None])]
    if timed:  # first: it fixes the time unit in which a physical velocity is stored
        s.set_dt(0.1 * h / u0)
    for c, a in enumerate(uvw):
        s.set_velocity(c, np.asfortranarray(a))
    return s, h, 0.1 * h / u0, uvw


def expected(s, h, dt, uvw):
    """(largest face Courant number, largest axis sum) over the interface cells, in numpy."""
    C = s.get_vof()
    band = (C > WISP) & (C < 1.0 - WISP)
    for ax in range(3):
        for sh in (1, -1):
            band |= np.abs(np.roll(C, sh, ax) - C) > WISP
    a = [np.abs(v) * dt / h for v in uvw]
    return max(float(v[band].max()) for v in a), float(sum(a)[band].max())


def state(s):
    return [np.ascontiguousarray(a).tobytes()
            for a in (s.get_u(), s.get_v(), s.get_w(), s.get_p(), s.get_vof())]


def refusal(fn):
    try:
        fn()
    except RuntimeError as e:
        return str(e)
    return ""


def check_variant(pf, variant):
    bad = []

    def check(ok, what):
        if not ok:
            bad.append(f"{variant}: {what}")

    s, h, dt, uvw = build(pf, variant)
    face, total = expected(s, h, dt, uvw)
    L = s.vof_step_limits()
    print(f"  {variant}: courant {L['courant']:.6f} (numpy {face:.6f}), courant_sum "
          f"{L['courant_sum']:.6f} (numpy {total:.6f}), cfl_dt {L['cfl_dt']:.4e}, "
          f"cfl_sum_dt {L['cfl_sum_dt']:.4e}")
    check(abs(L["courant"] - face) <= 1e-13 * face, "'courant' differs from the numpy value")
    check(abs(L["courant_sum"] - total) <= 1e-13 * total,
          "'courant_sum' differs from the numpy value")
    check(L["courant"] == s.vof_max_courant(), "'courant' is not vof_max_courant()")
    check(L["cfl_dt"] == dt * 0.25 / L["courant"], "'cfl_dt' is not dt * 0.25 / courant")
    check(abs(L["cfl_sum_dt"] * L["courant_sum"] / (0.5 * dt) - 1.0) < 1e-14,
          "'cfl_sum_dt' is not dt * 0.5 / courant_sum")
    check(L["cfl_sum_dt"] < 0.8 * L["cfl_dt"], "the case does not separate the two limits")
    check(L["binding"] == L["cfl_sum_dt"] and not L["capillary_binds"],
          "without surface tension 'binding' is not cfl_sum_dt")

    s.set_dt(1.01 * L["cfl_sum_dt"])
    before = state(s)
    said = refusal(s.step)
    check("axis sum" in said and "Weymouth-Yue boundedness cap" in said and "HEAD" in said,
          f"dt = 1.01 cfl_sum_dt was not refused at the head of step(): {said!r}")
    check(state(s) == before, "the refused step moved a field")
    check("axis sum" in refusal(lambda: s.advect_vof(1.01 * L["cfl_sum_dt"])),
          "advect_vof() accepted dt = 1.01 cfl_sum_dt")

    s.set_vof_cfl_limit(0.45)
    R = s.vof_step_limits()
    check(abs(R["cfl_dt"] / (1.8 * L["cfl_dt"]) - 1.0) < 1e-13, "the raised cap did not move cfl_dt")
    check(abs(R["cfl_sum_dt"] / L["cfl_sum_dt"] - 1.0) < 1e-13, "the raised cap moved cfl_sum_dt")
    check("axis sum" in refusal(s.step), "the raised face cap lifted the limit on the sum")
    s.set_dt(0.99 * L["cfl_sum_dt"])
    check(refusal(s.step) == "", "dt = 0.99 cfl_sum_dt was refused")

    a = build(pf, variant)[0]
    L = a.vof_step_limits()
    check(a.step_adaptive() == 0.4 * L["cfl_dt"], "step_adaptive() at the defaults changed")
    a = build(pf, variant)[0]
    a.set_vof_cfl_limit(0.45)
    L = a.vof_step_limits()
    check(a.step_adaptive(1.0) == 0.95 * L["cfl_sum_dt"],
          "step_adaptive(1.0) with the cap at 0.45 did not return 0.95 cfl_sum_dt")
    return bad


def check_binding(pf):
    """'binding' against the capillary limit from both sides; no time step yet; no interface."""
    bad = []
    for sigma, binds in ((1e-3, False), (10.0, True)):
        s = build(pf, "cell units", sigma)[0]
        L = s.vof_step_limits()
        want = min(L["cfl_dt"], L["cfl_sum_dt"], L["capillary_dt"])
        print(f"  sigma {sigma:g}: cfl_sum_dt {L['cfl_sum_dt']:.4f}, capillary_dt "
              f"{L['capillary_dt']:.4f}, binding {L['binding']:.4f}")
        if L["binding"] != want or L["capillary_binds"] is not binds:
            bad.append(f"sigma {sigma:g}: binding {L['binding']!r}, capillary_binds "
                       f"{L['capillary_binds']}, expected {want!r}, {binds}")
    for sigma in (0.0, 10.0):
        s, _, dt, _ = build(pf, "cell units", sigma, timed=False)
        B = s.vof_step_limits()
        s.set_dt(dt)
        A = s.vof_step_limits()
        if B["courant"] is not None or B["courant_sum"] is not None:
            bad.append(f"before set_dt a Courant number was reported: {B}")
        if any(abs(B[k] / A[k] - 1.0) > 1e-14 for k in ("cfl_dt", "cfl_sum_dt")) or \
                B["binding"] not in (B["cfl_sum_dt"], B["capillary_dt"]) or \
                B["capillary_binds"] is not A["capillary_binds"]:
            bad.append(f"sigma {sigma:g}: the limits before set_dt {B} differ from those after {A}")
    s = build(pf, "cell units")[0]
    s.set_vof(np.zeros((N, N, N), order="F"))
    L = s.vof_step_limits()
    if L["courant_sum"] != 0.0 or not np.isinf(L["cfl_sum_dt"]) or not np.isinf(L["binding"]):
        bad.append(f"no interface, but a limit: {L}")
    return bad


def main():
    try:
        import peclet.flow as pf
    except ImportError:
        print("SKIP: peclet.flow not importable (set PYTHONPATH to the build tree)")
        return 77
    bad = [b for v in VARIANTS for b in check_variant(pf, v)] + check_binding(pf)
    for b in bad:
        print("FAIL:", b)
    if not bad:
        print("PASS: the axis-sum limit is reported, enforced and used by step_adaptive")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

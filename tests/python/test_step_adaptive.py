#!/usr/bin/env python
"""Gate: Solver.step_adaptive() is the hand-written adaptive loop, bit for bit, on the host.

Why this test exists. step_adaptive is the production adaptive driver of the VoF gallery cases, and
its only ctest (device_sync_budget) is device-only: it exits 77 on a host build. Its contract
(the binding docstring, src/flow_bindings_core.hpp) is that one call is

    L = s.vof_step_limits(); dt = min(cfl_target * L['cfl_dt'], capillary_cfl * L['capillary_dt'],
                                      dt_max); s.set_dt(dt); s.step()

(the third term of the contract, 0.95 * cfl_sum_dt, binds only above the default cap and target and is
gated by tests/python/test_vof_step_limits.py) with both limits read from the CURRENT state. The invariant checked is that identity, BITWISE, not
a tolerance against a fixed-dt run: the two paths evaluate the same IEEE expressions on the same
state, and the one internal difference (step_adaptive marks the head-of-step pre-check done, since
it just evaluated the same limits) must not move a bit. A tolerance would hide exactly the
regression this gate is for: a re-ordered limit or a stale pre-check state.

The case: a drop (R = 3.6) at density ratio 10 with VoF momentum and surface tension, translating at
u = 0.6 and pushed by a body force on the liquid (so the CFL limit binds and moves), 12^3 periodic, 8 steps at cfl_target = 0.3, capillary_cfl = 0.5 (distinct factors, so
a swapped pair is caught). Checked:
  1. every returned dt equals the hand formula on the twin's state, and dt is re-picked (>= 2
     distinct values over the run);
  2. u, v, w, p, C of the two runs are byte-identical after 8 steps;
  3. dt_max binds: step_adaptive(..., dt_max=d) with d below both limits returns d exactly;
  4. max_growth: with a dt far below the limits the ratio of successive dt is the factor, also after a
     set_dt and after refused steps, which do not count; the first step without a dt is not limited; a factor that never binds, and None, change no bit;
  5. refusals: without enable_vof(), and with a non-positive target, it raises RuntimeError; max_growth of 1,
     inf or NaN raises ValueError.

Run:  OMP_NUM_THREADS=4 OMP_PROC_BIND=false PYTHONPATH=<build> python tests/python/test_step_adaptive.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

N, STEPS, CFL, CAP = 12, 8, 0.3, 0.5


def build(pf):
    x = np.arange(N) + 0.5
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    r = np.sqrt((X - 6.13) ** 2 + (Y - 6.27) ** 2 + (Z - 6.11) ** 2)
    s = pf.Solver(N, N, N)
    s.set_advection(True)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_pressure_geometry(np.full((N, N, N), 10.0, order="F"))
    s.enable_vof()
    s.set_vof(np.asfortranarray(np.clip(3.6 - r + 0.5, 0.0, 1.0)))
    s.set_property_model("rho", "linear", "C", [1.0, 9.0])
    s.set_property_model("force_x", "linear", "C", [0.0, 0.05])
    s.enable_vof_momentum(1.0, 10.0)
    s.set_surface_tension(1.0)
    s.set_pressure_pcg(True, 500, 1e-12)  # the driver last: the rho closure re-selects Chebyshev
    s.set_velocity(0, np.full((N, N, N), 0.6, order="F"))  # uniform, so divergence-free at step 0
    return s


def state(s):
    return [np.ascontiguousarray(a).tobytes()
            for a in (s.get_u(), s.get_v(), s.get_w(), s.get_p(), s.get_vof())]


def growth(pf, fails):
    a, b, c = build(pf), build(pf), build(pf)
    for n in range(3):
        got = (a.step_adaptive(CFL, CAP), b.step_adaptive(CFL, CAP, max_growth=None),
               c.step_adaptive(CFL, CAP, max_growth=1e6))
        if len(set(got)) != 1:
            fails.append(f"step {n}: dt without a limit, with None, with a factor of 1e6: {got}")
    if not state(a) == state(b) == state(c):
        fails.append("a max_growth that does not bind changed a field")
    free = got[0]
    for start in (free / 50, free / 90):
        a.set_dt(start)
        dts = [start] + [a.step_adaptive(CFL, CAP, max_growth=1.2) for _ in range(3)]
        if any(y != 1.2 * x for x, y in zip(dts, dts[1:])) or a.dt != dts[-1]:
            fails.append(f"max_growth=1.2 after set_dt({start:.3e}): dt {dts}")
    a.set_dt(100 * free)
    if a.step_adaptive(CFL, CAP, max_growth=1.2) >= 2 * free:
        fails.append("max_growth lifted the limit of the Courant number")
    base = free / 50
    a.set_dt(base)
    a.set_capillary_cfl(1e-9)  # every step is refused
    for _ in range(4):
        try:
            a.step_adaptive(CFL, CAP, max_growth=1.2)
            fails.append("step_adaptive made a step above the capillary limit")
        except RuntimeError:
            pass
    a.set_capillary_cfl(1.0)
    got = a.step_adaptive(CFL, CAP, max_growth=1.2)
    if got != 1.2 * base:
        fails.append(f"max_growth=1.2 after four refused steps: dt {got / base:.4f} times that of the last set_dt")
    a.set_dt(base)
    a.step()
    if a.step_adaptive(CFL, CAP, max_growth=1.2) != 1.2 * base:
        fails.append("max_growth=1.2 after a plain step(): not 1.2 times its dt")
    for bad in (1.0, 0.5, np.inf, np.nan):
        try:
            a.step_adaptive(CFL, CAP, max_growth=bad)
            fails.append(f"max_growth = {bad} did not raise")
        except ValueError:
            pass


def main():
    try:
        import peclet.flow as pf
    except ImportError:
        print("SKIP: peclet.flow not importable (set PYTHONPATH to the build tree)")
        return 77
    fails = []
    a, b = build(pf), build(pf)
    dts = []
    for n in range(STEPS):
        L = b.vof_step_limits()
        want = min(CFL * L["cfl_dt"], CAP * L["capillary_dt"])
        b.set_dt(want)
        b.step()
        got = a.step_adaptive(CFL, CAP)
        dts.append(got)
        if got != want:
            fails.append(f"step {n}: step_adaptive dt {got!r} != hand formula {want!r}")
    if len(set(dts)) < 2:
        fails.append(f"dt was not re-picked: {dts}")
    names = ("u", "v", "w", "p", "C")
    for k, x, y in zip(names, state(a), state(b)):
        if x != y:
            fails.append(f"{k} differs between step_adaptive and the hand loop after {STEPS} steps")

    L = a.vof_step_limits()
    cap = 0.5 * min(CFL * L["cfl_dt"], CAP * L["capillary_dt"])
    got = a.step_adaptive(CFL, CAP, cap)
    if got != cap:
        fails.append(f"dt_max did not bind: returned {got!r}, dt_max {cap!r}")

    s = pf.Solver(8, 8, 8)
    s.set_rho(1.0)
    s.set_mu(0.1)
    for label, fn in (("without enable_vof", lambda: s.step_adaptive()),
                      ("cfl_target = 0", lambda: a.step_adaptive(0.0, CAP))):
        try:
            fn()
            fails.append(f"step_adaptive {label} did not raise")
        except RuntimeError:
            pass

    growth(pf, fails)
    print(f"dts = {[f'{d:.6e}' for d in dts]}")
    if fails:
        for f in fails:
            print("FAIL:", f)
        return 1
    print(f"PASS: step_adaptive == hand loop bitwise over {STEPS} steps "
          f"({len(set(dts))} distinct dt), dt_max and max_growth bind, refusals raise")
    return 0


if __name__ == "__main__":
    sys.exit(main())

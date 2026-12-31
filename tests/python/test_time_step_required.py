#!/usr/bin/env python
"""A run needs a time step, and says which one it uses.

The solver started with dt = 50 and told nobody: a driver that forgot set_dt marched with it. A velocity
written with an extent before the first set_dt was converted with a time unit of 1 instead of dt, so it came
back dt times wrong after it.

1. Without a time step step(), advance_scalars(), march_to_steady(), the Anderson accelerator and the steady
   Stokes operator raise RuntimeError naming set_dt and leave the velocity as it was, on both grids and with
   both constructors; after set_dt the run is bitwise the run that had it from the start. The steady
   operator does not depend on dt, and its message says so. vof_max_courant() and
   diagnostics.reaction_budget_terms(), which read dt, raise as well.
   vof_step_limits() answers, since a driver picks its first dt from it: cfl_dt = limit / max|u/h| and
   capillary_dt are the same before and after set_dt, 'courant' is None before it, and the call leaves the run
   as it is. step_adaptive() needs no set_dt before it.
2. dt, rho and mu read back in the caller's units and are read-only; dt is None before a time step was given,
   and follows step_adaptive.
3. With an extent set_velocity and set_state raise before the first set_dt; in cell units they are exact.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> python tests/python/test_time_step_required.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

N = 12
SOLVERS = (pf.Solver, pf.SolverColocated)
FAIL = []


def check(name, ok, text=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}{': ' + text if text else ''}")
    if not ok:
        FAIL.append(name)


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def make(cls, extent, dt=None, scalar=False, advection=True):
    h = 1.0 if extent is None else extent / N
    s = cls(N, N, N) if extent is None else cls((N, N, N), extent=(extent,) * 3)
    s.set_rho(2.0)
    s.set_mu(0.3)
    if dt is not None:
        s.set_dt(dt)
    s.set_advection(advection)
    if scalar and cls is pf.SolverColocated:
        s.set_collocated_scheme("gauge-exact")  # the default, 'ghost', refuses this scalar beside a solid
    x, y, z = np.meshgrid(*(np.arange(N) + 0.5 - N / 2,) * 3, indexing="ij")
    s.set_solid(F((np.sqrt(x**2 + y**2 + z**2) - 3.3) * h), True)
    s.set_body_force((1e-2, 0.0, 0.0))
    if scalar:
        s.add_scalar("c", 0.1 * h * h)
        s.set_field("c", F(np.sin(2 * np.pi * (x + 0.5) / N)))
    return s


def refuses(call, note=""):
    """True if `call` raises a RuntimeError that names set_dt (and says `note`)."""
    try:
        call()
    except RuntimeError as e:
        return "set_dt" in str(e) and note in str(e)
    return False


def test_refusals():
    print("1. no call that needs dt runs without one")
    for cls in SOLVERS:
        for extent in (None, 0.06):
            tag = f"{cls.__name__}, {'cells' if extent is None else 'extent'}"
            s = make(cls, extent, scalar=True)
            check(f"{tag}: step", refuses(s.step) and not np.any(s.get_u()))
            check(f"{tag}: advance_scalars", refuses(s.advance_scalars))
            s = make(cls, extent, advection=False)
            check(f"{tag}: march_to_steady", refuses(lambda s=s: pf.march_to_steady(s, lambda: 1.0, max_steps=3)))
            s = make(cls, extent, advection=False)
            check(f"{tag}: Anderson step", refuses(lambda s=s: s.diagnostics.anderson_accelerator().step()))
            if cls is pf.Solver:
                zero = F(np.zeros((N, N, N)))
                check(f"{tag}: steady_residual",
                      refuses(lambda s=s: s.diagnostics.steady_residual(zero, zero, zero, zero)))
                check(f"{tag}: SteadyStokes.set_region",
                      refuses(lambda s=s: pf.SteadyStokes(s).set_region(np.ones((N, N, N), bool)),
                              note="does not depend on"))
                check(f"{tag}: reaction_budget_terms", refuses(s.diagnostics.reaction_budget_terms))
            out = []
            for late in (True, False):
                s = make(cls, extent, None if late else 0.7, scalar=True)
                if late:
                    refuses(s.step)
                    s.set_dt(0.7)
                for _ in range(3):
                    s.step()
                out.append([np.array(a) for a in (s.get_u(), s.get_v(), s.get_w(), s.get_p(),
                                                  s.get_field("c"))])
            check(f"{tag}: after set_dt", np.any(out[0][0]) and all(map(np.array_equal, *out)))


def two_phase(cls, extent, flow="rest"):
    """A box of liquid in gas, with surface tension. flow: "rest"; "uniform", a velocity of (0.1, -0.3, 0.2);
    "inlet", the box on an inflow face of speed 0.3; "raw", set_field("u", 0.3), a number in the solver's own unit."""
    s = cls(N, N, N) if extent is None else cls((N, N, N), extent=(extent,) * 3)
    s.set_rho(1.0)
    s.set_mu(0.1)
    if flow == "inlet":
        s.set_domain_bc("-x", "inflow", (0.3, 0.0, 0.0))
        s.set_domain_bc("+x", "outflow")
    s.set_pressure_geometry(F(np.full((N, N, N), 10.0)))
    s.set_body_force((0.1, 0.0, 0.0))
    s.enable_vof()
    c = np.zeros((N, N, N))
    c[(0 if flow == "inlet" else 4):8, 4:8, 4:8] = 1.0
    s.set_vof(F(c))
    s.set_property_model("rho", "linear", "C", [1.0, 8.0])
    s.set_surface_tension(0.02 if extent is None else 1e-7)
    if flow == "uniform":
        for a, v in enumerate((0.1, -0.3, 0.2)):
            s.set_velocity(a, F(np.full((N, N, N), v)))
    if flow == "raw":
        s.set_field("u", F(np.full((N, N, N), 0.3)))
    return s


def test_vof_limits():
    print("   the two-phase step limits, with and without a time step")
    dt = 0.013
    for cls in SOLVERS:
        # with an extent an initial velocity needs set_dt first, so a flow before it comes from an inlet or raw
        for extent, flow in ((None, "rest"), (None, "uniform"), (None, "inlet"), (0.06, "rest"), (0.06, "inlet"),
                             (0.06, "raw")):
            tag = f"{cls.__name__}, {'cells' if extent is None else 'extent'}, {flow}"
            if cls is pf.SolverColocated and flow in ("inlet", "raw"):
                continue  # its face field, which carries the colour, holds neither before a step
            h = 1.0 if extent is None else extent / N

            def cfl_dt(s, h=h, flow=flow):
                """limit h / max|u|, from the velocity the solver reports (the inlet's: 0.3)."""
                u = max(np.abs(a).max() for a in (s.get_u(), s.get_v(), s.get_w()))
                u = max(u, 0.3) if flow == "inlet" else u
                return s.vof_cfl_limit() * h / u if u > 0 else np.inf

            s = two_phase(cls, extent, flow)
            check(f"{tag}: vof_max_courant", refuses(s.vof_max_courant))
            before, exact = s.vof_step_limits(), cfl_dt(s)
            ok = before["courant"] is None and np.isclose(before["cfl_dt"], exact, rtol=1e-14, atol=0)
            check(f"{tag}: before set_dt", ok and s.dt is None, f"cfl_dt = {before['cfl_dt']:.6g}")
            s.set_dt(dt)
            after, exact = s.vof_step_limits(), cfl_dt(s)
            ok = np.isclose(after["cfl_dt"], exact, rtol=1e-14, atol=0) and (
                after["courant"] == s.vof_max_courant())
            check(f"{tag}: after set_dt", ok, f"cfl_dt = {after['cfl_dt']:.6g}, courant = {after['courant']:.3g}")
            if flow == "raw":
                continue  # a raw number changes its meaning with the first set_dt, as get_u shows
            same = all(np.isclose(before[k], after[k], rtol=1e-14, atol=0)
                       for k in ("cfl_dt", "capillary_dt", "binding"))
            check(f"{tag}: the same limits", same and before["capillary_binds"] == after["capillary_binds"]
                  and np.isfinite(before["capillary_dt"]), f"capillary_dt = {before['capillary_dt']:.6g}")
            out = []
            for ask in (False, True):  # asking before set_dt leaves no trace in the run
                r = two_phase(cls, extent, flow)
                if ask:
                    r.vof_step_limits()
                r.set_dt(0.1 * after["binding"])
                r.step()
                r.step()
                out.append([np.array(a) for a in (r.get_u(), r.get_v(), r.get_w(), r.get_p(), r.get_vof())])
            check(f"{tag}: the run is unchanged", np.any(out[0][0]) and all(map(np.array_equal, *out)))
            if flow == "inlet":
                continue  # test_first_step_inlet
            out = []
            for by_hand in (False, True):  # step_adaptive as the first call
                r = two_phase(cls, extent, flow)
                if by_hand:
                    first = min(0.2 * r.vof_step_limits()["cfl_dt"], 0.2 * r.vof_step_limits()["capillary_dt"])
                    r.set_dt(first)
                    r.step()
                else:
                    first = r.step_adaptive(cfl_target=0.2, capillary_cfl=0.2)
                out.append((np.array(r.get_u()), np.array(r.get_vof()), first, r.dt))
            check(f"{tag}: step_adaptive without set_dt", np.any(out[0][0]) and all(map(np.array_equal, *out)),
                  f"dt = {out[0][2]:.6g}")


def test_first_step_inlet():
    print("   the first step beside an inflow face: the boundary velocity is held in units of the first dt")
    for extent in (None, 0.06):
        for blocks in (False, True):
            dt = 0.2 * 0.25 * (1.0 if extent is None else extent / N) / 0.3  # 0.2 cfl_dt
            out = []
            for how in ("set_dt", "limits, set_dt", "step_adaptive"):
                s = two_phase(pf.Solver, extent, "inlet")
                if blocks:
                    s.enable_vof_blocks_from_field([(4, 4, 4, 8, 8, 8)])
                if how == "limits, set_dt":
                    s.vof_step_limits()
                if how == "step_adaptive":
                    s.step_adaptive(dt_max=dt)
                else:
                    s.set_dt(dt)
                    s.step()
                out.append([np.array(a) for a in (s.get_u(), s.get_v(), s.get_w(), s.get_p(), s.get_vof())])
            d = [max(np.abs(a - b).max() for a, b in zip(out[0], o)) for o in out[1:]]
            check(f"{'cells' if extent is None else 'extent'}{', blocks' if blocks else ''}",
                  np.any(out[0][0]) and max(d) == 0.0, "difference from set_dt + step after "
                  f"vof_step_limits {d[0]:.1e}, with step_adaptive {d[1]:.1e}; max|u| = {np.abs(out[0][0]).max():.2g}")


def test_properties():
    print("2. dt, rho and mu read back")
    for cls in SOLVERS:
        for extent in (None, 0.06):
            tag = f"{cls.__name__}, {'cells' if extent is None else 'extent'}"
            s = make(cls, extent)
            ok = s.dt is None and s.rho == 2.0 and s.mu == 0.3
            s.set_dt(0.7)
            s.step()
            s.set_dt(0.35)
            s.set_rho(5.0)
            s.set_mu(0.4)
            check(tag, ok and (s.dt, s.rho, s.mu) == (0.35, 5.0, 0.4), f"{s.dt}, {s.rho}, {s.mu}")
            locked = 0
            for name in ("dt", "rho", "mu"):
                try:
                    setattr(s, name, 1.0)
                except AttributeError:
                    locked += 1
            check(f"{tag}: read-only", locked == 3)
    s = pf.Solver(N, N, N)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_pressure_geometry(F(np.full((N, N, N), 10.0)))
    s.enable_vof()
    s.set_velocity(0, F(np.full((N, N, N), 0.1)))
    dt = s.step_adaptive(dt_max=0.5)
    check("step_adaptive gives the time step", s.dt == dt, f"dt = {s.dt}")
    s.step()


def test_initial_velocity():
    print("3. an initial velocity written before the first set_dt")
    v = F(np.random.default_rng(1).uniform(-1, 1, (N, N, N)))
    for cls in SOLVERS:
        s = cls((N, N, N), extent=(0.06,) * 3)
        s.set_rho(2.0)
        check(f"{cls.__name__}, extent: set_velocity refused", refuses(lambda s=s: s.set_velocity(0, v)))
        check(f"{cls.__name__}, extent: set_state refused", refuses(lambda s=s: s.set_state(v, v, v)))
        s.set_dt(1e-3)
        s.set_velocity(0, v)
        e = np.abs(np.asarray(s.get_u()) - v).max()
        check(f"{cls.__name__}, extent: exact after set_dt", e < 1e-15, f"{e:.1e}")
        s = cls(N, N, N)
        s.set_velocity(0, v)
        s.set_dt(1e-3)
        check(f"{cls.__name__}, cells: exact", np.array_equal(np.asarray(s.get_u()), v))


if __name__ == "__main__":
    test_refusals()
    test_vof_limits()
    test_first_step_inlet()
    test_properties()
    test_initial_velocity()
    print("PASS" if not FAIL else f"FAIL: {len(FAIL)} of the checks")
    sys.exit(1 if FAIL else 0)

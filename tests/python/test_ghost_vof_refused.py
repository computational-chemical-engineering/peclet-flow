#!/usr/bin/env python
"""VoF beside a solid with the ghost projection switched on: refused in a moving fluid, right without the option.

The face velocities of that projection are divergence-free only together with its closure terms, which the liquid flux
does not hold. In a box full of liquid the smallest volume fraction became 0.48 in 20 steps past a sphere, without a
message; without the option it is 0.86.

- step(), step_adaptive() and advect_vof() raise ValueError, on every rank, and change no field, whether the option or
  VoF came first and whatever drives the flow; block markers and phase change with a solid set after them too;
- the way out the message names works: after set_ghost_projection(False) and the same steps the liquid is that of a
  solver that never had the option;
- porous continuity, variable density and the Chebyshev solve, switched on after the solid, are refused in the step
  before a field changes, and run after set_ghost_projection(False);
- nothing is refused where the liquid is right: no solid, a fluid at rest, no option.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_ghost_vof_refused.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)
try:
    from mpi4py import MPI

    COMM = MPI.COMM_WORLD
except ImportError:
    COMM = None

SPLIT = bool(COMM) and COMM.size > 1 and hasattr(pf, "mpi_block")
SHAPE = (16, 12, 10)
FORCE = (0.02, 0.01, 0.004)
X, Y, Z = np.meshgrid(*(np.arange(n) + 0.5 for n in SHAPE), indexing="ij")
SPHERE = np.sqrt((X - 7.7) ** 2 + (Y - 5.6) ** 2 + (Z - 5.3) ** 2) - 2.6
NO_SOLID = np.full(SHAPE, 100.0)
FULL = np.ones(SHAPE)
DROP = np.clip(2.5 - np.sqrt((X - 13.0) ** 2 + (Y - 6.0) ** 2 + (Z - 5.0) ** 2) + 0.5, 0.0, 1.0)
FAILED = []


def report(ok, text):
    ok = COMM.allreduce(bool(ok), MPI.LAND) if SPLIT else ok
    FAILED.extend([] if ok else [text])
    if not COMM or COMM.rank == 0:
        print(f"  {'ok  ' if ok else 'FAIL'} {text}", flush=True)


ORIGIN, SIZE = pf.mpi_block(*SHAPE) if SPLIT else ((0, 0, 0), SHAPE)
BLOCK = tuple(slice(o, o + n) for o, n in zip(ORIGIN, SIZE, strict=True))


def local(a):
    return np.asfortranarray(np.asarray(a, dtype=float)[BLOCK])


def solver(force=FORCE, cls=pf.Solver):
    s = cls(*SIZE)
    if SPLIT:
        s.init_mpi(*SHAPE)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(0.5)
    s.set_advection(False)
    s.set_body_force(force)
    s.set_pressure_pcg(True, 800, 1e-12)
    return s


def flow(ghost=True, sdf=SPHERE, force=FORCE, vof_first=False, vof=FULL):
    """Stokes flow of a box full of liquid."""
    s = solver(force)
    if vof_first:
        s.enable_vof()
    if ghost:
        s.diagnostics.set_ghost_projection(True)
    if sdf is NO_SOLID:
        s.set_pressure_geometry(local(sdf))
    else:
        s.set_solid(local(sdf), cutcell_pressure=True)
    if vof is not None:
        s.enable_vof()
        s.set_vof(local(np.where(sdf > 0, vof, 0.0)))
    return s


def fields(s):
    return np.stack([np.asarray(a) for a in (s.get_u(), s.get_v(), s.get_w(), s.get_p(), s.get_vof())])


def lowest(s, sdf=SPHERE):
    c = np.asarray(s.get_vof())[local(sdf) >= 0].min(initial=1.0)
    return COMM.allreduce(c, MPI.MIN) if SPLIT else c


def refused(s, call):
    """ValueError with the way out, and no field changed."""
    before = fields(s)
    try:
        call()
    except ValueError as e:
        return "set_ghost_projection(False), then step()" in str(e) and np.array_equal(before, fields(s))
    return False


def refusals():
    s = flow()
    report(refused(s, s.step), "the option first: step() is refused, no field changes")
    s.diagnostics.set_ghost_projection(False)
    never = flow(ghost=False)
    for _ in range(20):
        s.step()
        never.step()
    apart = np.abs(fields(s)[4] - fields(never)[4]).max()
    report(
        lowest(s) > 0.8 and apart < 1e-9,
        f"the way out: smallest fraction {lowest(s):.4f} in 20 steps, {apart:.1e} from never having had the option",
    )
    s = flow(vof_first=True)
    report(refused(s, s.step), "VoF first: refused")
    report(refused(s, lambda: s.step_adaptive(0.2, 0.5, 0.5)), "step_adaptive(): refused")

    s = flow(vof=None)
    for _ in range(3):
        s.step()  # right: nothing is transported
    s.enable_vof()
    s.set_vof(local(np.where(SPHERE > 0, 1.0, 0.0)))
    report(refused(s, s.step), "VoF after steps with the option: step() is refused")
    report(refused(s, lambda: s.advect_vof(0.1)), "advect_vof(): refused")

    s = flow(force=(0.0, 0.0, 0.0))
    s.step()
    s.set_velocity(0, local(np.where(SPHERE > 0, 0.05, 0.0)))
    report(refused(s, s.step), "no force, a velocity set after a step at rest: refused")
    s = flow(force=(0.0, 0.0, 0.0), vof=DROP)
    s.set_surface_tension(0.01)
    report(refused(s, s.step), "driven by surface tension alone: refused")


def solid_set_later():
    """Block markers and phase change are for a box without a solid; one set after them is met in the step."""
    for name, enable in (
        ("block markers", lambda s: s.enable_vof_blocks([(4.0, 6.0, 5.0, 2.0)])),
        ("phase change", lambda s: s.enable_phase_change(1.0, 1.0, 1.0)),
    ):
        s = flow(sdf=NO_SOLID)
        enable(s)
        s.set_solid(local(SPHERE), cutcell_pressure=True)
        report(refused(s, s.step), f"{name}, then a solid: refused")
        if name == "block markers":
            s.set_velocity(0, local(np.where(SPHERE > 0, 0.05, 0.0)))
            report(refused(s, lambda s=s: s.advect_vof_blocks(0.1)), "advect_vof_blocks(): refused")


def modes_switched_on_later():
    """Modes the option refuses at once are refused in the step too when they come after the solid. The porous
    continuity used to run on, to a velocity of 1e49 in 20 steps; the others raised after the velocity had changed."""
    eps = local(np.where(SPHERE > 0, 0.6 + 0.2 * np.sin(2 * np.pi * X / SHAPE[0]), 1.0))
    for name, switch_on in (
        ("porous continuity", lambda s: (s.set_porous_continuity(True), s.set_field("eps", eps))),
        ("variable density", lambda s: (s.add_field("q"), s.set_property_model("rho", "linear", "q", [1.0, 0.0]))),
        ("the Chebyshev solve", lambda s: s.set_pressure_chebyshev(True, 400, 1e-10)),
    ):
        pair = []
        for ghost in (True, False):
            s = flow(ghost=ghost, vof=None)
            switch_on(s)
            if ghost:
                before = np.stack([np.asarray(a) for a in (s.get_u(), s.get_v(), s.get_w(), s.get_p())])
                error = ""
                try:
                    s.step()
                except RuntimeError as e:
                    error = str(e)
                after = np.stack([np.asarray(a) for a in (s.get_u(), s.get_v(), s.get_w(), s.get_p())])
                ok = "Call diagnostics.set_ghost_projection(False)" in error and np.array_equal(before, after)
                report(ok, f"{name} after the solid: refused, no field changes")
                s.diagnostics.set_ghost_projection(False)
            for _ in range(20):
                s.step()
            pair.append(np.asarray(s.get_u()))
        apart, size = np.abs(pair[0] - pair[1]).max(), np.abs(pair[1]).max()
        report(apart < 1e-8 * size, f"{name}, the way out: {apart:.1e} from never having had the option, of {size:.2f}")


def allowed():
    for name, kw, low in (
        ("no solid", {"sdf": NO_SOLID}, 1.0 - 1e-12),
        ("no option", {"ghost": False}, 0.8),
        ("at rest", {"force": (0.0, 0.0, 0.0)}, 1.0 - 1e-12),
    ):
        s = flow(**kw)
        for _ in range(20):
            s.step()
        c = lowest(s, kw.get("sdf", SPHERE))
        report(c > low, f"{name}: not refused, smallest fraction {c:.12f} in 20 steps")


if __name__ == "__main__":
    refusals()
    solid_set_later()
    modes_switched_on_later()
    allowed()
    if not COMM or COMM.rank == 0:
        print("PASS" if not FAILED else f"FAIL: {len(FAILED)}")
    sys.exit(1 if FAILED else 0)

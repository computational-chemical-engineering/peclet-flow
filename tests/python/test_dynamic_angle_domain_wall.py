#!/usr/bin/env python
"""Dynamic contact angle and contact-angle hysteresis with a wetting DOMAIN wall: refused.

Both act only on an immersed solid. On a 'wall' or 'slip' face of the domain every field of a run was that of the
static angle to the last bit, without a message.

- the setter raises ValueError and changes nothing when the wall and VoF are there already; step(), step_adaptive() and
  advect_vof() raise it, and change no field and no time step, when the wall or enable_vof() came after the setter; so
  do compute_vof_curvature() and contact_angle_diagnostics(), which would answer for the static angle; on every rank;
- the way out the message names works: after set_contact_angle_dynamic(False) the run is that of the static angle;
- nothing is refused, and the setting acts, with immersed solids only, open faces included;
- a domain wall without a contact angle, and one with a static angle, still run.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_dynamic_angle_domain_wall.py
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
SHAPE = (16, 12, 12)
X, Y, Z = np.meshgrid(*(np.arange(n) + 0.5 for n in SHAPE), indexing="ij")
WALLS = {"-z": "wall", "+z": "wall"}
OPEN = {"-x": "inflow", "+x": "outflow"}
SLAB = np.minimum(Z - 3.3, 11.7 - Z)  # solid below and above; the faces of the domain stay periodic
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


def drop(floor):
    return np.clip(4.5 - np.sqrt((X - 7.7) ** 2 + (Y - 6.2) ** 2 + (Z - floor) ** 2) + 0.5, 0.0, 1.0)


def dynamic(s):
    s.set_contact_angle_dynamic(True, 60.0, 0.1, 0.5, 1.0)


def hysteresis(s):
    s.set_contact_angle_hysteresis(70.0, 50.0)


def static(s):
    s.set_contact_angle(60.0)


def nothing(s):
    pass


SETTINGS = (("set_contact_angle_dynamic", dynamic), ("set_contact_angle_hysteresis", hysteresis))


def box(faces, sdf=None, before=nothing, between=nothing, vof=True):
    """A drop on a wall. `before` is called ahead of the domain faces and VoF, `between` ahead of VoF alone."""
    s = pf.Solver(*SIZE)
    if SPLIT:
        s.init_mpi(*SHAPE)
    s.set_rho(1.0)
    s.set_mu(0.5)
    s.set_advection(False)
    s.set_pressure_pcg(True, 400, 1e-12)
    before(s)
    for face, kind in faces.items():
        s.set_domain_bc(face, kind, (0.01, 0.0, 0.0) if kind == "inflow" else (0.0, 0.0, 0.0))
    if sdf is None:
        s.set_pressure_geometry(local(np.full(SHAPE, 100.0)))
    else:
        s.set_solid(local(sdf), cutcell_pressure=True)
    between(s)
    if vof:
        s.enable_vof()
        fill(s, sdf)
    return s


def fill(s, sdf=None):
    s.set_vof(local(drop(0.0) if sdf is None else np.where(sdf > 0, drop(3.3), 0.0)))
    s.set_surface_tension(1.0)
    s.set_dt(0.1)


def fields(s):
    return np.stack([np.asarray(a) for a in (s.get_u(), s.get_v(), s.get_w(), s.get_p(), s.get_vof())])


def march(s, steps=5):
    for _ in range(steps):
        s.step()
    return fields(s)


def refused(s, call, name):
    """ValueError with the setting, the faces and the way out, and no field changed."""
    before, dt = fields(s), s.dt
    try:
        call()
    except ValueError as e:
        told = all(t in str(e) for t in (name, "immersed solid", "'-z'", "set_contact_angle_dynamic(False)"))
        return told and s.dt == dt and np.array_equal(before, fields(s))
    return False


def refusals():
    plain = march(box(WALLS, between=static))
    for name, switch_on in SETTINGS:
        s = box(WALLS)
        static(s)
        report(refused(s, lambda s=s, f=switch_on: f(s), name), f"{name}, the wall first: the setter is refused")
        report(np.array_equal(march(s), plain), "  and leaves the static angle as it was")

        for order, kw in (("the setter before the wall", {"before": switch_on}),
                          ("the setter between wall and enable_vof()", {"between": switch_on})):
            s = box(WALLS, **kw)
            report(refused(s, s.step, name), f"{name}, {order}: step() is refused")
            report(refused(s, lambda s=s: s.step_adaptive(0.2, 0.5, 0.1), name), "  step_adaptive() too")
            report(refused(s, s.step, name), "  and step() again after it")
            report(refused(s, lambda s=s: s.advect_vof(0.1), name), "  advect_vof() too")
            for ask in (s.compute_vof_curvature, s.diagnostics.contact_angle_diagnostics):
                report(refused(s, ask, name), f"  {ask.__name__}() too")
            s.set_contact_angle_dynamic(False)
            static(s)
            s.set_dt(0.1)
            report(np.array_equal(march(s), plain), "  the way out gives the run of the static angle")

        s = box({"-z": "slip", "+z": "outflow"}, before=switch_on)
        report(refused(s, s.step, name), f"{name}, a free-slip face: refused")
        s = box(WALLS, sdf=np.sqrt((X - 7.7) ** 2 + (Y - 6.2) ** 2 + (Z - 6.1) ** 2) - 2.6, before=switch_on)
        report(refused(s, s.step, name), f"{name}, a wall and an immersed solid: refused")


def allowed():
    for name, switch_on in SETTINGS:
        for where, faces in (("immersed solid only", {}), ("immersed solid and open faces", OPEN)):
            still, moving = (march(box(faces, sdf=SLAB, between=f)) for f in (static, switch_on))
            apart = np.abs(still - moving).max()
            apart = COMM.allreduce(apart, MPI.MAX) if SPLIT else apart
            report(np.isfinite(moving).all() and apart > 1e-6, f"{name}, {where}: runs, acts, {apart:.1e} from static")
    report(np.isfinite(march(box(WALLS))).all(), "a domain wall without a contact angle: runs")
    report(np.isfinite(march(box(WALLS, between=static))).all(), "a domain wall with the static angle: runs")
    s = box(WALLS, before=dynamic, vof=False)
    s.set_dt(0.1)
    s.step()
    report(True, "a domain wall and no VoF: step() runs")


if __name__ == "__main__":
    refusals()
    allowed()
    if not COMM or COMM.rank == 0:
        print("PASS" if not FAILED else f"FAIL: {len(FAILED)}")
    sys.exit(1 if FAILED else 0)

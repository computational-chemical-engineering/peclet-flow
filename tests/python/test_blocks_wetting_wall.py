#!/usr/bin/env python
"""A contact angle on a wall of the DOMAIN together with VoF blocks (enable_vof_blocks): refused.

The block container forms the curvature per marker and never fills the wall, so a drop on the wall moved as if no angle
were set: 30 and 150 degree gave the same velocity to the last bit, without a message.

- the setter that comes last, of the angle or of the blocks, raises ValueError; no field changes; on every rank;
- each of the 120 orders of the five calls is refused before the first step;
- the way out that the message names works: enable_vof_blocks(None);
- blocks with a wall and no angle still run, and so do blocks with an angle and no wall.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_blocks_wetting_wall.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys
from itertools import permutations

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
SHAPE = (24, 16, 16)
DROP = [(11.7, 8.2, 5.5, 4.5)]
SIZE = pf.mpi_block(*SHAPE)[1] if SPLIT else SHAPE
FAILED = []


def report(ok, text):
    ok = COMM.allreduce(bool(ok), MPI.LAND) if SPLIT else ok
    FAILED.extend([] if ok else [text])
    if not COMM or COMM.rank == 0:
        print(f"  {'ok  ' if ok else 'FAIL'} {text}", flush=True)


def walls(s, kind="wall"):
    for face in ("-z", "+z"):
        s.set_domain_bc(face, kind)


def angle(s):
    s.set_contact_angle(60.0)


def angle_field(s):
    s.set_contact_angle_field(np.full(SIZE, 60.0, order="F"))


def blocks(s):
    s.enable_vof_blocks(DROP)
    s.enable_vof_block_csf()


def vof(s):
    s.enable_vof()
    s.set_surface_tension(1.0)


def geometry(s):
    s.set_pressure_geometry(np.full(SIZE, 100.0, order="F"))


def solver(*calls, last=(geometry,)):
    """A drop close to the lower face; `calls` in the order given, then the geometry, which fixes the face kinds."""
    s = pf.Solver(*SIZE)
    if SPLIT:
        s.init_mpi(*SHAPE)
    s.set_rho(1.0)
    s.set_mu(0.5)
    s.set_advection(False)
    s.set_pressure_pcg(True, 400, 1e-12)
    for call in (*calls, *last):
        call(s)
    s.set_dt(0.1)
    return s


def fields(s):
    return np.stack([np.asarray(a) for a in (s.get_u(), s.get_v(), s.get_w(), s.get_p(), s.get_vof())])


def refused(s, call):
    """ValueError with the cause, the faces and a way out, and no field and no time step changed."""
    before, dt = fields(s), s.dt
    try:
        call()
    except ValueError as e:
        told = all(t in str(e) for t in ("contact angle", "'-z'", "enable_vof_blocks(None)"))
        return told and s.dt == dt and np.array_equal(before, fields(s))
    return False


def runs(s, steps=3):
    for _ in range(steps):
        s.step()
    return np.isfinite(fields(s)).all()


def refusals():
    for setter in (angle, angle_field):
        s = solver(walls, vof, blocks)
        report(refused(s, lambda s=s, f=setter: f(s)), f"wall, blocks, then {setter.__name__}: the setter is refused")
        report(runs(s), "  and the run goes on without the angle")
    s = solver(walls, vof)  # on a domain wall the angle needs the geometry first
    angle(s)
    report(refused(s, lambda: s.enable_vof_blocks(DROP)), "wall, angle, then blocks: enable_vof_blocks() is refused")
    report(not s.vof_blocks_enabled() and runs(s), "  and the run goes on without the blocks")
    s = solver(lambda s: walls(s, "slip"), vof, blocks)
    report(refused(s, lambda: angle(s)), "a free-slip face: refused")
    s = solver(walls, vof, blocks)
    s.enable_vof_blocks(None)
    angle(s)
    report(runs(s), "the way out enable_vof_blocks(None), then the angle: runs")


def raises(order):
    try:
        solver(*order, last=()).step()
    except (ValueError, RuntimeError):
        return True
    return False


def orders():
    """Whatever the order, one of the calls is refused, by this rule or by the older ones on the order of calls."""
    silent = [[c.__name__ for c in o] for o in permutations((angle, walls, vof, blocks, geometry)) if not raises(o)]
    report(not silent, f"each of the 120 orders of angle, wall, vof, blocks and geometry is refused {silent[:3]}")


if __name__ == "__main__":
    refusals()
    orders()
    report(runs(solver(walls, vof, blocks)), "blocks and a wall without a contact angle: runs")
    report(runs(solver(angle, vof, blocks)), "blocks with an angle and no wall: runs")
    if not COMM or COMM.rank == 0:
        print("PASS" if not FAILED else f"FAIL: {len(FAILED)}")
    sys.exit(1 if FAILED else 0)

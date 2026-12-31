#!/usr/bin/env python
"""A scalar without `cutcell=True` that would stay where it is: refused, not left alone silently.

- After set_solid(..., cutcell_pressure=False), or without any geometry, the open fraction of the cell faces is not
  known and all of them counted as closed: no advection and no diffusion, on both grids. step() and advance_scalars()
  raise RuntimeError, on every rank, and change no field. Both ways out the message names transport the scalar.
- SolverColocated advects a scalar with the face velocities of its last projection. After a new geometry
  (set_field('u', ...), rebuild_geometry) there are none until a step(): advance_scalars() diffused the scalar and did
  not advect it. It raises RuntimeError in a moving fluid; after step() a uniform scalar stays 1 to 1e-11.
- Not refused: a cut-cell scalar and a fluid at rest, whose diffusion is right.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_scalar_not_transported.py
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
FORCE = (0.1, 0.05, 0.02)
CENTER, RADIUS = (7.7, 5.6, 5.3), 2.6
X, Y, Z = np.meshgrid(*(np.arange(n) + 0.5 for n in SHAPE), indexing="ij")
SPHERE = np.sqrt((X - CENTER[0]) ** 2 + (Y - CENTER[1]) ** 2 + (Z - CENTER[2]) ** 2) - RADIUS
NO_SOLID = np.full(SHAPE, 100.0)
WAVE, ONE = 1.0 + 0.3 * np.sin(2 * np.pi * X / SHAPE[0]), np.ones(SHAPE)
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


def solver(cls, force=FORCE, start=WAVE, cutcell=False):
    s = cls(*SIZE)
    if SPLIT:
        s.init_mpi(*SHAPE)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(0.5)
    s.set_advection(False)
    s.set_body_force(force)
    s.set_pressure_pcg(True, 800, 1e-12)
    if cls is pf.SolverColocated:
        s.set_collocated_scheme("gauge-exact")
    s.add_scalar("c", diffusivity=0.05, **({"cutcell": True} if cutcell else {"iters": 200}))
    s.set_field("c", local(start))
    return s


def fields(s):
    return np.stack([np.asarray(a) for a in (s.get_u(), s.get_v(), s.get_w(), s.get_p(), s.get_field("c"))])


def refused(s, call, words):
    """RuntimeError holding all `words`, and no field changed."""
    before = fields(s)
    try:
        call()
    except RuntimeError as e:
        return all(w in str(e) for w in words) and np.array_equal(before, fields(s))
    return False


def largest(a, where):
    d = np.abs(a)[local(where) >= 0].max(initial=0.0)
    return COMM.allreduce(d, MPI.MAX) if SPLIT else d


def no_openness(cls):
    ways = ("set_solid(..., cutcell_pressure=True)", "set_pressure_geometry")
    rest = (0.0, 0.0, 0.0)
    for name, force, geometry in (
        ("a solid without the cut-cell pressure", FORCE, lambda s: s.set_solid(local(SPHERE), cutcell_pressure=False)),
        ("the same at rest", rest, lambda s: s.set_solid(local(SPHERE), cutcell_pressure=False)),
        ("no geometry", rest, lambda s: None),
    ):
        s = solver(cls, force)
        geometry(s)
        report(refused(s, s.step, ways), f"{name}: step() is refused, no field changes")
        report(refused(s, s.advance_scalars, ways), f"{name}: advance_scalars() is refused")
    s.set_pressure_geometry(local(NO_SOLID))
    s.set_field("c", local(WAVE))
    s.step()  # the exact decay of a sine in one implicit step
    decay = 1.0 / (1.0 + 0.5 * 0.05 * (2.0 - 2.0 * np.cos(2 * np.pi / SHAPE[0])))
    error = largest(fields(s)[4] - local(1.0 + decay * (WAVE - 1.0)), NO_SOLID)
    report(error < 1e-10, f"after set_pressure_geometry it diffuses: {error:.1e} from the exact step")
    # a geometry with the openness, then one without: the old openness must not be used
    s = solver(cls)
    s.set_solid(local(SPHERE), cutcell_pressure=True)
    s.step()
    s.set_solid(local(SPHERE), cutcell_pressure=False)
    report(refused(s, s.step, ways), "cutcell_pressure True, then False: refused")
    s.set_solid(local(SPHERE), cutcell_pressure=True)
    s.set_field("c", local(ONE))
    for _ in range(20):
        s.step()
    off = largest(fields(s)[4] - 1.0, SPHERE)
    report(off < 1e-11, f"after set_solid(..., cutcell_pressure=True) 1 moves by {off:.1e} in 20 steps")
    s.set_field("c", local(WAVE))
    s.step()
    moved = largest(fields(s)[4] - local(WAVE), SPHERE)
    report(moved > 1e-2, f"and a wave is transported: {moved:.3f} in a step")


def scene(s):
    node, inst = np.zeros(16), np.zeros(17)
    node[0] = RADIUS
    node[14] = node[15] = inst[6] = inst[7] = 1.0
    inst[:3] = CENTER
    s.set_scene(np.array([1, -1, -1], np.int32), node, np.array([0, -1], np.int32), inst, periodic=True)
    s.set_solid_from_scene(True)


def no_face_field():
    ways = ("Call step() first",)
    for name, prepare in (
        ("set_field('u') on a new geometry", lambda s: s.set_field("u", local(np.where(SPHERE > 0, 0.1, 0.0)))),
        ("rebuild_geometry after steps", lambda s: ([s.step() for _ in range(5)], s.rebuild_geometry())),
    ):
        s = solver(pf.SolverColocated, start=ONE)
        scene(s)
        prepare(s)
        report(refused(s, s.advance_scalars, ways), f"{name}: advance_scalars() is refused, no field changes")
        s.step()
        for _ in range(20):
            s.advance_scalars()
        off = largest(fields(s)[4] - 1.0, SPHERE)
        report(off < 1e-11, f"{name}, then a step: 1 moves by {off:.1e} in 20 advances")


def allowed():
    for cls in (pf.Solver, pf.SolverColocated):
        s = solver(cls, force=(0.0, 0.0, 0.0), cutcell=True)
        s.set_solid(local(SPHERE), cutcell_pressure=False)
        s.step()
        moved = largest(fields(s)[4] - local(WAVE), SPHERE - 1.0)
        report(moved > 1e-4, f"{cls.__name__}: a cut-cell scalar at rest is not refused and diffuses ({moved:.1e})")
    s = solver(pf.SolverColocated, force=(0.0, 0.0, 0.0))
    s.set_solid(local(SPHERE), cutcell_pressure=True)
    s.advance_scalars()
    moved = largest(fields(s)[4] - local(WAVE), SPHERE)
    report(moved > 1e-4, f"SolverColocated at rest, no step yet: not refused and diffuses ({moved:.1e})")


if __name__ == "__main__":
    for grid in (pf.Solver, pf.SolverColocated):
        print(f"{grid.__name__}:") if not COMM or COMM.rank == 0 else None
        no_openness(grid)
    no_face_field()
    allowed()
    if not COMM or COMM.rank == 0:
        print("PASS" if not FAILED else f"FAIL: {len(FAILED)}")
    sys.exit(1 if FAILED else 0)

#!/usr/bin/env python
"""A scalar without `cutcell=True` beside a solid: refused with the ghost projection, uniform with the other schemes.

The face field of the ghost projection is divergence-free only together with its closure terms. The flux of such a
scalar does not hold them: a uniform 1 became 0.70 to 1.24 past a sphere in 20 steps, without a message.

- in a moving or driven fluid step() raises ValueError, on every rank, and changes no field;
- the message names two ways out, and with both of them the uniform scalar stays 1 to 1e-11 in the same flow;
- a refused solver can go on, after set_collocated_scheme('gauge-exact');
- nothing is refused where the scalar is right: no solid, a fluid at rest, walls (there the default is 'gauge-exact');
  a uniform scalar stays 1 there too, and diffusion in the fluid at rest is that of 'gauge-exact'.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_ghost_scalar_refused.py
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
X, Y, Z = np.meshgrid(*(np.arange(n) + 0.5 for n in SHAPE), indexing="ij")
SPHERE = np.sqrt((X - 7.7) ** 2 + (Y - 5.6) ** 2 + (Z - 5.3) ** 2) - 2.6  # its centre in one block of two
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
    return np.asfortranarray(a[BLOCK])


def flow(cls, scheme=None, sdf=SPHERE, force=FORCE, walls=False, start=ONE, scalar=True):
    """Stokes flow with a scalar `c`. scheme None: the default; 'diagnostics': set_ghost_projection."""
    s = cls(*SIZE)
    if SPLIT:
        s.init_mpi(*SHAPE)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(0.5)
    s.set_advection(False)
    s.set_body_force(force)
    s.set_pressure_pcg(True, 800, 1e-12)
    if walls:
        s.set_domain_bc("-z", "wall")
        s.set_domain_bc("+z", "wall")
    if scheme == "diagnostics":
        s.diagnostics.set_ghost_projection(True)
    elif scheme:
        s.set_collocated_scheme(scheme)
    if sdf is NO_SOLID:
        s.set_pressure_geometry(local(sdf))
    else:
        s.set_solid(local(sdf), cutcell_pressure=True)
    if scalar:
        s.add_scalar("c", diffusivity=0.05, iters=200)
        s.set_field("c", local(start))
    return s


def fields(s):
    return np.stack([np.asarray(a) for a in (s.get_u(), s.get_v(), s.get_w(), s.get_p(), s.get_field("c"))])


def off(s, sdf=SPHERE):
    """The largest deviation from 1 in the fluid."""
    d = np.abs(np.asarray(s.get_field("c")) - 1.0)[local(sdf) >= 0].max(initial=0.0)
    return COMM.allreduce(d, MPI.MAX) if SPLIT else d


def refused(call):
    try:
        call()
    except ValueError as e:
        return "set_collocated_scheme('gauge-exact')" in str(e) and "Solver, the staggered grid" in str(e)
    return False


def start_moving(s):
    s.set_body_force((0.0, 0.0, 0.0))
    s.set_velocity(0, local(np.where(SPHERE > 0, 0.1, 0.0)))


def refusals():
    for name, cls, scheme, prepare in (
        ("the default scheme", pf.SolverColocated, None, None),
        ("'ghost'", pf.SolverColocated, "ghost", None),
        ("the default scheme, no force, a velocity", pf.SolverColocated, None, start_moving),
        ("Solver with set_ghost_projection", pf.Solver, "diagnostics", None),
    ):
        s = flow(cls, scheme)
        if prepare:
            prepare(s)
        before = fields(s)
        report(refused(s.step) and np.array_equal(before, fields(s)), f"{name}: step() is refused, no field changes")
    # at rest at first: the refusal comes with the force, and advance_scalars() has it too
    s = flow(pf.SolverColocated, force=(0.0, 0.0, 0.0))
    s.step()
    s.set_body_force(FORCE)
    before = fields(s)
    report(refused(s.step) and np.array_equal(before, fields(s)), "a force after a step at rest: refused")
    # without the scalar the scheme runs; the face field of that step does not carry one added later
    s = flow(pf.SolverColocated, scalar=False)
    s.step()
    s.add_scalar("c", diffusivity=0.05, iters=200)
    s.set_field("c", local(ONE))
    before = fields(s)
    report(refused(s.advance_scalars) and np.array_equal(before, fields(s)), "advance_scalars() after a step: refused")
    s.set_collocated_scheme("gauge-exact")
    for _ in range(20):
        s.step()
    report(off(s) < 1e-11, f"the refused solver goes on with 'gauge-exact': 1 moves by {off(s):.1e} in 20 steps")


def allowed():
    for name, sdf, options in (
        ("Solver", SPHERE, {"cls": pf.Solver}),
        ("'gauge-exact'", SPHERE, {"cls": pf.SolverColocated, "scheme": "gauge-exact"}),
        ("'plain'", SPHERE, {"cls": pf.SolverColocated, "scheme": "plain"}),
        ("the default scheme between walls", SPHERE, {"cls": pf.SolverColocated, "walls": True}),
        ("the default scheme without a solid", NO_SOLID, {"cls": pf.SolverColocated}),
        ("the default scheme, fluid at rest", SPHERE, {"cls": pf.SolverColocated, "force": (0.0, 0.0, 0.0)}),
    ):
        s = flow(sdf=sdf, **options)
        for _ in range(20):
            s.step()
        report(off(s, sdf) < 1e-11, f"{name}: 1 moves by {off(s, sdf):.1e} in 20 steps")
    c = []
    for scheme in (None, "gauge-exact"):
        s = flow(pf.SolverColocated, scheme, force=(0.0, 0.0, 0.0), start=WAVE)
        for _ in range(5):
            s.step()
        c.append(fields(s)[4])
    report(np.array_equal(*c), "fluid at rest: the default scheme and 'gauge-exact' give the same diffusion")


if __name__ == "__main__":
    refusals()
    allowed()
    if not COMM or COMM.rank == 0:
        print("PASS" if not FAILED else f"FAIL: {len(FAILED)}")
    sys.exit(1 if FAILED else 0)

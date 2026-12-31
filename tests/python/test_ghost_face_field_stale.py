#!/usr/bin/env python
"""After the ghost projection is switched off, nothing is transported by its face velocities.

They are free of divergence only together with the closure terms of that projection. A scalar advanced with them after
set_collocated_scheme('gauge-exact'), without a step() in between, lost its uniformity: past a sphere 1 became 0.69 to
1.26 in 20 advances (0.72 to 1.27 with cutcell=True; Solver after set_ghost_projection(False) 0.52 to 1.53).

A steady flow past a sphere under the ghost projection, then another scheme:
- advance_scalars(), solve_scalar_steady(), advect_vof() and a step with VoF momentum raise ValueError, on every rank,
  and change no field;
- they still do after set_velocity, set_state, set_field('u'), rebuild_geometry and a failed switch back;
- after one step() the uniform scalar stays 1 to 1e-11;
- a fluid at rest and a flow under a scheme chosen from the start are not refused;
- a refused switch back to 'ghost' (set_solid was called) leaves 'gauge-exact' in force; it used to select 'plain'.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_ghost_face_field_stale.py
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
CENTER, RADIUS = (7.7, 5.6, 5.3), 2.6
X, Y, Z = np.meshgrid(*(np.arange(n) + 0.5 for n in SHAPE), indexing="ij")
FLUID = np.sqrt((X - CENTER[0]) ** 2 + (Y - CENTER[1]) ** 2 + (Z - CENTER[2]) ** 2) >= RADIUS
ORIGIN, SIZE = pf.mpi_block(*SHAPE) if SPLIT else ((0, 0, 0), SHAPE)
BLOCK = tuple(slice(o, o + n) for o, n in zip(ORIGIN, SIZE, strict=True))
FAILED = []


def report(ok, text):
    ok = COMM.allreduce(bool(ok), MPI.LAND) if SPLIT else ok
    FAILED.extend([] if ok else [text])
    if not COMM or COMM.rank == 0:
        print(f"  {'ok  ' if ok else 'FAIL'} {text}", flush=True)


def local(a):
    return np.asfortranarray(np.asarray(a, dtype=float)[BLOCK])


def sphere():
    node, inst = np.zeros(16), np.zeros(17)
    node[0] = RADIUS
    node[14] = node[15] = inst[6] = inst[7] = 1.0
    inst[:3] = CENTER
    return np.array([1, -1, -1], np.int32), node, np.array([0, -1], np.int32), inst


def flow(cls, scheme=None, force=FORCE, steps=20):
    """Stokes flow past the sphere. scheme None: the ghost projection."""
    s = cls(*SIZE)
    if SPLIT:
        s.init_mpi(*SHAPE)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(0.5)
    s.set_advection(False)
    s.set_body_force(force)
    s.set_pressure_pcg(True, 800, 1e-12)
    if scheme:
        s.set_collocated_scheme(scheme)
    elif cls is pf.Solver:
        s.diagnostics.set_ghost_projection(True)
    s.set_scene(*sphere(), periodic=True)
    s.set_solid_from_scene(cutcell_pressure=True)
    for _ in range(steps):
        s.step()
    return s


def switch(s, scheme):
    if isinstance(s, pf.Solver):
        s.diagnostics.set_ghost_projection(False)
    else:
        s.set_collocated_scheme(scheme)


def add_scalar(s, cutcell):
    s.add_scalar("c", diffusivity=0.05, **({"cutcell": True} if cutcell else {"iters": 200}))
    s.set_field("c", local(np.ones(SHAPE)))


def velocity(s):
    return [np.asfortranarray(np.asarray(a())) for a in (s.get_u, s.get_v, s.get_w)]


def refused(s, call, name=None, advice="step()"):
    """call() raises ValueError with the advice, and neither the flow nor the field `name` changes."""

    def fields():
        return np.stack([*velocity(s), np.asarray(s.get_p()), *([np.asarray(s.get_field(name))] if name else [])])

    before = fields()
    try:
        call()
    except ValueError as e:
        return "ghost projection" in str(e) and advice in str(e) and np.array_equal(before, fields())
    except RuntimeError:  # another refusal, without the way out
        pass
    return False


def off(s):
    d = np.abs(np.asarray(s.get_field("c")) - 1.0)[FLUID[BLOCK]].max(initial=0.0)
    return COMM.allreduce(d, MPI.MAX) if SPLIT else d


def ways_around(s):
    def back():
        try:
            if isinstance(s, pf.Solver):
                s.diagnostics.set_ghost_projection(True)
            else:
                s.set_collocated_scheme("ghost")
        except RuntimeError:
            return
        raise AssertionError("the ghost projection was accepted after set_solid")

    yield "nothing", lambda: None
    yield "set_field('u')", lambda: s.set_field("u", velocity(s)[0])
    yield "set_velocity", lambda: s.set_velocity(0, velocity(s)[0])
    yield "set_state", lambda: s.set_state(*velocity(s))
    yield "a failed switch back", back
    yield "rebuild_geometry", s.rebuild_geometry
    if SPLIT:
        yield "rebalance_by_weights", lambda: s.diagnostics.rebalance_by_weights(np.ones(X.size).tolist())


def scalars():
    for cls, schemes in ((pf.SolverColocated, ("gauge-exact", "plain", "embed")), (pf.Solver, ("off",))):
        for scheme in schemes:
            for cutcell in (False, True):
                name = f"{cls.__name__}, ghost, then {scheme}, cutcell={cutcell}"
                s = flow(cls)
                switch(s, scheme)
                add_scalar(s, cutcell)
                if cutcell:
                    report(refused(s, lambda s=s: s.solve_scalar_steady("c"), "c"), f"{name}: solve_scalar_steady")
                for way, do in ways_around(s):
                    do()
                    report(refused(s, s.advance_scalars, "c"), f"{name}: refused after {way}")
                s.step()
                for _ in range(20):
                    s.advance_scalars()
                report(off(s) < 1e-11, f"{name}: after one step() 1 moves by {off(s):.1e}")


def allowed():
    for name, cls, scheme, force in (
        ("at rest, then 'gauge-exact'", pf.SolverColocated, None, (0.0, 0.0, 0.0)),
        ("'gauge-exact' from the start", pf.SolverColocated, "gauge-exact", FORCE),
    ):
        s = flow(cls, scheme, force)
        switch(s, "gauge-exact")
        add_scalar(s, False)
        for _ in range(5):
            s.advance_scalars()
        report(off(s) < 1e-11, f"{name}: 1 moves by {off(s):.1e}")
    s = flow(pf.SolverColocated)
    switch(s, "gauge-exact")
    s.set_solid_from_scene(cutcell_pressure=True)  # the fluid is at rest again
    add_scalar(s, True)
    s.advance_scalars()
    report(off(s) < 1e-11, f"a new set_solid: 1 moves by {off(s):.1e}")


def refused_switch():
    runs = []
    for ask in (False, True):
        s = flow(pf.SolverColocated, "gauge-exact", steps=3)
        if ask:
            try:
                s.set_collocated_scheme("ghost")
                report(False, "'ghost' was accepted after set_solid")
            except RuntimeError:
                pass
        s.step()
        runs.append(np.stack([*velocity(s), np.asarray(s.get_p())]))
    report(np.array_equal(*runs), f"a refused 'ghost' changes the next step by {np.abs(runs[0] - runs[1]).max():.1e}")


def with_vof(s):
    s.enable_vof()
    s.set_vof(local(FLUID))


def volume_fraction():
    s = flow(pf.Solver)
    switch(s, None)
    with_vof(s)
    report(refused(s, lambda: s.advect_vof(0.5), "C"), "advect_vof")
    s.set_property_model("rho", "linear", "C", [0.5, 0.5])
    s.enable_vof_momentum(0.5, 1.0)
    s.set_pressure_pcg(True, 800, 1e-12)
    report(refused(s, s.step, "C", "before enable_vof_momentum"), "a step with VoF momentum")
    s = flow(pf.Solver)
    switch(s, None)
    s.step()
    with_vof(s)
    s.advect_vof(0.5)
    s.enable_vof_momentum(0.5, 1.0)
    s.set_property_model("rho", "linear", "C", [0.5, 0.5])
    s.set_pressure_pcg(True, 800, 1e-12)
    s.step()
    report(True, "both run after one step() without VoF momentum")


if __name__ == "__main__":
    scalars()
    allowed()
    refused_switch()
    volume_fraction()
    if not COMM or COMM.rank == 0:
        print("PASS" if not FAILED else f"FAIL: {len(FAILED)}")
    sys.exit(1 if FAILED else 0)

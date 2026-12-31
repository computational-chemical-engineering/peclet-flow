#!/usr/bin/env python
"""A domain wall is not part of a moving body.

The wall area of the bodies in a cell follows from the differences of its face openness. A closed domain face
(wall) has openness 0 in the pressure system, and the cells along it used to count that face as body surface,
moving with the nearest body: the walls of a closed box pumped fluid at the speed of the body, a flux of
1.0 U x (cross section) through every plane of the box, and the traction got a viscous part of -39 where
+1.0 (6 pi mu a U) is right.

A sphere moves with U along -z in a closed box of 24^3 cells (Stokes, 20 steps):
- the volume flux through every plane clear of the sphere is zero: 1e-8 of U x (cross section);
- the area moments of the sphere (wall_area_probe) are those in a periodic box: 1e-12;
- traction, pressure and viscous part along z: 1.290 and 1.015, the values of the same box made of a hollow
  body in the scene of a periodic solver, which has no closed domain faces. Bar 2 %;
- a sphere that the wall cuts, sliding along it: divergence 1e-10, and the mirror image at the opposite wall
  has the mirrored traction, 1e-8 (the low and the high face take different paths in the code).

The collocated solver refuses a moving body with every scheme, on every rank, before it changes anything: next to one
the velocity was off by 0.4 to more than 1e4 times the speed of the body, with and without domain walls. Solver with
diagnostics.set_ghost_projection does too, whichever comes first (off by 3.4 to 9 times). A body at rest is accepted.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_moving_body_domain_walls.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError as e:
    print(f"SKIP: {e}")
    sys.exit(77)
COMM, RANK = None, 0
if hasattr(pf, "mpi_block"):
    try:
        from mpi4py import MPI

        COMM = MPI.COMM_WORLD
        RANK = COMM.Get_rank()
    except ImportError:
        pass
N, RADIUS, MU, U = 24, 4.2, 0.084, 0.1
FREE = (11.3, 12.4, 12.2)
FACES = ("-x", "+x", "-y", "+y", "-z", "+z")
UNIT = 6 * np.pi * MU * RADIUS * U
OK = True


def check(name, value, bar):
    global OK
    good = bool(value <= bar)
    OK &= good
    if RANK == 0:
        print(f"{name:52s} {value:.1e} (bar {bar:.0e})  {'ok' if good else 'FAIL'}", flush=True)


def on_all_ranks(name, refusal):
    fails = 0 if refusal else 1
    check(f"{name}: not refused on a rank", fails if COMM is None else COMM.allreduce(fails), 0)


def box(solver, walls):
    shape, extent = (N,) * 3, (float(N),) * 3
    if COMM is None:
        s = solver(shape, extent=extent)
    else:
        local = tuple(int(k) for k in pf.mpi_block(*shape)[1])
        s = solver(local, extent=extent, global_cells=shape)
        s.init_mpi(*shape)
    s.set_rho(1.0)
    s.set_mu(MU)
    s.set_dt(1.0)
    s.set_advection(False)
    for f in FACES if walls else ():
        s.set_domain_bc(f, "wall", (0.0, 0.0, 0.0))
    s.set_pressure_pcg(True, 300, 1e-11)
    return s


def sphere(center, velocity=(0.0,) * 6):
    """The arguments of set_scene; `velocity`: linear and angular, as part of the scene."""
    node_real, inst_real = np.zeros(16), np.zeros(17)
    node_real[0] = RADIUS
    node_real[14] = node_real[15] = inst_real[6] = inst_real[7] = 1.0
    inst_real[:3] = center
    inst_real[8:14] = velocity
    return np.array([1, -1, -1], dtype=np.int32), node_real, np.array([0, -1], dtype=np.int32), inst_real


def march(center, motion, walls=True):
    s = box(pf.Solver, walls)
    s.set_scene(*sphere(center), periodic=not walls)
    s.set_instance_motion(0, motion, (0.0, 0.0, 0.0))
    s.set_solid_from_scene(cutcell_pressure=True)
    for _ in range(20):
        s.step()
    return s


def flux_z(s):
    """Volume flux through every plane of faces normal to z, in U x (cross section)."""
    w = np.asarray(s.get_w())
    q = np.zeros(N)
    oz = 0 if COMM is None else int(pf.mpi_block(N, N, N)[0][2])
    q[oz:oz + w.shape[2]] = w.sum((0, 1))
    return (q if COMM is None else COMM.allreduce(q)) / (U * N * N)


def traction(s):
    return np.asarray(s.diagnostics.hydro_force_torque_traction())[:, 0] / UNIT


def refused(call):
    try:
        call()
    except ValueError as e:
        return "Use Solver" in str(e)
    return False


def collocated_refuses(scheme):
    """Moving or spinning, by set_instance_motion or in the scene; then the body at rest runs as if nobody had asked."""
    runs = []
    for ask in (False, True):
        s = box(pf.SolverColocated, walls=False)
        if scheme:
            s.set_collocated_scheme(scheme)
        s.set_body_force((1e-3, 0.0, 0.0))
        s.set_scene(*sphere(FREE), periodic=True)
        if ask:
            for motion in ((0, 0, 0, 0, 0, 1e-9), (-U, 0, 0, 0, 0, 0)):
                if not refused(lambda m=motion: s.set_instance_motion(0, m[:3], m[3:])):
                    return False
                if not refused(lambda m=motion: s.set_scene(*sphere((9.0, 9.0, 9.0), m), periodic=True)):
                    return False
        s.set_instance_motion(0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        s.set_solid_from_scene(cutcell_pressure=True)
        for _ in range(2):
            s.step()
        runs.append(np.stack([np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)]))
    return not s.has_moving_instance() and np.abs(runs[0]).max() > 0 and np.array_equal(*runs)


def ghost_projection_refuses():
    """Solver with diagnostics.set_ghost_projection: motion refused in either order; what was set before stays in force."""
    turn = (0.0, 0.0, 1e-9)
    s = box(pf.Solver, walls=False)
    s.diagnostics.set_ghost_projection(True)
    s.set_scene(*sphere(FREE), periodic=True)
    good = refused(lambda: s.set_instance_motion(0, (0.0, 0.0, -U), (0.0, 0.0, 0.0)))
    good &= refused(lambda: s.set_instance_motion(0, (0.0, 0.0, 0.0), turn))
    good &= refused(lambda: s.set_scene(*sphere(FREE, (0.0, 0.0, -U, 0.0, 0.0, 0.0)), periodic=True))
    s.set_instance_motion(0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    s.set_solid_from_scene(cutcell_pressure=True)
    s.step()
    good &= not s.has_moving_instance()
    runs = []
    for way in ("not asked", "motion", "scene"):
        s = box(pf.Solver, walls=False)
        s.set_scene(*sphere(FREE, (0.0, 0.0, -U if way == "scene" else 0.0, 0.0, 0.0, 0.0)), periodic=True)
        if way != "scene":
            s.set_instance_motion(0, (0.0, 0.0, -U), (0.0, 0.0, 0.0))
        good &= way == "not asked" or refused(lambda s=s: s.diagnostics.set_ghost_projection(True))
        s.set_solid_from_scene(cutcell_pressure=True)
        s.step()
        runs.append(np.stack([np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)]))
    return good and all(np.array_equal(runs[0], r) for r in runs[1:])


def main():
    clear = [k for k in range(N) if abs(k - FREE[2]) > RADIUS + 1]
    down = (0.0, 0.0, -U)
    s = march(FREE, down)
    check("flux clear of the sphere", np.abs(flux_z(s)[clear]).max(), 1e-8)
    area = [np.asarray(x.diagnostics.wall_area_probe()) for x in (s, march(FREE, down, walls=False))]
    check("area against the periodic box", np.abs(area[0] / area[1] - 1).max(), 1e-12)
    _, _, pressure, viscous = traction(s)
    check("traction, pressure part against 1.290", abs(pressure[2] / 1.290 - 1), 0.02)
    check("traction, viscous part against 1.015", abs(viscous[2] / 1.015 - 1), 0.02)
    along = (U, 0.0, 0.0)
    low, high = march((11.3, 12.4, 3.6), along), march((11.3, 12.4, N - 3.6), along)
    check("cut by a wall: divergence", max(low.max_open_divergence(), high.max_open_divergence()), 1e-10)
    mirrored = traction(high)[0] * (1, 1, -1)
    check("cut by a wall: force against the mirror image", np.abs(traction(low)[0] - mirrored).max(), 1e-8)
    for scheme in ("", "ghost", "gauge-exact", "plain", "embed"):
        on_all_ranks(f"collocated, scheme '{scheme or 'default'}'", collocated_refuses(scheme))
    on_all_ranks("Solver, set_ghost_projection", ghost_projection_refuses())
    if RANK == 0:
        print("PASS" if OK else "FAIL")
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())

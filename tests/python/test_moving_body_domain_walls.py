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
  has the mirrored traction, 1e-8 (the low and the high face take different paths in the code);
- collocated solver: the flux and the area.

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


def march(center, motion, walls=True, solver=pf.Solver):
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
    node_real, inst_real = np.zeros(16), np.zeros(17)
    node_real[0] = RADIUS
    node_real[14] = node_real[15] = inst_real[6] = inst_real[7] = 1.0
    inst_real[:3] = center
    s.set_scene(np.array([1, -1, -1], dtype=np.int32), node_real, np.array([0, -1], dtype=np.int32),
                inst_real, periodic=not walls)
    s.set_instance_motion(0, motion, (0.0, 0.0, 0.0))
    s.set_solid_from_scene(cutcell_pressure=True)
    s.set_pressure_pcg(True, 300, 1e-11)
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


def main():
    clear = [k for k in range(N) if abs(k - FREE[2]) > RADIUS + 1]
    down = (0.0, 0.0, -U)
    for name, solver in (("staggered", pf.Solver), ("collocated", pf.SolverColocated)):
        s = march(FREE, down, solver=solver)
        # a collocated cell velocity carries the wall-near O(h) divergence of the approximate projection
        check(f"{name}: flux clear of the sphere", np.abs(flux_z(s)[clear]).max(),
              1e-8 if solver is pf.Solver else 1e-2)
        area = [np.asarray(x.diagnostics.wall_area_probe())
                for x in (s, march(FREE, down, walls=False, solver=solver))]
        check(f"{name}: area against the periodic box", np.abs(area[0] / area[1] - 1).max(), 1e-12)
        if solver is pf.Solver:
            _, _, pressure, viscous = traction(s)
            check("traction, pressure part against 1.290", abs(pressure[2] / 1.290 - 1), 0.02)
            check("traction, viscous part against 1.015", abs(viscous[2] / 1.015 - 1), 0.02)
    along = (U, 0.0, 0.0)
    low, high = march((11.3, 12.4, 3.6), along), march((11.3, 12.4, N - 3.6), along)
    check("cut by a wall: divergence", max(low.max_open_divergence(), high.max_open_divergence()), 1e-10)
    mirrored = traction(high)[0] * (1, 1, -1)
    check("cut by a wall: force against the mirror image", np.abs(traction(low)[0] - mirrored).max(), 1e-8)
    if RANK == 0:
        print("PASS" if OK else "FAIL")
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())

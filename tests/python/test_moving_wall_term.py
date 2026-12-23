#!/usr/bin/env python
"""The moving-wall term of the momentum right-hand side belongs to the operator of the same iteration.

The wall velocity of a moving body enters the right-hand side of a cut row times the coefficients of its cut
links. With implicit advection these coefficients contain the upwind part, which changes every Picard
iteration. The right-hand side used to be built before the operator: its wall term was one iteration old, and
had no upwind part at all in the first step after refresh_wall_velocity(), rebuild_geometry() or a rebalance.
A driver that rebuilds the geometry every step (a resolved moving particle) kept that error: 2.7e-2 of max|u|.

Each case runs plain and with a rebuild that changes nothing: the wall velocity refreshed before every step,
the geometry rebuilt before every step, and one rebalance (np 1: onto the same block; np 2: the cut moves).
Cases: a spinning sphere in an open box, a sphere with a translation velocity between walls, a spinning sphere
in a periodic box with implicit advection, and the first one with 2 outer iterations.
Bars: bitwise; the np 2 rebalance 1e-10 of max|u| (the reductions of the pressure solve depend on the blocks).
No np 2 rebalance with 2 outer iterations: there the blocks change the result also for a fixed body and without
a rebalance (np 1 against np 2: 1e-3 of max|u|; a separate defect).
Also required: the wall velocity matters, and the blocks moved.

Two absolute checks, which a term that is wrong in both runs cannot pass:
- fluid and sphere move together, so u = U is the exact solution, for three right-hand sides (constant density,
  with a cell force field, with variable viscosity), wall velocity set once and refreshed: 1e-12 of max|U|;
- a density field written before every step, fixed sphere: density and sphere shifted along the periodic axis
  give the shifted flow, 1e-8 of max|u|. The right-hand side used to read the density ghosts of the last step.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_moving_wall_term.py
Exit 0 pass, 1 fail, 77 skipped (no module, or more than 2 ranks).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError as e:
    print(f"SKIP: {e}")
    sys.exit(77)
COMM, NP, RANK = None, 1, 0
if hasattr(pf, "mpi_block"):
    try:
        from mpi4py import MPI

        COMM = MPI.COMM_WORLD
        NP, RANK = COMM.Get_size(), COMM.Get_rank()
    except ImportError:
        pass
if NP > 2:
    print("SKIP: 1 or 2 ranks")
    sys.exit(77)
SHAPE, STEPS = (32, 16, 16), 12
H = 1.0  # a rebalance with a cell size other than 1 divides the signed distance by it (a separate defect)
RADIUS, CENTER, U = 4.2, (13.3, 7.7, 8.2), 0.3
MU = U * 2 * RADIUS / 20.0                      # Re = 20 on the diameter, rho = 1
SPIN = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.3 * U / (RADIUS * H)))
SHIFT = ((0.3 * U, 0.1 * U, 0.0), (0.0, 0.0, 0.0))
CASES = {"spinning, open box": dict(box="open", motion=SPIN),
         "translating, between walls": dict(box="walls", motion=SHIFT),
         "spinning, periodic, implicit": dict(box="periodic", motion=SPIN),
         "spinning, open, 2 outer it.": dict(box="open", motion=SPIN, outer=2)}


def make(box, motion, outer=1):
    extent = tuple(n * H for n in SHAPE)
    if COMM is None:
        s = pf.Solver(SHAPE, extent=extent)
    else:
        _, local = (tuple(int(k) for k in b) for b in pf.mpi_block(*SHAPE))
        s = pf.Solver(local, extent=extent, global_cells=SHAPE)
        s.init_mpi(*SHAPE)
    s.set_rho(1.0)
    s.set_mu(MU)
    s.set_dt(0.3 * H / U)
    if box == "open":
        s.set_domain_bc("-x", "inflow", (U, 0, 0))
        s.set_domain_bc("+x", "outflow", (0.0, 0, 0))
    if box == "walls":
        for f in ("-z", "+z"):
            s.set_domain_bc(f, "wall", (0.0, 0, 0))
    if box != "walls":
        s.set_body_force((0.0 if box == "open" else U / (30 * H / U), 0, 0))
    s.set_implicit_advection(True)
    node_int = np.array([1, -1, -1], dtype=np.int32)
    node_real, inst_real = np.zeros(16), np.zeros(17)
    node_real[0] = RADIUS * H
    node_real[14] = node_real[15] = inst_real[6] = inst_real[7] = 1.0
    inst_real[:3] = np.array(CENTER) * H
    s.set_scene(node_int, node_real, np.array([0, -1], dtype=np.int32), inst_real, periodic=box == "periodic")
    if motion:
        s.set_instance_motion(0, *motion)
    s.set_solid_from_scene(cutcell_pressure=True)
    s.set_pressure_pcg(True, 300, 1e-12)
    s.diagnostics.set_outer_iterations(outer)
    return s


def velocity(s):
    """The whole field on every rank: with two ranks the blocks are layers in x, in rank order."""
    parts = [np.asarray(a()).copy() for a in (s.get_u, s.get_v, s.get_w)]
    return np.stack(parts if NP == 1 else [np.concatenate(COMM.allgather(p), axis=0) for p in parts])


def rebalance(s):
    w = np.ones(SHAPE)
    if NP == 2:
        w[:12] = 5.0 / 3.0                      # 12 x 5/3 = 20 x 1: the cut moves from x = 16 to 12
    s.diagnostics.rebalance_by_weights(w.ravel(order="F"))


def run(every=None, once=None, **case):
    s = make(**case)
    for k in range(STEPS):
        if every:
            every(s)
        if once and k == 5:
            once(s)
        s.step()
    planes = [SHAPE[0]] if NP == 1 else COMM.allgather(np.asarray(s.get_u()).shape[0])
    return velocity(s), planes


def block():
    """The slices of this rank's block in the global arrays."""
    if NP == 1:
        return tuple(slice(0, n) for n in SHAPE)
    origin, cells = (tuple(int(k) for k in b) for b in pf.mpi_block(*SHAPE))
    return tuple(slice(o, o + n) for o, n in zip(origin, cells))


def local(a):
    return np.asfortranarray(a[block()])


GRID = np.stack(np.meshgrid(*[np.arange(n) + 0.5 for n in SHAPE], indexing="ij"))


def distance(center, component=None):
    """Signed distance to the periodic sphere, at the cell centers or at the faces of a component."""
    d = [GRID[i] - (0.5 if i == component else 0.0) - center[i] for i in range(3)]
    d = [q - n * np.round(q / n) for q, n in zip(d, SHAPE)]
    return np.sqrt(sum(q * q for q in d)) - RADIUS


def moving_together(variant, refresh):
    """Largest |u - U| in the fluid over all steps, relative to max|U|: sphere and fluid both move with U."""
    vel = (0.3, 0.1, -0.05)
    s = make(box="periodic", motion=(vel, (0.0, 0.0, 0.0)))
    s.set_body_force((0.0, 0.0, 0.0))
    if variant == "force field":
        s.enable_cell_force()
        s.set_field("force_x", local(np.zeros(SHAPE)))
    if variant == "variable viscosity":
        s.add_scalar("T", 0.01)
        s.set_field("T", local(1 + np.sin(2 * np.pi * GRID[0] / SHAPE[0])))
        s.set_property_model("mu", "linear", "T", [MU, 0.4 * MU])
    for c, v in enumerate(vel):
        s.set_velocity(c, local(np.full(SHAPE, v)))
    fluid = np.stack([distance(CENTER, c) > 1e-9 for c in range(3)])
    worst = 0.0
    for _ in range(STEPS):
        if refresh:
            s.refresh_wall_velocity()
        s.step()
        d = np.abs(velocity(s) - np.array(vel)[:, None, None, None])
        worst = max(worst, float(d[fluid].max()) / max(map(abs, vel)))
    return worst


def density_written(shift):
    """The flow around a fixed sphere with a moving density wave written before every step."""
    s = make(box="periodic", motion=None)
    s.set_solid(local(distance((CENTER[0] + shift, *CENTER[1:]))), cutcell_pressure=True)
    s.diagnostics.set_density_mode("variable")
    for k in range(6):
        wave = np.sin(2 * np.pi * (GRID[0] - shift - 0.4 * k) / SHAPE[0])
        s.set_field("rho", local(2 + wave * (1 + 0.3 * np.cos(2 * np.pi * GRID[1] / SHAPE[1]))))
        s.step()
    return velocity(s)


def absolute():
    ok = True
    for variant in ("constant density", "force field", "variable viscosity"):
        once, each = moving_together(variant, False), moving_together(variant, True)
        good = max(once, each) <= 1e-12
        ok &= good
        if RANK == 0:
            print(f"np {NP} moving together, {variant:18s} off by {once:.1e}  refreshed {each:.1e}  "
                  f"{'ok' if good else 'FAIL'}", flush=True)
    a = density_written(0)  # 10 cells: not a multiple of the block, so np 2 sees the ghosts too
    d = np.max(np.abs(np.roll(a, 10, axis=1) - density_written(10))) / np.max(np.abs(a))
    good = d <= 1e-8
    if RANK == 0:
        print(f"np {NP} density written every step, shifted by 10 cells: {d:.1e}  "
              f"{'ok' if good else 'FAIL'}", flush=True)
    return ok and good


def main():
    ok = absolute()
    for name, case in CASES.items():
        plain, _ = run(**case)
        scale = np.max(np.abs(plain))
        still, _ = run(**{**case, "motion": None})
        effect = np.max(np.abs(plain - still)) / scale
        good = effect > 1e-2 and np.isfinite(scale)
        line = f"np {NP} {name:29s} wall velocity matters {effect:.1e}"
        acts = {"refreshed": dict(every=lambda s: s.refresh_wall_velocity()),
                "rebuilt": dict(every=lambda s: s.rebuild_geometry())}
        if COMM is not None and (NP == 1 or case.get("outer", 1) == 1):
            acts["rebalanced"] = dict(once=rebalance)
        for act, how in acts.items():
            a, planes = run(**how, **case)
            d = np.max(np.abs(a - plain)) / scale
            moved = act == "rebalanced" and NP == 2
            good &= d <= (1e-10 if moved else 0.0) and (not moved or planes == [12, 20])
            line += f"  {act} {d:.1e}" + (f" {planes}" if moved else "")
        ok &= good
        if RANK == 0:
            print(f"{line}  {'ok' if good else 'FAIL'}", flush=True)
    if RANK == 0:
        print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

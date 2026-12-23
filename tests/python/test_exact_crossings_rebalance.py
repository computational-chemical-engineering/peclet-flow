#!/usr/bin/env python
"""A rebalance keeps the exact wall crossings of a scene (mpirun -np 2 and 3).

set_exact_crossings_from_scene stores the wall distances per block. A rebalance used to drop them, without a
message, on every rank whose cell count changed, and to keep the values of the OLD block on a rank whose
cell count stayed the same: 3.6e-2 of max|u| at np 2, 7.3e-2 at np 3. They are now evaluated again on the
new block, on all ranks.

16 x 16 x 48, three spheres, 5 steps, a rebalance, 20 steps, against the same run without the rebalance.
np 2 moves the cut from z = 24 to 16; np 3 from (16, 32) to (12, 28), so the middle rank keeps 16 planes.
No sphere has a wall crossing on a grid segment that joins two blocks: there the overlay reads the wrong
crossing also without a rebalance (open, a separate defect).
Bar: 1e-12 of max|u| (round-off: the reductions of the pressure solve depend on the blocks). Also required:
the blocks moved as said, and the sampled distance gives another velocity (the crossings matter).

Crossings given by the caller (set_exact_crossings, before init_mpi) cannot be evaluated again: they are
dropped on ALL ranks when any block moves. np 3 moves only the cut z = 32 to 28, so rank 0 keeps its block; it
used to keep its crossings alone. Right after the geometry, bitwise the run without crossings.

Run: OMP_NUM_THREADS=1 PYTHONPATH=<build> mpirun -np 3 python tests/python/test_exact_crossings_rebalance.py
Exit 0 pass, 1 fail, 77 skipped (no module, no MPI support, or not 2 or 3 ranks).
"""
import sys

import numpy as np

try:
    from mpi4py import MPI

    import peclet.flow as pf
except ImportError as e:
    print(f"SKIP: {e}")
    sys.exit(77)

COMM = MPI.COMM_WORLD
NP, RANK = COMM.Get_size(), COMM.Get_rank()
if NP not in (2, 3) or not hasattr(pf, "mpi_block"):
    print("SKIP: needs an MPI module and 2 or 3 ranks")
    sys.exit(77)
SHAPE, BAR = (16, 16, 48), 1e-12
CENTERS = {2: (7.6, 23.4, 39.7), 3: (6.0, 22.0, 40.0)}[NP]  # no wall crossing on a segment across a cut
# New planes per rank and their weight, which makes the blocks equally heavy.
LAYERS = {2: ((16, 3.0), (32, 1.5)), 3: ((12, 4.0), (16, 3.0), (20, 2.4))}[NP]
ONE_CUT = ((16, 3.0), (12, 4.0), (20, 2.4))  # np 3: rank 0 keeps its block


def make(spin, force, exact=True, given=None):
    _, local = (tuple(int(k) for k in b) for b in pf.mpi_block(*SHAPE))
    s = pf.Solver(*local)
    if given is not None:  # the same fraction on every segment that crosses a wall
        s.diagnostics.set_exact_crossings(np.full(9 * int(np.prod(local)), given))
    s.init_mpi(*SHAPE)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(2.0)
    s.set_advection(False)
    node_int = np.array([1, -1, -1], dtype=np.int32)
    node_real = np.zeros(16)
    node_real[0] = 4.3  # radius
    node_real[14] = node_real[15] = 1.0
    inst_real = np.zeros(17 * 3)
    for k, z in enumerate(CENTERS):
        inst_real[17 * k:17 * k + 3] = 7.6, 7.7, z
        inst_real[17 * k + 6] = inst_real[17 * k + 7] = 1.0
    s.set_scene(node_int, node_real, np.array([0, -1] * 3, dtype=np.int32), inst_real, periodic=True)
    if spin:
        for k, z in enumerate(CENTERS):
            s.set_instance_motion(k, ang_vel=[0, 0, spin * (k + 1)], center=[7.6, 7.7, z])
    if exact:
        s.diagnostics.set_exact_crossings_from_scene()
    s.set_solid_from_scene(cutcell_pressure=True)
    s.set_body_force((force, 0, 0))
    s.diagnostics.set_velocity_solver("gauss_seidel")
    s.set_pressure_pcg(True, 300, 1e-10)
    return s


def steps(s, n):
    for _ in range(n):
        s.step()


def velocity(s):
    """The whole field on every rank: the blocks are layers in z, in rank order."""
    return [np.concatenate(COMM.allgather(np.asarray(a())), axis=2) for a in (s.get_u, s.get_v, s.get_w)]


def run(move, before=5, **args):
    s = make(**args)
    steps(s, before)
    if move:
        w = np.concatenate([np.full((16, 16, n), v) for n, v in move], axis=2)
        s.diagnostics.rebalance_by_weights(w.ravel(order="F"))
    planes = COMM.allgather(np.asarray(s.get_u()).shape[2])
    steps(s, 20)
    return velocity(s), planes


def given_by_the_caller():
    args = dict(spin=0.0, force=1e-3, exact=False)
    (a, planes), (r, _), (kept, _) = (run(m, before=0, given=g, **args)
                                      for m, g in ((ONE_CUT, 0.5), (ONE_CUT, None), (None, 0.5)))
    scale = max(np.max(np.abs(x)) for x in r)
    d, effect = (max(np.max(np.abs(x - y)) for x, y in zip(q, r, strict=True)) / scale for q in (a, kept))
    good = d == 0.0 and effect > 1e-3 and planes == [n for n, _ in ONE_CUT]
    if RANK == 0:
        print(f"np {NP} given by the caller          max rel dU {d:.1e} (bitwise)  planes after the move {planes}  "
              f"crossings matter {effect:.1e}  {'ok' if good else 'FAIL'}", flush=True)
    return good


def main():
    ok = NP != 3 or given_by_the_caller()
    for name, args in (("fixed spheres, body force", dict(spin=0.0, force=1e-3)),
                       ("spinning spheres", dict(spin=0.05, force=0.0))):
        (a, planes), (r, _), (sampled, _) = run(LAYERS, **args), run(None, **args), run(None, exact=False, **args)
        scale = max(np.max(np.abs(x)) for x in r)
        d, effect = (max(np.max(np.abs(x - y)) for x, y in zip(q, r, strict=True)) / scale for q in (a, sampled))
        good = d <= BAR and effect > 1e-3 and planes == [n for n, _ in LAYERS]
        ok &= good
        if RANK == 0:
            print(f"np {NP} {name:28s} max rel dU {d:.1e} (<= {BAR:.0e})  planes after the move {planes}  "
                  f"crossings matter {effect:.1e}  {'ok' if good else 'FAIL'}", flush=True)
    if RANK == 0:
        print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

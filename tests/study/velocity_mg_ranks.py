#!/usr/bin/env python
"""Velocity multigrid with set_velocity_mg_coarse on several MPI ranks against one rank.

    PYTHONPATH=<build with MPI> mpirun -np NP python tests/study/velocity_mg_ranks.py --ref DIR [g6 uneven few]

Gate G6 of doc/velocity_mg_sw_design.md section 8, for both operators: cut-cell rows, and staircase with
recombined cycles. np 1 writes its results to DIR, more ranks compare with them. Exit code 1 for a miss.
  g6      sphere 0.52 and bed 0.60, beta 100 and 1e4, from rest and from a random field, N 64 and 128 (--n):
          levels and cycles of one rank, velocity within 1e-11 of max|u|
  few     as G6 asks for blocks that allow only three levels: sphere 0.216 in <= 21 cycles, bed 0.45 in
          <= 12 (the note gives the criterion for the cut-cell rows; the staircase is judged by it too).
          np 8: blocks of 20 and 44 cells on every axis (20 -> 10 -> 5). Fewer ranks cannot block all axes:
          max_levels=3 on even blocks
  uneven  no criterion of the note: blocks of 20 and 44 cells on the axes that are cut. These stop at three
          levels and the other axes go on. The solve must reach the tolerance; cycles are printed
Problem, start and measure as in velocity_mg_cut_cell.py (one component has a right-hand side).
"""
import argparse
import os
import sys

import numpy as np
from mpi4py import MPI
from velocity_mg_cut_cell import CAP, MODEL, TOL, geometry

from peclet import flow

COMM = MPI.COMM_WORLD
NP, RANK = COMM.Get_size(), COMM.Get_rank()
MODES = {"cut-cell": ("cut_cell", "recombined"), "staircase": ("staircase", "staircase, recombined")}


def solve(sdf, beta, start, coarse, max_levels=0, uneven=False):
    """-> levels, cycles, q, this rank's block (origin, size), its velocity"""
    N = len(sdf)
    origin, size = flow.mpi_block(N, N, N)
    s = flow.Solver(*size)
    s.init_mpi(N, N, N)
    s.set_rho(1.0)
    s.set_mu(1.0)
    s.set_dt(beta)
    s.set_body_force((1.0 if start == "zero" else 0.0, 0.0, 0.0))
    s.set_advection(False)

    def local(a):
        return np.asfortranarray(a[tuple(slice(o, o + n) for o, n in zip(origin, size, strict=True))])

    s.set_solid(local(sdf), cutcell_pressure=False)
    s.diagnostics.set_velocity_mg_coarse(coarse, max_levels=max_levels, recombine=True)
    s.set_velocity_multigrid(True, levels=3, vcycles=CAP)
    s.set_velocity_residual_tolerance(TOL)
    if uneven:  # equal weight on both sides of a cut at 20 of 64
        cut = 20 * N // 64
        w = np.where(np.arange(N) < cut, (N - cut) / cut, 1.0)
        f = [w if COMM.allreduce(size[a] < N, MPI.LOR) else np.ones(N) for a in range(3)]
        weights = f[0][:, None, None] * f[1][None, :, None] * f[2][None, None, :]
        s.diagnostics.rebalance_by_weights(weights.ravel(order="F"))
        size = np.asarray(s.get_u()).shape  # the origin is not needed below: start "zero" only
    if start == "random":
        u0 = np.asfortranarray(np.random.default_rng(1).uniform(-1, 1, (N, N, N)))
        u0[sdf + np.roll(sdf, 1, 0) <= 0] = 0.0
        s.set_velocity(0, local(u0))
    s.step()
    d = s.diagnostics
    if d.velocity_solver() != "multigrid":
        raise SystemExit("the velocity multigrid is not active")
    # the two components without a right-hand side stop after one cycle each
    return (d.velocity_multigrid_levels()[0], d.last_step_timers()["momentum_sweeps"] - 2,
            d.last_momentum_residual(), (origin, size), np.asarray(s.get_u()).copy())


def everywhere(value):
    return len(set(COMM.allgather(value))) == 1


def say(*text):
    if RANK == 0:
        print(*text, flush=True)


def model_cycles(variant, name, N, beta, start):
    for v, g, n, _, b, s, _, cycles, _ in MODEL["recombination"]["cases64"]:
        if (v, g, n, b, s) == (variant, name, N, beta, start):
            return cycles
    return None


def g6(ref, sizes):
    missed = 0
    for N in sizes:
        for name in ("sphere0.52", "bed0.60"):
            sdf = geometry(name, N)
            for mode, (coarse, variant) in MODES.items():
                for beta in (100, 1e4):
                    for start in ("zero", "random"):
                        levels, cycles, q, (o, n), u = solve(sdf, beta, start, coarse)
                        path = os.path.join(ref, f"{name}_{N}_{coarse}_{beta:g}_{start}.npz")
                        label = f"G6 np {NP} N {N:<3d} {name:10s} {mode:9s} beta {beta:<6g} {start:6s}"
                        if NP == 1:
                            np.savez(path, u=u, levels=levels, cycles=cycles)
                            say(f"{label} levels {levels} cycles {cycles:2d} (model "
                                f"{model_cycles(variant, name, N, beta, start)}) q {q:.1e} | reference")
                            continue
                        one = np.load(path)
                        block = one["u"][tuple(slice(a, a + b) for a, b in zip(o, n, strict=True))]
                        difference = COMM.allreduce(float(abs(u - block).max()), MPI.MAX) / abs(one["u"]).max()
                        ok = (everywhere((levels, cycles)) and q <= TOL and levels == one["levels"]
                              and cycles == one["cycles"] and difference <= 1e-11)
                        missed += not ok
                        say(f"{label} levels {levels} ({one['levels']}) cycles {cycles:2d} ({one['cycles']}) "
                            f"q {q:.1e} velocity {difference:.1e} <= 1e-11: {'PASS' if ok else 'MISS'}")
    return missed


def few(ref, sizes):
    missed = 0
    for name, most in (("sphere0.216", 21), ("bed0.45", 12)):
        sdf = geometry(name, 64)
        for mode, (coarse, _) in MODES.items():
            levels, cycles, q, (_, n), _ = solve(sdf, 1e4, "zero", coarse, 0 if NP == 8 else 3, NP == 8)
            ok = everywhere((levels, cycles)) and levels == 3 and cycles <= most and q <= TOL
            missed += not ok
            say(f"G6 few levels np {NP} {name:11s} {mode:9s} blocks {COMM.allgather(tuple(n))} "
                f"{'' if NP == 8 else 'max_levels=3 '}levels {levels} cycles {cycles} <= {most} q {q:.1e}: "
                f"{'PASS' if ok else 'MISS'}")
    return missed


def uneven(ref, sizes):
    missed = 0
    for name in ("sphere0.216", "sphere0.52", "bed0.45", "bed0.60"):
        sdf = geometry(name, 64)
        for mode, (coarse, _) in MODES.items():
            levels, cycles, q, (_, n), _ = solve(sdf, 1e4, "zero", coarse, uneven=True)
            ok = everywhere((levels, cycles)) and q <= TOL
            missed += not ok
            say(f"uneven np {NP} {name:11s} {mode:9s} blocks {sorted(set(COMM.allgather(tuple(n))))} levels {levels} "
                f"cycles {cycles} q {q:.1e}: {'ok' if ok else 'MISS'}")
    return missed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="*", default=["g6"], choices=["g6", "few", "uneven"])
    ap.add_argument("--ref", required=True, help="directory of the np 1 results")
    ap.add_argument("--n", type=int, action="append", help="N of g6 (default 64 and 128)")
    a = ap.parse_args()
    os.makedirs(a.ref, exist_ok=True)
    missed = sum({"g6": g6, "few": few, "uneven": uneven}[p](a.ref, a.n or [64, 128]) for p in a.parts)
    say(f"{missed} missed")
    COMM.Barrier()
    sys.exit(missed > 0)


if __name__ == "__main__":
    main()

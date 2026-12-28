#!/usr/bin/env python
"""set_velocity_mg_coarse("cut_cell") between domain walls, on stretched cells and with implicit advection.

    PYTHONPATH=<build with MPI> mpirun -np NP python tests/study/velocity_mg_settings.py --ref DIR
        [walls faces stretched advection solution]

Gates G10 and G13 of doc/velocity_mg_sw_design.md section 8. np 1 judges the number of cycles and writes its
results to DIR; more ranks must give the same levels and cycles and the velocity within 1e-11 of max|u|.
Exit code 1 for a miss.
  walls      G10: sphere 0.216 and bed 0.45 between two walls, x component, walls normal to x and to y, beta 640
             and 1e4, from rest and from a random field: cycles within 1 of the model (recombination.walls)
  faces      no criterion of the note beyond the tolerance: inflow and outflow, free-slip, walls on all axes
  stretched  G13: sphere 0.216 with h_z = 2 h_x and h_z = h_x/2, beta 1e4 on the smallest spacing, <= 20 cycles
  advection  G10: implicit first-order advection at cell Reynolds numbers 1 and 10, periodic and between walls,
             <= 20 cycles per component. The advecting field is the Stokes flow of the case, scaled
  solution   np 1: each setting at N 32 against Gauss-Seidel, both to 1e-12: velocity within 1e-10
Problem, start and measure as in velocity_mg_cut_cell.py.
"""
import argparse
import os
import sys

import numpy as np
from mpi4py import MPI
from peclet import flow
from velocity_mg_cut_cell import CAP, MODEL, TOL, geometry

COMM = MPI.COMM_WORLD
NP, RANK = COMM.Get_size(), COMM.Get_rank()
WALL, INFLOW, OUTFLOW, SLIP = ("wall",), ("inflow", (1.0, 0.0, 0.0)), ("outflow",), ("slip",)


def say(*text):
    if RANK == 0:
        print(*text, flush=True)


class Problem:
    """One momentum solve on this rank's block. `faces`: {face: (type[, velocity])}; `h`: cell sizes."""

    def __init__(self, sdf, beta, faces=(), h=None, force=(1.0, 0.0, 0.0), implicit=False, tol=TOL):
        self.origin, self.size = flow.mpi_block(*sdf.shape)
        if h is None:
            s = flow.Solver(*self.size)
        else:
            s = flow.Solver(cells=self.size, extent=tuple(n * d for n, d in zip(sdf.shape, h, strict=True)))
        self.s = s
        s.init_mpi(*sdf.shape)
        s.set_rho(1.0)
        s.set_mu(1.0)
        s.set_dt(beta)
        s.set_body_force(force)
        s.set_advection(implicit)
        s.set_implicit_advection(implicit)
        for face, bc in dict(faces).items():
            s.set_domain_bc(face, *bc)
        s.set_solid(self.local(sdf), cutcell_pressure=False)
        s.diagnostics.set_velocity_mg_coarse("cut_cell")
        s.set_velocity_multigrid(True, levels=3, vcycles=CAP)
        s.set_velocity_residual_tolerance(tol)

    def local(self, a):
        return np.asfortranarray(a[tuple(slice(o, o + n) for o, n in zip(self.origin, self.size, strict=True))])

    def velocity(self):
        return np.stack([np.asarray(f()) for f in (self.s.get_u, self.s.get_v, self.s.get_w)])

    def solve(self, start=None):
        """From `start` (3 local fields; default rest) -> levels, sum of the cycles of the components, q"""
        for c in range(3):
            self.s.set_velocity(c, np.asfortranarray(start[c]) if start is not None else np.zeros(self.size, order="F"))
        self.s.step()
        d = self.s.diagnostics
        return max(d.velocity_multigrid_levels()), d.last_step_timers()["momentum_sweeps"], d.last_momentum_residual()


class Judge:
    """np 1: `ok` decides, and the case is stored. More ranks: equal to the stored case as well."""

    def __init__(self, ref):
        self.ref, self.missed = ref, 0

    def __call__(self, label, key, problem, result, ok, criterion):
        levels, cycles, q = result
        u, path, extra = problem.velocity(), os.path.join(self.ref, f"set_{key}.npz"), ""
        ok = bool(ok and q <= TOL and len(set(COMM.allgather(result[:2]))) == 1)
        if NP == 1:
            np.savez(path, u=u, levels=levels, cycles=cycles)
        else:
            one = np.load(path)
            block = np.stack([problem.local(c) for c in one["u"]])
            difference = COMM.allreduce(float(abs(u - block).max()), MPI.MAX) / abs(one["u"]).max()
            ok = ok and levels == one["levels"] and cycles == one["cycles"] and difference <= 1e-11
            extra = f" | np 1: {one['cycles']}, velocity {difference:.1e} <= 1e-11"
        self.missed += not ok
        say(f"{label} np {NP} levels {levels} cycles {cycles:3d} q {q:.1e} | {criterion}{extra}: {'PASS' if ok else 'MISS'}")


def random_start(problem, sdf):
    u0 = np.random.default_rng(1).uniform(-1, 1, sdf.shape)
    u0[sdf + np.roll(sdf, 1, 0) <= 0] = 0.0
    zero = np.zeros(problem.size)
    return [problem.local(u0), zero, zero]


def walls(judge):
    names = {"Fw0": "normal", "Fw1": "tangential"}
    for variant, name, N, levels, beta, start, _, want, _ in MODEL["recombination"]["walls"]:
        if variant not in names or name not in ("sphere0.216", "bed0.45"):
            continue
        axis, sdf, rest = int(variant[-1]), geometry(name, N), start == "zero"
        p = Problem(sdf, beta, {side + "xyz"[axis]: WALL for side in "-+"}, force=(float(rest), 0.0, 0.0))
        used, cycles, q = p.solve(None if rest else random_start(p, sdf))
        cycles -= 2  # the two components without a right-hand side stop after one cycle each
        judge(f"G10  {name:11s} walls {names[variant]:10s} beta {beta:<6g} {start:6s}", f"{variant}_{name}_{beta:g}_{start}",
              p, (used, cycles, q), abs(cycles - want) <= 1 and used == levels, f"{want} +- 1 on {levels} levels")


CHANNEL = {"-x": INFLOW, "+x": OUTFLOW}
FACES = {"inflow, outflow": CHANNEL,
         "inflow, outflow, walls": CHANNEL | {"-y": WALL, "+y": WALL},
         "inflow, outflow, slip": CHANNEL | {side + axis: SLIP for side in "-+" for axis in "yz"},
         "walls on all axes": {side + axis: WALL for side in "-+" for axis in "xyz"}}


def faces(judge):
    for name in ("sphere0.216", "bed0.45"):
        for label, bc in FACES.items():
            for beta in (640.0, 1e4):
                p = Problem(geometry(name, 64), beta, bc, force=(1.0, 0.5, 0.25))
                judge(f"faces {name:11s} {label:24s} beta {beta:<6g}", f"{label.replace(', ', '-')}_{name}_{beta:g}", p,
                      p.solve(), True, "converges; cycles of 3 components")


def stretched_sphere(N, h):
    """Sphere of solid fraction 0.216 in a cube of side N h_x, distance in the units of h."""
    side = N * h[0]
    x = [(np.arange(round(side / d)) + 0.5) * d - side / 2 for d in h]
    r = np.sqrt(x[0][:, None, None] ** 2 + x[1][None, :, None] ** 2 + x[2][None, None, :] ** 2)
    return np.asfortranarray(r - (3 * 0.216 / (4 * np.pi)) ** (1 / 3) * side)


CELLS = {"h_z = 2 h_x": (1.0, 1.0, 2.0), "h_z = h_x/2": (2.0, 2.0, 1.0)}


def stretched(judge):
    for label, h in CELLS.items():
        for comp in range(3):
            p = Problem(stretched_sphere(64, h), 1e4, h=h, force=tuple(float(a == comp) for a in range(3)))
            levels, cycles, q = p.solve()
            judge(f"G13  sphere0.216 {label} {'xyz'[comp]}", f"cells{h[2]:g}_{comp}", p, (levels, cycles - 2, q),
                  cycles - 2 <= 20, "<= 20 cycles")


def advected(sdf, beta, reynolds, bc, tol=TOL):
    """The solver with implicit advection and its start: the Stokes flow of the case with max|u| h/nu = reynolds."""
    force = (1.0, 0.5, 0.25)
    stokes = Problem(sdf, beta, bc, force=force)
    stokes.solve()
    u = stokes.velocity()
    scale = reynolds / COMM.allreduce(float(abs(u).max()), MPI.MAX)
    return Problem(sdf, beta, bc, force=tuple(f * scale for f in force), implicit=True, tol=tol), u * scale


def advection(judge):
    for name in ("sphere0.216", "bed0.45"):
        for where, bc in {"periodic": {}, "walls y": {"-y": WALL, "+y": WALL}}.items():
            for reynolds in (1.0, 10.0):
                for beta in (640.0, 1e4):
                    p, u = advected(geometry(name, 64), beta, reynolds, bc)
                    p.s.set_velocity_multigrid(True, levels=3, vcycles=20)  # so q <= TOL means <= 20 cycles each
                    judge(f"G10  {name:11s} advection Re_h {reynolds:<3g} {where:8s} beta {beta:<6g}",
                          f"adv_{name}_{where[:2]}_{reynolds:g}_{beta:g}", p, p.solve(u), True,
                          "each component <= 20 cycles (sum shown)")


def solution(judge):
    if NP > 1:
        return
    sdf, force = geometry("sphere0.216", 32), (1.0, 0.5, 0.25)
    cases = {label: (Problem(sdf, 100.0, bc, force=force, tol=1e-12), None) for label, bc in FACES.items()}
    cases |= {label: (Problem(stretched_sphere(32, h), 100.0, h=h, force=force, tol=1e-12), None)
              for label, h in CELLS.items() if "stretched" in judge.parts}
    if "advection" in judge.parts:
        cases |= {f"advection {r:g}": advected(sdf, 100.0, r, {}, 1e-12) for r in (1.0, 10.0)}
    for label, (p, start) in cases.items():
        result, d = p.solve(start), p.s.diagnostics
        u = p.velocity()
        d.set_velocity_solver("gauss_seidel")
        d.set_velocity_solver_params(200000)
        p.solve(start)
        gs = p.velocity()
        difference = float(abs(u - gs).max() / abs(gs).max())
        ok = result[2] <= 1e-12 and d.last_momentum_residual() <= 1e-11 and difference <= 1e-10
        judge.missed += not ok
        say(f"solution {label:24s} levels {result[0]} q {result[2]:.1e} | Gauss-Seidel {d.last_momentum_residual():.1e} "
            f"| difference {difference:.1e} <= 1e-10: {'PASS' if ok else 'MISS'}")


PARTS = {"walls": walls, "faces": faces, "stretched": stretched, "advection": advection, "solution": solution}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="*", default=list(PARTS))
    ap.add_argument("--ref", required=True, help="directory of the np 1 results")
    a = ap.parse_args()
    os.makedirs(a.ref, exist_ok=True)
    judge = Judge(a.ref)
    judge.parts = a.parts
    for part in a.parts:
        PARTS[part](judge)
    say(f"{judge.missed} missed")
    COMM.Barrier()
    sys.exit(judge.missed > 0)


if __name__ == "__main__":
    main()

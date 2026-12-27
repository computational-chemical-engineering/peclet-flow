#!/usr/bin/env python
"""Convergence rate of the velocity multigrid with cut-cell coarse levels, against the numpy model.

    PYTHONPATH=<build> python tests/study/velocity_mg_cut_cell.py [g1 g3 g11] [--json FILE]

Gates of doc/velocity_mg_sw_design.md section 8 (WO-1): g1 = the rates of the model for three and five
levels, with and without the clean-fluid mask; g3 = the sphere on five levels, where the staircase
diverges; g11 = one coarsening level without the mask at beta 20 and 40. Exit code 1 when a case misses.

The method is that of r3_case.py of the M3 study:
* Problem: the momentum equation of one time step, (rho/dt - mu L) u = rho/dt u_n + f, in cell units with
  rho = mu = 1, dt = beta, no advection, set_solid(..., cutcell_pressure=False): step() is the momentum
  solve and nothing else. Only the x component has a right-hand side.
* Start `zero`: u_n = 0, f = (1, 0, 0). Start `random`: u_n uniform in [-1, 1], f = 0.
* q_k = max|b - A u_k| / max(max|b|, max|A u_0|) after k cycles, from last_momentum_residual(). The
  solver returns the exit value only, so the solve is repeated from the same start with 1, 2, 3, ... cycles.
* K = the first k with q_k <= 1e-10 (cap 200); rate = (q_K / q_{K-5})^(1/5).
* The solver stops when the residual does not fall in a cycle. Such a case is not converged; it is
  repeated for 60 cycles without a stop test, and q_k comes from residual() below.
Spheres: one in a cubic box, solid fraction in the name. Beds: velocity_mg_beds.json.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

from peclet import flow

HERE = os.path.dirname(os.path.abspath(__file__))
TOL, CAP, BLIND = 1e-10, 200, 60
TINY = 1e-300  # a positive tolerance that is never met: all cycles run, with a residual at the end


def geometry(name, N):
    """Signed distance in cells at the cell centres, positive in the fluid."""
    if name.startswith("sphere"):
        x, r = np.array([[0.5, 0.5, 0.5]]), (3 * float(name[6:]) / (4 * np.pi)) ** (1 / 3)
    else:
        with open(os.path.join(HERE, "velocity_mg_beds.json")) as f:
            bed = json.load(f)[name]
        x, r = np.array(bed["centers"]), bed["radius"]
    g = (np.arange(N) + 0.5) / N
    points = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    distance = cKDTree(x, boxsize=1.0).query(points)[0].reshape(N, N, N)
    return np.asfortranarray((distance - r) * N)


def residual(sdf, u, u0, f, beta):
    """Row-scaled residual of the x-momentum equation, written independently of the solver."""
    s = 0.5 * (sdf + np.roll(sdf, 1, 0))
    solid = s <= 0
    Lu, D = np.zeros_like(u), np.full(u.shape, np.inf)
    for a in range(3):
        up, um, sp, sm = (np.roll(v, d, a) for v in (u, s) for d in (-1, 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            tp, tm = np.clip(s / (s - sp), 1e-4, 1), np.clip(s / (s - sm), 1e-4, 1)
        wp, wm = (sp < 0) & ~solid, (sm < 0) & ~solid
        Lu += np.select([wp & wm, wp, wm],
                        [-2 * u / (tp * tm), 2 * um / (1 + tp) - 2 * u / tp, 2 * up / (1 + tm) - 2 * u / tm],
                        up + um - 2 * u)
        D = np.minimum(D, np.select([wp & wm, wp, wm], [tp * tm, tp * (1 + tp), tm * (1 + tm)], np.inf))
    r = np.where(np.isinf(D), 1.0, D) * (f + (u0 - u) / beta + Lu)
    r[solid] = 0.0
    return r


class Case:
    def __init__(self, sdf, beta, start, coarse, levels, keep_mask=True):
        N = len(sdf)
        self.sdf, self.beta, self.levels = sdf, beta, levels
        s = self.s = flow.Solver(N, N, N)
        s.set_rho(1.0)
        s.set_mu(1.0)
        s.set_dt(beta)
        self.f = 1.0 if start == "zero" else 0.0
        s.set_body_force((self.f, 0.0, 0.0))
        s.set_advection(False)
        s.set_solid(sdf, cutcell_pressure=False)
        s.diagnostics.set_velocity_mg_coarse(coarse, max_levels=levels, keep_mask=keep_mask)
        self.u0 = np.zeros((N, N, N), order="F")
        if start == "random":
            self.u0[:] = np.random.default_rng(1).uniform(-1, 1, (N, N, N))
            self.u0[sdf + np.roll(sdf, 1, 0) <= 0] = 0.0

    def run(self, cycles, tol):
        """`cycles` V-cycles from the start -> (cycles used, q)."""
        s = self.s
        s.set_velocity_multigrid(True, levels=self.levels, vcycles=cycles)
        s.set_velocity_residual_tolerance(tol)
        s.set_velocity(0, self.u0)
        s.step()
        if s.diagnostics.velocity_solver() != "multigrid":
            raise SystemExit("the velocity multigrid is not active")
        # v and w have a zero right-hand side: with a tolerance each stops after one cycle
        used = s.diagnostics.last_step_timers()["momentum_sweeps"] - (2 if tol > 0 else 2 * cycles)
        return used, s.diagnostics.last_momentum_residual()

    def own_q(self):
        """q of the present field from residual()."""
        r0 = residual(self.sdf, self.u0, self.u0, self.f, self.beta)
        b = residual(self.sdf, 0 * self.u0, self.u0, self.f, self.beta)
        r = residual(self.sdf, np.asarray(self.s.get_u()), self.u0, self.f, self.beta)
        return float(abs(r).max() / max(abs(b).max(), abs(b - r0).max()))

    def measure(self):
        K, q = self.run(CAP, TOL)
        own = self.own_q()
        if q <= TOL:
            m = max(K - 5, 1)
            used, qm = self.run(m, TINY)
            if used != m:
                raise SystemExit("a history run stopped early")
            rate = (q / qm) ** (1 / (K - m))
            return dict(status="converged", cycles=K, rate=rate, q=q, q_own=own)
        qs = []
        for k in (BLIND - 5, BLIND):
            self.run(k, 0.0)
            qs.append(self.own_q())
        rate = (qs[1] / qs[0]) ** (1 / 5)
        status = "cap" if K == CAP else "diverged" if rate > 1 else "stopped"
        return dict(status=status, cycles=K, rate=rate, q=q, q_own=own)


def g1(run):
    with open(os.path.join(HERE, "velocity_mg_sw_model.json")) as f:
        model = {tuple(r[:2] + [r[3], r[5]]): r[6:8] for r in json.load(f)["wo1"]}
    for geometry_ in ("sphere0.216", "bed0.45"):
        for keep in (True, False):
            for levels in (3, 5):
                for start in ("zero", "random"):
                    key = ("mask kept" if keep else "mask dropped", geometry_, str(levels), start)
                    rate, cycles = model[key]
                    run("G1", geometry_, 1e4, start, "cut_cell", levels, keep,
                        f"rate {rate:.3f} +- 0.03 (model: {cycles} cycles)",
                        lambda r, want=rate: r["status"] == "converged" and abs(r["rate"] - want) <= 0.03)


def g3(run):
    run("G3", "sphere0.216", 1e4, "zero", "staircase", 5, True, "diverges (release: 1.19)",
        lambda r: r["status"] == "diverged")
    run("G3", "sphere0.216", 1e4, "zero", "cut_cell", 5, True, "1e-10 in <= 18 cycles",
        lambda r: r["status"] == "converged" and r["cycles"] <= 18)


def g11(run):
    for geometry_ in ("sphere0.5236", "sphere0.216"):
        for beta in (20, 40):
            for start in ("zero", "random"):
                run("G11", geometry_, beta, start, "cut_cell", 2, False, "converges, rate <= 0.75",
                    lambda r: r["status"] == "converged" and r["rate"] <= 0.75)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gates", nargs="*", default=["g1", "g3", "g11"])
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--json")
    a = ap.parse_args()
    sdf, rows = {}, []

    def run(gate, name, beta, start, coarse, levels, keep, criterion, accept):
        if name not in sdf:
            sdf[name] = geometry(name, a.n)
        r = Case(sdf[name], beta, start, coarse, levels, keep).measure()
        ok = bool(accept(r))
        rows.append(dict(gate=gate, geometry=name, N=a.n, beta=beta, start=start, coarse=coarse,
                         levels=levels, keep_mask=keep, criterion=criterion, passed=ok, **r))
        print(f"{gate:4s} {name:12s} beta {beta:<7g} {start:6s} {coarse:9s} levels {levels} "
              f"mask {'kept   ' if keep else 'dropped'} {r['status']:9s} cycles {r['cycles']:3d} "
              f"rate {r['rate']:.4f} q {r['q']:.1e} own {r['q_own']:.1e} | {criterion}: "
              f"{'PASS' if ok else 'MISS'}", flush=True)

    for gate in a.gates:
        dict(g1=g1, g3=g3, g11=g11)[gate](run)
    missed = sum(not r["passed"] for r in rows)
    print(f"{len(rows) - missed} of {len(rows)} cases pass")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)
    sys.exit(missed > 0)


if __name__ == "__main__":
    main()

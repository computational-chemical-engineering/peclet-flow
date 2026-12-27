#!/usr/bin/env python
"""Convergence rate of the velocity multigrid with cut-cell coarse levels, against the numpy model.

    PYTHONPATH=<build> python tests/study/velocity_mg_cut_cell.py [GATE ...] [--n N] [--json FILE]

Gates of doc/velocity_mg_sw_design.md section 8. Exit code 1 when a case misses.
Plain V-cycles (WO-1):
  g1   the rates of the model for three and five levels, with and without the clean-fluid mask
  g3   the sphere on five levels, where the staircase diverges
  g11  one coarsening level without the mask at beta 20 and 40
Levels from beta and recombined V-cycles (WO-2; cycles within 1 of the model):
  g2   two spheres and two beds, beta 100, 640, 1e4 (N 64 and 128, or --n)
  g2s  the same with the staircase rows on the same levels (no gate of the note, same criterion)
  g4   the solution against red-black Gauss-Seidel
  g5   the y and z components in the beds
  g12  dilute and thin solids, on which plain cycles diverge or stall
  g14  a tolerance below round-off: the solve must end by its stagnation stop
Table, no criterion:
  cost cycles and wall time of a step for the 48 cases of g2: released staircase, staircase recombined,
       cut-cell plain, cut-cell recombined

The method is that of r3_case.py of the M3 study:
* Problem: the momentum equation of one time step, (rho/dt - mu L) u = rho/dt u_n + f, in cell units with
  rho = mu = 1, dt = beta, no advection, set_solid(..., cutcell_pressure=False): step() is the momentum
  solve and nothing else. Only one component has a right-hand side, x unless stated.
* Start `zero`: u_n = 0, f = 1. Start `random`: u_n uniform in [-1, 1], f = 0.
* q_k = max|b - A u_k| / max(max|b|, max|A u_0|) after k cycles, from last_momentum_residual(). The
  solver returns the exit value only, so the solve is repeated from the same start with 1, 2, 3, ... cycles.
* K = the first k with q_k <= 1e-10 (cap 200); rate = (q_K / q_{K-5})^(1/5).
* The solver stops when the residual does not fall in a cycle. Such a case is not converged; it is
  repeated for 60 cycles without a stop test, and q_k comes from residual() below.
Spheres: one in a cubic box, solid fraction in the name. Beds: velocity_mg_beds.json. Others: section
recombination.geometries of velocity_mg_sw_model.json.
"""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

from peclet import flow

HERE = os.path.dirname(os.path.abspath(__file__))
TOL, CAP, BLIND = 1e-10, 200, 60
TINY = 1e-300  # a positive tolerance that is never met: all cycles run, with a residual at the end


def load(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


MODEL = load("velocity_mg_sw_model.json")


def geometry(name, N):
    """Signed distance in cells at the cell centres, positive in the fluid."""
    g = np.arange(N) + 0.5

    def periodic(x0):  # distance to the coordinate x0 (box units) along one axis
        return np.abs((g - x0 * N + N / 2) % N - N / 2)

    shapes = MODEL["recombination"]["geometries"]
    shape = shapes[name] if isinstance(shapes.get(name), dict) else {"kind": "spheres"}
    kind = shape["kind"]
    if kind == "spheres":
        if name.startswith("sphere"):
            x, r = np.array([[0.5, 0.5, 0.5]]), (3 * float(name[6:].split("@")[0]) / (4 * np.pi)) ** (1 / 3)
        else:
            shape = shape if "centers" in shape else load("velocity_mg_beds.json")[name]
            x, r = np.array(shape["centers"]), shape["radius"]
        points = np.stack(np.meshgrid(g / N, g / N, g / N, indexing="ij"), -1).reshape(-1, 3)
        s = (cKDTree(x, boxsize=1.0).query(points)[0].reshape(N, N, N) - r) * N
    elif kind == "cylinders":
        s = np.full((N, N, N), np.inf)
        for axis, u, v in shape["axis_u_v"]:
            d = np.hypot(periodic(u)[:, None], periodic(v)[None, :]) - shape["radius"] * N
            s = np.minimum(s, np.expand_dims(d, axis))
    elif kind == "cylinder along z":
        x, y = shape["center"]
        s = (np.hypot(periodic(x)[:, None], periodic(y)[None, :]) - shape["radius"] * N)[:, :, None]
    else:  # a plate normal to y, possibly with a square hole
        s = (periodic(shape["center_y"]) - shape["thickness_cells"] / 2)[None, :, None]
        if "hole_cells" in shape:
            x, z = shape["hole_center_x_z"]
            across = np.maximum(periodic(x)[:, None, None], periodic(z)[None, None, :])
            s = np.maximum(s, shape["hole_cells"] / 2 - across)
    return np.asfortranarray(np.broadcast_to(s, (N, N, N)))


def residual(sdf, u, u0, f, beta, comp=0):
    """Row-scaled residual of the momentum equation of `comp`, written independently of the solver."""
    s = 0.5 * (sdf + np.roll(sdf, 1, comp))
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
    """One momentum solve. `levels` = depth of the plain cycles; 0 = chosen from beta by the solver."""

    def __init__(self, sdf, beta, start, coarse, levels, keep_mask=True, recombine=False, comp=0):
        N = len(sdf)
        self.sdf, self.beta, self.levels, self.comp = sdf, beta, levels, comp
        s = self.s = flow.Solver(N, N, N)
        s.set_rho(1.0)
        s.set_mu(1.0)
        s.set_dt(beta)
        self.f = 1.0 if start == "zero" else 0.0
        s.set_body_force(tuple(self.f * (a == comp) for a in range(3)))
        s.set_advection(False)
        s.set_solid(sdf, cutcell_pressure=False)
        s.diagnostics.set_velocity_mg_coarse(coarse, max_levels=levels, keep_mask=keep_mask, recombine=recombine)
        self.u0 = np.zeros((N, N, N), order="F")
        if start == "random":  # the model swaps axis `comp` with x: swap its numbers back
            u0 = np.random.default_rng(1).uniform(-1, 1, (N, N, N))
            self.u0[:] = np.swapaxes(u0, 0, comp)
            self.u0[sdf + np.roll(sdf, 1, comp) <= 0] = 0.0

    def step(self, cycles, tol):
        """`cycles` V-cycles from the start; returns the wall time of step()."""
        s = self.s
        s.set_velocity_multigrid(True, levels=self.levels or 3, vcycles=cycles)
        s.set_velocity_residual_tolerance(tol)
        s.set_velocity(self.comp, self.u0)
        t = time.perf_counter()
        s.step()
        t = time.perf_counter() - t
        if s.diagnostics.velocity_solver() != "multigrid":
            raise SystemExit("the velocity multigrid is not active")
        return t

    def run(self, cycles, tol):
        """`cycles` V-cycles from the start -> (cycles used, q)."""
        self.step(cycles, tol)
        # the two others have a zero right-hand side: with a tolerance each stops after one cycle
        used = self.s.diagnostics.last_step_timers()["momentum_sweeps"] - (2 if tol > 0 else 2 * cycles)
        return used, self.s.diagnostics.last_momentum_residual()

    def velocity(self):
        return np.asarray((self.s.get_u, self.s.get_v, self.s.get_w)[self.comp]())

    def own_q(self):
        """q of the present field from residual()."""
        r0, b, r = (residual(self.sdf, u, self.u0, self.f, self.beta, self.comp)
                    for u in (self.u0, 0 * self.u0, self.velocity()))
        return float(abs(r).max() / max(abs(b).max(), abs(b - r0).max()))

    def measure(self):
        K, q = self.run(CAP, TOL)
        own = self.own_q()
        used_levels = self.s.diagnostics.velocity_multigrid_levels()[self.comp]
        if q <= TOL:
            m = max(K - 5, 1)
            used, qm = self.run(m, TINY)
            if used != m:
                raise SystemExit("a history run stopped early")
            rate = (q / qm) ** (1 / (K - m)) if K > m else 0.0
            return dict(status="converged", cycles=K, rate=rate, q=q, q_own=own, used_levels=used_levels)
        qs = []
        for k in (BLIND - 5, BLIND):
            self.run(k, 0.0)
            qs.append(self.own_q())
        rate = (qs[1] / qs[0]) ** (1 / 5)
        status = "cap" if K == CAP else "diverged" if rate > 1 else "stopped"
        return dict(status=status, cycles=K, rate=rate, q=q, q_own=own, used_levels=used_levels)


def g1(run):
    model = {tuple(r[:2] + [r[3], r[5]]): r[6:8] for r in MODEL["wo1"]}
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


def recombined(run, gate, rows, coarse, max_rate=None):
    """`rows` of the model (variant, geometry[:component], N, levels, beta, start, rate, cycles, status)."""
    for _, name, N, levels, beta, start, _, cycles, _ in rows:
        name, _, comp = name.partition(":")
        run(gate, name, beta, start, coarse, 0, True,
            f"{cycles} +- 1 cycles on {levels} levels" + (f", rate <= {max_rate}" if max_rate else ""),
            lambda r, K=cycles, L=levels: r["status"] == "converged" and abs(r["cycles"] - K) <= 1
            and r["used_levels"] == L and (max_rate is None or r["rate"] <= max_rate),
            recombine=True, comp="xyz".index(comp or "x"), N=N)


def cases64(variant):
    return [r for r in MODEL["recombination"]["cases64"] if r[0] == variant and r[4] >= 100]


def g2(run):
    recombined(run, "G2", cases64("recombined"), "cut_cell", max_rate=0.15)


def g2s(run):
    recombined(run, "G2s", cases64("staircase, recombined"), "staircase")


def g5(run):
    recombined(run, "G5", [r for r in MODEL["recombination"]["components"] if r[0] == "recombined"], "cut_cell")


G12 = {"susp0.05n64": 18, "rand0.02n27s7": 17, "cross0.03n6s7": 21, "plate2": 14, "plate1.5c0.41": 14,
       "holes2_6": 15, "cyl0.015c0.37": 14, "sphere0.01@0.0": 13}


def g12(run):
    recombined(run, "G12", [("", name, 64, 5, 1e4, "zero", None, K, "") for name, K in G12.items()], "cut_cell")


def g4(_):
    """max|u - u_GS| <= 1e-10 max|u_GS|, both solvers to the residual 1e-12.

    Gauss-Seidel stops at the first sweep that does not lower max|r|, which can be above 1e-12. It is then
    repeated with twice as many sweeps and no stop test, and q comes from residual()."""
    missed = 0
    for name in ("sphere0.216", "sphere0.52", "bed0.45", "bed0.60"):
        sdf = geometry(name, 64)
        for beta in (10.0, 1e4):
            case = Case(sdf, beta, "zero", "cut_cell", 0, recombine=True)
            cycles, q = case.run(CAP, 1e-12)
            u = case.velocity().copy()
            s = case.s
            s.diagnostics.set_velocity_solver("gauss_seidel")
            s.diagnostics.set_velocity_solver_params(100000)
            s.set_velocity(0, case.u0)
            s.step()
            q_gs = s.diagnostics.last_momentum_residual()
            sweeps = s.diagnostics.last_step_timers()["momentum_sweeps"]
            stopped = f" (stopped at {sweeps} with q {q_gs:.1e}, repeated)" if q_gs > 1e-12 else ""
            if stopped:
                sweeps *= 2
                s.diagnostics.set_velocity_solver_params(sweeps, 0.0)
                s.set_velocity_residual_tolerance(0.0)
                s.set_velocity(0, case.u0)
                s.step()
                q_gs = case.own_q()
            u_gs = case.velocity()
            difference = float(abs(u - u_gs).max() / abs(u_gs).max())
            ok = difference <= 1e-10 and q <= 1e-12 and q_gs <= 1e-12
            missed += not ok
            print(f"G4   {name:12s} beta {beta:<7g} cycles {cycles:3d} q {q:.1e} | Gauss-Seidel sweeps {sweeps} "
                  f"q {q_gs:.1e}{stopped} | difference {difference:.1e} <= 1e-10: {'PASS' if ok else 'MISS'}", flush=True)
    return missed


def g14(_):
    case = Case(geometry("susp0.05n64", 64), 1e4, "zero", "cut_cell", 0, recombine=True)
    cycles, q = case.run(CAP, 1e-14)
    ok = 1e-14 < q <= 1e-12 and cycles <= 45
    print(f"G14  susp0.05n64 resTol 1e-14: ends after {cycles} cycles at q {q:.2e} | <= 45 cycles, 1e-14 < q <= "
          f"1e-12: {'PASS' if ok else 'MISS'}")
    return not ok


VARIANTS = {"release": ("staircase", 3, False), "staircase, recombined": ("staircase", 0, True),
            "cut-cell, plain": ("cut_cell", 0, False), "cut-cell, recombined": ("cut_cell", 0, True)}


def cost(sizes, path):
    """Wall time of a step (median of 3, after one step that allocates), from the same start."""
    rows = []
    for _, name, N, _, beta, start, *_ in cases64("recombined"):
        if N not in sizes:
            continue
        sdf = geometry(name, N)
        for variant, (coarse, levels, recombine) in VARIANTS.items():
            case = Case(sdf, beta, start, coarse, levels, recombine=recombine)
            case.step(1, TOL)
            times = [case.step(CAP, TOL) for _ in range(3)]
            d = case.s.diagnostics
            rows.append(dict(variant=variant, geometry=name, N=N, beta=beta, start=start,
                             levels=d.velocity_multigrid_levels()[0], load=os.getloadavg()[0],
                             cycles=d.last_step_timers()["momentum_sweeps"] - 2,
                             q=d.last_momentum_residual(), seconds=statistics.median(times), times=times))
            print(json.dumps(rows[-1]), flush=True)
            if path:
                with open(path, "w") as f:
                    json.dump(rows, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gates", nargs="*", default=["g1", "g3", "g11"])
    ap.add_argument("--n", type=int, help="only this N (default: g2 at 64 and 128, all others at 64)")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.gates == ["cost"]:
        return cost([a.n] if a.n else [64, 128], a.json)
    sdf, rows, missed = {}, [], 0

    def run(gate, name, beta, start, coarse, levels, keep, criterion, accept, recombine=False, comp=0, N=64):
        if a.n and gate in ("G2", "G2s") and N != a.n:
            return
        if (name, N) not in sdf:
            sdf[name, N] = geometry(name, N)
        r = Case(sdf[name, N], beta, start, coarse, levels, keep, recombine, comp).measure()
        ok = bool(accept(r))
        rows.append(dict(gate=gate, geometry=name, component="xyz"[comp], N=N, beta=beta, start=start,
                         coarse=coarse, levels=levels, keep_mask=keep, recombine=recombine,
                         criterion=criterion, passed=ok, **r))
        print(f"{gate:4s} {name:14s} {'xyz'[comp]} N {N:<3d} beta {beta:<7g} {start:6s} {coarse:9s} "
              f"{'recombined' if recombine else 'plain':10s} levels {r['used_levels']} "
              f"mask {'kept   ' if keep else 'dropped'} {r['status']:9s} cycles {r['cycles']:3d} "
              f"rate {r['rate']:.4f} q {r['q']:.1e} own {r['q_own']:.1e} | {criterion}: "
              f"{'PASS' if ok else 'MISS'}", flush=True)

    gates = dict(g1=g1, g2=g2, g2s=g2s, g3=g3, g4=g4, g5=g5, g11=g11, g12=g12, g14=g14)
    for gate in a.gates:
        missed += gates[gate](run) or 0
    if rows:
        print(f"{sum(r['passed'] for r in rows)} of {len(rows)} cases pass")
    missed += sum(not r["passed"] for r in rows)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)
    sys.exit(missed > 0)


if __name__ == "__main__":
    main()

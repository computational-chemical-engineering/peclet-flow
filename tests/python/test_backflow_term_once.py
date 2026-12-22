#!/usr/bin/env python
"""The outflow backflow term enters the momentum diagonal once, not once per step.

set_backflow_stabilization adds beta rho |min(u.n, 0)| to the diagonal of the outlet cells with
reversed flow. Implicit advection rebuilds the stencil before each addition; Stokes flow past a solid
keeps the stored one, and the terms of all earlier steps and Picard iterations used to stay in it:
the outlet velocity decayed for hundreds of steps.

16^3, inflow -x, outflow +x, force_x = cos(2 pi y / N), which reverses the flow over half the outlet:
  stored = rebuilt, bitwise: the same run with a dt change and back before every step, which
      rebuilds the stencil. Same kernels, same operands.
  one term per Picard iteration: the steady state with 3 iterations is that with 1 (the term at
      u^k = u is the same). Bar 1e-7 of max|u|: what is left of the transient after 800 steps is
      9e-9 (3e-12 after 1600). Staggered only: the steady state of the collocated approximate
      projection depends on the number of iterations, also where the stencil is always rebuilt.
  steady: the outlet minimum moves by less than 1e-8 of max|u| over the last 50 of 800 steps.
The Navier-Stokes control (stencil rebuilt per iteration) is held to the first bar only: its march
takes longer, with or without the term.
Each case also requires reversal at the outlet at the end, and an effect of beta.

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_backflow_term_once.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

N, DT, STEPS = 16, 2.0, 800
X, Y, Z = np.meshgrid(*(np.arange(N) + 0.5,) * 3, indexing="ij")
WAVE = np.cos(2 * np.pi * Y / N)
DRIFT, PICARD = 1e-8, 1e-7


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def run(collocated=False, solver="gauss_seidel", advection=False, picard=1, beta=0.2, rebuild=False,
        steps=STEPS):
    """(u, v, w, p) at the end and the outlet minimum of u after each step."""
    s = (pf.SolverColocated if collocated else pf.Solver)(N, N, N)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(DT)
    s.set_advection(advection)
    if collocated:
        s.set_collocated_scheme("gauge-exact")
    s.set_domain_bc("-x", "inflow", (0.01, 0, 0))
    s.set_domain_bc("+x", "outflow")
    s.set_solid(F(np.sqrt((X - 8) ** 2 + (Y - 8) ** 2 + (Z - 8) ** 2) - 4.3), cutcell_pressure=True)
    s.set_backflow_stabilization(beta)
    s.diagnostics.set_velocity_solver(solver)
    s.diagnostics.set_outer_iterations(picard)
    s.set_pressure_pcg(True, 200, 1e-10)
    s.enable_cell_force()
    s.set_field("force_x", F(1e-2 * WAVE))
    s.diagnostics.exchange_field("force_x")
    s.set_state(F(0.05 * WAVE), F(0 * X), F(0 * X))
    low = []
    for _ in range(steps):
        if rebuild:
            s.set_dt(2 * DT)  # a CHANGED dt marks the stencil for a rebuild
            s.set_dt(DT)
        s.step()
        low.append(float(np.min(np.asarray(s.get_u())[-1])))
    fields = [np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)]
    return fields + [np.asarray(s.get_field("p"))], low


CASES = [
    ("Stokes", {}),
    ("Stokes, velocity multigrid", dict(solver="multigrid")),
    ("Stokes, collocated", dict(collocated=True)),
    ("Navier-Stokes (control)", dict(advection=True)),
]


def main():
    ok = True
    for name, args in CASES:
        (a, low), (r, _) = run(**args), run(rebuild=True, **args)
        off, _ = run(beta=0.0, steps=20, **args)
        on, _ = run(steps=20, **args)
        scale = max(np.max(np.abs(x)) for x in r[:3])
        diff = max(np.max(np.abs(x - y)) for x, y in zip(a[:3], r[:3], strict=True)) / scale
        same = all(np.array_equal(x, y) for x, y in zip(a, r, strict=True))
        drift = max(abs(v - low[-1]) for v in low[-50:]) / scale
        steady, iterate = not args.get("advection"), not args.get("collocated")
        three = run(picard=3, **args)[0] if steady and iterate else r
        picard = max(np.max(np.abs(x - y)) for x, y in zip(three[:3], r[:3], strict=True)) / scale
        acted = np.max(np.abs(on[0] - off[0])) / np.max(np.abs(off[0]))
        good = same and (drift <= DRIFT or not steady) and picard <= PICARD and low[-1] < -1e-3 * scale and acted > 1e-3
        ok &= good
        iters = f"{picard:.1e}" if steady and iterate else "-"
        print(f"{name:48s} outlet min u {low[9]:.4f} {low[99]:.4f} {low[-1]:.4f}  "
              f"rebuilt every step: rel dU {diff:.1e} (bitwise)  drift {drift:.1e}  3 Picard iterations: {iters}  "
              f"beta effect {acted:.1e}  {'ok' if good else 'FAIL'}", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

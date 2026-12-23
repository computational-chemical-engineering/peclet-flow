#!/usr/bin/env python
"""diagnostics.steady_residual: the residual r(z) = K z - b(f) of the steady discrete equations.

The method returns, for given internal fields z = (u, v, w, p), the momentum residual on every face
(the predictor's operator without its rho/dt term, plus its pressure gradient, minus the body and
cell force) and the continuity residual on every cell (the projection's divergence). Checks:

  1. operator identities on an all-fluid periodic box (exact discrete eigen-relations, internal units):
     a shear mode u = sin(k y): r_u = mu' lam_h u with lam_h = 4 sin^2(k/2) (the rho/dt term is gone);
     a pressure mode p = cos(k x): r_u(i) = p(i) - p(i-1) (the MAC face gradient), r_c = 0;
     a velocity mode: r_c(i) = u(i+1) - u(i); the forcing: r(0) = -(f + face mean of the cell force);
  2. affine: |r(z1+z2) - r(z1) - r(z2) + r(0)| / |r(z1)| <= 1e-14 on random fields (cut-cell sphere);
  3. inert when no mode or wall velocity was left over: steps with steady_residual calls in between (also before the first step) are bitwise
     equal to steps without;
  4. fixed point: at the steady state of march_to_steady, max|r_u|/max|b_u| <= 1e-7 and
     max|r_c|/max|u| <= 1e-9 (internal units, h = 1), while a perturbed state is far from zero;
  5. refusals: advection on, SolverColocated.

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_steady_residual.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import math
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

N = 32
L = 1.0
RHO, MU = 1.0, 0.05
FAILS = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def solver(sdf, force=None, body=(0.0, 0.0, 0.0), cls=None, diffusion_number=6.0):
    s = (cls or pf.Solver)((N, N, N), extent=(L, L, L))
    h = L / N
    s.set_rho(RHO)
    s.set_mu(MU)
    s.set_dt(diffusion_number * h * h * RHO / MU)  # nu dt / h^2
    s.set_advection(False)
    s.diagnostics.set_velocity_solver_params(200)
    s.set_pressure_pcg(True, max_iter=400, rtol=1e-12)
    s.set_body_force(body)
    s.set_solid(np.asfortranarray(sdf), cutcell_pressure=True)
    if force is not None:
        s.enable_cell_force()
        sc = s.unit_scales["force_density_to_internal"]
        for c, name in enumerate(("force_x", "force_y", "force_z")):
            s.set_field(name, np.asfortranarray(force[c] * sc[c]))
            s.diagnostics.exchange_field(name)
    return s


def centres():
    x = (np.arange(N) + 0.5) * L / N
    return np.meshgrid(x, x, x, indexing="ij")


def sphere_sdf():
    X, Y, Z = centres()
    return np.sqrt((X - 0.5) ** 2 + (Y - 0.45) ** 2 + (Z - 0.52) ** 2) - 0.31


def rel(a, b):
    return float(np.abs(a - b).max()) / max(float(np.abs(b).max()), 1e-300)


def zero():
    return [np.zeros((N, N, N), order="F") for _ in range(4)]


def residual(s, z):
    return [np.asarray(x) for x in s.diagnostics.steady_residual(*z)]


def identities():
    s = solver(np.full((N, N, N), 10.0))
    mu = MU * s.unit_scales["viscosity_to_internal"]
    i = np.arange(N)
    k = 2.0 * math.pi * 3 / N  # wavenumber in cells
    z = zero()
    z[0] = np.asfortranarray(np.broadcast_to(np.sin(k * i)[None, :, None], (N, N, N)))
    r = residual(s, z)
    want = mu * 4.0 * math.sin(k / 2.0) ** 2 * z[0]
    check(rel(r[0], want) <= 1e-12 and max(float(np.abs(x).max()) for x in r[1:]) == 0.0,
          f"identity: shear mode r_u = mu' lam_h u (rel {rel(r[0], want):.2e})")
    z = zero()
    z[3] = np.asfortranarray(np.broadcast_to(np.cos(k * i)[:, None, None], (N, N, N)))
    r = residual(s, z)
    want = z[3] - np.roll(z[3], 1, axis=0)
    check(rel(r[0], want) <= 1e-14 and float(np.abs(r[3]).max()) == 0.0,
          f"identity: pressure mode r_u = p(i) - p(i-1), r_c = 0 (rel {rel(r[0], want):.2e})")
    z = zero()
    z[0] = np.asfortranarray(np.broadcast_to(np.sin(k * i + 0.3)[:, None, None], (N, N, N)))
    r = residual(s, z)
    want = np.roll(z[0], -1, axis=0) - z[0]
    check(rel(r[3], want) <= 1e-14, f"identity: continuity r_c = u(i+1) - u(i) (rel {rel(r[3], want):.2e})")
    rng = np.random.default_rng(3)
    fc = [rng.standard_normal((N, N, N)) for _ in range(3)]
    body = (0.7, -0.2, 0.4)
    s = solver(np.full((N, N, N), 10.0), force=fc, body=body)
    r = residual(s, zero())
    sc = s.unit_scales["force_density_to_internal"]
    err = max(rel(-r[c], body[c] * sc[c] + 0.5 * (fc[c] + np.roll(fc[c], 1, axis=c)) * sc[c]) for c in range(3))
    check(err <= 1e-14, f"identity: r(0) = -(f + face mean of the cell force) (rel {err:.2e})")


def sphere_case():
    rng = np.random.default_rng(7)
    sdf = sphere_sdf()
    fc = [np.where(sdf >= 0.0, rng.standard_normal((N, N, N)), 0.0) for _ in range(3)]
    return sdf, fc


def affine():
    sdf, fc = sphere_case()
    s = solver(sdf, force=fc)
    rng = np.random.default_rng(11)
    z1 = [np.asfortranarray(rng.standard_normal((N, N, N))) for _ in range(4)]
    z2 = [np.asfortranarray(rng.standard_normal((N, N, N))) for _ in range(4)]
    r0, r1, r2 = residual(s, zero()), residual(s, z1), residual(s, z2)
    r12 = residual(s, [a + b for a, b in zip(z1, z2)])
    num = math.sqrt(sum(float(np.sum((a - b - c + d) ** 2)) for a, b, c, d in zip(r12, r1, r2, r0)))
    den = math.sqrt(sum(float(np.sum(a ** 2)) for a in r1))
    check(num / den <= 1e-14, f"affine: |r(z1+z2) - r(z1) - r(z2) + r(0)| / |r(z1)| = {num / den:.2e}")


def fields(s):
    return [np.asarray(s.get_field(n)) for n in ("u", "v", "w", "p")]


def one_sphere_scene(s):
    """The analytic sphere of radius 0.2 at the box centre as the solid: the reaction force needs scene instances."""
    nr, ir = np.zeros(16), np.zeros(17)
    nr[0], nr[14], nr[15] = 0.2, 1.0, 1.0
    ir[0:3], ir[6], ir[7] = (0.5, 0.5, 0.5), 1.0, 1.0
    s.set_scene(np.array([1, -1, -1], np.int32), nr, np.array([0, -1], np.int32), ir, periodic=True)
    s.set_solid_from_scene(cutcell_pressure=True)


def inert():
    _, fc = sphere_case()  # a cell force too: steady_residual stashes those fields
    a, b = (solver(np.full((N, N, N), 1.0), force=fc, body=(1.0, 0.3, -0.2)) for _ in range(2))
    rng = np.random.default_rng(5)
    for s in (a, b):
        one_sphere_scene(s)
    for _ in range(3):
        b.diagnostics.steady_residual(*[np.asfortranarray(rng.standard_normal((N, N, N))) for _ in range(4)])
        a.step()
        b.step()
    b.diagnostics.steady_residual(*fields(b))
    same = all(np.array_equal(x, y) for x, y in zip(fields(a), fields(b)))
    check(same and max(float(np.abs(x).max()) for x in fields(a)[:3]) > 1e-3,
          "inert: three steps with steady_residual calls between them are bitwise unchanged")
    fa, fb = (np.asarray(s.hydro_force_torque_reaction()) for s in (a, b))
    # Atomic sums: repeated calls on ONE solver differ by the thread order (3e-16; bitwise at one thread).
    top = float(np.abs(fa).max()) if fa.size else 0.0
    err = float(np.abs(fa - fb).max()) / top if top > 1e-3 else np.inf
    check(err <= 1e-13, f"inert: the reaction force is unchanged to round-off (rel {err:.1e} of {top:.2e})")


def fixed_point():
    sdf, fc = sphere_case()
    # march_to_steady bounds the change of the monitor, not r_u. At nu dt / h^2 = 6 the slowest mode decays by only
    # 0.9998 per step, so the certified r_u depended on the thread count (6e-9 at 1 thread, 1.2e-6 at 2). At 0.25
    # it decays by 0.9988 per step and the certified state has r_u 5e-10.
    s = solver(sdf, force=fc, diffusion_number=0.25)
    sc = s.unit_scales["force_density_to_internal"]
    F = [np.asfortranarray(fc[c] * sc[c]) for c in range(3)]

    def monitor():
        return float(sum(np.sum(F[c] * np.asarray(g())) for c, g in enumerate((s.get_uf, s.get_vf, s.get_wf))))

    res = pf.march_to_steady(s, monitor, rtol=1e-12, max_steps=4000, accelerate=True)
    z = fields(s)
    r, b = residual(s, z), residual(s, zero())
    ru = max(float(np.abs(x).max()) for x in r[:3]) / max(float(np.abs(x).max()) for x in b[:3])
    rc = float(np.abs(r[3]).max()) / max(float(np.abs(x).max()) for x in z[:3])
    check(bool(res.converged) and ru <= 1e-7 and rc <= 1e-9,
          f"fixed point after {res.steps} steps ({res.reason}): max|r_u|/max|b_u| = {ru:.2e}, "
          f"max|r_c|/max|u| = {rc:.2e}")
    z[0] = z[0] * 1.01
    r = residual(s, z)
    ru = max(float(np.abs(x).max()) for x in r[:3]) / max(float(np.abs(x).max()) for x in b[:3])
    check(ru > 1e-4, f"fixed point: a 1 % perturbation of u is seen (max|r_u|/max|b_u| = {ru:.2e})")


def refusals():
    sdf = sphere_sdf()
    s = solver(sdf)
    s.set_advection(True)
    try:
        s.diagnostics.steady_residual(*zero())
        check(False, "refusal: advection on")
    except RuntimeError as e:
        check("set_advection(False)" in str(e), "refusal: advection on")
    try:
        c = solver(sdf, cls=pf.SolverColocated)
        c.diagnostics.steady_residual(*zero())
        check(False, "refusal: SolverColocated")
    except RuntimeError as e:
        check("staggered" in str(e), "refusal: SolverColocated")


if __name__ == "__main__":
    identities()
    affine()
    inert()
    fixed_point()
    refusals()
    print(f"{'FAIL' if FAILS else 'PASS'}: steady_residual ({len(FAILS)} failed)")
    sys.exit(1 if FAILS else 0)

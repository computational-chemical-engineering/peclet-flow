#!/usr/bin/env python
"""In a physical domain, a stored field follows the time unit that the first set_dt fixes.

The solver works in units of the cell, the first density and the first time step. A field that is
converted once and stored before the first set_dt used to keep the unit in force then:
  the wall velocity of a moving body (set_solid_from_scene before set_dt): sphere spinning at rest,
      max|u| 88 instead of 0.69;
  the default field of set_property_mode('variable') (the scalar viscosity, never written by the
      user): mean u 4.9e-4 instead of 6.3e-2;
  the liquid viscosity of set_contact_angle_dynamic: the contact-line capillary number was too large
      by 1 / dt, so the angle sat at its clamp.
Its `sigma` argument was not converted at all: the surface tension given twice must change nothing.

Each case compares, bitwise in u, v, w, p on 16^3, a solver whose first set_dt comes late with one that
calls set_dt first: same numbers, same kernels. Each case also requires a flow (max|u| > 0).

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_late_time_unit.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

N, STEPS, DT = 16, 30, 2.0 / 16**2


def finish(s):
    s.diagnostics.set_velocity_solver("gauss_seidel")
    s.set_pressure_pcg(True, 200, 1e-10)
    for _ in range(STEPS):
        s.step()
    return [np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)] + [np.asarray(s.get_field("p"))]


def solver(dt_first, collocated=False, dt=DT):
    s = (pf.SolverColocated if collocated else pf.Solver)((N, N, N), extent=(1.0,) * 3)
    s.set_rho(1.0)
    s.set_mu(1.0)
    if dt_first:
        s.set_dt(dt)
    s.set_advection(False)
    if collocated:
        s.set_collocated_scheme("gauge-exact")
    return s


def spinning_sphere(dt_first, **args):
    s = solver(dt_first, **args)
    node_int = np.array([1, -1, -1], dtype=np.int32)
    node_real = np.zeros(16)
    node_real[0] = 0.27  # radius
    node_real[14] = node_real[15] = 1.0
    inst_int = np.array([0, -1], dtype=np.int32)
    inst_real = np.zeros(17)
    inst_real[:3] = 0.5  # center
    inst_real[6] = inst_real[7] = 1.0
    s.set_scene(node_int, node_real, inst_int, inst_real, periodic=True)
    s.set_instance_motion(0, ang_vel=[0.0, 0.0, 3.0], center=[0.5] * 3)
    s.set_solid_from_scene(cutcell_pressure=True)
    s.set_dt(DT)
    return finish(s)


def default_viscosity_field(dt_first, **args):
    s = solver(dt_first, **args)
    s.diagnostics.set_property_mode("variable")
    s.set_dt(DT)
    x, y, z = np.meshgrid(*((np.arange(N) + 0.5) / N,) * 3, indexing="ij")
    sdf = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2) - 0.27
    s.set_solid(np.asfortranarray(sdf), cutcell_pressure=True)
    s.set_body_force((1.0, 0.0, 0.0))
    return finish(s)


def spreading_drop(dt_first, angle_sigma=False):
    """A hemisphere on a wall, dynamic contact angle. mu dt / (rho h^2) = 0.25, sigma dt^2 / (rho h^3) = 0.02."""
    h, wall = 1.0 / N, 4.25
    s = solver(dt_first, dt=0.25 * h**2)
    x, y, z = np.meshgrid(*(np.arange(N) + 0.5,) * 3, indexing="ij")
    s.set_solid(np.asfortranarray(np.minimum(z - wall, N - wall - z) * h), cutcell_pressure=True)
    r = np.sqrt((x - 8) ** 2 + (y - 8) ** 2 + (z - wall) ** 2)
    s.enable_vof()
    s.set_vof(np.asfortranarray(np.clip(5.5 - r, 0.0, 1.0) * np.clip(z - wall + 0.5, 0.0, 1.0)))
    sigma = 0.02 * h**3 / (0.25 * h**2) ** 2
    s.set_surface_tension(sigma)
    s.set_contact_angle_dynamic(True, 30.0, 0.1 * h, 1.0, sigma if angle_sigma else 0.0)
    s.set_dt(0.25 * h**2)
    return [*finish(s), np.asarray(s.get_field("C"))]


CASES = [
    ("spinning sphere", spinning_sphere),
    ("spinning sphere, collocated", lambda first: spinning_sphere(first, collocated=True)),
    ("default viscosity field", default_viscosity_field),
    ("default viscosity field, collocated",
     lambda first: default_viscosity_field(first, collocated=True)),
    ("dynamic contact angle", spreading_drop),
    ("dynamic contact angle, sigma given", spreading_drop, lambda first: spreading_drop(first, True)),
]


def early_view_refused():
    """field_view('mu') of the default field before the scales are fixed: refused (writes through it
    cannot be seen, and their unit would not be known). A field the user wrote is left alone."""
    s = solver(False)
    s.diagnostics.set_property_mode("variable")
    try:
        s.diagnostics.field_view("mu")
        return False
    except RuntimeError as e:
        refused = "set_dt" in str(e)
    s.set_field("mu", np.asfortranarray(np.full((N, N, N), 0.25)))
    s.set_dt(DT)
    return refused and bool(np.all(np.asarray(s.get_field("mu")) == 0.25))


def main():
    ok = True
    for name, case, *late in CASES:
        a, r = (late[0] if late else case)(False), case(True)
        same = all(np.array_equal(x, y) for x, y in zip(a, r, strict=True))
        va, vr = (max(np.max(np.abs(x)) for x in q[:3]) for q in (a, r))
        ok &= same and vr > 0
        print(f"{name:42s} max|u| {va:.6e} (reference {vr:.6e})  (bitwise)  "
              f"{'ok' if same and vr > 0 else 'FAIL'}", flush=True)
    refused = early_view_refused()
    ok &= refused
    print(f"{'early view refused, user field kept':42s} {'ok' if refused else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

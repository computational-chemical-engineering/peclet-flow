#!/usr/bin/env python
"""SteadyStokes: refusals after set_region, data edge cases, and the step at its solution (study A7 T-3j).

Case of test_steady_stokes.py (32^3 periodic box, 8 cut-cell spheres).

  stale     every Solver call that changes the operator or the geometry after set_region is refused
            by name in solve (the table CHANGES), and set_region cures it: bitwise a fresh solver
  setters   a Schur setter on a stale region rebuilds nothing on its views
  data      an unbalanced right-hand side is 'inconsistent' and the input comes back
  strength  two separate balls, one driven 1e-3 times as hard: each velocity = that ball solved alone
  step      100 steps of the Solver from the direct solution move it by <= 1e-12 u_max: K and b are
            the step's own equations (steady_residual, which SteadyStokes is built on, not used here)

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_steady_stokes_guard.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

import test_steady_stokes as T  # exits 77 without the module or scipy

pf, N, L = T.pf, T.N, T.L
H = L / N


def F(a, dtype=np.float64):
    return np.asfortranarray(np.asarray(a, dtype=dtype))


def region(sdf):
    return F(T.ball(sdf, (16.0, 16.0, 16.0), 6.0), np.uint8)


def one_sphere(s, x=0.5):
    """An analytic scene (not yet the solid): one sphere of radius 0.2 at (x, 0.5, 0.5)."""
    nr, ir = np.zeros(16), np.zeros(17)
    nr[0], nr[14], nr[15] = 0.2, 1.0, 1.0
    ir[0:3], ir[6], ir[7] = (x, 0.5, 0.5), 1.0, 1.0
    s.set_scene(np.array([1, -1, -1], np.int32), nr, np.array([0, -1], np.int32), ir, periodic=True)


# --- the changes: each takes the Solver after set_region -----------------------------------------


def from_scene(s):
    one_sphere(s)
    s.set_solid_from_scene(cutcell_pressure=True)


def moved_scene(s):
    s.set_instance_transform(0, [0.52, 0.5, 0.5])
    s.rebuild_geometry()


def wall_moved_and_stopped(s):
    s.set_instance_motion(0, lin_vel=[1e-2, 0.0, 0.0])
    s.refresh_wall_velocity()
    s.set_instance_motion(0)


def slip_by_contact_angle(s):
    s.set_contact_angle_dynamic(True, 90.0, 0.4 * H, 0.05, 1.0)


def step_with_implicit_advection(s):
    s.set_advection(True)
    s.set_implicit_advection(True)
    s.step()
    s.set_advection(False)


def step_with_variable_viscosity(s):
    s.diagnostics.set_property_mode("variable")
    s.set_field("mu", F(np.full((N, N, N), 2.0) * s.get_field("mu")))
    s.step()
    s.diagnostics.set_property_mode("constant")


def rescaled_units(s):
    """The first set_rho pins the reference density: rho', mu', dt' keep their values, p' does not."""
    s.set_rho(2.0)
    s.set_mu(2.0 * T.MU)


def make_plain(sdf):
    return T.solver(sdf)


def make_scene(_):
    s = T.solver(np.full((N, N, N), 1.0))
    from_scene(s)
    return s


def make_slip(sdf):
    s = T.solver(sdf)
    s.set_wall_slip_length(0.2 * H)
    return s


def make_unset_rho(sdf):
    s = pf.Solver((N, N, N), extent=(L, L, L))
    s.set_mu(T.MU)
    s.set_dt(6.0 * H * H / T.MU)
    s.set_advection(False)
    s.set_solid(F(sdf), cutcell_pressure=True)
    return s


CHANGES = (
    ("set_solid", make_plain, lambda s: s.set_solid(F(T.spheres_sdf() + 0.32 * H), cutcell_pressure=True)),
    ("set_pressure_geometry", make_plain, lambda s: s.set_pressure_geometry(F(T.spheres_sdf() + 0.32 * H))),
    ("set_solid_from_scene", make_plain, from_scene),
    ("rebuild_geometry", make_scene, moved_scene),
    ("a wall velocity set and unset", make_scene, wall_moved_and_stopped),
    ("set_wall_slip_length", make_plain, lambda s: s.set_wall_slip_length(0.2 * H)),
    ("set_contact_angle_dynamic (slip on)", make_slip, slip_by_contact_angle),
    ("a step with implicit advection", make_plain, step_with_implicit_advection),
    ("a step with variable viscosity", make_plain, step_with_variable_viscosity),
    ("the first set_rho (reference scales)", make_unset_rho, rescaled_units),
)


def stale(sdf):
    z = [np.zeros((N, N, N), order="F") for _ in range(4)]
    z[3] = T.smooth_fields()[3]
    for name, make, change in CHANGES:
        s = make(sdf)
        st = pf.SteadyStokes(s)
        st.set_region(region(sdf))
        ok = st.solve(*z)[4].converged
        change(s)
        refused = T.raises(lambda: st.solve(*z), "changed since the region was set; call set_region(cells) again")
        T.check(ok and refused, f"stale: {name} after set_region is refused by name")
    s = make_plain(sdf)
    pf.SteadyStokes(s).set_region(region(sdf))
    o = [np.asarray(g()).ravel(order="F").tolist() for g in (s.get_ox, s.get_oy, s.get_oz)]
    T.check(T.raises(lambda: s.diagnostics.set_openness_override(*o), "BEFORE the geometry"),
            "stale: set_openness_override after the geometry refuses itself")
    s = T.solver(sdf)
    st = pf.SteadyStokes(s)
    st.set_region(region(sdf))
    st.solve(*z)
    s.step()
    T.check(st.solve(*z)[4].converged, "stale: a step in scope does not make the region stale")


def cured(sdf):
    """set_region after a geometry change = a fresh solver on the new geometry; the setters on a stale region."""
    z = [np.zeros((N, N, N), order="F") for _ in range(4)]
    z[3] = T.smooth_fields()[3]
    new = sdf + 0.32 * H
    s = T.solver(sdf)
    st = pf.SteadyStokes(s)
    st.set_region(region(sdf))
    s.set_solid(F(new), cutcell_pressure=True)
    st.set_schur_deflation(0.05)
    st.set_schur_cycles(4)
    st.set_schur_approximation("simple")
    T.check(T.raises(lambda: st.solve(*z), "call set_region(cells) first"),
            "setters: on a stale region they drop it, solve asks for set_region")
    fresh = pf.SteadyStokes(T.solver(new))
    out = []
    for q in (st, fresh):
        q.set_schur_deflation(0.1)
        q.set_schur_cycles(8)
        q.set_schur_approximation("darcy")
        q.set_region(region(new))
        out.append(q.solve(*z))
    T.check(out[0][4].converged and all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(*(o[:4] for o in out))),
            "stale: set_region after the change = a fresh solver, bitwise")


def inconsistent(sdf):
    s = T.solver(sdf)
    st = pf.SteadyStokes(s)
    st.set_region(F(T.ball(sdf, (16.0, 16.0, 16.0), 10.0), np.uint8))
    X = T.centres()[0]
    z = [F(X - 0.5)] + [np.zeros((N, N, N), order="F") for _ in range(3)]  # div u = 1: net flux out
    out = st.solve(*z)
    r = out[4]
    print(f"  data: consistency {r.consistency:.2e}, reason {r.reason}")
    T.check(r.reason == "inconsistent" and not r.converged and not r.rtol_met and r.iterations == 0
            and len(r.residual_norms) == 0 and len(r.data_norms) == st.num_components + 1
            and all(np.array_equal(np.asarray(a), b) for a, b in zip(out[:4], z)),
            "data: an unbalanced right-hand side is refused, the input comes back")


def strength(sdf):
    weak, rtol = 1e-3, 1e-11
    a, b = T.ball(sdf, (9.0, 16.0, 16.0), 5.0), T.ball(sdf, (22.0, 16.0, 16.0), 5.0)
    both = F(a | b, np.uint8)
    s = T.solver(sdf)
    z = T.smooth_fields()[:3] + [np.zeros((N, N, N), order="F")]
    z = T.balanced(s, T._flow._SteadyRegion(s, both), z)
    for q in z:
        q[15:29] *= weak  # the held data of the second ball
    err = []
    st = pf.SteadyStokes(s)
    st.set_region(both)
    out = st.solve(*z, rtol=rtol)
    for cells in (a, b):
        one = pf.SteadyStokes(s)
        one.set_region(F(cells, np.uint8))
        alone = one.solve(*z, rtol=1e-12)
        unk = [np.asarray(m) == 1 for m in one.unknown_masks()[:3]]
        d = max(float(np.abs(np.asarray(out[t]) - np.asarray(alone[t]))[unk[t]].max()) for t in range(3))
        err.append(d / max(float(np.abs(np.asarray(alone[t])[unk[t]]).max()) for t in range(3)))
    r = out[4]
    print(f"  strength 1 : {weak:g}: iterations {r.iterations}, {r.reason}, floor {r.floor_segments}, velocity error "
          f"strong {err[0]:.2e}, weak {err[1]:.2e}")
    T.check(r.converged and max(err) <= 1e-9, "strength: each component to 1e-9 of its own velocity")


def step_test(sdf):
    s = T.solver(sdf)
    s.set_body_force((1.0, 0.3, -0.2))
    st = pf.SteadyStokes(s)
    st.set_region(np.ones((N, N, N), np.uint8, order="F"))
    out = st.solve(*[np.zeros((N, N, N), order="F") for _ in range(4)], rtol=1e-12)
    k = list(s.unit_scales["velocity_to_internal"]) + [s.unit_scales["pressure_to_internal"]]
    z = [F(np.asarray(q) * c) for q, c in zip(out[:4], k)]
    s2 = T.solver(sdf)
    s2.set_body_force((1.0, 0.3, -0.2))
    for name, q in zip("uvwp", z):
        s2.set_field(name, q)
    for _ in range(100):
        s2.step()
    umax = max(float(np.abs(q).max()) for q in z[:3])
    move = max(float(np.abs(np.asarray(s2.get_field(n)) - q).max()) for n, q in zip("uvw", z)) / umax
    print(f"  step: direct solve {out[4].iterations} iterations, {out[4].reason}; 100 steps move it by {move:.2e} u_max")
    T.check(out[4].converged and umax > 0.0 and move <= 1e-12, "step: 100 steps from the direct solution, 1e-12 u_max")


def main():
    sdf = T.spheres_sdf()
    stale(sdf)
    cured(sdf)
    inconsistent(sdf)
    strength(sdf)
    step_test(sdf)
    if T.FAILS:
        print(f"FAILED {len(T.FAILS)}: " + "; ".join(T.FAILS))
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

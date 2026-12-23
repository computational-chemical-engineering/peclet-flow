#!/usr/bin/env python
"""SteadyStokes: refusals after set_region, data edge cases, and the step at its solution.

Case of test_steady_stokes.py (32^3 periodic box, 8 cut-cell spheres).

  stale     every Solver call that changes the operator or the geometry after set_region is refused
            by name in solve (the table CHANGES), and u, v, w, p of the Solver stay bitwise as they were
  not stale a setter given the present value refuses nothing, nor does a value set back after a step
  cured     set_region after each of them, and after each mode switched on for some steps and off again
            (DETOURS), = a solver built directly in the final state, bitwise, for a flow and not u = 0
  residual  steady_residual after the same modes = the fresh solver's, bitwise
  scope     a feature outside the scope, switched on after set_region (the table OUTSIDE), is refused by name
            at every entry point, and u, v, w, p stay as they were; so do they after a bad argument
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


DT = 6.0 * H * H * T.RHO / T.MU  # the step of T.solver
BODY = (1.0, 0.3, -0.2)
FLOWS = 1e-3 * L * L / T.MU  # a velocity that is a flow, not round-off (the driven box reaches 0.5 to 4)


def region():
    """The whole periodic box. A uniform force in a closed region at rest is balanced by the pressure:
    its exact velocity is 0 for ANY momentum stencil, so a comparison there tests nothing."""
    return np.ones((N, N, N), np.uint8, order="F")


def held():
    z = [np.zeros((N, N, N), order="F") for _ in range(4)]
    z[3] = T.smooth_fields()[3]
    return z


def umax(z):
    return max(float(np.abs(np.asarray(q)).max()) for q in z[:3])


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


def steps(s, n=20):
    for _ in range(n):
        s.step()


def implicit_advection_on_off(s):
    s.set_advection(True)
    s.set_implicit_advection(True)
    steps(s)  # from rest the first step advects with u = 0: its stencil is the Stokes one
    s.set_advection(False)


def variable_viscosity_on_off(s):
    s.diagnostics.set_property_mode("variable")
    s.set_field("mu", F(2.0 * np.asarray(s.get_field("mu"))))
    steps(s)
    s.diagnostics.set_property_mode("constant")


def variable_density_on_off(s):
    s.diagnostics.set_density_mode("variable")
    s.set_field("rho", F(2.0 * np.asarray(s.get_field("rho"))))
    steps(s)
    s.diagnostics.set_density_mode("constant")


def porous_on_off(s):
    s.set_porous_continuity(True)
    s.set_field("eps", F(np.full((N, N, N), 0.5)))
    steps(s)
    s.set_porous_continuity(False)


def explicit_advection_on_off(s):
    s.set_advection(True)
    steps(s)
    s.set_advection(False)


def viscosity_doubled_and_back(s):
    s.set_mu(2.0 * T.MU)
    steps(s)
    s.set_mu(T.MU)


def there_and_back(setter, value):
    """The values are as before, but the momentum operator is marked for a rebuild."""
    def change(s):
        getattr(s, setter)(2.0 * value)
        getattr(s, setter)(value)
    return change


def velocity_multigrid_on_off(s):
    s.set_velocity_multigrid(True)
    steps(s)
    s.set_velocity_multigrid(False)


def rescaled_units(s):
    """The first set_rho pins the reference density: rho', mu', dt' keep their values, p' does not."""
    s.set_rho(2.0)
    s.set_mu(2.0 * T.MU)


def make_plain(sdf):
    s = T.solver(sdf)
    s.set_body_force(BODY)
    return s


def make_smaller(sdf):
    return make_plain(sdf + 0.32 * H)


def make_scene(_, x=0.5):
    s = make_plain(np.full((N, N, N), 1.0))
    one_sphere(s, x)
    s.set_solid_from_scene(cutcell_pressure=True)
    return s


def make_slip(sdf):
    s = make_plain(sdf)
    s.set_wall_slip_length(0.2 * H)
    return s


def make_slip_by_contact_angle(sdf):
    s = make_slip(sdf)
    slip_by_contact_angle(s)
    return s


def make_unset_rho(sdf, rho=None, mu=T.MU):
    s = pf.Solver((N, N, N), extent=(L, L, L))
    s.set_body_force(BODY)
    if rho is not None:
        s.set_rho(rho)
    s.set_mu(mu)
    s.set_dt(6.0 * H * H / T.MU)
    s.set_advection(False)
    s.set_solid(F(sdf), cutcell_pressure=True)
    return s


# (name, the solver, the change after set_region, a solver built directly in the state after the change)
CHANGES = (
    ("set_solid", make_plain, lambda s: s.set_solid(F(T.spheres_sdf() + 0.32 * H), cutcell_pressure=True), make_smaller),
    ("set_pressure_geometry", make_plain, lambda s: s.set_pressure_geometry(F(T.spheres_sdf() + 0.32 * H)), make_smaller),
    ("set_solid_from_scene", make_plain, from_scene, make_scene),
    ("rebuild_geometry", make_scene, moved_scene, lambda sdf: make_scene(sdf, 0.52)),
    ("a wall velocity set and unset", make_scene, wall_moved_and_stopped, make_scene),
    ("set_wall_slip_length", make_plain, lambda s: s.set_wall_slip_length(0.2 * H), make_slip),
    ("set_contact_angle_dynamic (slip on)", make_slip, slip_by_contact_angle, make_slip_by_contact_angle),
    ("implicit advection on and off", make_plain, implicit_advection_on_off, make_plain),
    ("variable viscosity x 2 on and off", make_plain, variable_viscosity_on_off, make_plain),
    ("variable density x 2 on and off", make_plain, variable_density_on_off, make_plain),
    ("porous continuity on and off", make_plain, porous_on_off, make_plain),
    ("the first set_rho (reference scales)", make_unset_rho, rescaled_units, lambda sdf: make_unset_rho(sdf, 2.0, 2.0 * T.MU)),
    ("set_mu x 2 and back", make_plain, there_and_back("set_mu", T.MU), make_plain),
    ("set_rho x 2 and back", make_plain, there_and_back("set_rho", T.RHO), make_plain),
    ("set_dt x 2 and back", make_plain, there_and_back("set_dt", DT), make_plain),
    ("set_mu x 2, 20 steps and back", make_plain, viscosity_doubled_and_back, make_plain),
)

# Detours that leave K as it was: only the cure is tested.
DETOURS = (
    ("explicit advection on and off", make_plain, explicit_advection_on_off, make_plain),
    ("velocity multigrid on and off", make_plain, velocity_multigrid_on_off, make_plain),
)


def refusal(s, call, word):
    """(refused with `word`, how many of the Solver's u, v, w, p the refused call changed)"""
    for name, q in zip("uvwp", T.smooth_fields()):
        s.set_field(name, F(q))
    before = [np.array(s.get_field(name)) for name in "uvwp"]
    refused = T.raises(call, word)
    return refused, sum(not np.array_equal(np.asarray(s.get_field(name)), q) for name, q in zip("uvwp", before))


def stale(sdf):
    z = held()
    for name, make, change, _ in CHANGES:
        s = make(sdf)
        st = pf.SteadyStokes(s)
        st.set_region(region())
        out = st.solve(*z)
        change(s)
        refused, changed = refusal(s, lambda: st.solve(*z), "changed since the region was set; call set_region(mask) again")
        T.check(out[4].converged and umax(out) > FLOWS and refused and changed == 0,
                f"stale: {name} after set_region is refused by name (fields changed: {changed} of 4)")
    s = make_plain(sdf)
    pf.SteadyStokes(s).set_region(region())
    o = [np.asarray(g()).ravel(order="F").tolist() for g in (s.get_ox, s.get_oy, s.get_oz)]
    T.check(T.raises(lambda: s.diagnostics.set_openness_override(*o), "BEFORE the geometry"),
            "stale: set_openness_override after the geometry refuses itself")
    s = make_plain(sdf)
    st = pf.SteadyStokes(s)
    st.set_region(region())
    first = st.solve(*z)
    s.step()
    again = st.solve(*z)
    T.check(again[4].converged and umax(first) > FLOWS and same(first, again), "stale: a step in scope changes nothing, bitwise")


def not_stale(sdf):
    """What solve accepts: a setter with the present value, and a value set back once a step has rebuilt the operator."""
    z = held()
    for setter, value in (("set_mu", T.MU), ("set_rho", T.RHO), ("set_dt", DT)):
        s = make_plain(sdf)
        st = pf.SteadyStokes(s)
        st.set_region(region())
        first = st.solve(*z)
        getattr(s, setter)(value)
        second = st.solve(*z)
        there_and_back(setter, value)(s)
        s.step()
        third = st.solve(*z)
        T.check(first[4].converged and umax(first) > FLOWS and same(first, second) and same(first, third),
                f"not stale: {setter} with the present value, and x 2 and back followed by a step, change nothing, bitwise")


def force_from_model(s):
    s.add_field("T")
    s.set_property_model("force_x", "linear", "T", [0.0, 1.0])


def moving_wall(s):
    s.set_instance_motion(0, lin_vel=[1e-2, 0.0, 0.0])


def divergence_source(s):
    s.set_divergence_source(np.zeros((N, N, N), order="F"))


# (name, the solver, the change after set_region, a word of the refusal)
OUTSIDE = (
    ("a force written by a property model", make_plain, force_from_model, "static cell forces only"),
    ("a transform without rebuild_geometry", make_scene, lambda s: s.set_instance_transform(0, [0.52, 0.5, 0.5]), "rebuild_geometry() first"),
    ("a moving wall", make_scene, moving_wall, "static geometry only"),
    ("advection", make_plain, lambda s: s.set_advection(True), "Stokes only"),
    ("variable viscosity", make_plain, lambda s: s.diagnostics.set_property_mode("variable"), "constant density and viscosity only"),
    ("variable density", make_plain, lambda s: s.diagnostics.set_density_mode("variable"), "constant density and viscosity only"),
    ("porous continuity", make_plain, lambda s: s.set_porous_continuity(True), "constant density and viscosity only"),
    ("implicit drag", make_plain, lambda s: s.enable_drag(), "porous continuity and implicit drag"),
    ("a VoF phase", make_plain, lambda s: s.enable_vof(), "single phase only"),
    ("the non-incremental scheme", make_plain, lambda s: s.diagnostics.set_incremental_pressure(False), "incremental pressure scheme only"),
    ("a divergence source", make_plain, divergence_source, "no phase change or divergence source"),
    ("a superficial velocity", make_plain, lambda s: s.set_superficial_velocity(True, "x", 1.0), "not with set_superficial_velocity"),
)


def outside_scope(sdf):
    """What is outside the steady equations: every entry point refuses it by name and leaves the flow fields alone."""
    z = held()
    for name, make, change, word in OUTSIDE:
        s = make(sdf)
        st = pf.SteadyStokes(s)
        st.set_region(region())
        good = st.solve(*z)
        s.diagnostics.steady_residual(*z)
        change(s)
        # solve first: a refused set_region drops the region.
        rows = [refusal(s, lambda: st.solve(*z), w) for w in (word, "SteadyStokes.solve: ")]
        calls = (lambda: st.set_region(region()), lambda: pf.SteadyStokes(s), lambda: s.diagnostics.steady_residual(*z))
        rows += [refusal(s, c, word) for c in calls]
        T.check(good[4].converged and umax(good) > FLOWS and all(r == (True, 0) for r in rows),
                f"scope: {name} is refused by name, fields kept (solve twice, set_region, new object, steady_residual: {rows})")


def bad_arguments(sdf):
    z, small = held(), np.zeros((N, N, N - 1), order="F")
    s = make_plain(sdf)
    st = pf.SteadyStokes(s)
    rows = [refusal(s, lambda: st.solve(*z), "call set_region(mask) first"),
            refusal(s, lambda: st.set_region(F(small, np.uint8)), "(nx, ny, nz) mask")]
    st.set_region(region())
    rows += [refusal(s, lambda: st.solve(z[0], z[1], z[2], small), "(nx, ny, nz) array")]
    rows += [refusal(s, lambda: st.solve(*z, **{key: value}), key) for key, value in (("rtol", 0.0), ("max_iter", 0), ("restart", 64))]
    T.check(all(r == (True, 0) for r in rows), f"arguments: a bad call is refused, fields kept ({rows})")


def same(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a[:4], b[:4]))


def difference(a, b):
    """max |du| / max |u| over the velocity components."""
    return umax([np.asarray(x) - np.asarray(y) for x, y in zip(a[:3], b[:3])]) / umax(b)


def cured(sdf):
    """set_region after a change = a fresh solver in the same state; steady_residual too."""
    z = held()
    probe = [F(q * k) for q, k in zip(T.smooth_fields(), (1.0, 2.0, 3.0, 0.5))]  # any state: r(z) is affine in it
    for name, make, change, fresh in CHANGES + DETOURS:
        s, ref = make(sdf), fresh(sdf)
        st = pf.SteadyStokes(s)
        st.set_region(region())
        change(s)
        r = [s.diagnostics.steady_residual(*probe), ref.diagnostics.steady_residual(*probe)]
        T.check(same(*r) and umax(r[1]) > 0.0, f"residual: steady_residual after {name} = a fresh solver, bitwise")
    for name, make, change, fresh in CHANGES + DETOURS:
        s = make(sdf)
        out = []
        st = pf.SteadyStokes(s)
        st.set_region(region())
        change(s)
        for q in (st, pf.SteadyStokes(fresh(sdf))):
            q.set_region(region())
            out.append(q.solve(*z))
        err, u = difference(*out), umax(out[1])
        print(f"  cured: {name}: velocity error {err:.2e} of max|u| {u:.2e}, iterations {out[0][4].iterations} / {out[1][4].iterations}")
        T.check(out[0][4].converged and out[1][4].converged and u > FLOWS and same(*out),
                f"cured: set_region after {name} = a fresh solver, bitwise")


def setters(sdf):
    """The Schur setters on a stale region."""
    z = held()
    s = make_plain(sdf)
    st = pf.SteadyStokes(s)
    st.set_region(region())
    s.set_solid(F(sdf + 0.32 * H), cutcell_pressure=True)
    st.diagnostics.set_schur_deflation(0.05)
    st.diagnostics.set_schur_cycles(4)
    st.diagnostics.set_schur_approximation("simple")
    T.check(T.raises(lambda: st.solve(*z), "call set_region(mask) first"),
            "setters: on a stale region they drop it, solve asks for set_region")
    st.diagnostics.set_schur_deflation(0.1)
    st.diagnostics.set_schur_cycles(8)
    st.diagnostics.set_schur_approximation("darcy")
    out = []
    for q in (st, pf.SteadyStokes(make_smaller(sdf))):
        q.set_region(region())
        out.append(q.solve(*z))
    T.check(out[0][4].converged and umax(out[1]) > FLOWS and same(*out),
            "setters: set back, then set_region = a fresh solver, bitwise")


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
            and len(st.diagnostics.residual_norms) == 0 and len(st.diagnostics.data_norms) == st.num_components + 1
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
        unk = [np.asarray(m) == 1 for m in one.get_unknown_masks()[:3]]
        d = max(float(np.abs(np.asarray(out[t]) - np.asarray(alone[t]))[unk[t]].max()) for t in range(3))
        err.append(d / max(float(np.abs(np.asarray(alone[t])[unk[t]]).max()) for t in range(3)))
    r = out[4]
    print(f"  strength 1 : {weak:g}: iterations {r.iterations}, {r.reason}, floor {r.num_floor_segments}, velocity error "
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
    not_stale(sdf)
    cured(sdf)
    outside_scope(sdf)
    bad_arguments(sdf)
    setters(sdf)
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

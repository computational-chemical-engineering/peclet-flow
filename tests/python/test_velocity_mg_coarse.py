#!/usr/bin/env python
"""diagnostics.set_velocity_mg_coarse: when the option acts, and that it follows dt and the geometry
(doc/velocity_mg_sw_design.md sections 3.5, 3.6).

  release   mu dt/(rho h^2) <= 16: bitwise the released three-level staircase, two steps with projection
  levels    the number of levels against the rule, the limit max_levels, 0 with another solver
  dt        a time step that crosses 16 and back: bitwise a new solver at each side
  geometry  set_solid after a step: bitwise a new solver with that geometry (the coarse distances are kept
            between steps otherwise)
  solution  eight spheres in 16^3 with 4^3 the coarsest level, where plain cut-cell cycles diverge: the
            velocity of Gauss-Seidel within 1e-9
  walls     cut-cell levels between domain faces (inflow, outflow, walls; walls on all sides): the velocity of
            Gauss-Seidel within 1e-9; at mu dt/(rho h^2) = 16 bitwise the release
  stall     no stall is reported by a solve that converges, nor by one that ends at round-off above a tolerance of
            1e-15; step() warns once, and the solves are counted, where the cut-cell solve is given up far above
            round-off (a sphere about one cell high at aspect ratio 16; the release fails there too)
  refusals  ValueError at step(), no field changed: implicit advection, drag, the Chebyshev smoother

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_velocity_mg_coarse.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys
import warnings

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

MODES = {"cut-cell": dict(mode="cut_cell"), "staircase, recombined": dict(mode="staircase", recombine=True)}
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")


def spheres(N, radius):
    """Eight spheres on a simple cubic lattice; radius in cells."""
    x = np.arange(N) + 0.5
    d = np.minimum(abs(x - 0.25 * N), abs(x - 0.75 * N))
    return np.asfortranarray(np.sqrt(d[:, None, None] ** 2 + d[None, :, None] ** 2 + d[None, None, :] ** 2) - radius)


def solver(sdf, beta, option=None, project=True, faces=None, extent=None):
    s = pf.Solver(cells=sdf.shape, extent=extent) if extent else pf.Solver(*sdf.shape)
    s.set_rho(1.0)
    s.set_mu(1.0)
    s.set_dt(beta)
    s.set_body_force((1.0, 0.2, 0.0))
    s.set_advection(False)
    s.set_velocity_multigrid(True, levels=3, vcycles=60)
    s.set_velocity_residual_tolerance(1e-10)
    if project:
        s.set_pressure_pcg(True, 200, 1e-9)
    for face, bc in (faces or {}).items():
        s.set_domain_bc(face, *bc)
    s.set_solid(sdf, cutcell_pressure=project)
    if option:
        s.diagnostics.set_velocity_mg_coarse(**option)
    return s


def state(s):
    return [np.array(f()) for f in (s.get_u, s.get_v, s.get_w, s.get_p)]


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(state(a), state(b)))


def levels(s):
    return list(s.diagnostics.velocity_multigrid_levels())


A, B = spheres(32, 5.8), spheres(32, 5.0)
for beta in (10.0, 16.0):
    ref = solver(A, beta)
    ref.step(), ref.step()
    for name, option in MODES.items():
        s = solver(A, beta, option)
        s.step(), s.step()
        check(f"release beta {beta:g} {name}", same(s, ref) and levels(s) == [3, 3, 3], levels(s))

for name, option in MODES.items():
    for beta, limit, want in ((17.0, 0, 4), (1e4, 0, 4), (1e4, 3, 3), (1e4, 2, 2)):
        s = solver(A, beta, dict(option, max_levels=limit), project=False)
        s.step()
        check(f"levels beta {beta:g} max_levels {limit} {name}", levels(s) == [want] * 3, levels(s))
    s.diagnostics.set_velocity_solver("gauss_seidel")
    s.step()
    check(f"levels gauss_seidel {name}", levels(s) == [0, 0, 0], levels(s))

    s = solver(A, 10.0, option, project=False)
    for beta in (10.0, 1e4, 10.0):
        fresh = solver(A, beta, option, project=False)
        fresh.set_state(*state(s)[:3])
        s.set_dt(beta)
        s.step(), fresh.step()
        check(f"dt to beta {beta:g} {name}", same(s, fresh) and levels(s) == levels(fresh), levels(s))

    s = solver(A, 1e4, option)
    s.step()
    s.set_solid(B, cutcell_pressure=True)
    fresh = solver(B, 1e4, option)
    s.step(), fresh.step()
    check(f"geometry {name}", same(s, fresh))

small = spheres(16, 2.9)
gs = solver(small, 1e4, project=False)
gs.diagnostics.set_velocity_solver("gauss_seidel")
gs.diagnostics.set_velocity_solver_params(100000)
gs.set_velocity_residual_tolerance(1e-12)
gs.step()
for name, option in dict(MODES, plain=dict(mode="cut_cell", recombine=False)).items():
    s = solver(small, 1e4, option, project=False)
    s.set_velocity_residual_tolerance(1e-12)
    s.step()
    difference = max(abs(a - b).max() for a, b in zip(state(s)[:3], state(gs)[:3])) / abs(state(gs)[0]).max()
    ok = difference <= 1e-9 if name != "plain" else difference > 1e-3
    check(f"solution {name}", ok, f"difference {difference:.1e}, momentum cycles "
          f"{s.diagnostics.last_step_timers()['momentum_sweeps']}" + (" (must fail)" if name == "plain" else ""))

CHANNEL = {"-x": ("inflow", (1.0, 0.0, 0.0)), "+x": ("outflow",), "-y": ("wall",), "+y": ("wall",)}
BOX = {side + axis: ("wall",) for side in "-+" for axis in "xyz"}
for name, faces in {"channel": CHANNEL, "closed box": BOX}.items():
    ref = solver(A, 16.0, faces=faces)
    s = solver(A, 16.0, MODES["cut-cell"], faces=faces)
    ref.step(), s.step()
    check(f"walls release beta 16 {name}", same(s, ref) and levels(s) == [3, 3, 3], levels(s))
    gs = solver(small, 1e3, project=False, faces=faces)
    gs.diagnostics.set_velocity_solver("gauss_seidel")
    gs.diagnostics.set_velocity_solver_params(100000)
    s = solver(small, 1e3, MODES["cut-cell"], project=False, faces=faces)
    for x in (gs, s):
        x.set_velocity_residual_tolerance(1e-12)
        x.step()
    difference = max(abs(a - b).max() for a, b in zip(state(s)[:3], state(gs)[:3])) / abs(state(gs)[0]).max()
    check(f"walls solution {name}", difference <= 1e-9, f"difference {difference:.1e}, momentum cycles "
          f"{s.diagnostics.last_step_timers()['momentum_sweeps']}")



def stall(s):
    """One step: stall warnings, stalled solves counted, largest residual, cycles."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        s.step()
    told = sum(issubclass(w.category, RuntimeWarning) and "momentum solve" in str(w.message) for w in seen)
    d = s.diagnostics
    return told, d.num_momentum_stalled_solves, d.last_momentum_residual(), d.last_step_timers()["momentum_sweeps"]


for name, option in MODES.items():
    for tol in (1e-10, 1e-15):
        s = solver(A, 1e4, option, project=False)
        s.set_velocity_residual_tolerance(tol)
        told, count, residual, cycles = stall(s)
        ended = residual <= tol if tol == 1e-10 else tol < residual < 1e-11 and cycles < 180  # 60 per component
        check(f"stall tolerance {tol:g} {name}", ended and told == 0 and count == 0,
              f"{told} warning(s), {count} counted, residual {residual:.1e}, cycles {cycles}")

x = np.arange(16) - 7.5
flat = np.asfortranarray(np.sqrt(x[:, None, None] ** 2 + x[None, :, None] ** 2 + (16 * x[None, None, :]) ** 2) - 9.6)
told, count, residual, cycles = stall(solver(flat, 1e4, MODES["cut-cell"], project=False, extent=(16.0, 16.0, 256.0)))
check("stall given up", told == 1 and count >= 1 and residual > 1 and cycles < 180,
      f"{told} warning(s), {count} counted, residual {residual:.1e}, cycles {cycles}")

for option, faces in ((MODES["cut-cell"], {"-x": ("outflow",), "+x": ("inflow", (-1.0, 0.0, 0.0))}), (MODES["staircase, recombined"], CHANNEL)):
    s = solver(small, 1e3, option, project=False, faces=faces)
    try:
        s.step()
        check("refusal of domain faces", False, "no error")
    except ValueError as e:
        check("refusal of domain faces", True, str(e))


def add_drag(s):
    s.enable_drag()
    s.set_field("drag_beta", np.full(A.shape, 5.0, order="F"))


for name, option in MODES.items():
    for reason, change in {"implicit advection": lambda s: (s.set_advection(True), s.set_implicit_advection(True)),
                           "drag": add_drag,
                           "Chebyshev": lambda s: s.diagnostics.set_velocity_mg_smoother("chebyshev")}.items():
        s = solver(A, 10.0, option, project=False)
        s.step()  # fields that are not zero
        change(s)
        before = state(s)
        try:
            s.step()
            check(f"refusal {reason} {name}", False, "no error")
        except ValueError as e:
            check(f"refusal {reason} {name}", all(np.array_equal(a, b) for a, b in zip(before, state(s))), str(e))
    try:
        s.diagnostics.set_velocity_mg_coarse(**dict(option, max_levels=1))
        check(f"max_levels 1 {name}", False, "no error")
    except ValueError:
        check(f"max_levels 1 {name}", True)

print("FAIL" if failures else "PASS")
sys.exit(failures > 0)

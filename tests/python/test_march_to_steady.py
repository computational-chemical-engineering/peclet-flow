#!/usr/bin/env python3
"""ctest `march_to_steady`: peclet.flow.march_to_steady and its Anderson accelerator
(doc/steady_acceleration.md rev 2, work orders WO-4, WO-7).

* G0(b) — `march_to_steady(accelerate=False)` IS the study's march (tests/study/
  study_avg_velocity_spheres.py, the instrument copied verbatim below as `study_march`): the §11
  case (one sphere, phi = 0.125, periodic unit cube, rho = mu = F = 1, nu dt / h^2 = 6, Stokes,
  PCG(200, 1e-8), 200 velocity sweeps), N = 16, staggered and collocated 'ghost': identical step
  count and bit-identical <u_x>.
* a small G1 — the same case at N = 12, tight inner solves (PCG(400, 1e-12), velocity residual
  tolerance 1e-12, rtol 1e-10), accelerated and plain both `converged=True` with
  |K_acc / K_plain - 1| <= 1e-8, on both grids.
* G7a — staggered N = 16 at mu = 0.0158, dt = 1.234e-2, SOU advection, whose plain march diverges:
  `converged=False` with reason "diverged" or "max_steps" for accelerate=False and for
  accelerate=True at windows 3, 5 and 8 (rev 2: no instability guard; the plain steps of the
  certification expose the growth).
* the adapter (review R4, R5), N = 12 production, both grids: `set_dt` between calls resets the
  history (`num_resets` + 1) and that call does not mix (bitwise the plain step of a twin solver,
  while without `set_dt` a mix was pending); the same for staggered `set_advection(True)` (the
  advection settings are in the signature, review R5); a refused feature enabled after construction
  (`set_pressure_warmstart(True)`) is refused at the next call; collocated `set_advection(True)`
  after construction (4 -> 7 state fields) is reported as a configuration change and resets.
* cell force, both grids, N = 12 tight: the uniform drive written as static force_x|y|z
  in every cell and the same drive by set_body_force reach the same state (max|du|/max|u| <= 1e-12;
  every face mean of the field is f, so the two RHS paths agree); a smooth non-uniform static load
  converges accelerated and plain with |<u>_acc / <u>_plain - 1| <= 1e-8, and 10 plain steps after
  the accelerated result move u by <= 1e-9 of max|u| (a fixed point of the plain map); a closure
  writing force_z is refused with its own message; a write of the fields between accelerator calls
  resets the history (num_resets + 1, that call bitwise the plain step) and 10 calls without one
  do not reset.
* four pure-Python tests of the driver's certification (`peclet.flow.steady._certify`) on scripted
  monitor sequences: (i) four blocks with R > 1, then a geometric tail inside the budget -> "pass";
  (ii) a clean tail at R = 0.99 that fails the remainder bound -> "slow" at the first such block;
  (iii) a sequence that never passes -> "budget" after exactly 2 (num_passes + 3) blocks;
  (iv) two passing blocks at R = 0.9, then R = 1.1 for every later block -> "budget" after exactly
  2 (num_passes + 3) blocks, never "pass" (R >= 1 resets the pass count — what rev 2 relies on).
* the warning for an rtol the stop test does not guarantee (below roundoff / (1 - slow_rate **
  check_every) = 6.7e-10 with the defaults), on a scripted geometric decay: one RuntimeWarning at
  the caller's line for 1e-10 and 1e-12, none for 1e-9 and 1e-4 nor for 1e-12 with roundoff 1e-15;
  none for the two values the text advises; the result is the same with the warning shown or
  ignored.

Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import math
import re
import sys
import warnings

import numpy as np

try:
    import peclet.flow as pf
    from peclet.flow import steady
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

PHI = 0.125
L = 1.0
FAILED = []


def check(ok, what):
    print(f"  [{'ok' if ok else 'FAIL'}] {what}", flush=True)
    if not ok:
        FAILED.append(what)


# ---- the study's instrument, verbatim (tests/study/study_avg_velocity_spheres.py, march()) ------
TOL_K, CHECK_EVERY, N_PASS, MAX_STEPS = 1e-4, 5, 3, 1500
RHO_SLOW = 0.997
ROUNDOFF = 1e-11


def study_march(step, umean):
    prev = dprev = None
    passes = 0
    for it in range(MAX_STEPS):
        step()
        if it % CHECK_EVERY != CHECK_EVERY - 1:
            continue
        m = umean()
        if prev is not None:
            d = m - prev
            ok = abs(d) <= ROUNDOFF * abs(m)
            if not ok and dprev:
                R = d / dprev
                ok = 0.0 < R < 1.0 and \
                    abs(d) / (1.0 - max(R, RHO_SLOW ** CHECK_EVERY)) < TOL_K * abs(m)
            passes = passes + 1 if ok else 0
            if passes >= N_PASS:
                return it + 1, True
            dprev = d
        prev = m
    return MAX_STEPS, False


def sphere_solver(Cls, N, *, tight, mu=1.0, dt=None, advection=None):
    s = Cls((N, N, N), extent=(L, L, L))
    s.set_rho(1.0)
    s.set_mu(mu)
    h = L / N
    s.set_dt(dt if dt is not None else 6.0 * h * h / mu)
    s.set_body_force((1.0, 0.0, 0.0))
    if advection:
        s.set_advection(True)
        s.set_advection_scheme(advection)
    else:
        s.set_advection(False)
    s.diagnostics.set_velocity_solver_params(200)
    s.set_pressure_multigrid(True, levels=max(2, int(np.log2(N)) - 1))
    if tight:
        s.set_pressure_pcg(True, max_iter=400, rtol=1e-12)
        s.set_velocity_residual_tolerance(1e-12)
    else:
        s.set_pressure_pcg(True, max_iter=200, rtol=1e-8)
    cx, cy, cz = s.cell_centers()
    X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij")
    R = (3.0 * PHI / (4.0 * math.pi)) ** (1.0 / 3.0) * L
    sdf = np.sqrt((X - 0.5 * L) ** 2 + (Y - 0.5 * L) ** 2 + (Z - 0.5 * L) ** 2) - R
    s.set_solid(np.asfortranarray(sdf), cutcell_pressure=True)
    return s


def umean(s):
    return float(s.get_u().mean())


SCHEMES = (("staggered", pf.Solver), ("collocated", pf.SolverColocated))


def gate_g0b():
    print("G0(b): march_to_steady(accelerate=False) == the study's march, N = 16", flush=True)
    for name, Cls in SCHEMES:
        a = sphere_solver(Cls, 16, tight=False)
        steps_a, ok_a = study_march(a.step, lambda a=a: umean(a))
        u_a = umean(a)
        b = sphere_solver(Cls, 16, tight=False)
        res = pf.march_to_steady(b, lambda b=b: umean(b), rtol=TOL_K, max_steps=MAX_STEPS,
                                 accelerate=False)
        check(ok_a and res.converged and res.steps == steps_a and res.monitor == u_a
              and umean(b) == u_a and res.accelerated_steps == 0,
              f"{name}: study {steps_a} steps <u_x> {u_a!r}; march_to_steady {res.steps} steps "
              f"<u_x> {res.monitor!r} ({res.reason})")


def gate_g1_small():
    print("G1 (small): tight, N = 12, |K_acc / K_plain - 1| <= 1e-8", flush=True)
    for name, Cls in SCHEMES:
        out = {}
        for acc in (False, True):
            s = sphere_solver(Cls, 12, tight=True)
            res = pf.march_to_steady(s, lambda s=s: umean(s), rtol=1e-10, max_steps=20000,
                                     accelerate=acc)
            out[acc] = res
        p, a = out[False], out[True]
        rel = abs(p.monitor / a.monitor - 1.0)  # K ~ 1 / <u_x>: K_acc / K_plain = u_p / u_a
        check(p.converged and a.converged and rel <= 1e-8,
              f"{name}: plain {p.steps} steps, accelerated {a.steps} ({a.accelerated_steps} "
              f"accelerated, {a.num_restarts} restarts), |K_acc/K_plain - 1| = {rel:.2e}")


def gate_g7a():
    print("G7a: a case whose plain march diverges -> converged=False for both drivers",
          flush=True)
    for acc, window in ((False, 5), (True, 3), (True, 5), (True, 8)):
        s = sphere_solver(pf.Solver, 16, tight=False, mu=0.0158, dt=1.234e-2, advection="sou")
        res = pf.march_to_steady(s, lambda s=s: umean(s), rtol=1e-4, max_steps=5000,
                                 accelerate=acc, window=window)
        check(not res.converged and res.reason in ("diverged", "max_steps"),
              f"accelerate={acc} window={window}: converged={res.converged} reason={res.reason} "
              f"steps={res.steps} (accelerated {res.accelerated_steps})")


def state_of(s):
    return [np.array(s.get_field(f)) for f in ("u", "v", "w", "p")]


def accelerated(Cls, calls):
    """A production N = 12 sphere solver and its accelerator after `calls` step(True) calls."""
    s = sphere_solver(Cls, 12, tight=False)
    acc = s.diagnostics.anderson_accelerator(window=5)
    for _ in range(calls):
        acc.step(True)
    return s, acc


def no_mix_after(Cls, change, what, make=None):
    """`change(solver)` between calls: num_resets + 1 and NO mix on that call. Twins: four
    identical solvers take the same 10 accelerated calls (bit-identical trajectories). C (True)
    and D (False) without the change differ, so a mix is pending (the check is not vacuous);
    A (True) and B (False) after the change are bitwise equal, so A's call did not mix.
    `make(Cls, calls)` builds a solver and its accelerator (default `accelerated`)."""
    make = make or accelerated
    sa, aa = make(Cls, 10)
    sb, ab = make(Cls, 10)
    sc, ac = make(Cls, 10)
    sd, ad = make(Cls, 10)
    ac.step(True)
    ad.step(False)
    pending = any(not np.array_equal(x, y) for x, y in zip(state_of(sc), state_of(sd)))
    r0 = aa.num_resets
    change(sa)
    change(sb)
    aa.step(True)
    ab.step(False)
    plain = all(np.array_equal(x, y) for x, y in zip(state_of(sa), state_of(sb)))
    check(pending and plain and aa.num_resets == r0 + 1 and aa.status == "active",
          f"{what}: num_resets {r0} -> {aa.num_resets}, the call is bitwise the plain step "
          f"{plain} (a mix was pending without the change: {pending})")


def gate_adapter():
    print("adapter: signature reset, refusal re-check, configuration change (review R4, R5)",
          flush=True)
    dt2 = 2.0 * 6.0 * (L / 12) ** 2
    # staggered set_advection between calls: the advection settings are in the signature (R5)
    no_mix_after(pf.Solver, lambda s: s.set_advection(True), "staggered: set_advection(True)")
    for name, Cls in SCHEMES:
        no_mix_after(Cls, lambda s: s.set_dt(dt2), f"{name}: set_dt between calls")
        # the refusals are re-checked at every call: a refused feature enabled after construction
        s, acc = accelerated(Cls, 3)
        s.diagnostics.set_pressure_warmstart(True)
        try:
            acc.step(True)
            msg = None
        except RuntimeError as e:
            msg = str(e)
        check(msg is not None and "pressure warm start" in msg and "accelerate=False" in msg,
              f"{name}: set_pressure_warmstart(True) after construction -> refused at the next "
              f"call: {msg!r}")
    # a change of the field count is a configuration change, not a reallocation (collocated
    # set_advection(True) adds the face field uf/vf/wf: 4 -> 7 fields)
    s, acc = accelerated(pf.SolverColocated, 3)
    r0 = acc.num_resets
    s.set_advection(True)
    try:
        acc.step(True)
        msg = None
    except Exception as e:  # std::logic_error
        msg = str(e)
    check(msg is not None and "configuration change" in msg and "reallocated" not in msg
          and acc.num_resets == r0 + 1,
          f"collocated: set_advection(True) after construction -> {msg!r}, num_resets {r0} -> "
          f"{acc.num_resets}")


def set_cell_force(s, fx, fy, fz):
    """Write the per-cell force fields in PHYSICAL force density (converted to the registry's
    internal units) and exchange their ghosts."""
    sc = s.unit_scales["force_density_to_internal"]
    shape = tuple(len(c) for c in s.cell_centers())
    for c, (name, f) in enumerate(zip(("force_x", "force_y", "force_z"), (fx, fy, fz))):
        s.set_field(name, np.asfortranarray(np.broadcast_to(f, shape) * sc[c]))
        s.diagnostics.exchange_field(name)


def cell_force_solver(Cls, N, *, uniform):
    """The §11 sphere at N, tight, with the drive moved from set_body_force to the static per-cell
    force fields: uniform = f = (1, 0, 0) in EVERY cell (every face mean is f, so the forced RHS
    equals the body-force RHS); otherwise a smooth non-uniform load with a mean drive along x."""
    s = sphere_solver(Cls, N, tight=True)
    s.set_body_force((0.0, 0.0, 0.0))
    s.enable_cell_force()
    if uniform:
        set_cell_force(s, 1.0, 0.0, 0.0)
    else:
        X, Y, Z = np.meshgrid(*s.cell_centers(), indexing="ij")
        set_cell_force(s, 1.0 + 0.5 * np.sin(2 * math.pi * Y / L), 0.3 * np.cos(2 * math.pi * Z / L),
                       0.2 * np.sin(2 * math.pi * X / L))
    return s


def rel_state(a, b):
    """max over u, v, w of max|a - b|, relative to max over u, v, w of max|b|."""
    umax = max(float(np.abs(y).max()) for y in b[:3])
    return max(float(np.abs(x - y).max()) for x, y in zip(a[:3], b[:3])) / umax


def gate_cell_force():
    print("cell force: static force_x|y|z fields are a constant RHS like set_body_force",
          flush=True)
    for name, Cls in SCHEMES:
        # (i) the same drive through the two RHS paths: one fixed point
        b = sphere_solver(Cls, 12, tight=True)
        rb = pf.march_to_steady(b, lambda b=b: umean(b), rtol=1e-10, max_steps=20000)
        c = cell_force_solver(Cls, 12, uniform=True)
        rc = pf.march_to_steady(c, lambda c=c: umean(c), rtol=1e-10, max_steps=20000)
        d = rel_state(state_of(c), state_of(b))
        bit = all(np.array_equal(x, y) for x, y in zip(state_of(c), state_of(b)))
        check(rb.converged and rc.converged and d <= 1e-12,
              f"{name}: uniform cell force vs set_body_force, both accelerated: {rc.steps} / "
              f"{rb.steps} steps, max|du|/max|u| = {d:.2e} (bitwise {bit})")
        # (ii) a non-uniform static load: accelerated == plain, and a fixed point of the plain map
        out = {}
        for acc in (False, True):
            s = cell_force_solver(Cls, 12, uniform=False)
            out[acc] = (s, pf.march_to_steady(s, lambda s=s: umean(s), rtol=1e-10, max_steps=20000,
                                              accelerate=acc))
        (_, p), (sa, a) = out[False], out[True]
        rel = abs(p.monitor / a.monitor - 1.0)
        x0 = state_of(sa)
        for _ in range(10):
            sa.step()
        fp = rel_state(state_of(sa), x0)
        check(p.converged and a.converged and rel <= 1e-8 and fp <= 1e-9,
              f"{name}: non-uniform cell force: plain {p.steps} steps, accelerated {a.steps}, "
              f"|<u>_acc/<u>_plain - 1| = {rel:.2e}; 10 plain steps after: max|du|/max|u| = "
              f"{fp:.2e}")
    # (iii) the force fields are in the map's change detection (their fingerprint): a write
    # between accelerator calls resets the history like set_body_force would, and a call that
    # leaves them alone keeps it (the 10 calls of the twins above see no reset)
    def accelerated_cf(Cls, calls):
        s = cell_force_solver(Cls, 12, uniform=False)
        acc = s.diagnostics.anderson_accelerator(window=5)
        for _ in range(calls):
            acc.step(True)
        return s, acc

    def rewrite(s):
        X, Y, Z = np.meshgrid(*s.cell_centers(), indexing="ij")
        set_cell_force(s, 1.0 + 0.5 * np.sin(2 * math.pi * Y / L), 0.3 * np.cos(2 * math.pi * Z / L),
                       0.2 * np.sin(2 * math.pi * X / L) + 1e-3)

    for name, Cls in SCHEMES:
        s, acc = accelerated_cf(Cls, 10)
        check(acc.num_resets == 0, f"{name}: static force fields, 10 calls: num_resets "
              f"{acc.num_resets} (no spurious reset)")
        no_mix_after(Cls, rewrite, f"{name}: force_z rewritten between calls", make=accelerated_cf)
    # (iv) a closure writing a force field makes it non-static: refused with its own message
    s = sphere_solver(pf.Solver, 12, tight=False)
    s.add_field("T")
    s.set_property_model("force_z", "linear", "T", [0.0, 1.0])
    try:
        pf.march_to_steady(s, lambda: umean(s), rtol=1e-4, max_steps=50)
        msg = None
    except RuntimeError as e:
        msg = str(e)
    check(msg is not None and "force_z" in msg and "closure" in msg and "accelerate=False" in msg,
          f"a closure writing force_z -> refused: {msg!r}")


def scripted(values):
    """A fake step and a monitor that returns values[k] after the k-th step."""
    state = {"k": 0}

    def step():
        state["k"] += 1

    def monitor():
        return values[state["k"] - 1]

    return step, monitor, state


def certify(values, **kw):
    step, monitor, state = scripted(values)
    counter = steady._Counter()
    args = dict(rtol=1e-4, check_every=5, num_passes=3, slow_rate=0.997, roundoff=1e-11,
                max_steps=10 ** 6, counter=counter, callback=None, phase="certify")
    args.update(kw)
    out = steady._certify(step, monitor, **args)
    return out, counter.steps


def per_block(blocks):
    """A monitor sequence (one value per step) whose block-end values are `blocks`."""
    seq = []
    for v in blocks:
        seq += [float("nan")] * 4 + [v]  # only every 5th step is read
    return seq


def gate_certify():
    print("driver certification on scripted monitor sequences", flush=True)
    budget = 2 * (3 + 3)
    # (i) block changes that GROW (R > 1) for four blocks, at |d| ~ 1e-9 of |m|, then a clean
    # geometric tail with R = 0.5: passes inside the 12-block budget.
    m0 = 1.0
    blocks = [m0]
    d = 1e-9
    for _ in range(4):
        d *= 3.0
        blocks.append(blocks[-1] + d)
    d = 2e-6
    for _ in range(6):
        d *= 0.5
        blocks.append(blocks[-1] + d)
    out, steps = certify(per_block(blocks), budget=budget, slow_exit=True,
                         growth_residual=lambda: 0.0, growth_ref=1.0)
    check(out == "pass" and steps <= 5 * budget, f"(i) R > 1 then a geometric tail: {out} after "
          f"{steps} steps ({steps // 5} blocks)")
    # (ii) a clean geometric tail at R = 0.99 (>= 0.997^5 = 0.985) whose remainder bound fails:
    # "slow" at the first block where R is defined.
    blocks = [1.0]
    d = 1e-4
    for _ in range(8):
        blocks.append(blocks[-1] + d)
        d *= 0.99
    out, steps = certify(per_block(blocks), budget=budget, slow_exit=True,
                         growth_residual=lambda: 0.0, growth_ref=1.0)
    check(out == "slow" and steps == 15, f"(ii) clean R = 0.99 tail: {out} after {steps} steps "
          "(expected 'slow' at step 15, the first block with a ratio)")
    # (iii) a sequence that never passes (alternating sign): "budget" after exactly 12 blocks.
    blocks = [1.0 + (1e-3 if k % 2 else 0.0) for k in range(40)]
    out, steps = certify(per_block(blocks), budget=budget, slow_exit=True,
                         growth_residual=lambda: 0.0, growth_ref=1.0)
    check(out == "budget" and steps == 5 * budget,
          f"(iii) never passing: {out} after {steps} steps (expected 'budget' at {5 * budget})")
    # (iv) two passing blocks (R = 0.9, |d| / (1 - 0.985) < rtol |m|), then R = 1.1 for every later
    # block: R >= 1 never passes and resets the pass count, so the third pass never comes and the
    # run ends at the budget, never "pass".
    blocks = [1.0]
    d = 1e-6
    blocks.append(blocks[-1] + d)  # first change: no ratio yet
    for _ in range(2):
        d *= 0.9
        blocks.append(blocks[-1] + d)
    for _ in range(30):
        d *= 1.1
        blocks.append(blocks[-1] + d)
    out, steps = certify(per_block(blocks), budget=budget, slow_exit=True,
                         growth_residual=lambda: 0.0, growth_ref=1.0)
    check(out == "budget" and steps == 5 * budget,
          f"(iv) two passes at R = 0.9, then R = 1.1: {out} after {steps} steps (expected 'budget' "
          f"at {5 * budget}, never 'pass')")


class DecayingSolver:
    """A fake solver whose monitor is 1 + 1e-3 * 0.997**steps (the slowest decay assumed)."""

    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1

    def monitor(self):
        return 1.0 + 1e-3 * 0.997 ** self.steps


def march_decay(action="always", **kw):
    """A plain march of a DecayingSolver: its result and the RuntimeWarnings it gave."""
    s = DecayingSolver()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter(action)
        res = pf.march_to_steady(s, s.monitor, max_steps=20000, accelerate=False, **kw)
    return res, [w for w in caught if issubclass(w.category, RuntimeWarning)]


def gate_rtol_warning():
    print("rtol below what the stop test guarantees -> one RuntimeWarning", flush=True)
    for kw, expected in (({"rtol": 1e-10}, 1), ({"rtol": 1e-12}, 1), ({"rtol": 1e-9}, 0),
                         ({"rtol": 1e-4}, 0), ({"rtol": 1e-12, "roundoff": 1e-15}, 0)):
        res, caught = march_decay(**kw)
        check(len(caught) == expected and all(w.filename == __file__ for w in caught),
              f"{kw}: {len(caught)} warnings (expected {expected}), {res.reason} after "
              f"{res.steps} steps")
    shown, caught = march_decay(rtol=1e-12)
    ignored, _ = march_decay(action="ignore", rtol=1e-12)
    check(shown == ignored, f"the result is the same with the warning shown or ignored: {shown}")
    text = str(caught[0].message) if caught else ""
    advised = re.search(r"smallest rtol guaranteed is (\S+)\. .* pass roundoff=(\S+) or", text)
    check("rtol=1e-12" in text and "max_steps" in text and advised is not None, f"text: {text!r}")
    if advised:
        rtol, roundoff = map(float, advised.groups())
        check(not march_decay(rtol=rtol)[1] and not march_decay(rtol=1e-12, roundoff=roundoff)[1],
              f"no warning at the advised rtol={rtol:g}, nor at 1e-12 with roundoff={roundoff:g}")


def main():
    gate_certify()
    gate_rtol_warning()
    gate_adapter()
    gate_cell_force()
    gate_g0b()
    gate_g1_small()
    gate_g7a()
    print("PASS" if not FAILED else f"FAIL ({len(FAILED)}): " + "; ".join(FAILED))
    return 0 if not FAILED else 1


def test_march_to_steady():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())

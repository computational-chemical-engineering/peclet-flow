#!/usr/bin/env python
"""Full viscous stress next to immersed cut-cell solids: the G-A harness of
doc/vof_viscous_stress_solids.md (§11 G-A1..G-A4, Amendment S1; work order A0).

  a4       G-A1  Amendment A4 as a gate: the sphere array of full_stress_large_dt.py (N = 32, dt 20),
                 mu = mu0 (1 + eps cos 2 pi x/N), eps in {0, 1e-9, 1e-6, 1e-4, 1e-3}; 'full' against
                 'laplacian' (both explicit), steady to a step change <= 1e-14 max|u| (the A4 march).
                 Rows: K_full/K_lap - 1, max|u_full - u_lap|/U, and the ratio of the velocity metric at
                 1e-3 to 1e-4 (pass after WO-A1: [8, 12.5]; eps 1e-9 <= 1e-6; eps 0 exactly 0).
                 The Q-S8 reaction (full vs laplacian at eps 1e-9) is attempted and its refusal recorded.
                 --a4-eps picks the eps values; --staircase runs set_solid(sdf, cutcell_pressure=False)
                 (review N1: the staircase path; same bars).
  channel  G-A2  the oblique channel: periodic N x N x 4 box, solid slabs of normal n = (1, 2, 0)/sqrt5,
                 period P = N/sqrt5 cells, thickness 0.3P, fluid gap H = 0.7P; mu(n') = mu0 (1 + 0.5
                 sin(pi n'/H)), body force G along t = (2, -1, 0)/sqrt5, rho uniform, advection off;
                 analytic u(n') = int_0^n' (A - G s)/mu(s) ds with u(H) = 0. N in {32, 64, 128};
                 e = max over fluid nodes |u - u_ex| / max u_ex (two node sets, see channel()); LS orders. A0 sensitivity check:
                 e_full,old(128) >= 3 e_lap(128) (a false premise, Amendment S2.1). After WO-A1:
                 order(full) >= order(lap) - 0.2 and e_full(128) <= 1.5 e_lap(128); and (S2.1/S2.2)
                 e_diff = max over the 'all' fluid nodes |u_full - u_lap| / max u_ex falls >= 1.8x from
                 N = 32 to 64, e_diff(64) <= 2 %, and e_diff <= the old rule's e_diff at each N
                 (1.944e-2 at N = 32, 1.137e-2 at N = 64; --ediff-old to override or extend).
  spheres  G-A3  10x mu(x) sphere array: K(dt 20) = K(dt 100) to 1e-6, steps full/laplacian <= 2;
                 D = mu_min dt/(rho h^2) = 1e4 (the FVS rotcore convention), 2000 steps, A3 no-growth
                 d_n <= 2 d_0 (u^0 = rest) and (S2.4) d_2000(full) <= 2 d_2000(laplacian), d_2000 the
                 relative d_last/d_0 of each form; K_full/K_lap - 1 reported. The S1.4 reaction test (N 32, 64) is attempted
                 and its refusal recorded.
  hashes   G-A4/G-B8  SHA-256 of u, v, w, p (and C) after 5 steps: solids + 'laplacian' (10x mu(x)
                 sphere array); solids + VoF + 'averaged' + 'laplacian' (tilted layer through a sphere
                 array, LinearMix mu and rho); solids + 'full' (the old rule; INFO, moves at WO-A1).
  dump     G-A0(ii)  the 10x mu(x) sphere array, 'full', 3 steps: the state after each step to an .npz.
  mpi_hash / serial_hash  G-A4 (ruling R4): the same case, 'full', 3 steps, gathered global state hash
                 under mpirun -np 1/2/4 --bind-to none (distributed) and on one serial Solver.

Geometry conventions: cell units (h = 1), cell centres at i + 0.5, u[i, j, k] at (i, j + .5, k + .5).
Rows go to --out (one JSON line each) and to stdout.

Run:  OMP_NUM_THREADS=4 OMP_PROC_BIND=false PYTHONPATH=<build> \
          python tests/study/full_stress_solids.py <cmd> [...] --out rows.jsonl [--dump-dir DIR]
Exit 0 = ran (verdicts are in the rows), 77 = no module.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

F = np.asfortranarray
OUT = None
SQ5 = np.sqrt(5.0)


def emit(row):
    row = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}
    line = json.dumps(row, sort_keys=True)
    print(line, flush=True)
    if OUT:
        with open(OUT, "a") as f:
            f.write(line + "\n")


def provenance():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        sha = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=False).stdout.strip()
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--", "../../src"],
                               capture_output=True, text=True, check=False).stdout.strip() != ""
    except OSError:
        sha, dirty = "?", True
    return {"git": sha, "src_dirty": dirty, "module": pf.__file__,
            "omp": os.environ.get("OMP_NUM_THREADS", "unset")}


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a), dtype=np.float64).tobytes()).hexdigest()


def state(s):
    d = {"u": np.array(s.get_u()), "v": np.array(s.get_v()), "w": np.array(s.get_w()),
         "p": np.array(s.get_p())}
    if s.has_field("C"):
        d["C"] = np.array(s.get_vof())
    return d


def state_hash(d):
    h = hashlib.sha256()
    for k in sorted(d):
        h.update(sha(d[k]).encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------
# The sphere array (full_stress_large_dt.py spheres(), G3(iii)): 8 spheres R = 0.18 N per box.

def sphere_sdf(N):
    R = 0.18 * N
    cs = np.array([0.25 * N, 0.75 * N])
    xs = np.arange(N) + 0.5
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    sdf = np.full((N, N, N), 1e30)
    for sx in cs:
        for sy in cs:
            for sz in cs:
                dx = X - sx
                dx -= N * np.round(dx / N)
                dy = Y - sy
                dy -= N * np.round(dy / N)
                dz = Z - sz
                dz -= N * np.round(dz / N)
                sdf = np.minimum(sdf, np.sqrt(dx * dx + dy * dy + dz * dz) - R)
    return sdf, X


def mu_eps(N, mu0, eps):
    """G-A1 / A4: mu0 (1 + eps cos 2 pi x/N)."""
    X = np.meshgrid(np.arange(N) + 0.5, np.arange(N), np.arange(N), indexing="ij")[0]
    return mu0 * (1.0 + eps * np.cos(2 * np.pi * X / N))


def mu_10x(N, mu0):
    """G3(iii): the smooth 10x mu(x) = mu0 10^((1 - cos 2 pi x/N)/2)."""
    X = np.meshgrid(np.arange(N) + 0.5, np.arange(N), np.arange(N), indexing="ij")[0]
    return mu0 * 10.0 ** ((1.0 - np.cos(2 * np.pi * X / N)) / 2.0)


def sphere_solver(form, mu, dt, N=32, mu0=0.1, Fb=1e-3, block=None, cutcell=True):
    """block = (origin, size) of this rank's block under init_mpi (mu is then the global field).
    cutcell = False: the staircase solid (set_solid(sdf, cutcell_pressure=False))."""
    sdf, _ = sphere_sdf(N)
    if block is None:
        s = pf.Solver(N, N, N)
    else:
        (ox, oy, oz), (lx, ly, lz) = block
        sl = np.s_[ox:ox + lx, oy:oy + ly, oz:oz + lz]
        sdf, mu = sdf[sl], mu[sl]
        s = pf.Solver(lx, ly, lz)
        s.init_mpi(N, N, N)
    s.set_rho(1.0)
    s.set_mu(mu0)
    s.set_dt(dt)
    s.set_body_force((Fb, 0.0, 0.0))
    s.set_advection(False)
    s.set_pressure_pcg(True, 400, 1e-12)
    s.set_solid(F(sdf), cutcell_pressure=cutcell)
    s.diagnostics.set_property_mode("variable", False)
    s.set_field("mu", F(mu))
    s.set_viscous_stress(form)  # explicit both ways: with a solid AUTO resolves to laplacian (A4)
    return s


def march(s, tol, max_steps):
    """Step to max|u^n - u^(n-1)| <= tol max|u^n| (u-component, as full_stress_large_dt). Returns
    (u, steps, last relative change, capped, finite)."""
    prev = np.array(s.get_u())
    d, n = float("inf"), 0
    for n in range(1, max_steps + 1):
        s.step()
        u = np.array(s.get_u())
        if not np.isfinite(u).all():
            return u, n, float("inf"), False, False
        d = np.abs(u - prev).max() / max(np.abs(u).max(), 1e-300)
        prev = u
        if d <= tol:
            return u, n, float(d), False, True
    return prev, n, float(d), True, True


def try_reaction(s):
    """Q-S8 / S1.4 read the discrete reaction; record what the solver does with it."""
    try:
        r = np.asarray(s.hydro_force_torque_reaction())
    except Exception as e:  # noqa: BLE001 -- the refusal text is the datum
        return {"reaction": None, "reaction_error": str(e)}
    return {"reaction": r.tolist(), "reaction_n_instances": int(r.shape[1]) if r.ndim == 3 else 0}


def cmd_a4(a):
    N, mu0, Fb, dt = 32, 0.1, 1e-3, 20.0
    vel = {}
    for eps in a.a4_eps:
        res = {}
        for form in ("laplacian", "full"):
            s = sphere_solver(form, mu_eps(N, mu0, eps), dt, N, mu0, Fb, cutcell=not a.staircase)
            u, n, d, capped, fin = march(s, 1e-14, 40000)
            res[form] = (mu0 * float(u.mean()) / Fb, u, n, d, capped, fin, try_reaction(s))
        Kl, ul, nl, dl, cl, fl, rl = res["laplacian"]
        Kf, uf, nf, df, cf, ff, rf = res["full"]
        U = float(np.abs(ul).max())
        vel[eps] = float(np.abs(uf - ul).max() / U)
        emit({"gate": "G-A1", "case": f"eps={eps:g}" + (" staircase" if a.staircase else ""), "N": N,
              "dt": dt, "K_lap": Kl, "K_full": Kf,
              "K_ratio_m1": Kf / Kl - 1.0, "du_over_U": vel[eps], "steps_lap": nl, "steps_full": nf,
              "last_du_lap": dl, "last_du_full": df, "capped": cl or cf, "finite": fl and ff,
              "reaction_lap": rl, "reaction_full": rf})
    if all(e in vel for e in (0.0, 1e-9, 1e-4, 1e-3)):
        emit({"gate": "G-A1", "case": "linearity", "ratio_1e-3_over_1e-4": vel[1e-3] / vel[1e-4],
              "pass_after_A1": "[8, 12.5]", "eps1e-9_du": vel[1e-9], "eps0_du": vel[0.0]})


# ---------------------------------------------------------------------------------------------
# G-A2: the oblique channel.

def channel_coords(N, P, H):
    """n' (the lower-wall distance, extended smoothly into the slab up to its mid-plane) at points
    (x, y): s = n.x mod P; solid for s in [H, P); n' = s below H + 0.15P, s - P above."""
    def nprime(x, y):
        s = np.mod((x + 2.0 * y) / SQ5, P)
        return np.where(s < H + 0.15 * P, s, s - P)
    return nprime


def channel_exact(H, mu0, G, n_gl=64):
    """u(n') = int_0^n' (A - G s)/mu(s) ds, A from u(H) = 0; Gauss-Legendre per point (mu is entire,
    64 nodes are exact to round-off on [0, H])."""
    xi, wi = np.polynomial.legendre.leggauss(n_gl)
    mu = lambda s: mu0 * (1.0 + 0.5 * np.sin(np.pi * s / H))

    def integ(b, f):  # int_0^b f(s) ds, b an array
        b = np.asarray(b, dtype=np.float64)
        sn = 0.5 * b[..., None] * (1.0 + xi)
        return 0.5 * b * (f(sn) * wi).sum(axis=-1)

    i1 = integ(np.array(H), lambda s: 1.0 / mu(s))
    i2 = integ(np.array(H), lambda s: s / mu(s))
    A = G * i2 / i1
    return lambda nn: integ(nn, lambda s: (A - G * s) / mu(s)), mu


def channel(form, N, mu0=0.1, G=1e-4, dt=100.0, nz=4, tol=1e-12, max_steps=200000):
    P = N / SQ5
    H = 0.7 * P
    nprime = channel_coords(N, P, H)
    uex, mu = channel_exact(H, mu0, G)
    xc = np.arange(N) + 0.5
    Xc, Yc = np.meshgrid(xc, xc, indexing="ij")
    npc = nprime(Xc, Yc)
    sdf = np.minimum(npc, H - npc)                      # > 0 in the fluid gap, < 0 in the slab
    rep = lambda a: F(np.repeat(a[:, :, None], nz, axis=2))
    s = pf.Solver(N, N, nz)
    s.set_rho(1.0)
    s.set_mu(mu0)
    s.set_dt(dt)
    s.set_advection(False)
    s.set_body_force((G * 2.0 / SQ5, -G / SQ5, 0.0))
    s.set_pressure_pcg(True, 400, 1e-12)
    s.set_solid(rep(sdf), cutcell_pressure=True)
    s.diagnostics.set_property_mode("variable", False)
    s.set_field("mu", rep(mu(npc)))
    s.set_viscous_stress(form)
    prev = state(s)
    d, n, capped, fin = float("inf"), 0, True, True
    for n in range(1, max_steps + 1):
        s.step()
        cur = state(s)
        m = max(np.abs(cur[k]).max() for k in "uvw")
        if not all(np.isfinite(cur[k]).all() for k in "uvw"):
            fin = False
            break
        d = max(np.abs(cur[k] - prev[k]).max() for k in "uvw") / max(m, 1e-300)
        prev = cur
        if d <= tol:
            capped = False
            break
    # exact field at the nodes: u at (i, j+.5), v at (i+.5, j), w at (i+.5, j+.5) == 0
    # Two node sets, both reported (the note says "fluid nodes"): 'all' = every node whose position
    # is in the analytic fluid gap; 'active' = those the solver does not hold at zero (a node inside
    # the gap by < h whose staircase cell is masked carries |u| ~ 1e-21: its error is |u_ex| there,
    # identical for every viscous form).
    i = np.arange(N, dtype=np.float64)
    tx, ty = 2.0 / SQ5, -1.0 / SQ5
    Xu, Yu = np.meshgrid(i, i + 0.5, indexing="ij")
    Xv, Yv = np.meshgrid(i + 0.5, i, indexing="ij")
    Xw, Yw = np.meshgrid(i + 0.5, i + 0.5, indexing="ij")
    nodes = (("u", (Xu, Yu), tx), ("v", (Xv, Yv), ty), ("w", (Xw, Yw), 0.0))
    umax = 0.0
    for _, (X, Y), _ in nodes:
        nn = nprime(X, Y)
        umax = max(umax, float(np.abs(uex(np.clip(nn, 0.0, H))[(nn > 0.0) & (nn < H)]).max()))
    err_all = err_act = 0.0
    n_held = 0
    for comp, (X, Y), tc in nodes:
        nn = nprime(X, Y)
        fluid = np.repeat(((nn > 0.0) & (nn < H))[:, :, None], nz, axis=2)
        ue = (tc * np.where(nn > 0.0, uex(np.clip(nn, 0.0, H)), 0.0))[:, :, None]
        dif = np.abs(prev[comp] - ue)
        err_all = max(err_all, float(dif[fluid].max()))
        if tc != 0.0:
            act = fluid & (np.abs(prev[comp]) > 1e-12 * umax)
            n_held += int(fluid.sum() - act.sum())
            err_act = max(err_act, float(dif[act].max()))
    fl = {comp: np.repeat(((nprime(X, Y) > 0.0) & (nprime(X, Y) < H))[:, :, None], nz, axis=2)
          for comp, (X, Y), _ in nodes}
    return err_all / umax, n, d, capped, fin, err_act / umax, n_held, prev, fl, umax


def ls_order(Ns, es):
    return float(-np.polyfit(np.log(np.asarray(Ns, float)), np.log(np.asarray(es, float)), 1)[0])


def cmd_channel(a):
    Ns = a.channel_n
    e = {(f, w): [] for f in ("laplacian", "full") for w in ("all", "active")}
    ediff = []
    for N in Ns:
        fin = {}
        for form in ("laplacian", "full"):
            r = channel(form, N)
            fin[form] = r
            e[(form, "all")].append(r[0])
            e[(form, "active")].append(r[5])
            emit({"gate": "G-A2", "case": f"{form} N={N}", "N": N, "form": form, "e_all": r[0],
                  "e_active": r[5], "held_nodes": r[6], "steps": r[1], "last_du": r[2],
                  "capped": r[3], "finite": r[4]})
        # S2.1: the rule's own artifact, max over the 'all' fluid nodes |u_full - u_lap| / max u_ex
        ul, uf, fl, umax = fin["laplacian"][7], fin["full"][7], fin["full"][8], fin["full"][9]
        ed = max(float(np.abs(uf[k] - ul[k])[fl[k]].max()) for k in "uvw") / umax
        ediff.append(ed)
        old = a.ediff_old.get(N)
        emit({"gate": "G-A2/S2.1", "case": f"e_diff N={N}", "N": N, "e_diff": ed, "e_diff_old": old,
              "le_old_pass": (bool(ed <= old) if old is not None else None)})
    if 32 in Ns and 64 in Ns:
        e32, e64 = ediff[Ns.index(32)], ediff[Ns.index(64)]
        emit({"gate": "G-A2/S2.1", "case": "e_diff fall 32->64", "fall": e32 / e64,
              "e_diff_64": e64, "fall_pass": bool(e32 / e64 >= 1.8), "e64_pass": bool(e64 <= 0.02)})
    for w in ("all", "active"):
        el, ef = e[("laplacian", w)], e[("full", w)]
        row = {"gate": "G-A2", "case": f"orders nodes={w}", "Ns": Ns, "e_lap": el, "e_full": ef}
        if len(Ns) > 1:
            ol, of = ls_order(Ns, el), ls_order(Ns, ef)
            row.update({"order_lap": ol, "order_full": of})
        if Ns[-1] == 128:
            row.update({"efull_over_elap_128": ef[-1] / el[-1],
                        "A0_sensitivity_pass": bool(ef[-1] >= 3.0 * el[-1])})
            if len(Ns) > 1:
                row["after_A1_pass"] = bool(of >= ol - 0.2 and ef[-1] <= 1.5 * el[-1])
        emit(row)


# ---------------------------------------------------------------------------------------------
# G-A3: large dt with solids.

def cmd_spheres(_a):
    N, mu0, Fb = 32, 0.1, 1e-3
    res = {}
    for form in ("laplacian", "full"):
        for dt in (20.0, 100.0):
            s = sphere_solver(form, mu_10x(N, mu0), dt, N, mu0, Fb)
            u, n, d, capped, fin = march(s, 1e-10, 20000)
            res[(form, dt)] = (mu0 * float(u.mean()) / Fb, n)
            emit({"gate": "G-A3", "case": f"{form} dt={dt:g}", "K": res[(form, dt)][0], "steps": n,
                  "last_du": d, "capped": capped, "finite": fin})
    for form in ("laplacian", "full"):
        k20, k100 = res[(form, 20.0)][0], res[(form, 100.0)][0]
        emit({"gate": "G-A3", "case": f"{form} K(dt20)==K(dt100)", "rel": abs(k20 - k100) / abs(k100),
              "pass": bool(abs(k20 - k100) / abs(k100) <= 1e-6)})
    for dt in (20.0, 100.0):
        r = res[("full", dt)][1] / res[("laplacian", dt)][1]
        emit({"gate": "G-A3", "case": f"steps full/lap dt={dt:g}", "ratio": r, "pass": bool(r <= 2.0)})
    emit({"gate": "G-A3", "case": "K_full/K_lap-1",
          "dt20": res[("full", 20.0)][0] / res[("laplacian", 20.0)][0] - 1.0,
          "dt100": res[("full", 100.0)][0] / res[("laplacian", 100.0)][0] - 1.0})
    # D = mu_min dt / (rho h^2) = 1e4 (full_stress_gates.rotcore's convention), 2000 steps, from rest
    D, steps = 1e4, 2000
    dlast = {}
    for form in ("laplacian", "full"):
        s = sphere_solver(form, mu_10x(N, mu0), D / mu0, N, mu0, Fb)
        hist = [np.zeros((3,) + (N, N, N))]
        for _ in range(steps):
            s.step()
            hist.append(np.stack([np.array(s.get_u()), np.array(s.get_v()), np.array(s.get_w())]))
        ref = hist[-1]
        dd = np.array([float(np.abs(h - ref).max()) for h in hist[:-1]])
        fin = bool(np.isfinite(dd).all() and dd[0] > 0)
        peak = float(dd.max() / dd[0]) if fin else float("inf")
        last = float(dd[-1] / dd[0]) if fin else float("inf")
        dlast[form] = last
        emit({"gate": "G-A3", "case": f"{form} D=1e4 {steps} steps", "dt": D / mu0,
              "max_dn_over_d0": peak, "d_last_over_d0": last, "d0": float(dd[0]) if fin else None,
              "no_growth": bool(fin and peak <= 2.0),
              "K": mu0 * float(ref[0].mean()) / Fb})
        del hist
    # S2.4: d_2000 <= 1e-8 d_0 replaced by d_2000(full) <= 2 d_2000(laplacian), same start
    emit({"gate": "G-A3/S2.4", "case": f"D=1e4 d_{steps}(full) <= 2 d_{steps}(lap)",
          "ratio": dlast["full"] / dlast["laplacian"],
          "pass": bool(dlast["full"] <= 2.0 * dlast["laplacian"])})
    # Amendment S1.4: the reaction full vs laplacian on the 10x mu(x) array at N = 32 and 64
    for Nr in (32, 64):
        for form in ("laplacian", "full"):
            s = sphere_solver(form, mu_10x(Nr, mu0), 20.0, Nr, mu0, Fb)
            s.step()
            emit({"gate": "G-A3", "case": f"S1.4 reaction {form} N={Nr}", **try_reaction(s)})


# ---------------------------------------------------------------------------------------------
# Hashes (G-A4, G-B8) and the T-dump state (G-A0(ii)).

def vof_solid_solver(N=16, ratio=10.0, grav=2e-3):
    """Solids + VoF: a tilted layer through the sphere array (contact lines on several spheres),
    mu and rho LinearMix(C), zero-mean buoyancy, 'averaged' + 'laplacian' explicit."""
    sdf, _ = sphere_sdf(N)
    sub = (np.arange(4) + 0.5) / 4.0
    xs = (np.arange(N)[:, None] + sub[None, :]).ravel()
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    plane = 0.5 * N + 0.35 * (X - 0.5 * N) + 0.15 * (Y - 0.5 * N)
    c0 = (Z < plane).astype(np.float64).reshape(N, 4, N, 4, N, 4).mean(axis=(1, 3, 5))
    s = pf.Solver(N, N, N)
    s.set_rho(1.0)
    s.set_mu(0.05)
    s.set_dt(0.5)
    s.set_advection(False)
    s.set_pressure_pcg(True, 400, 1e-12)
    s.set_solid(F(sdf), cutcell_pressure=True)
    s.enable_vof()
    s.set_vof(F(c0))
    liq = float(c0.mean())
    s.set_property_model("rho", "linear", "C", [1.0, ratio - 1.0])
    s.set_property_model("mu", "linear", "C", [0.05, 0.45])
    s.set_property_model("force_z", "linear", "rho", [grav * (liq * ratio + 1.0 - liq), -grav])
    s.set_viscous_stress("laplacian")
    s.set_vof_viscous_interface("averaged")
    return s


def cmd_hashes(_a):
    cases = (("solids_laplacian", lambda: sphere_solver("laplacian", mu_10x(32, 0.1), 20.0)),
             ("solids_vof_averaged_laplacian", vof_solid_solver),
             ("solids_full_oldrule_INFO", lambda: sphere_solver("full", mu_10x(32, 0.1), 20.0)))
    for name, mk in cases:
        s = mk()
        for _ in range(5):
            s.step()
        d = state(s)
        emit({"gate": "G-A4/G-B8", "case": name, "steps": 5, "hash": state_hash(d),
              **{f"h_{k}": sha(v)[:16] for k, v in d.items()}})


def cmd_mpi_hash(a):
    """G-A4 (orchestrator ruling R4 (a)): the 10x mu(x) sphere array under 'full', 3 steps, at the
    np this runs under (mpirun -np 1/2/4 --bind-to none; distributed via init_mpi). The blocks are
    gathered into the global arrays, so the hash is comparable across np (and with serial)."""
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    N, mu0 = 32, 0.1
    block = pf.mpi_block(N, N, N)
    s = sphere_solver("full", mu_10x(N, mu0), 20.0, N, block=block)
    for _ in range(3):
        s.step()
    loc = state(s)
    allb = comm.gather((block, loc), root=0)
    if comm.Get_rank() == 0:
        g = {k: np.zeros((N, N, N)) for k in loc}
        for ((ox, oy, oz), (lx, ly, lz)), d in allb:
            for k in d:
                g[k][ox:ox + lx, oy:oy + ly, oz:oz + lz] = d[k]
        if a.dump_dir != ".":
            os.makedirs(a.dump_dir, exist_ok=True)
            np.savez(os.path.join(a.dump_dir, f"mpi_hash_np{comm.Get_size()}.npz"), **g)
        emit({"gate": "G-A4/R4", "case": f"spheres10x full 3 steps np={comm.Get_size()}",
              "hash": state_hash(g), **{f"h_{k}": sha(v)[:16] for k, v in g.items()}})


def cmd_serial_hash(_a):
    """The serial reference of mpi_hash: the same case on one undistributed Solver."""
    s = sphere_solver("full", mu_10x(32, 0.1), 20.0, 32)
    for _ in range(3):
        s.step()
    g = state(s)
    emit({"gate": "G-A4/R4", "case": "spheres10x full 3 steps serial", "hash": state_hash(g),
          **{f"h_{k}": sha(v)[:16] for k, v in g.items()}})


def cmd_dump(a):
    """G-A0(ii) data: the 10x mu(x) sphere array under 'full' (the old rule), 3 steps; the state
    before and after every step, so that T(u^n) can be re-evaluated on each u^n."""
    N = 32
    s = sphere_solver("full", mu_10x(N, 0.1), 20.0, N)
    out = {"mu": mu_10x(N, 0.1), "sdf": sphere_sdf(N)[0]}
    for n in range(4):
        if n:
            s.step()
        for k, v in state(s).items():
            out[f"{k}{n}"] = v
    os.makedirs(a.dump_dir, exist_ok=True)
    path = os.path.join(a.dump_dir, "a0_spheres10x_full_3steps.npz")
    np.savez(path, **out)
    emit({"gate": "G-A0(ii)", "case": "state dump", "path": path,
          "hash": state_hash({k: out[k] for k in sorted(out)})})


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="+", choices=["a4", "channel", "spheres", "hashes", "dump",
                                                  "mpi_hash", "serial_hash"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump-dir", default=".")
    ap.add_argument("--channel-n", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--a4-eps", type=float, nargs="+", default=[0.0, 1e-9, 1e-6, 1e-4, 1e-3])
    ap.add_argument("--staircase", action="store_true", help="a4: set_solid(..., cutcell_pressure=False)")
    ap.add_argument("--ediff-old", type=str, default="32:1.944e-2,64:1.137e-2",
                    help="the old rule's e_diff per N (S2.1), 'N:value,...'")
    a = ap.parse_args()
    a.ediff_old = {int(k): float(v) for k, v in (t.split(":") for t in a.ediff_old.split(",") if t)}
    OUT = a.out
    emit({"gate": "provenance", "cmds": a.cmd, **provenance()})
    for c in a.cmd:
        globals()["cmd_" + c](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""The sharp VoF viscous interface stress next to immersed cut-cell solids: the G-B harness of
doc/vof_viscous_stress_solids.md (§11 G-B1..G-B7; work order G). One JSON line per row (provenance
row first), to --out and stdout. Cell units (h = 1). Common to the steady VoF gates (§11 preamble):
host, frozen colour, rho uniform, sigma = 0, the G-SV1P steady procedure (doc/vof_sharp_viscous_stress.md
§6.6: GMRES(60) on the frozen-colour step map, converged momentum, certificate 1e-12 max|u|, D_hi =
mu_hi dt/(rho h^2) = 100; tests/study/sharp_viscous/gsv1.py's driver), 'full' viscous stress in both
modes ('sharp' gated, 'averaged' the comparison), mu = LinearMix(C) with mu_B = 1 (phase C = 0).

  gb1  G-B1 oblique two-layer Poiseuille: G-A2's slabs (full_stress_solids.channel_coords), phase A on
       n' < d = H/2, mu_A/mu_B in {1e-2, 1e2}, N in {48, 96, 192} (N x N x 4); analytic piecewise
       quadratic. e = max over fluid nodes |u - u_ex| / max u_ex on G-A2's two node sets ('all' and
       'active'; both reported and judged). Film variant: d = 2.5 cells at N = 96.
  gb2  G-B2 drop near a solid sphere (G-SV2 set-up, §6.7, at L = 6R): drop centre at the vertex L/2,
       solid sphere of radius R centred 2.75R from it along -(1, 2, 0)/sqrt5 (gap 0.75R);
       kappa in {1e-2, 1e2}, d/h in {12, 16, 24}; U_d as G-SV2; self-convergence by the exact
       3-level fit U(h) = U_inf + c h^p.
  gb3  G-B3 simple-cubic sphere array (the Zick-Homsy path: one sphere of radius 0.3N centred in the
       box), frozen liquid slug x in [0.25N, 0.75N), mu_l/mu_g = 55, body force G along y,
       N in {32, 48, 64}; M = <v> mu_g / G; Richardson from the three N. Control at ratio 1 vs the
       single-phase 'laplacian' run (bitwise).
  gb4  G-B4 tests/study/vof_wetting_dynamic.py jurin (3 runs) and spread under 'auto' vs 'averaged'
       (the script unchanged: its Solver is wrapped to set the interface mode).
  gb6  G-B6 G-B3 at N = 32, 20 production steps from rest, run under mpirun -np 1/2/4 --bind-to none;
       per step census (summed over ranks) and the gathered state to --dump-dir; 'gb6cmp' compares.
  gb7  G-B7 G-B3 at N = 64, production steps: median of 50 steps after 10 warm-up, per configuration.
Not implemented: G-B5 and the G-B3 dynamic smoke (open set-up questions, see the WO-G report).

Run:  OMP_NUM_THREADS=4 OMP_PROC_BIND=false PYTHONPATH=<build> \\
          python tests/study/sharp_viscous_solids.py <cmd> [--out rows.jsonl] [...]
Exit 0 = ran (verdicts are in the rows), 77 = no module.
"""
import argparse
import contextlib
import importlib.util
import io
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "sharp_viscous"))
import full_stress_solids as fss  # exits 77 without peclet.flow
import gsv1

pf = fss.pf
F = np.asfortranarray
SQ5 = math.sqrt(5.0)
emit = fss.emit


# ---------------------------------------------------------------------------------------------
# Common: the solver, the steady map, the census.

class StepMapS(gsv1.StepMap):
    """gsv1.StepMap on a non-cubic block, without the periodic gauge (a solid holds the fluid)."""

    def __init__(self, s, C0, shp):
        super().__init__(s, C0, 1, None)
        self.shp, self.n = tuple(shp), int(np.prod(shp))


class PlainMap:
    """The step map of a single-phase solver (no colour to freeze), the same interface as StepMap."""

    def __init__(self, s, shp):
        self.s, self.shp, self.n = s, tuple(shp), int(np.prod(shp))
        self.steps, self.refused_cfl, self.rescaled = 0, float("nan"), 0

    def gauge(self, x):
        return x

    def __call__(self, x, track=False):
        s, n = self.s, self.n
        for c in range(3):
            s.set_velocity(c, F(x[c * n:(c + 1) * n].reshape(self.shp, order="F")))
        p = x[3 * n:]
        s.set_field("p", F((p - p.mean()).reshape(self.shp, order="F")))
        s.step()
        self.steps += 1
        U = [np.asarray(q) for q in (s.get_u(), s.get_v(), s.get_w())]
        P = np.asarray(s.get_field("p")).ravel(order="F")
        return np.concatenate([q.ravel(order="F") for q in U] + [P - P.mean()])


def vof_solid(shp, sdf, C, muA, muB, dt, mode, form="full", block=None, glob=None):
    """VoF + immersed solid, mu = LinearMix(C) = [muB, muA - muB], rho = 1, advection off.
    block = (origin, size) under init_mpi; sdf and C are then the global arrays (sliced here)."""
    if block is not None:
        (ox, oy, oz), (lx, ly, lz) = block
        sl = np.s_[ox:ox + lx, oy:oy + ly, oz:oz + lz]
        sdf, C = sdf[sl], C[sl]
        s = pf.Solver(lx, ly, lz)
        s.init_mpi(*glob)
    else:
        s = pf.Solver(*shp)
    s.set_dt(dt)
    s.set_rho(1.0)
    s.set_mu(muB)
    s.set_advection(False)
    s.set_solid(F(sdf), cutcell_pressure=True)
    s.enable_vof()
    s.set_vof(F(C))
    if muA != muB:
        s.set_property_model("mu", "linear", "C", [muB, muA - muB])
    s.set_pressure_pcg(True, gsv1.PCAP, gsv1.PRTOL)
    s.set_viscous_stress(form)
    s.set_vof_viscous_interface(mode)
    return s


def single_phase_solid(shp, sdf, mu, dt, form="laplacian"):
    s = pf.Solver(*shp)
    s.set_dt(dt)
    s.set_rho(1.0)
    s.set_mu(mu)
    s.set_advection(False)
    s.set_solid(F(sdf), cutcell_pressure=True)
    s.set_pressure_pcg(True, gsv1.PCAP, gsv1.PRTOL)
    s.set_viscous_stress(form)
    return s


def census(s):
    c = s.diagnostics.vof_viscous_interface_census()
    keys = ("band_cells", "virtual_cells", "film_cells", "fit_fallbacks", "num_solid_excluded_cells",
            "blended_edges", "tied_edges")
    return {k: int(c[k]) for k in keys if k in c} | {"resolved": c.get("mode", "?")}


def steady(s, C, shp, umax):
    """The G-SV1P procedure from rest: gsv1.gmres_steady on the frozen-colour step map, converged
    momentum (§6.6 rule). Returns (u, v, w arrays, row dict)."""
    gsv1.converge_momentum(s)
    s.update_properties()
    S = StepMapS(s, C, shp)
    n = int(np.prod(shp))
    t0 = time.time()
    xs, status, steps, inc, cycles = gsv1.gmres_steady(S, np.zeros(4 * n), 3 * n, umax)
    inc_def = gsv1.default_step_increment(S, xs, 3 * n)
    vel = [xs[c * n:(c + 1) * n].reshape(shp, order="F") for c in range(3)]
    return vel, {"status": status, "steps": steps, "cycles": cycles, "inc": inc, "inc_default_step": inc_def,
                 "max_p_it": S.max_pit, "max_momentum_sweeps": S.max_msw, "rescaled": S.rescaled,
                 "secs": round(time.time() - t0, 1), **census(s)}


def dt_for(mu_hi):
    return gsv1.D_HI * 1.0 / mu_hi  # D_hi = mu_hi dt/(rho h^2), h = rho = 1


def ls_order(Ns, es):
    return fss.ls_order(Ns, es)


def fit3(hs, vs):
    """Exact 3-level fit v(h) = v_inf + c h^p (p by bisection on the ratio). Returns (p, v_inf) or
    (nan, nan) when the differences do not have one sign (no monotone power law through the points)."""
    h1, h2, h3 = hs
    v1, v2, v3 = vs
    d12, d23 = v1 - v2, v2 - v3
    if d12 == 0.0 or d23 == 0.0 or (d12 > 0) != (d23 > 0):
        return float("nan"), float("nan")
    r = d12 / d23
    g = lambda p: (h1**p - h2**p) / (h2**p - h3**p) - r
    lo, hi = 1e-3, 12.0
    if g(lo) * g(hi) > 0:
        return float("nan"), float("nan")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(lo) * g(mid) <= 0:
            hi = mid
        else:
            lo = mid
    p = 0.5 * (lo + hi)
    c = d23 / (h2**p - h3**p)
    return p, v3 - c * h3**p


# ---------------------------------------------------------------------------------------------
# G-B1: oblique two-layer Poiseuille.

def layer_frac_2d(N, P, o, a):
    """Exact cell area fraction of {(n.x - o) mod P < a}, n = (1, 2)/sqrt5, on the N x N unit grid."""
    n = np.array([1.0 / SQ5, 2.0 / SQ5, 0.0])
    hi = n[0] + n[1]
    C = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            base = (i + 2.0 * j) / SQ5
            tot = 0.0
            for q in range(math.floor((base - o) / P) - 1, math.ceil((base + hi - o) / P) + 1):
                c0 = q * P + o
                tot += gsv1.cube_frac(n, c0 + a - base) - gsv1.cube_frac(n, c0 - base)
            C[i, j] = min(1.0, max(0.0, tot))
    return C


def two_layer_exact(H, d, muA, muB):
    """Per unit G: U(n') piecewise quadratic, U(0) = U(H) = 0, [U] = [mu U'] = 0 at d."""
    A = (d * d / (2 * muA) + (H * H - d * d) / (2 * muB)) / (d / muA + (H - d) / muB)
    Ud = (A * d - d * d / 2) / muA

    def U(nn):
        nn = np.asarray(nn, float)
        lo = (A * nn - nn * nn / 2) / muA
        up = Ud + (A * (nn - d) - (nn * nn - d * d) / 2) / muB
        return np.where(nn <= d, lo, up)
    return U


def channel_errors(vel, N, nz, P, H, U):
    """G-A2's two node sets (full_stress_solids.channel): 'all' = nodes in the analytic gap,
    'active' = those the solver does not hold at zero. Returns (e_all, e_active, held, umax)."""
    nprime = fss.channel_coords(N, P, H)
    i = np.arange(N, dtype=np.float64)
    tx, ty = 2.0 / SQ5, -1.0 / SQ5
    nodes = ((np.meshgrid(i, i + 0.5, indexing="ij"), tx), (np.meshgrid(i + 0.5, i, indexing="ij"), ty),
             (np.meshgrid(i + 0.5, i + 0.5, indexing="ij"), 0.0))
    umax = 0.0
    for (X, Y), _ in nodes:
        nn = nprime(X, Y)
        umax = max(umax, float(np.abs(U(np.clip(nn, 0.0, H))[(nn > 0) & (nn < H)]).max()))
    ea = eact = 0.0
    held = 0
    for comp, ((X, Y), tc) in enumerate(nodes):
        nn = nprime(X, Y)
        fluid = np.repeat(((nn > 0) & (nn < H))[:, :, None], nz, axis=2)
        ue = (tc * np.where(nn > 0, U(np.clip(nn, 0.0, H)), 0.0))[:, :, None]
        dif = np.abs(vel[comp] - ue)
        ea = max(ea, float(dif[fluid].max()))
        if tc != 0.0:
            act = fluid & (np.abs(vel[comp]) > 1e-12 * umax)
            held += int(fluid.sum() - act.sum())
            eact = max(eact, float(dif[act].max()))
    return ea / umax, eact / umax, held, umax


def gb1_case(N, ratio, mode, d=None, nz=4):
    P = N / SQ5
    H = 0.7 * P
    d = 0.5 * H if d is None else d
    muA, muB = ratio, 1.0
    dt = dt_for(max(muA, muB))
    nprime = fss.channel_coords(N, P, H)
    xc = np.arange(N) + 0.5
    npc = nprime(*np.meshgrid(xc, xc, indexing="ij"))
    sdf = np.repeat(np.minimum(npc, H - npc)[:, :, None], nz, axis=2)
    # phase A = {n' < d}, n' extended to the slab mid-plane (channel_coords): {(s - o) mod P < a}
    o = H + 0.15 * P
    C = np.repeat(layer_frac_2d(N, P, o, P - o + d)[:, :, None], nz, axis=2)
    U = two_layer_exact(H, d, muA, muB)
    u1 = float(np.max(U(np.linspace(0, H, 2001))))
    G = 1e-3 / (dt * u1)  # colour CFL ~ 1e-3 at the analytic peak (linear problem)
    s = vof_solid((N, N, nz), sdf, C, muA, muB, dt, mode)
    s.set_body_force((G * 2.0 / SQ5, -G / SQ5, 0.0))
    vel, row = steady(s, C, (N, N, nz), G * u1)
    Ug = lambda nn: G * U(nn)
    ea, eact, held, _ = channel_errors(vel, N, nz, P, H, Ug)
    return {"N": N, "ratio": ratio, "mode": mode, "d": d, "d_cells_from_wall": d, "e_all": ea,
            "e_active": eact, "held_nodes": held, **row}


def cmd_gb1(a):
    rows = {}
    for ratio in a.ratios:
        for N in a.gb1_n:
            for mode in ("sharp", "averaged"):
                r = gb1_case(N, ratio, mode)
                rows[(ratio, N, mode)] = r
                emit({"gate": "G-B1", "case": f"ratio={ratio:g} N={N} {mode}", **r})
        Ns = a.gb1_n
        for w in ("all", "active"):
            es = [rows[(ratio, N, "sharp")]["e_" + w] for N in Ns]
            ea = [rows[(ratio, N, "averaged")]["e_" + w] for N in Ns]
            osh, oav = ls_order(Ns, es), ls_order(Ns, ea)
            excl = [rows[(ratio, N, "sharp")].get("num_solid_excluded_cells", -1) for N in Ns]
            fb = [rows[(ratio, N, "sharp")].get("fit_fallbacks", -1) for N in Ns]
            capped = [rows[(ratio, N, m)]["status"] for N in Ns for m in ("sharp", "averaged")]
            v = {"order_sharp": osh, "order_averaged": oav, "e_sharp": es, "e_averaged": ea,
                 "ratio_e_finest": es[-1] / ea[-1], "solid_excluded": excl, "fit_fallbacks": fb,
                 "statuses": capped,
                 "pass_order": bool(osh >= 1.7), "pass_e": bool(es[-1] <= 0.5 * ea[-1]),
                 "pass_excluded": all(x == 0 for x in excl), "pass_fallbacks": all(x == 0 for x in fb),
                 "all_certified": all(c == "ok" for c in capped)}
            v["PASS"] = bool(v["pass_order"] and v["pass_e"] and v["pass_excluded"] and v["pass_fallbacks"]
                             and v["all_certified"])
            emit({"gate": "G-B1", "case": f"verdict ratio={ratio:g} nodes={w}",
                  "bars": "order>=1.7; e_sharp(Nmax)<=0.5 e_avg(Nmax); excluded=0; fallbacks=0", **v})
        if a.film:
            f = {m: gb1_case(96, ratio, m, d=2.5) for m in ("sharp", "averaged")}
            for m, r in f.items():
                emit({"gate": "G-B1 film", "case": f"ratio={ratio:g} N=96 d=2.5 {m}", **r})
            for w in ("all", "active"):
                q = f["sharp"]["e_" + w] / f["averaged"]["e_" + w]
                emit({"gate": "G-B1 film", "case": f"verdict ratio={ratio:g} nodes={w}",
                      "e_sharp_over_e_avg": q, "bar": "<= 1.05", "PASS": bool(q <= 1.05)})


# ---------------------------------------------------------------------------------------------
# G-B2: drop near a solid sphere.

def drop_colour(N, R, sub=32):
    """G-SV2 colour (§6.7) at L = N: exact z-chord average over sub x sub midpoint sub-columns of the
    sphere of radius R centred at the vertex (N/2)^3, exact 0/1 by the corner test (R integer)."""
    xc = 0.5 * N
    off = (np.arange(sub) + 0.5) / sub
    g = (np.arange(N)[:, None] + off[None, :]).ravel()
    X, Y = np.meshgrid(g, g, indexing="ij")
    sz = np.sqrt(np.maximum(R * R - (X - xc) ** 2 - (Y - xc) ** 2, 0.0))
    lo, hi = xc - sz, xc + sz
    C = np.zeros((N, N, N))
    for k in range(N):
        ln = np.clip(np.minimum(k + 1.0, hi) - np.maximum(float(k), lo), 0.0, 1.0)
        C[:, :, k] = ln.reshape(N, sub, N, sub).mean(axis=(1, 3))
    q = np.arange(N + 1) - N // 2
    d2 = q[:, None, None] ** 2 + q[None, :, None] ** 2 + q[None, None, :] ** 2
    cmax = np.zeros((N, N, N), dtype=np.int64)
    cmin = np.full((N, N, N), np.iinfo(np.int64).max, dtype=np.int64)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                v = d2[i:i + N, j:j + N, k:k + N]
                cmax, cmin = np.maximum(cmax, v), np.minimum(cmin, v)
    C[cmax <= R * R] = 1.0
    C[cmin >= R * R] = 0.0
    return C


def gb2_case(doh, kappa, mode):
    R = doh // 2
    N = 6 * R
    xc = np.array([0.5 * N] * 3)
    cs = xc - 2.75 * R * np.array([1.0, 2.0, 0.0]) / SQ5
    g = np.arange(N) + 0.5
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    dx = [(A - c) - N * np.round((A - c) / N) for A, c in zip((X, Y, Z), cs)]
    sdf = np.sqrt(dx[0] ** 2 + dx[1] ** 2 + dx[2] ** 2) - R
    C = drop_colour(N, R)
    mu_out = 1.0
    dt = dt_for(max(kappa, 1.0) * mu_out)
    phi_h = float(np.mean(C))
    Vh = float(np.sum(C))
    k_hr = (2.0 + 3.0 * kappa) / (3.0 * (1.0 + kappa))
    U_hr = 1e-3 / dt
    drg = U_hr * 9.0 * mu_out * k_hr / (2.0 * R * R)
    s = vof_solid((N, N, N), sdf, C, kappa * mu_out, mu_out, dt, mode)
    s.enable_cell_force()
    fi = np.atleast_1d(s.unit_scales["force_density_to_internal"])
    for c in range(3):
        sc = float(fi[c if fi.size == 3 else 0])
        s.set_field("force_" + "xyz"[c], F(sc * drg * (C - phi_h) if c == 2 else np.zeros((N, N, N))))
    vel, row = steady(s, C, (N, N, N), U_hr)
    w = vel[2]
    wbar = 0.5 * (w + np.roll(w, -1, axis=2))
    Ud = float(np.sum(C * wbar)) / float(np.sum(C)) - float(np.mean(w))
    Ud_nomean = float(np.sum(C * wbar)) / float(np.sum(C))
    return {"doh": doh, "N": N, "R": R, "kappa": kappa, "mode": mode, "Ud": Ud, "Ud_no_mean_sub": Ud_nomean,
            "U_hr": U_hr, "Vh": Vh, "phi_h": phi_h, "gap_cells": float(np.linalg.norm(cs - xc) - 2 * R), **row}


def cmd_gb2(a):
    dohs = a.gb2_doh
    for kappa in a.kappas:
        res = {}
        for doh in dohs:
            for mode in ("sharp", "averaged"):
                r = gb2_case(doh, kappa, mode)
                res[(doh, mode)] = r
                emit({"gate": "G-B2", "case": f"kappa={kappa:g} d/h={doh} {mode}", **r})
        hs = [1.0 / d for d in dohs]
        fits = {m: fit3(hs, [res[(d, m)]["Ud"] for d in dohs]) for m in ("sharp", "averaged")}
        (ps, Us), (pa, Ua) = fits["sharp"], fits["averaged"]
        U24s, U24a = res[(dohs[-1], "sharp")]["Ud"], res[(dohs[-1], "averaged")]["Ud"]
        err_s = abs(U24s - Us) / abs(Us)
        err_a_own = abs(U24a - Ua) / abs(Ua) if math.isfinite(Ua) else float("nan")
        err_a_vs_sharp = abs(U24a - Us) / abs(Us)
        excl = [res[(d, "sharp")].get("num_solid_excluded_cells", -1) for d in dohs]
        st = [res[(d, m)]["status"] for d in dohs for m in ("sharp", "averaged")]
        v = {"p_sharp": ps, "Uinf_sharp": Us, "p_averaged": pa, "Uinf_averaged": Ua,
             "rich_err_sharp": err_s, "rich_err_avg_own_fit": err_a_own, "rich_err_avg_vs_sharp_Uinf": err_a_vs_sharp,
             "solid_excluded": excl, "statuses": st, "pass_order": bool(ps >= 1.7),
             "pass_rich_own": bool(err_s <= 0.5 * err_a_own), "pass_rich_vs_sharp": bool(err_s <= 0.5 * err_a_vs_sharp),
             "pass_excluded": all(x == 0 for x in excl), "all_certified": all(c == "ok" for c in st)}
        emit({"gate": "G-B2", "case": f"verdict kappa={kappa:g}",
              "bars": "p_sharp>=1.7; rich_err_sharp(24)<=0.5 averaged's; excluded=0", **v})


# ---------------------------------------------------------------------------------------------
# G-B3: two-phase porous medium (simple-cubic sphere array, frozen slug).

def gb3_geometry(N):
    g = np.arange(N) + 0.5
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    c = 0.5 * N
    sdf = np.sqrt((X - c) ** 2 + (Y - c) ** 2 + (Z - c) ** 2) - 0.3 * N
    lo, hi = 0.25 * N, 0.75 * N
    cx = np.clip(np.minimum(np.arange(N) + 1.0, hi) - np.maximum(np.arange(N, dtype=float), lo), 0.0, 1.0)
    C = np.broadcast_to(cx[:, None, None], (N, N, N)).copy()
    return sdf, C


GB3_RATIO, GB3_G = 55.0, 1e-3


def gb3_solver(N, mode, ratio=GB3_RATIO, form="full", block=None):
    sdf, C = gb3_geometry(N)
    dt = dt_for(max(ratio, 1.0))
    s = vof_solid((N, N, N), sdf, C, ratio, 1.0, dt, mode, form, block=block, glob=(N, N, N))
    s.set_body_force((0.0, GB3_G * 1e-3 / dt, 0.0))
    return s, C, sdf, dt


def gb3_case(N, mode, ratio=GB3_RATIO):
    s, C, _, dt = gb3_solver(N, mode, ratio)
    G = GB3_G * 1e-3 / dt
    vel, row = steady(s, C, (N, N, N), G * N * N / max(ratio, 1.0))
    M = float(np.mean(vel[1])) * 1.0 / G
    return {"N": N, "mode": mode, "ratio": ratio, "M": M, "G": G, **row}


def gb3_control(N):
    """Ratio 1 (sharp inert) vs the single-phase solids 'laplacian' run (the Zick-Homsy path), same
    steady procedure. Bitwise comparison of M and of the state."""
    sv, C, sdf, dt = gb3_solver(N, "sharp", ratio=1.0)
    G = GB3_G * 1e-3 / dt
    v1, r1 = steady(sv, C, (N, N, N), G * N * N)
    sl = single_phase_solid((N, N, N), sdf, 1.0, dt, "laplacian")
    sl.set_body_force((0.0, G, 0.0))
    gsv1.converge_momentum(sl)
    n = N**3
    W = PlainMap(sl, (N, N, N))
    xs, status, steps, _, _ = gsv1.gmres_steady(W, np.zeros(4 * n), 3 * n, G * N * N)
    vl = [xs[c * n:(c + 1) * n].reshape((N, N, N), order="F") for c in range(3)]
    M1, Ml = float(np.mean(v1[1])) / G, float(np.mean(vl[1])) / G
    same = all(np.array_equal(a, b) for a, b in zip(v1, vl))
    return {"N": N, "M_vof_ratio1_sharp": M1, "M_laplacian": Ml, "M_bitwise": bool(M1 == Ml),
            "state_bitwise": bool(same), "max_abs_du": max(float(np.max(np.abs(a - b))) for a, b in zip(v1, vl)),
            "status_vof": r1["status"], "status_lap": status, "steps_vof": r1["steps"], "steps_lap": steps}


def cmd_gb3(a):
    Ns = a.gb3_n
    res = {}
    for N in Ns:
        for mode in ("sharp", "averaged"):
            r = gb3_case(N, mode)
            res[(N, mode)] = r
            emit({"gate": "G-B3", "case": f"N={N} {mode}", **r})
    hs = [1.0 / N for N in Ns[-3:]]
    ps, Ms = fit3(hs, [res[(N, "sharp")]["M"] for N in Ns[-3:]])
    pa, Ma = fit3(hs, [res[(N, "averaged")]["M"] for N in Ns[-3:]])
    Nf = Ns[-1]
    rs, ra = res[(Nf, "sharp")], res[(Nf, "averaged")]
    band = rs.get("band_cells", 0)
    fb = rs.get("fit_fallbacks", -1)
    ex = rs.get("num_solid_excluded_cells", -1)
    v = {"p_sharp": ps, "M_ext": Ms, "p_averaged": pa, "M_ext_averaged": Ma,
         "err_sharp_Nmax": abs(rs["M"] - Ms), "err_avg_Nmax": abs(ra["M"] - Ms),
         "avg_ext_rel_to_M_ext": abs(Ma - Ms) / abs(Ms) if math.isfinite(Ma) else float("nan"),
         "fallback_frac": [res[(N, "sharp")].get("fit_fallbacks", 0) / max(res[(N, "sharp")].get("band_cells", 0), 1) for N in Ns],
         "solid_excluded_frac": [res[(N, "sharp")].get("num_solid_excluded_cells", 0)
                                 / max(res[(N, "sharp")].get("num_solid_excluded_cells", 0) + res[(N, "sharp")].get("band_cells", 0), 1)
                                 for N in Ns],
         "band_cells": [res[(N, "sharp")].get("band_cells", 0) for N in Ns],
         "statuses": [res[(N, m)]["status"] for N in Ns for m in ("sharp", "averaged")]}
    judged = math.isfinite(ps) and 1.0 <= ps <= 3.0
    v.update({"order_in_[1,3]": bool(judged), "pass_closer": bool(v["err_avg_Nmax"] >= v["err_sharp_Nmax"]),
              "pass_consistent_1pc": bool(v["avg_ext_rel_to_M_ext"] <= 0.01),
              "pass_fallbacks": all(f <= 1e-3 for f in v["fallback_frac"])})
    v["VERDICT"] = ("NOT JUDGED (order outside [1, 3]: add N = 96)" if not judged else
                    "PASS" if (v["pass_closer"] and v["pass_consistent_1pc"] and v["pass_fallbacks"]
                               and all(x == "ok" for x in v["statuses"])) else "MISS")
    emit({"gate": "G-B3", "case": "verdict", "band_Nmax": band, "fallbacks_Nmax": fb, "excluded_Nmax": ex,
          "bars": "order in [1,3]; |M_avg-M_ext|>=|M_sharp-M_ext| at Nmax; avg ext within 1%; fallbacks<=0.1%", **v})
    if a.control:
        for N in a.control_n:
            r = gb3_control(N)
            emit({"gate": "G-B3 control", "case": f"ratio 1 vs laplacian N={N}", **r,
                  "PASS": bool(r["M_bitwise"])})


# ---------------------------------------------------------------------------------------------
# G-B4: contact lines (vof_wetting_dynamic.py, unchanged, its Solver wrapped).

def cmd_gb4(a):
    spec = importlib.util.spec_from_file_location("vwd", os.path.join(HERE, "vof_wetting_dynamic.py"))
    vwd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vwd)
    real = vwd.pf

    class Proxy:
        mode, last = "auto", None

        def __getattr__(self, k):
            return getattr(real, k)

        def Solver(self, *args, **kw):
            s = real.Solver(*args, **kw)
            s.set_vof_viscous_interface(Proxy.mode)
            Proxy.last = s
            return s
    vwd.pf = Proxy()
    runs = (("jurin theta30", {"theta": 30.0, "steps": 600}), ("jurin theta60", {"theta": 60.0, "steps": 600}),
            ("jurin theta30 flat", {"theta": 30.0, "steps": 1200, "flat_start": True}))
    res = {}
    log = open(a.gb4_log, "a") if a.gb4_log else None  # noqa: SIM115 -- closed at the end
    for mode in ("auto", "averaged"):
        Proxy.mode = mode
        for name, kw in runs:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                diff, ref = vwd.g3_static(**kw)
            if log:
                log.write(f"## {mode} {name}\n{buf.getvalue()}\n")
            s = Proxy.last
            res[(mode, name)] = {"diff": diff, "ref": ref, "err": (diff - ref) / ref, "max_u": float(vwd.max_u(s)),
                                 **census(s)}
            emit({"gate": "G-B4", "case": f"{name} {mode}", **res[(mode, name)]})
        if a.spread:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                slope, want, _ = vwd.g2_spread(steps=2000, probe=50)
            if log:
                log.write(f"## {mode} spread\n{buf.getvalue()}\n")
            res[(mode, "spread")] = {"slope": slope, "want": want, **census(Proxy.last)}
            emit({"gate": "G-B4", "case": f"spread {mode}", **res[(mode, "spread")]})
    for name, _ in runs:
        A, V = res[("auto", name)], res[("averaged", name)]
        q = abs(A["diff"] - V["diff"]) / abs(V["diff"])
        emit({"gate": "G-B4", "case": f"verdict {name}", "level_diff_rel": q, "pass_1pc": bool(q <= 0.01),
              "jurin_err_auto": A["err"], "pass_jurin_5pc": bool(abs(A["err"]) <= 0.05),
              "max_u_ratio": A["max_u"] / V["max_u"], "pass_parasitic_1p5": bool(A["max_u"] <= 1.5 * V["max_u"])})
    if a.spread:
        A, V = res[("auto", "spread")], res[("averaged", "spread")]
        q = abs(A["slope"] / V["slope"] - 1.0)
        emit({"gate": "G-B4", "case": "verdict spread", "slope_rel": q, "pass_5pc": bool(q <= 0.05)})
    if log:
        log.close()


# ---------------------------------------------------------------------------------------------
# G-B6: parallel (run under mpirun; gb6cmp compares the dumps).

def cmd_gb6(a):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    N, steps = 32, 20
    npr = comm.Get_size()
    for mode in ("sharp", "averaged"):
        block = pf.mpi_block(N, N, N)
        s, C, _, _ = gb3_solver(N, mode, block=block)
        (ox, oy, oz), (lx, ly, lz) = block
        Cl = F(C[ox:ox + lx, oy:oy + ly, oz:oz + lz])
        cens = []
        for _ in range(steps):
            s.step()
            s.set_vof(Cl)
            c = census(s)
            cens.append({k: comm.allreduce(v) for k, v in c.items() if k != "resolved"})
        loc = fss.state(s)
        allb = comm.gather((block, loc), root=0)
        if comm.Get_rank() == 0:
            g = {k: np.zeros((N, N, N)) for k in loc}
            for ((bx, by, bz), (sx, sy, sz)), d in allb:
                for k in d:
                    g[k][bx:bx + sx, by:by + sy, bz:bz + sz] = d[k]
            os.makedirs(a.dump_dir, exist_ok=True)
            np.savez(os.path.join(a.dump_dir, f"gb6_{mode}_np{npr}.npz"), **g)
            emit({"gate": "G-B6", "case": f"{mode} np={npr}", "hash": fss.state_hash(g), "census_steps": cens})


def cmd_gb6cmp(a):
    import json
    with open(a.gb6_rows) as fh:
        rows = [json.loads(x) for x in fh if '"G-B6"' in x]
    by = {r["case"]: r for r in rows}
    out = {}
    for mode in ("sharp", "averaged"):
        g1 = np.load(os.path.join(a.dump_dir, f"gb6_{mode}_np1.npz"))
        U = max(float(np.max(np.abs(g1[k]))) for k in "uvw")
        for npr in (2, 4):
            gn = np.load(os.path.join(a.dump_dir, f"gb6_{mode}_np{npr}.npz"))
            out[(mode, npr)] = {"bitwise": by[f"{mode} np={npr}"]["hash"] == by[f"{mode} np=1"]["hash"],
                                "du_over_U": max(float(np.max(np.abs(gn[k] - g1[k]))) for k in "uvw") / U,
                                "census_equal": by[f"{mode} np={npr}"]["census_steps"] == by[f"{mode} np=1"]["census_steps"]}
    for npr in (2, 4):
        s, av = out[("sharp", npr)], out[("averaged", npr)]
        bar = "bitwise" if av["bitwise"] else f"du/U <= 1.1 x {av['du_over_U']:.3e}"
        ok_state = s["bitwise"] if av["bitwise"] else s["du_over_U"] <= 1.1 * av["du_over_U"]
        emit({"gate": "G-B6", "case": f"verdict np={npr} vs np=1", "sharp": s, "averaged": av, "state_bar": bar,
              "pass_census": bool(s["census_equal"]), "pass_state": bool(ok_state),
              "PASS": bool(s["census_equal"] and ok_state)})


# ---------------------------------------------------------------------------------------------
# G-B7: cost (production steps, frozen colour reset outside the timed region).

def cmd_gb7(a):
    N = 64
    cfgs = (("sharp", "full"), ("averaged", "full"), ("averaged", "laplacian"))
    med = {}
    for mode, form in cfgs:
        s, C, _, _ = gb3_solver(N, mode, form=form)
        Cf = F(C)
        ts = []
        for i in range(60):
            t0 = time.perf_counter()
            s.step()
            t1 = time.perf_counter()
            s.set_vof(Cf)
            if i >= 10:
                ts.append(t1 - t0)
        med[(mode, form)] = float(np.median(ts))
        emit({"gate": "G-B7", "case": f"{mode} {form} N={N}", "median_s": med[(mode, form)],
              "min_s": float(np.min(ts)), "max_s": float(np.max(ts)), **census(s)})
    r1 = med[("sharp", "full")] / med[("averaged", "full")]
    r2 = med[("averaged", "full")] / med[("averaged", "laplacian")]
    emit({"gate": "G-B7", "case": "verdict host", "sharp_over_averaged": r1, "pass_1p15": bool(r1 <= 1.15),
          "full_over_laplacian": r2, "pass_1p10": bool(r2 <= 1.10), "gpu": "NOT JUDGED (no CUDA build of the branch)",
          "memory": "svElig_ 1 B/cell persistent (vof::SvByte), by construction; not measured"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gb1", "gb2", "gb3", "gb4", "gb6", "gb6cmp", "gb7"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump-dir", default=".")
    ap.add_argument("--ratios", type=float, nargs="+", default=[1e-2, 1e2])
    ap.add_argument("--gb1-n", type=int, nargs="+", default=[48, 96, 192])
    ap.add_argument("--film", type=int, default=1)
    ap.add_argument("--kappas", type=float, nargs="+", default=[1e-2, 1e2])
    ap.add_argument("--gb2-doh", type=int, nargs="+", default=[12, 16, 24])
    ap.add_argument("--gb3-n", type=int, nargs="+", default=[32, 48, 64])
    ap.add_argument("--control", type=int, default=1)
    ap.add_argument("--control-n", type=int, nargs="+", default=[32])
    ap.add_argument("--spread", type=int, default=1)
    ap.add_argument("--gb4-log", default=None)
    ap.add_argument("--gb6-rows", default=None)
    a = ap.parse_args()
    fss.OUT = a.out
    if a.cmd != "gb6" or int(os.environ.get("OMPI_COMM_WORLD_RANK", "0")) == 0:
        emit({"gate": "provenance", "cmd": a.cmd, **fss.provenance()})
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()

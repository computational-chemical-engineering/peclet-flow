#!/usr/bin/env python
"""SteadyStokes: the steady Stokes solve of a region with held data.

Case: a periodic 32^3 box, 8 spheres (cut-cell), Stokes; region = the fluid cells in a ball of radius
10 cells; held data = smooth u, v, w, p made zero-net-flux per component (each component's net
continuity data removed through its outer held faces). Checks (each label starts a PASS/FAIL line):

  direct           the solution vs scipy spsolve on K restricted to the unknowns, K probed through
                   diagnostics.steady_residual (a lattice probe, 4 * 4^3 calls; the gauge columns are
                   zero and their continuity rows redundant, both dropped): max error <= 1e-9 relative
                   per block (velocity, pressure) at rtol 1e-12 in <= 60 iterations;
  rerun            a second solve is bitwise the first;
  aliased stencil  the velocity-block V-cycle with the aliased stencil (bindFineStencil) equals the
                   copying one (setFineStencil) bitwise;
  schur weights    against K's probed blocks B, Bt, A_ff with flow's probe t and row scale s: the graph
                   Laplacian of omega_a w_a vs that of w^P = w^S max(1, A_ff t / s)
                   (w^S = -b bt / A_ff) on the faces joining two unknown pressures, and D_s vs
                   diag(-B diag(A)^-1 Bt), both <= 1e-12 relative (max entry);
  probe            max|r|/max|b| <= 1e-2 within 30 V-cycles per component, and flow's t vs
                   spsolve(A_a, s_a) on the unknown faces <= 1e-2 relative (max);
  pockets          flow's pockets = the pieces of the strength test, the coarse matrix and the Schur
                   inverse = the numpy maps, and the deflated solve = spsolve;
  two regions      two disjoint regions (separation >= 1 cell) in one mask = each alone: <= 1e-10;
  floor report     a floor-accepted component: two disjoint regions, the held data of the second scaled
                   so that rtol s_c < 1e-13 S. converged but not rtol_met, floor_segments and the two
                   class residuals = the per-component residuals of K x - b taken from
                   steady_residual, and the same region alone meets rtol with no floor segment;
  norms            the same solve's data_norms and residual_norms per segment = numpy's (1e-12, 1e-2);
  zero data        zero held velocity, uniform held pressure, noise on the unknowns of the input: the
                   exact solution, u = 0 and p = the held pressure, not the noise;
  failed set-up    a set-up that throws (whole box at theta 0.2: a pocket group above the cap): after
                   the setter's throw the previous state still solves, bitwise; after set_region's,
                   solve asks for set_region;
  refusals         by name: advection, SolverColocated, a domain BC, and set_dt / set_rho / set_mu
                   after set_region (SteadyStokes.solve and _SteadyRegion.apply / rhs).
Reported, not gated: iterations of the 'simple' Schur arm.

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> python tests/python/test_steady_stokes.py
Exit 0 pass, 1 fail, 77 skipped (no module).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
    from peclet.flow import _flow
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)
try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from scipy.sparse.csgraph import connected_components
except ImportError:
    print("SKIP: scipy not importable")
    sys.exit(77)

N = 32
L = 1.0
RHO, MU = 1.0, 0.05
FAILS = []
AX = (0, 1, 2)  # field axis of velocity component a in (x, y, z) arrays
THETA_UNIT = 0.2  # the pocket checks' threshold: at 0.1 the ball has 0 pockets (interior w^S / D_s ~ 1/6)


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def centres():
    x = (np.arange(N) + 0.5) * L / N
    return np.meshgrid(x, x, x, indexing="ij")


def spheres_sdf():
    rng = np.random.default_rng(7)
    X, Y, Z = centres()
    sdf = np.full((N, N, N), np.inf)
    for c in rng.uniform(0.0, 1.0, (8, 3)):
        d2 = 0.0
        for q, cq in zip((X, Y, Z), c):
            dq = np.abs(q - cq)
            d2 = d2 + np.minimum(dq, L - dq) ** 2
        sdf = np.minimum(sdf, np.sqrt(d2) - 0.11)
    return sdf


def solver(sdf, cls=None, bc=False):
    s = (cls or pf.Solver)((N, N, N), extent=(L, L, L))
    h = L / N
    s.set_rho(RHO)
    s.set_mu(MU)
    s.set_dt(6.0 * h * h * RHO / MU)
    s.set_advection(False)
    s.set_pressure_pcg(True, max_iter=400, rtol=1e-12)
    if bc:
        s.set_domain_bc("-x", "wall")
        s.set_domain_bc("+x", "wall")
    s.set_solid(np.asfortranarray(sdf), cutcell_pressure=True)
    return s


def ball(sdf, centre, radius):
    idx = np.arange(N) + 0.5
    X, Y, Z = np.meshgrid(idx, idx, idx, indexing="ij")
    r2 = (X - centre[0]) ** 2 + (Y - centre[1]) ** 2 + (Z - centre[2]) ** 2
    return ((r2 <= radius * radius) & (sdf > 0.0)).astype(np.uint8)


def smooth_fields():
    X, Y, Z = centres()
    t = 2.0 * np.pi
    u = 0.02 * np.sin(t * Y) * np.cos(t * Z) + 0.01
    v = 0.015 * np.cos(t * X) * np.sin(t * Z)
    w = 0.01 * np.sin(t * (X + Y))
    p = 0.3 * np.cos(t * X) * np.cos(t * Y) + 0.1 * np.sin(t * Z)
    return [np.asfortranarray(a) for a in (u, v, w, p)]


def balanced(s, h, z):
    """z (physical) with each component's net continuity data removed through its outer held faces
    (faces whose other cell is in no component), in K's continuity weights (openness, internal)."""
    vs = s.unit_scales["velocity_to_internal"]
    z = [a.copy() for a in z]
    cid = np.asarray(h.component_ids())
    uk = h.unknown_masks()[:3]
    o = [np.asarray(g()) for g in (s.get_ox, s.get_oy, s.get_oz)]
    nc = h.num_components
    S, Q, terms = np.zeros(nc), np.zeros(nc), []
    for a in range(3):
        uH = np.where(uk[a] > 0, 0.0, z[a] * vs[a])
        lo, hi = np.roll(cid, 1, axis=AX[a]), cid  # face a of cell i: high face of i - e_a
        for cell, sgn, other in ((lo, 1.0, hi), (hi, -1.0, lo)):
            m = (cell >= 0) & (cell != other) & (o[a] > 0)
            np.add.at(S, cell[m], sgn * o[a][m] * uH[m])
            free = m & (other < 0) & (uk[a] == 0)
            np.add.at(Q, cell[free], o[a][free] ** 2)
            terms.append((a, free, cell, sgn))
    alpha = np.where(Q > 0, -S / np.where(Q > 0, Q, 1.0), 0.0)
    for a, free, cell, sgn in terms:
        z[a][free] += alpha[cell[free]] * sgn * o[a][free] / vs[a]
    return z


def probe_k(s):
    """K by the lattice probe of steady_residual (internal units): dict (row field, col field) of
    (rows, cols, vals) over all cells; K z = r(z) - r(0)."""
    zero = [np.zeros((N, N, N), order="F") for _ in range(4)]
    r0 = s.diagnostics.steady_residual(*zero)
    idx = np.arange(N)
    entries = []
    for t in range(4):
        for ox in range(4):
            for oy in range(4):
                for oz in range(4):
                    z = [np.zeros((N, N, N), order="F") for _ in range(4)]
                    lat = np.zeros((N, N, N), bool)
                    lat[ox::4, oy::4, oz::4] = True
                    z[t][lat] = 1.0
                    r = s.diagnostics.steady_residual(*z)
                    for q in range(4):
                        d = np.asarray(r[q]) - np.asarray(r0[q])
                        rows = np.argwhere(d != 0.0)
                        for x, y, zz in rows:
                            # the unique lattice cell within one cell of the row (periodic)
                            c = []
                            for v, o in ((x, ox), (y, oy), (zz, oz)):
                                cand = [w % N for w in (v - 1, v, v + 1) if (w % N) % 4 == o]
                                c.append(cand[0])
                            entries.append((q, x + N * (y + N * zz), t,
                                            c[0] + N * (c[1] + N * c[2]), d[x, y, zz]))
    del idx
    return entries


def reference(s, h, zphys, entries):
    """x on the unknowns (internal) by spsolve; returns the solved physical fields."""
    vs = s.unit_scales["velocity_to_internal"]
    ps = s.unit_scales["pressure_to_internal"]
    masks = [np.asarray(m).ravel(order="F") for m in h.unknown_masks()]
    unk = [masks[a] == 1 for a in range(3)] + [masks[3] == 1]   # columns: gauges excluded
    rowm = [masks[a] == 1 for a in range(3)] + [masks[3] == 1]  # rows: gauge rows dropped too
    cmap, rmap, off = [], [], 0
    for t in range(4):
        m = np.full(N ** 3, -1)
        m[unk[t]] = off + np.arange(unk[t].sum())
        cmap.append(m)
        off += int(unk[t].sum())
    n = off
    off = 0
    for t in range(4):
        m = np.full(N ** 3, -1)
        m[rowm[t]] = off + np.arange(rowm[t].sum())
        rmap.append(m)
        off += int(rowm[t].sum())
    R, C, V = [], [], []
    for q, ri, t, ci, val in entries:
        a, b = rmap[q][ri], cmap[t][ci]
        if a >= 0 and b >= 0:
            R.append(a)
            C.append(b)
            V.append(val)
    K = sp.csr_matrix((V, (R, C)), shape=(n, n))
    # b = -r(z_H): the held data with the unknowns zeroed (gauges keep their value).
    zi = [zphys[a] * vs[a] for a in range(3)] + [zphys[3] * ps]
    zH = []
    for t in range(4):
        f = zi[t].ravel(order="F").copy()
        f[unk[t]] = 0.0
        zH.append(np.asfortranarray(f.reshape((N, N, N), order="F")))
    r = s.diagnostics.steady_residual(*zH)
    b = np.zeros(n)
    for q in range(4):
        rq = np.asarray(r[q]).ravel(order="F")
        b[rmap[q][rowm[q]]] = -rq[rowm[q]]
    x = spla.spsolve(K.tocsc(), b)
    out = []
    for t in range(4):
        f = zphys[t].ravel(order="F").copy()
        scale = ps if t == 3 else vs[t]
        f[unk[t]] = x[cmap[t][unk[t]]] / scale
        out.append(f.reshape((N, N, N), order="F"))
    return out


def block_err(a, b, sel):
    """max |a - b| / max |b| over the fields sel; inf when b is zero (0 = 0 proves nothing)."""
    num = max(float(np.abs(a[t] - b[t]).max()) for t in sel)
    den = max(float(np.abs(b[t]).max()) for t in sel)
    return num / den if den > 0.0 else np.inf


def g31_g34(s, sdf):
    cells = ball(sdf, (16.0, 16.0, 16.0), 10.0)
    h = _flow._SteadyRegion(s, np.asfortranarray(cells))
    z = balanced(s, h, smooth_fields())
    st = pf.SteadyStokes(s)
    st.set_region(np.asfortranarray(cells))
    out = st.solve(*z, rtol=1e-12)
    res = out[4]
    print(f"  direct: components {st.num_components}, iterations {res.iterations}, restarts "
          f"{res.num_restarts}, residual {res.residual:.2e}, consistency {res.consistency:.2e}, floor "
          f"{res.num_floor_segments}, reason {res.reason}, {res.seconds:.2f} s", flush=True)
    entries = probe_k(s)
    ref = reference(s, h, z, entries)
    eu, ep = block_err(out[:4], ref, (0, 1, 2)), block_err(out[:4], ref, (3,))
    print(f"  direct: max error vs spsolve: velocity {eu:.2e}, pressure {ep:.2e}", flush=True)
    check(res.converged and res.iterations <= 60 and eu <= 1e-9 and ep <= 1e-9,
          "direct: SteadyStokes = spsolve(K) to 1e-9 in <= 60 iterations")
    again = st.solve(*z, rtol=1e-12)
    check(all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(out[:4], again[:4]))
          and again[4].iterations == res.iterations, "rerun: a second solve is bitwise the first")
    print(f"  probe: cycles {st.diagnostics.probe_cycles}, residual "
          f"{[f'{x:.1e}' for x in st.diagnostics.probe_residual]}", flush=True)
    st.diagnostics.set_schur_approximation("simple")
    rm = st.solve(*z, rtol=1e-12, max_iter=400)[4]
    print(f"  INFO simple arm: iterations {rm.iterations}, reason {rm.reason}", flush=True)
    return h, z, entries, ref, cells


def k_blocks(entries):
    """K's blocks from the lattice probe, one sparse matrix per (row field, col field) over all
    N^3 cells (flat index x + N (y + N z))."""
    n = N ** 3
    acc = {}
    for q, ri, t, ci, val in entries:
        acc.setdefault((q, t), ([], [], []))
        r, c, v = acc[(q, t)]
        r.append(ri)
        c.append(ci)
        v.append(val)
    return {k: sp.csr_matrix((v, (r, c)), shape=(n, n)) for k, (r, c, v) in acc.items()}


def laplacian(i, j, w):
    n = N ** 3
    return sp.csr_matrix((np.concatenate([w, w, -w, -w]),
                          (np.concatenate([i, j, i, j]), np.concatenate([i, j, j, i]))),
                         shape=(n, n))


def faces(kb, sw, masks, a):
    """Axis a's unknown faces from the probed K: lo, hi cells, the F2 subset, A_ff, w^S, omega w_a, and
    the D_s terms of both sides."""
    pk = masks[3] > 0  # unknown pressures, gauges included
    cell = np.arange(N ** 3)
    uk = np.flatnonzero(masks[a] == 1)
    lo = [cell % N, (cell // N) % N, cell // (N * N)]
    lo = [((c - 1) % N if ax == a else c) for ax, c in enumerate(lo)]
    lo = (lo[0] + N * (lo[1] + N * lo[2]))[uk]
    hi = uk
    dA = kb[(a, a)].diagonal()[uk]
    B, Bt = kb[(3, a)].tocsc(), kb[(a, 3)].tocsr()
    b_lo, b_hi = np.asarray(B[lo, uk]).ravel(), np.asarray(B[hi, uk]).ravel()
    t_lo, t_hi = np.asarray(Bt[uk, lo]).ravel(), np.asarray(Bt[uk, hi]).ravel()
    om = np.asarray(sw["omega"][a]).ravel(order="F")[uk] * sw["metric"][a]
    return dict(uk=uk, lo=lo, hi=hi, f2=pk[lo] & pk[hi] & (b_hi != 0.0), dA=dA, ws=-b_hi * t_hi / dA,
                om=om, ds_lo=-b_lo * t_lo / dA, ds_hi=-b_hi * t_hi / dA)


def gt3a(h, entries):
    """The Schur weights and the probe on the ball region."""
    kb = k_blocks(entries)
    sw = h.schur_weights()
    masks = [np.asarray(m).ravel(order="F") for m in h.unknown_masks()]
    pk = masks[3] > 0  # unknown pressures, gauges included
    lp_np, lp_fl, ds_np, terr, pres = [], [], np.zeros(N ** 3), 0.0, []
    for a in range(3):
        fa = faces(kb, sw, masks, a)
        uk, lo, hi, f2, dA, ws, om = (fa[k] for k in ("uk", "lo", "hi", "f2", "dA", "ws", "om"))
        np.add.at(ds_np, lo, fa["ds_lo"])
        np.add.at(ds_np, hi, fa["ds_hi"])
        s_f = np.asarray(sw["s"][a]).ravel(order="F")[uk]
        t_f = np.asarray(sw["t"][a]).ravel(order="F")[uk]
        wp = ws * np.maximum(1.0, dA * t_f / s_f)
        lp_np.append(laplacian(lo[f2], hi[f2], wp[f2]))
        lp_fl.append(laplacian(lo[f2], hi[f2], om[f2]))
        # probe: A_a on the unknown faces (held faces Dirichlet 0), t = A_a^-1 s_a
        A = kb[(a, a)]
        tref = spla.spsolve(A[uk][:, uk].tocsc(), s_f)
        terr = max(terr, float(np.abs(t_f - tref).max()) / float(np.abs(t_f).max()))
        pres.append((sw["probe_cycles"][a], sw["probe_residual"][a]))
    Lnp, Lfl = sum(lp_np), sum(lp_fl)
    el = float(abs(Lfl - Lnp).max()) / float(abs(Lnp).max())
    ds_fl = np.asarray(sw["ds"])
    ds_ref = ds_np[pk]
    ed = float(np.abs(ds_fl - ds_ref).max()) / float(np.abs(ds_ref).max())
    print(f"  schur weights: L(omega w) vs L_P {el:.2e}, D_s vs diag(-S_simple) {ed:.2e}", flush=True)
    check(el <= 1e-12 and ed <= 1e-12, "schur weights: omega w = w^P and D_s = diag(-S_simple) (1e-12)")
    print(f"  probe: (cycles, residual) {pres}, t vs spsolve {terr:.2e}", flush=True)
    check(all(c <= 30 and 0.0 <= r <= 1e-2 for c, r in pres) and terr <= 1e-2,
          "probe: residual <= 1e-2 in <= 30 cycles, t vs A^-1 s <= 1e-2")


def canonical(ids, anchor):
    """-1 on the anchor pieces, the pockets renumbered by first appearance."""
    out = np.full(ids.size, -1, np.int64)
    pocket = ~np.isin(ids, anchor)
    _u, first, inv = np.unique(ids[pocket], return_index=True, return_inverse=True)
    rank = np.empty(first.size, np.int64)
    rank[np.argsort(first)] = np.arange(first.size)
    out[pocket] = rank[inv]
    return out


def compact_lp(h, entries):
    """L_P (flow's omega w_a on the F2 faces) on the compact p entries, w^S per F2 face (i, j), flow's D_s,
    the components and gauges of the p entries."""
    kb = k_blocks(entries)
    sw = h.schur_weights()
    masks = [np.asarray(m).ravel(order="F") for m in h.unknown_masks()]
    pc = np.flatnonzero(masks[3] > 0)
    pos = np.full(N ** 3, -1)
    pos[pc] = np.arange(pc.size)
    parts = [faces(kb, sw, masks, a) for a in range(3)]
    i, j, ws, om = (np.concatenate([f[k][f["f2"]] for f in parts]) for k in ("lo", "hi", "ws", "om"))
    i, j = pos[i], pos[j]
    n = pc.size
    lp = sp.csr_matrix((np.concatenate([om, om, -om, -om]),
                        (np.concatenate([i, j, i, j]), np.concatenate([i, j, j, i]))), shape=(n, n))
    o = h.offsets[3]
    seg = np.asarray(h.segments())[o:]
    gauge = masks[3][pc] > 1.5
    return dict(lp=lp, i=i, j=j, ws=ws, ds=np.asarray(sw["ds"]), seg=seg, gauge=gauge, o=o)


def gauge_project(c, x):
    g = np.zeros(int(c["seg"].max()) + 1)
    g[c["seg"][c["gauge"]]] = x[c["gauge"]]
    return x - g[c["seg"]]


def numpy_lambda(h, c, agg, anchor, k):
    """The numpy Lambda_k (BNN over the pieces, FCG(1) on L_P) with flow's V-cycle (theta 0)."""
    lp, o, gp = c["lp"], c["o"], (lambda x: gauge_project(c, x))
    can = canonical(agg, anchor)
    sel = np.flatnonzero(can >= 0)
    P = sp.csr_matrix((np.ones(sel.size), (sel, can[sel])), shape=(can.size, int(can.max()) + 1))
    ac = (P.T @ (lp @ P)).toarray()
    Q = lambda r: P @ np.linalg.solve(ac, P.T @ r)                       # noqa: E731
    V = lambda q: np.asarray(h.precondition(np.concatenate([np.zeros(o), q]), "darcy", 1, 0.0))[o:] \
        - gp(q / c["ds"])                                                 # noqa: E731

    def mb(q):
        x = Q(q)
        v = V(q - lp @ x)
        return gp(x + v - Q(lp @ v))

    def lam(q):
        x, r, pp, app = np.zeros_like(q), q.copy(), None, None
        for _ in range(k):
            zz = mb(r)
            p = zz if pp is None else zz - ((zz @ app) / (pp @ app)) * pp
            ap = lp @ p
            al = (p @ r) / (p @ ap)
            x, r, pp, app = x + al * p, r - al * ap, p, ap
        return gp(x)
    return (mb if k == 1 else lam), ac


def gt3b(h, entries):
    """The pockets on the ball at THETA_UNIT: flow's pockets vs the connected pieces of the w^S
    test (flow's D_s), A_c = P^T L_P P, and Lambda_1, Lambda_8 vs the numpy maps (flow's V-cycle)."""
    c = compact_lp(h, entries)
    link = c["ws"] >= THETA_UNIT * np.minimum(c["ds"][c["i"]], c["ds"][c["j"]])
    n = c["lp"].shape[0]
    agg = connected_components(sp.coo_matrix((np.ones(int(link.sum())), (c["i"][link], c["j"][link])),
                                             shape=(n, n)), directed=False)[1]
    anchor = np.unique(agg[c["gauge"]])
    d = h.schur_pockets(THETA_UNIT)
    same = np.array_equal(canonical(agg, anchor), np.asarray(d["pocket"]).astype(np.int64))
    q = np.random.default_rng(7).standard_normal(n)
    q -= (np.bincount(c["seg"], q) / np.bincount(c["seg"]))[c["seg"]]
    o, gp = c["o"], (lambda x: gauge_project(c, x))
    dev = {k: np.asarray(h.precondition(np.concatenate([np.zeros(o), q]), "darcy", k, THETA_UNIT))[o:]
           - gp(q / c["ds"]) for k in (1, 8)}
    errs = {}
    for k in (1, 8):
        f, ac = numpy_lambda(h, c, agg, anchor, k)
        y = f(q)
        errs[k] = float(np.abs(dev[k] - y).max() / np.abs(y).max())
    eac = float(np.abs(np.asarray(d["ac"]) - ac).max() / np.abs(ac).max()) if ac.size else np.inf
    print(f"  pockets: ball theta {THETA_UNIT}: pockets {d['pockets']} (pieces {d['pieces']}, cells {d['cells']}, "
          f"groups {d['groups']}, max {d['group_max']}), partition equal {same}; A_c {eac:.1e}; Lambda_1 "
          f"{errs[1]:.1e}, Lambda_8 {errs[8]:.1e}", flush=True)
    check(d["pockets"] > 0 and same and eac <= 1e-12 and max(errs.values()) <= 1e-10,
          "pockets: = the pieces of the w^S test, A_c (1e-12), Lambda_1/Lambda_8 = numpy maps (1e-10)")


def gt3b_solve(s, cells, z, ref):
    """The ball solve with pocket deflation at (0.1, 8): spsolve to 1e-9 in <= 60 iterations, a rerun bitwise."""
    st = pf.SteadyStokes(s)
    st.diagnostics.set_schur_deflation(0.1)
    st.diagnostics.set_schur_cycles(8)
    st.set_region(np.asfortranarray(cells))
    out = st.solve(*z, rtol=1e-12)
    res = out[4]
    eu, ep = block_err(out[:4], ref, (0, 1, 2)), block_err(out[:4], ref, (3,))
    again = st.solve(*z, rtol=1e-12)
    bit = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(out[:4], again[:4]))
    print(f"  pockets: ball solve (0.1, 8): iterations {res.iterations}, pockets {st.diagnostics.num_deflation_pockets}, error "
          f"velocity {eu:.2e}, pressure {ep:.2e}, rerun bitwise {bit}, breakdowns {st.diagnostics.num_inner_breakdowns}", flush=True)
    check(res.converged and res.iterations <= 60 and eu <= 1e-9 and ep <= 1e-9 and bit
          and again[4].iterations == res.iterations, "pockets: deflated solve = spsolve(K) to 1e-9 in <= 60, bitwise")


def g32(s, sdf):
    a = ball(sdf, (9.0, 16.0, 16.0), 5.0)
    b = ball(sdf, (22.0, 16.0, 16.0), 5.0)  # centres 13 apart: >= 1 cell between the balls
    both = (a | b).astype(np.uint8)
    # One held state for all three solves: balanced on the combined mask (the same components and
    # outer faces as each region alone, the regions being separated).
    z = balanced(s, _flow._SteadyRegion(s, np.asfortranarray(both)), smooth_fields())
    outs = []
    for cells in (both, a, b):
        st = pf.SteadyStokes(s)
        st.set_region(np.asfortranarray(cells))
        outs.append((st.solve(*z, rtol=1e-12), [np.asarray(m) == 1 for m in st.get_unknown_masks()]))
    # each alone vs the combined mask, on the alone region's unknowns
    err = 0.0
    for k in (1, 2):
        sol, unk = outs[k]
        for t in range(4):
            err = max(err, block_err([np.asarray(outs[0][0][t])[unk[t]]], [np.asarray(sol[t])[unk[t]]], (0,)))
    print(f"  two regions: iterations combined {outs[0][0][4].iterations}, alone "
          f"{outs[1][0][4].iterations}/{outs[2][0][4].iterations}, max rel diff {err:.2e}")
    check(all(o[0][4].converged for o in outs) and err <= 1e-10,
          "two regions: in one mask = each alone (1e-10)")


def component_residuals(s, h, z, sol):
    """(||W r||_c, ||W b||_c, S) per component: r = K sol - b from steady_residual on the unknown rows, b from h."""
    vs, ps = s.unit_scales["velocity_to_internal"], s.unit_scales["pressure_to_internal"]
    k = [vs[0], vs[1], vs[2], ps]
    zi, xi = ([np.asfortranarray(np.asarray(f[t]) * k[t]) for t in range(4)] for f in (z, sol))
    c = h.consistency(h.rhs(*zi))
    r = s.diagnostics.steady_residual(*xi)
    rc = np.concatenate([np.asarray(q).ravel(order="F")[np.asarray(m).ravel(order="F") > 0]
                         for q, m in zip(r, h.unknown_masks())])   # the compact order: u, v, w, p, x fastest
    nr = h.consistency(rc)["scale"]
    nc = h.num_components
    return np.array(nr[:nc]), np.array(c["scale"][:nc]), c["total"]


def floor_report(s, sdf):
    """A component accepted at the 1e-13 S floor is told apart from those held to rtol."""
    rtol, tiny = 1e-10, 1e-7
    # The first ball is small, so it converges first and the stop is left to the floor of the second.
    a, b = ball(sdf, (5.0, 16.0, 16.0), 3.0), ball(sdf, (21.0, 16.0, 16.0), 9.0)
    both = np.asfortranarray((a | b).astype(np.uint8))
    h = _flow._SteadyRegion(s, both)
    z = balanced(s, h, smooth_fields()[:3] + [np.zeros((N, N, N), order="F")])  # p = 0: no pressure offset
    for q in z:
        q[10:] *= tiny                                  # the held data of the second ball
    st = pf.SteadyStokes(s)
    st.diagnostics.set_schur_cycles(2)  # at k = 8 this solve stalls at 3e-13 S (net-sum round-off per component)
    st.set_region(both)
    out = st.solve(*z, rtol=rtol)
    res = out[4]
    bn, rn = np.array(st.diagnostics.data_norms), np.array(st.diagnostics.residual_norms)
    true_norm = st.diagnostics.true_norm[-1]
    nr, sc, total = component_residuals(s, h, z, out[:4])
    data = sc > 1e-13 * total
    floor = data & (rtol * sc < 1e-13 * total)
    rel = np.where(data, nr / np.where(data, sc, 1.0), 0.0)
    want = (rel[data & ~floor].max(initial=0.0), rel[floor].max(initial=0.0))
    st.set_region(np.asfortranarray(b))
    alone = st.solve(*z, rtol=rtol)[4]
    print(f"  floor report: components {len(sc)}, floor {res.num_floor_segments} (numpy {int(floor.sum())}), rtol residual "
          f"{res.rtol_residual:.3e} ({want[0]:.3e}), floor residual {res.floor_residual:.3e} ({want[1]:.3e}), "
          f"rtol_met {res.rtol_met}, reason {res.reason}, iterations {res.iterations}; second ball alone: "
          f"floor {alone.num_floor_segments}, rtol_met {alone.rtol_met}, residual {alone.residual:.3e}", flush=True)
    check(res.converged and not res.rtol_met and res.num_floor_segments == int(floor.sum()) >= 1
          and res.rtol_residual <= rtol < res.floor_residual
          and res.residual == max(res.rtol_residual, res.floor_residual)
          and abs(res.rtol_residual - want[0]) <= 1e-2 * want[0]
          and abs(res.floor_residual - want[1]) <= 1e-2 * want[1],
          "floor report: a floor-accepted component is not rtol_met, class residuals = numpy's (1e-2)")
    check(len(bn) == len(rn) == len(sc) + 1 and np.all(np.abs(bn[:-1] - sc) <= 1e-12 * total)
          and np.all(np.abs(rn[:-1] - nr) <= 1e-2 * nr) and abs(np.linalg.norm(rn) / true_norm - 1.0) <= 1e-12,
          "norms: data_norms and residual_norms per segment = numpy's, their total = true_norm")
    check(alone.converged and alone.rtol_met and alone.num_floor_segments == 0 and alone.floor_residual == 0.0
          and alone.rtol_residual == alone.residual, "floor report: the same component alone meets rtol, no floor segment")


def zero_data(s, cells):
    """Zero data: S = 0 returns the exact solution on the unknowns, whatever the input held there."""
    st = pf.SteadyStokes(s)
    st.set_region(np.asfortranarray(cells))
    rng = np.random.default_rng(5)
    p_held = 0.7
    z = [np.asfortranarray(np.where(np.asarray(m) == 1, rng.standard_normal((N, N, N)), v))
         for m, v in zip(st.get_unknown_masks(), (0.0, 0.0, 0.0, p_held))]
    before = st.diagnostics.data_norms
    out = st.solve(*z)
    check(before == [] and len(st.diagnostics.data_norms) == st.num_components + 1,
          "zero data: diagnostics hold the norms of the last solve, none before it")
    umax = max(float(np.abs(np.asarray(q)).max()) for q in out[:3])
    perr = float(np.abs(np.asarray(out[3]) - p_held).max())
    print(f"  zero data: {out[4].reason}, iterations {out[4].iterations}, max|u| {umax:.2e}, pressure error {perr:.2e}")
    check(out[4].converged and out[4].rtol_met and out[4].iterations == 0 and umax == 0.0 and perr <= 1e-14,
          "zero data: returns u = 0, p = the held pressure on the unknowns")
    check(abs(out[4].pressure_offset - p_held) <= 1e-14, "zero data: pressure_offset is the held pressure, physical units")


def caught_throw(sdf):
    """A caught set-up error leaves the previous deflation in use, or no region at all."""
    s = solver(sdf)
    s.set_body_force((1e-3, 0.0, 0.0))
    cells = np.asfortranarray((sdf > 0.0).astype(np.uint8))
    z = [np.zeros((N, N, N), order="F") for _ in range(4)]
    st = pf.SteadyStokes(s)
    st.set_region(cells)
    ref = st.solve(*z)
    threw = raises(lambda: st.diagnostics.set_schur_deflation(0.2), "lower the threshold")
    again = st.solve(*z)
    same = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(ref[:4], again[:4]))
    umax = max(float(np.abs(np.asarray(q)).max()) for q in ref[:3])
    print(f"  failed set-up: whole box: iterations {ref[4].iterations} / {again[4].iterations} after the throw, bitwise {same}, max|u| {umax:.2e}")
    check(threw and ref[4].converged and umax > 1e-3 * 1e-3 * L * L / MU and same,
          "failed set-up: set_schur_deflation that throws leaves the previous state usable, bitwise")
    fresh = pf.SteadyStokes(s)
    fresh.diagnostics.set_schur_deflation(0.2)
    threw = raises(lambda: fresh.set_region(cells), "lower the threshold")
    check(threw and raises(lambda: fresh.solve(*z), "call set_region(mask) first"),
          "failed set-up: set_region that throws leaves no region: solve asks for set_region")
    fresh.diagnostics.set_schur_deflation(0.1)
    fresh.set_region(cells)
    out = fresh.solve(*z)
    check(all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(ref[:4], out[:4])),
          "failed set-up: the object recovers with a lower theta, bitwise to a fresh one")


def raises(fn, word):
    try:
        fn()
    except (RuntimeError, ValueError) as e:
        return word in str(e)
    return False


def g35(sdf):
    cells = np.asfortranarray(ball(sdf, (16.0, 16.0, 16.0), 6.0))
    s = solver(sdf)
    s.set_advection(True)
    check(raises(lambda: pf.SteadyStokes(s), "set_advection(False)"), "refusals: advection")
    sc = solver(sdf, cls=pf.SolverColocated)
    check(raises(lambda: pf.SteadyStokes(sc), "staggered"), "refusals: SolverColocated")
    sb = solver(sdf, bc=True)
    check(raises(lambda: pf.SteadyStokes(sb), "periodic box"), "refusals: a domain BC")
    z = smooth_fields()
    for name, change in (("set_dt", lambda q: q.set_dt(2.0 * L / N)), ("set_rho", lambda q: q.set_rho(2.0)),
                         ("set_mu", lambda q: q.set_mu(0.1))):
        s = solver(sdf)
        st = pf.SteadyStokes(s)
        st.set_region(cells)
        h = _flow._SteadyRegion(s, cells)
        change(s)
        ok = raises(lambda: st.solve(*z), "set_region")
        ok = ok and raises(lambda: h.apply(np.zeros(h.size)), "_SteadyRegion")
        ok = ok and raises(lambda: h.rhs(*z), "_SteadyRegion")
        check(ok, f"refusals: {name} after set_region refused by name (solve, apply, rhs)")


def g38(s, h):
    rng = np.random.default_rng(3)
    ok = True
    for a in range(3):
        v = rng.standard_normal(h.size)
        za = np.asarray(h.velocity_vcycle(a, v, alias=True))
        zc = np.asarray(h.velocity_vcycle(a, v, alias=False))
        ok = ok and np.array_equal(za, zc) and float(np.abs(za).max()) > 0.0
    print(f"  aliased stencil: velocity levels {h.velocity_levels}")
    check(ok, "aliased stencil: bindFineStencil V-cycle = setFineStencil bitwise (u, v, w)")


def main():
    sdf = spheres_sdf()
    s = solver(sdf)
    h, z, entries, ref, cells = g31_g34(s, sdf)
    g38(s, h)
    gt3a(h, entries)
    gt3b(h, entries)
    gt3b_solve(s, cells, z, ref)
    g32(s, sdf)
    floor_report(s, sdf)
    zero_data(s, cells)
    caught_throw(sdf)
    g35(sdf)
    if FAILS:
        print(f"FAILED {len(FAILS)}: " + "; ".join(FAILS))
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

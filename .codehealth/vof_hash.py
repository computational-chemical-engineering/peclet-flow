#!/usr/bin/env python
"""Code-health reference tier `vof_hash`: SHA-256 of short VoF runs over the features that neither
tests/regression/state_hash.py (structured VoF + CSF without advection, collocated bfp) nor
.codehealth/sharp_vof_hash.py (sharp viscous + muscl_phase momentum without solids) reaches.

The VoF ctests in those areas are tolerance gates, so an inert refactor that moves a digit there
passes them; this tier is the bitwise half. One line per case: the case name, the SHA-256 over every
array the case touches, a short per-array digest, and the census of the feature it covers. A census
that finds the feature INACTIVE prints 'INACTIVE(<what>)' (the tier's fail_regex) and the script
exits 1, so the gate cannot pass on a path that silently stopped running the feature.

  blocks         two OVERLAPPING block markers (the second carrying a debris speck inside the first
                 one's interface band), block CSF with debris removal + residue return, variable rho,
                 a periodic shear, 6 steps. Hash: u, v, w, p, union C, each marker's own colour and
                 its ledger (vof_block_stats). Census: 2 markers, overlap_cells, debris_cells,
                 residue_returned.
  blocks_mpi     the same scene distributed (Solver(local) + init_mpi); run under mpirun -np 1 and
                 -np 2, the line is named blocks_mpi_np<size>. Fields are reassembled into the global
                 array (rank-layout independent).
  phase_change   an evaporating bubble in superheated liquid: thermal mass flux + consistent energy
                 (set_phase_change_energy) and its energy budget
                 (diagnostics.set_phase_change_budget), 5 steps. Hash: u, v, w, p, C, T, mdot, pc_source, the
                 phase_change_diagnostics / phase_change_budget / carry-ledger numbers. Census:
                 interface cells, nonzero mdot, budget calls.
  wetting        a hemispherical drop spreading on a cut-cell wall: dynamic (Cox-Voinov) contact
                 angle + Navier wall slip, WITH VoF momentum (so the cut-cell momentum kernels run,
                 vof/momentum_advect.hpp momentumFluxesCut/momentumUpdateCut), 6 steps. Census: cut
                 cells, dynamic angle cells, nonzero contact-line speed, momentum transport on.
  open_bc        two-phase open boundaries: liquid inflow colour at -z, an outflow with inletOutlet
                 backflow colour at +z, a liquid slug leaving through it, 6 steps. Census: liquid
                 entered at -z and left at +z (vof_bc_volumes_total).
  step_adaptive  the production adaptive driver step_adaptive() on a drop with VoF momentum, 6 steps;
                 the dt sequence is hashed with the fields. Census: dt re-picked (>= 2 distinct).

Every case is small (<= 32 x 20 x 20) and runs a few seconds on one thread.

Run:  OMP_NUM_THREADS=1 OMP_PROC_BIND=false PYTHONPATH=<build> python .codehealth/vof_hash.py [case ...]
      OMP_NUM_THREADS=1 OMP_PROC_BIND=false PYTHONPATH=<build> mpirun -np 2 --bind-to none \\
          python .codehealth/vof_hash.py blocks_mpi
With no case named, every serial case runs (blocks_mpi only when named).
"""
import hashlib
import math
import sys

import numpy as np

import peclet.flow as pf

FAILED = []


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a), dtype=np.float64).tobytes()).hexdigest()


def numbers(d):
    """The numeric values of a diagnostics dict, keys sorted, tuples/lists flattened."""
    out = []
    for k in sorted(d):
        v = d[k]
        if isinstance(v, (list, tuple)):
            out.extend(float(x) for x in v)
        elif isinstance(v, (bool, int, float)):
            out.append(float(v))
    return np.array(out, dtype=np.float64)


def report(name, d, census, active):
    """One line: name, total hash, 12-char per-array digests, census; INACTIVE flags a dead feature."""
    h = hashlib.sha256()
    parts = []
    for k in sorted(d):
        hk = sha(d[k]); h.update(hk.encode()); parts.append(f"{k}={hk[:12]}")
    dead = [what for what, ok in active if not ok]
    flag = f"  INACTIVE({','.join(dead)})" if dead else ""
    cen = " ".join(f"{k}={v}" for k, v in census.items())
    print(f"{name:24s} {h.hexdigest()}  " + " ".join(parts) + f"  {cen}{flag}", flush=True)
    if dead:
        FAILED.append(name)


def fields(s, extra=()):
    d = {"u": s.get_u(), "v": s.get_v(), "w": s.get_w(), "p": s.get_p(), "C": s.get_vof()}
    for f in extra:
        d[f] = s.get_field(f)
    return d


def sphere_fractions(shape, R, c, lo=(0, 0, 0), sub=4):
    """Exact-ish sphere colour by sub-sampling, on the index box lo + [0, shape)."""
    off = (np.arange(sub) + 0.5) / sub
    acc = np.zeros(shape)
    for a in off:
        for b in off:
            for e in off:
                x = np.arange(shape[0])[:, None, None] + lo[0] + a
                y = np.arange(shape[1])[None, :, None] + lo[1] + b
                z = np.arange(shape[2])[None, None, :] + lo[2] + e
                acc += ((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) < R * R
    return np.asfortranarray(acc / sub ** 3)


# ---------------------------------------------------------------------------------------- blocks
# Two R = 4 markers 6 cells apart (2 cells of overlap); marker B's box reaches back over A's low-x
# interface, where three cells of B's colour (a speck, no B cell above 1/2 within two cells) are
# debris for the block CSF's removal pass (doc/vof_overlap_design.md 5.3; the G5 scene of
# tests/kokkos_mpi/test_vof_blocks_debris_mpi.cpp, scaled down).
BN = (32, 20, 20)
BR, BA, BB, BYZ = 4.0, 11.3, 17.3, (10.2, 10.1)
BBOX = [(5, 4, 4, 18, 17, 17), (5, 4, 4, 24, 17, 17)]  # inner (lo, hi) boxes, half-open
BSPECK = (7, 9, 10, (1e-5, 1e-2, 3e-3))  # x, y0, z, three values along y
BSIGMA, BGAMMA, BRHO = 0.5, 0.05, (1.0, 0.1)


def block_colours():
    cols = []
    for m, cx in enumerate((BA, BB)):
        lo, hi = BBOX[m][:3], BBOX[m][3:]
        shp = tuple(h - l for l, h in zip(lo, hi))
        c = sphere_fractions(shp, BR, (cx,) + BYZ, lo=lo)
        if m == 1:
            sx, sy, sz, vals = BSPECK
            for k, val in enumerate(vals):
                c[sx - lo[0], sy + k - lo[1], sz - lo[2]] = val
        cols.append(np.asfortranarray(c))
    return cols


def build_blocks(local=None, origin=(0, 0, 0)):
    n = local or BN
    s = pf.Solver(*n)
    if local is not None:
        s.init_mpi(*BN)
    s.set_advection(False)
    s.set_rho(BRHO[0])
    s.set_mu(0.5)
    s.set_pressure_geometry(np.asfortranarray(np.full(n, 10.0)))
    s.enable_vof()
    s.set_vof(np.zeros(n, order="F"))
    s.set_property_model("rho", "linear", "C", [BRHO[0], BRHO[1] - BRHO[0]])
    s.set_surface_tension(BSIGMA)
    s.enable_vof_blocks_from_colors(BBOX, block_colours())
    s.enable_vof_block_csf()  # debris removal defaults ON under the block CSF
    s.set_pressure_pcg(True, 500, 1e-12)  # after the rho closure
    # u = gamma sin(2 pi y / ny): divergence-free, periodic, shears the pair against each other.
    y = np.arange(n[1]) + origin[1] + 0.5
    u = np.asfortranarray(np.broadcast_to(BGAMMA * np.sin(2 * np.pi * y / BN[1])[None, :, None], n))
    s.set_velocity(0, u)
    s.set_velocity(1, np.zeros(n, order="F"))
    s.set_velocity(2, np.zeros(n, order="F"))
    s.set_dt(0.25 * s.capillary_dt())
    return s


def run_blocks(s, steps=6):
    seen = {"overlap_cells": 0, "debris_cells": 0}
    for _ in range(steps):
        s.step()
        st = s.diagnostics.vof_block_stats()
        seen["overlap_cells"] = max(seen["overlap_cells"], int(st[0]["overlap_cells"]))
        seen["debris_cells"] += sum(int(b["debris_cells"]) for b in st)
    return seen


def case_blocks():
    s = build_blocks()
    seen = run_blocks(s)
    st = s.diagnostics.vof_block_stats()
    d = fields(s)
    for b in st:
        d[f"blk{b['id']}_C"] = s.vof_block_color(b["id"])
        d[f"blk{b['id']}_ledger"] = numbers(b)
    d["vof_diag"] = numbers(s.diagnostics.vof_diagnostics())
    resid = sum(abs(b["residue_returned"]) for b in st)
    census = {"markers": len(st), **seen, "residue_returned": f"{resid:.3e}"}
    report("blocks", d, census, [("markers", len(st) == 2), ("overlap", seen["overlap_cells"] > 0),
                                 ("debris", seen["debris_cells"] > 0), ("residue", resid > 0.0)])


def case_blocks_mpi():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    origin, size = pf.mpi_block(*BN)
    s = build_blocks(tuple(size), tuple(origin))
    seen = run_blocks(s)
    st = s.diagnostics.vof_block_stats()
    rank = comm.Get_rank()
    loc = {k: np.asarray(v, dtype=np.float64) for k, v in fields(s).items()}
    mine = {}
    for b in st:  # the measured entries live on the block's master only
        if b["master"] == rank:
            mine[b["id"]] = (s.vof_block_color(b["id"]), numbers(b), b["residue_returned"])
    seen_all = {"overlap_cells": comm.allreduce(seen["overlap_cells"], op=MPI.MAX),
                "debris_cells": comm.allreduce(seen["debris_cells"], op=MPI.SUM)}
    parts = comm.gather((tuple(origin), loc, mine), root=0)
    if rank != 0:
        return
    d = {k: np.zeros(BN, order="F") for k in loc}
    blk = {}
    for (o, lf, mn) in parts:
        for k, a in lf.items():
            d[k][o[0]:o[0] + a.shape[0], o[1]:o[1] + a.shape[1], o[2]:o[2] + a.shape[2]] = a
        blk.update(mn)
    resid = 0.0
    for i in sorted(blk):
        d[f"blk{i}_C"], d[f"blk{i}_ledger"], r = blk[i]
        resid += abs(r)
    census = {"markers": len(blk), **seen_all, "residue_returned": f"{resid:.3e}"}
    report(f"blocks_mpi_np{comm.Get_size()}", d, census,
           [("markers", len(blk) == 2), ("overlap", seen_all["overlap_cells"] > 0),
            ("debris", seen_all["debris_cells"] > 0), ("residue", resid > 0.0)])


# ---------------------------------------------------------------------------------- phase change
def case_phase_change():
    """A vapour bubble (R = 4) in liquid superheated by dT far away, T = T_sat = 0 inside; thermal
    mass flux with the consistent energy equation; outflow on every face (the Scriven layout of
    tests/study/vof_profile.py, at 16^3 and in cell units)."""
    n, R, ctr = 16, 4.0, (8.3, 8.2, 8.1)
    rho_l, rho_v, cp, dT, ja, alpha = 1.0, 0.1, 1.0, 1.0, 0.5, 1.0
    k_l = alpha * rho_l * cp
    k_v = k_l / 10.0
    h_lv = rho_l * cp * dT / (rho_v * ja)
    s = pf.Solver(n, n, n)
    s.set_rho(rho_l)
    s.set_mu(1e-2)
    s.set_advection(False)
    for f in ("-x", "+x", "-y", "+y", "-z", "+z"):
        s.set_domain_bc(f, "outflow")
    s.set_pressure_geometry(np.full((n, n, n), 1.0, order="F"))
    s.enable_vof()
    s.set_vof(np.asfortranarray(1.0 - sphere_fractions((n, n, n), R, ctr)))  # C = 1 liquid
    s.set_property_model("rho", "linear", "C", [rho_v, rho_l - rho_v])
    s.set_pressure_fcg(True, 600, 1e-10)  # after the rho closure
    x = np.arange(n) + 0.5
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    r = np.sqrt((X - ctr[0]) ** 2 + (Y - ctr[1]) ** 2 + (Z - ctr[2]) ** 2)
    s.add_scalar("T", alpha, "koren", 60)
    for f in ("-x", "+x", "-y", "+y", "-z", "+z"):
        s.set_scalar_bc("T", f, "dirichlet", dT)
    s.set_field("T", np.asfortranarray(np.where(r > R, dT * (1.0 - R / np.maximum(r, R)), 0.0)))
    s.enable_phase_change(rho_v, rho_l, h_lv)
    s.set_phase_change_thermal(True, "T", 0.0, k_v, k_l, 0.0)
    s.set_phase_change_energy(True, rho_v * cp, rho_l * cp)
    s.diagnostics.set_phase_change_budget(True)  # the WO-P3f energy-budget instrument
    s.set_dt(0.05)
    for _ in range(5):
        s.step()
    pcd = s.diagnostics.phase_change_diagnostics()
    bud = s.diagnostics.phase_change_budget()
    d = fields(s, ("T", "mdot", "pc_source"))
    d["pc_diag"] = numbers(pcd)
    d["pc_budget"] = numbers(bud)
    d["pc_carry"] = numbers(s.diagnostics.phase_change_carry_ledger())
    d["vof_diag"] = numbers(s.diagnostics.vof_diagnostics())
    calls = int(bud["calls"])
    census = {"interface_cells": int(pcd["interface_cells"]), "mdot_max": f"{pcd['mdot_max']:.3e}",
              "budget_calls": calls}
    report("phase_change", d, census,
           [("interface", pcd["interface_cells"] > 0), ("mdot", abs(pcd["mdot_max"]) > 0.0),
            ("budget", calls > 0)])


# --------------------------------------------------------------------------------------- wetting
def case_wetting():
    """A hemispherical drop (R = 5) on the cut-cell wall z = 3.25 of a 20 x 20 x 12 box, released
    at 90 degrees towards theta_e = 30 (tests/study/vof_wetting_dynamic.py G2, scaled down), with the
    Cox-Voinov angle, the Navier wall slip at the same lambda, a density ratio 10 and VoF momentum."""
    nx, nz, zw, R, th, lam, sigma = 20, 12, 3.25, 5.0, 30.0, 0.1, 1.0
    rho_l, rho_g = 1.0, 0.1
    mu_l = 0.1 * math.sqrt(rho_l * sigma * 2.0 * R)
    mu_g = 0.1 * mu_l
    z = (np.arange(nz) + 0.5)[None, None, :]
    sdf = np.asfortranarray(np.broadcast_to(np.minimum(z - zw, (nz - zw) - z), (nx, nx, nz)).astype(float))
    # hemisphere on the wall: liquid fraction of the FLUID part of each cell
    sub = (np.arange(4) + 0.5) / 4.0
    px = np.arange(nx)[:, None, None, None, None, None] + sub[None, None, None, :, None, None]
    py = np.arange(nx)[None, :, None, None, None, None] + sub[None, None, None, None, :, None]
    pz = np.arange(nz)[None, None, :, None, None, None] + sub[None, None, None, None, None, :]
    c = 0.5 * nx
    inside = ((px - c) ** 2 + (py - c) ** 2 + (pz - zw) ** 2) < R * R
    fluid = np.broadcast_to((pz >= zw) & (pz <= nz - zw), inside.shape)
    tot = fluid.sum(axis=(3, 4, 5))
    c0 = np.asfortranarray(np.where(tot > 0, (fluid & inside).sum(axis=(3, 4, 5)) / np.maximum(tot, 1), 0.0))
    s = pf.Solver(nx, nx, nz)
    s.set_advection(True)
    s.set_rho(rho_l)
    s.set_mu(mu_l)
    s.set_solid(sdf, cutcell_pressure=True)
    s.enable_vof()
    s.set_vof(c0)
    s.set_property_model("rho", "linear", "C", [rho_g, rho_l - rho_g])
    s.set_property_model("mu", "linear", "C", [mu_g, mu_l - mu_g])
    s.enable_vof_momentum(rho_g, rho_l)
    s.set_surface_tension(sigma)
    s.set_contact_angle_dynamic(True, th, lam, mu_l, sigma)
    s.set_wall_slip_length(lam)
    s.set_pressure_pcg(True, 500, 1e-12)  # after the rho closure
    s.set_dt(0.25 * s.capillary_dt())
    for _ in range(6):
        s.step()
    ca = s.diagnostics.contact_angle_diagnostics()
    vd = s.diagnostics.vof_diagnostics()
    vm = s.diagnostics.vof_momentum_diagnostics()
    d = fields(s)
    d["ca_diag"] = numbers(ca)
    d["vof_diag"] = numbers(vd)
    d["mom_diag"] = numbers(vm)
    d["sandwich"] = np.array(s.diagnostics.wall_slip_sandwich_cells(), dtype=np.float64)
    census = {"cut_cells": int(vd["cut_cells"]), "dynamic_cells": int(ca["dynamic_cells"]),
              "max_contact_speed": f"{ca['max_contact_speed']:.3e}",
              "sum_momentum": f"{sum(abs(x) for x in vm['sum_momentum']):.3e}"}
    report("wetting", d, census,
           [("cut_cells", vd["cut_cells"] > 0), ("dynamic_angle", ca["dynamic_cells"] > 0),
            ("contact_speed", ca["max_contact_speed"] > 0.0), ("vof_momentum", any(x != 0.0 for x in vm["sum_momentum"]))])


# --------------------------------------------------------------------------------------- open BC
def case_open_bc():
    """Walls on +-x, +-y; a velocity inflow at -z carrying liquid colour 1 into a gas-filled box, an
    outflow at +z with backflow colour 0 that a liquid slug (the top four layers) leaves through
    (tests/study/vof_open_boundaries.py case 1, with a rho closure and surface tension)."""
    nx, nz, W = 8, 16, 0.5
    rho_l, rho_g = 1.0, 0.1
    s = pf.Solver(nx, nx, nz)
    s.set_rho(rho_l)
    s.set_mu(0.5)
    s.set_advection(False)
    for f in ("-x", "+x", "-y", "+y"):
        s.set_domain_bc(f, "wall", (0, 0, 0))
    s.set_domain_bc("-z", "inflow", (0.0, 0.0, W))
    s.set_domain_bc("+z", "outflow", (0, 0, 0))
    s.set_pressure_geometry(np.full((nx, nx, nz), 1e30, order="F"))
    s.enable_vof()
    c = np.zeros((nx, nx, nz), order="F")
    c[:, :, nz - 4:] = 1.0
    c[:, :, nz - 5] = 0.4
    s.set_vof(c)
    s.set_property_model("rho", "linear", "C", [rho_g, rho_l - rho_g])
    s.set_surface_tension(0.05)
    s.set_vof_inflow("-z", 1.0)
    s.set_vof_backflow("+z", 0.0)
    s.set_pressure_pcg(True, 500, 1e-12)  # after the rho closure
    s.set_dt(0.25)
    for _ in range(6):
        s.step()
    tot = list(s.vof_bc_volumes_total())
    d = fields(s)
    d["bc_total"] = np.array(tot, dtype=np.float64)
    d["vof_diag"] = numbers(s.diagnostics.vof_diagnostics())
    census = {"in_-z": f"{tot[4]:.3e}", "in_+z": f"{tot[5]:.3e}"}
    report("open_bc", d, census, [("inflow", tot[4] > 0.0), ("outflow", tot[5] < 0.0)])


# ---------------------------------------------------------------------------------- step_adaptive
def case_step_adaptive():
    """A drop (R = 3.6) at density ratio 10 with VoF momentum, translating at u = 0.6 and pushed by a
    body force on the liquid, driven by step_adaptive(0.4, 0.4): the CFL limit binds and moves with the
    accelerating drop, so dt is re-picked every step."""
    n = 12
    x = np.arange(n) + 0.5
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    r = np.sqrt((X - 6.13) ** 2 + (Y - 6.27) ** 2 + (Z - 6.11) ** 2)
    s = pf.Solver(n, n, n)
    s.set_advection(True)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_pressure_geometry(np.asfortranarray(np.full((n, n, n), 10.0)))
    s.enable_vof()
    s.set_vof(np.asfortranarray(np.clip(3.6 - r + 0.5, 0.0, 1.0)))
    s.set_property_model("rho", "linear", "C", [1.0, 9.0])
    s.set_property_model("force_x", "linear", "C", [0.0, 0.05])
    s.enable_vof_momentum(1.0, 10.0)
    s.set_surface_tension(1.0)
    s.set_pressure_pcg(True, 500, 1e-12)  # after the rho closure
    s.set_velocity(0, np.full((n, n, n), 0.6, order="F"))  # uniform: divergence-free
    dts = [s.step_adaptive(0.4, 0.4) for _ in range(6)]
    d = fields(s)
    d["dt"] = np.array(dts, dtype=np.float64)
    nd = len(set(dts))
    report("step_adaptive", d, {"distinct_dt": nd, "dt_last": f"{dts[-1]:.6e}"},
           [("re_pick", nd >= 2)])


CASES = ["blocks", "phase_change", "wetting", "open_bc", "step_adaptive"]

if __name__ == "__main__":
    want = [a for a in sys.argv[1:] if not a.startswith("-")] or CASES
    for c in want:
        globals()["case_" + c]()
    sys.exit(1 if FAILED else 0)

"""Gate: a conjugate body keeps its solid material after a rebalance (design §2.7).

The uncut solid cells take their material from the scene. Before the fix they read a per-cell owner map that
redistribute() leaves behind: with another block size every uncut solid cell got body 0, with the same block
size at another place the owners of the old block. Silent, and wrong in the solid mass and in every flux.

Two spheres (D_s 0.2 and 20, C_s 1 and 3) in a 64 x 16 x 16 box, end faces at c = 1 and 0. One run is rebalanced, its
twin never moves; both march on.
  A. np 2, 4: the split planes move and the block sizes change.
  B. np 4: the planes go from x = 16, 32, 48 to 24, 40, 56, so the two middle ranks keep their size and move.
Pass: solid mass, fluid mass, the end-face flux and the wall flux per body (relative to the end-face flux) agree
to 1e-10 after the next step and after the steady solve; np 1 runs the pair without a move.
Run: mpirun --bind-to none -np 4 python test_scalar_cutcell_body_mpi.py   (also np 1, 2)
"""
import sys

import numpy as np

NX, NY, NZ = 64, 16, 16
CENTRES = ((1.55, 0.52, 0.5), (2.62, 0.47, 0.51))  # the second straddles x = 40 cells: every plane of B cuts a body
RADIUS = 0.36


def two_spheres():
    """Scene arrays of two sphere instances (body ids 0 and 1)."""
    ni = np.array([1, -1, -1], dtype=np.int32)
    nr = np.zeros(16)
    nr[0] = RADIUS
    nr[14] = nr[15] = 1.0  # rotation w, scale
    ii = np.array([0, -1, 0, -1], dtype=np.int32)
    ir = np.zeros(2 * 18)
    for k, c in enumerate(CENTRES):
        ir[18 * k:18 * k + 3] = c
        ir[18 * k + 6] = ir[18 * k + 7] = 1.0
    return ni, nr, ii, ir


def weights(cuts):
    """Cell weights whose quarter points along x are `cuts`."""
    w = np.ones((NX, NY, NZ))
    edges = (0,) + tuple(cuts) + (NX,)
    for a, b in zip(edges[:-1], edges[1:]):
        w[a:b] = 1.0 / (b - a)
    return list(w.ravel(order="F"))


def main():
    try:
        import peclet.flow as pf
        from mpi4py import MPI
    except ImportError as e:
        print(f"SKIP: {e}")
        return 77
    if not hasattr(pf, "mpi_block"):
        print("SKIP: peclet.flow built without PECLET_FLOW_MPI")
        return 77
    comm = MPI.COMM_WORLD
    (ox, _, _), (lx, ly, lz) = pf.mpi_block(NX, NY, NZ)

    def build():
        s = pf.Solver((lx, ly, lz), extent=(4.0, 1.0, 1.0), global_cells=(NX, NY, NZ))
        s.init_mpi(NX, NY, NZ)
        for f in ("-x", "+x"):
            s.set_domain_bc(f, "wall", (0.0, 0.0, 0.0))
        s.set_rho(1.0); s.set_mu(1.0); s.set_dt(0.02)
        s.set_scene(*two_spheres(), periodic=False)
        s.set_solid_from_scene(cutcell_pressure=False)
        s.add_scalar("c", diffusivity=1.0, cutcell=True)
        s.set_scalar_solid("c", diffusivity=0.2, capacity=1.0, instance=0)
        s.set_scalar_solid("c", diffusivity=20.0, capacity=3.0, instance=1)
        s.set_scalar_bc("c", "-x", "dirichlet", 1.0)
        s.set_scalar_bc("c", "+x", "dirichlet", 0.0)
        s.set_scalar_residual_tolerance("c", 1e-13)
        for _ in range(3):
            s.advance_scalars()
        return s

    def read(s):
        b = s.diagnostics.scalar_budget("c")
        c = np.asarray(s.get_field("c"))
        x = np.asarray(s.cell_centers()[0]).ravel()
        left = float(np.sum(1.0 - c[0])) if x[0] < 0.05 else 0.0  # ~ the flux in through -x
        f = s.scalar_wall_flux("c")
        return dict(mass_solid=b["mass_solid"], mass=b["mass"], wall0=f[0], wall1=f[1],
                    inflow=comm.allreduce(left))

    def compare(tag, a, b, only=None):
        for k in a:
            # a body's net flux is a small difference (0 when steady): relative to the end-face flux
            d = abs(a[k] - b[k]) / abs(a["inflow" if k.startswith("wall") else k])
            worst[0] = max(worst[0], d)
            if not d <= 1e-10:
                errs.append(f"{tag} {k}: {b[k]:.8g} after the rebalance, {a[k]:.8g} without ({d:.1e})")

    errs, worst = [], [0.0]
    cases = {1: {}, 2: {"A": (12, 24, 44)}}.get(comm.size, {"A": (12, 28, 44), "B": (24, 40, 56)})
    for tag, cuts in cases.items():
        r, s = build(), build()
        old = (lx, ly, lz)
        s.diagnostics.rebalance_by_weights(weights(cuts))
        new = np.asarray(s.get_field("c")).shape
        moved = comm.allgather((float(np.asarray(s.cell_centers()[0]).ravel()[0]) != (ox + 0.5) * 4.0 / NX, new == old))
        if not any(m for m, _ in moved):
            errs.append(f"{tag}: the rebalance moved nothing")
        if tag == "B" and sum(m and same for m, same in moved) != 2:
            errs.append(f"B: expected two ranks that move and keep their size, got {moved}")
        r.advance_scalars(); s.advance_scalars()
        compare(f"{tag} step", read(r), read(s))
        r.solve_scalar_steady("c"); s.solve_scalar_steady("c")
        compare(f"{tag} steady", read(r), read(s))
    if not cases:
        r = build()
        ref = read(r)
        if not ref["mass_solid"] > 0.0:
            errs.append("np 1: no solid mass")
    if comm.rank == 0:
        for e in errs:
            print("FAIL", e)
        print(f"np {comm.size}: {'FAIL' if errs else 'PASS'} (worst relative difference {worst[0]:.1e})")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())

"""Gate: cut-cell scalar read-outs never return values of an old geometry or partition.

The operator arrays of a cut-cell scalar (per facet, per cell) belong to the geometry and the block they
were built for. After redistribute() / rebalance_by_weights() or a new set_solid, and before the next
advance or steady solve, a read-out must refuse. Before the fix (found by session vof, 2026-12-22) at
np = 2 scalar_wall_flux returned 21.18 instead of 12.10 and the heap was corrupted (read/write past the
old facet arrays; 'free(): invalid pointer' at exit).

  A. rebalance, then read: wall flux, budget, mean flux, solid field raise RuntimeError; the facet table
     keeps its geometry (total area unchanged) and gives NaN for the flux.
  B. rebalance, then advance, then read: equal to a run that never moved (relative 1e-10).
  C. a new set_solid (other radius), then read: refuses as A; after a solve it reads again.
Run: mpirun --bind-to none -np 2 python test_scalar_cutcell_stale_mpi.py   (also np 1, 4)
"""
import sys

import numpy as np

NX, NY, NZ = 32, 16, 16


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
    (ox, oy, oz), (lx, ly, lz) = pf.mpi_block(NX, NY, NZ)
    h = 1.0 / NY

    def sdf(o, n, radius):
        x, y, z = [(np.arange(o[a], o[a] + n[a]) + 0.5) * h for a in range(3)]
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        return np.asfortranarray(np.sqrt((X - 0.8)**2 + (Y - 0.5)**2 + (Z - 0.5)**2) - radius)

    def build():
        s = pf.Solver((lx, ly, lz), extent=(2.0, 1.0, 1.0), global_cells=(NX, NY, NZ))
        s.init_mpi(NX, NY, NZ)
        s.set_rho(1.0); s.set_mu(1.0); s.set_dt(0.01)
        s.set_solid(sdf((ox, oy, oz), (lx, ly, lz), 0.3))
        s.add_scalar("cw", diffusivity=1.0, cutcell=True)          # Dirichlet wall
        s.set_scalar_wall("cw", "dirichlet", 1.0)
        s.add_scalar("cj", diffusivity=1.0, cutcell=True)          # conjugate sphere
        s.set_scalar_solid("cj", diffusivity=5.0)

        s.advance_scalars()
        return s

    def fluxes(s):
        f = s.diagnostics.scalar_facets("cw")
        return dict(wall=float(np.sum(s.scalar_wall_flux("cw"))),
                    budget=s.diagnostics.scalar_budget("cw")["wall_in"],
                    mass=s.diagnostics.scalar_budget("cw")["mass"],
                    facets=comm.allreduce(float(np.sum(f["flux"] * f["area"]))))

    def area(s):
        return comm.allreduce(float(np.sum(s.diagnostics.scalar_facets("cw")["area"])))

    def check_refused(s, tag):
        for what, f in (("wall_flux", lambda: s.scalar_wall_flux("cw")),
                        ("budget", lambda: s.diagnostics.scalar_budget("cw")),
                        ("mean_flux", lambda: s.scalar_mean_flux("cw")),
                        ("solid", lambda: s.get_scalar_solid("cj"))):
            try:
                f()
            except RuntimeError as e:
                assert "advance or solve it first" in str(e), f"{tag} {what}: other error: {e}"
            else:
                raise AssertionError(f"{tag} {what}: returned a value of the old operator")
        flux = s.diagnostics.scalar_facets("cw")["flux"]
        assert np.all(np.isnan(flux)), f"{tag} facets: flux of the old operator"

    err = None
    try:
        s, r = build(), build()
        a0 = area(s)
        w = np.ones((NX, NY, NZ)); w[: NX // 4] = 6.0             # moves the x split plane
        s.diagnostics.rebalance_by_weights(list(w.ravel(order="F")))
        check_refused(s, "A")
        assert abs(area(s) - a0) <= 1e-12 * a0, "A: facet area changed by the rebalance"
        s.advance_scalars(); r.advance_scalars()
        a, b = fluxes(r), fluxes(s)
        worst = max(abs(a[k] - b[k]) / abs(a[k]) for k in a)
        assert worst <= 1e-10, f"B: after rebalance + advance the read-outs differ by {worst:.2e}"
        r.set_solid(sdf((ox, oy, oz), (lx, ly, lz), 0.25))
        check_refused(r, "C")
        r.advance_scalars()
        c = fluxes(r)
        assert abs(c["wall"] - c["facets"]) <= 1e-10 * abs(c["wall"]), "C: read-outs disagree after the solve"
    except AssertionError as e:
        err = str(e)
    errs = [e for e in comm.allgather(err) if e]
    if comm.rank == 0:
        print(f"np {comm.size}:", "FAIL " + errs[0] if errs else f"PASS (B: worst relative difference {worst:.1e})")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())

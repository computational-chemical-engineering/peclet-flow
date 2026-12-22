"""Gate: an immersed wall on, or within round-off of, a plane of cell faces is never lost (design §2.2, Amendment A4).

Before the fix a facet on a cell face belonged to a cell without solid (conjugate: dropped) or, 2e-15 to 8e-15 of a
cell to the other side, to a cell without fluid (every wall type: dropped). Silent: conjugate flux 0, Dirichlet flux 0.

  slab      a slab from cell 8 to cell 12 of 16, moved by the offsets below, on three axes, isotropic and
            anisotropic cells, four wall types; the exact linear solution, relative 1e-8 (np 2: a wall on the rank
            boundary; np 4: both walls)
  shapes    a box, and a cylinder with flat ends along each axis, faces on cell faces, all sizes changed by the
            offsets; equal to the body changed by +1e-6 or -1e-6 cell (walls never lost there), relative 1e-5
  grids     np 1: the 29 grids n = 8 ... 120 of a slab from 1/4 to 3/4, distance from s.cell_centers(), 2 origins
  carrier   np 1: c = 1 stays 1 to 1e-12 in a flow past a box and a two-cell plate at the offsets, and the
            flux dropped at the walls stays below 1e-6 of the largest. A plate of ONE cell, through which the flow
            itself leaks (doc/scalar_ibm_design.md, A4), is not kept uniform: gated is that the census says so
Run: python test_scalar_cutcell_face_walls.py; mpirun --bind-to none -np 4 python test_scalar_cutcell_face_walls.py
"""
import sys

import numpy as np

OFFSETS = (0.0, 2e-15, -2e-15, 8e-15, -8e-15, 3e-14, -3e-14, 1e-10, -1e-10, 1e-9, -1e-9, 2e-9, -2e-9)  # cells
KINDS = ("conjugate", "dirichlet", "robin", "neumann")
FACES = ("-x", "+x", "-y", "+y", "-z", "+z")
D, DS, K, Q = 1.0, 5.0, 2.0, 0.3  # fluid and solid diffusivity, Robin coefficient, wall flux into the fluid


class Case:
    """One steady solve on this rank's block: `phi(i, j, k)` takes cell-centre coordinates in cells."""

    def __init__(self, pf, comm, cells, spacing, axis, kind, phi):
        self.comm, self.axis, h = comm, axis, spacing
        o, n = pf.mpi_block(*cells) if comm else ((0, 0, 0), cells)
        ext = tuple(c * d for c, d in zip(cells, h))
        s = pf.Solver(tuple(n), extent=ext, **(dict(global_cells=cells) if comm else {}))
        if comm:
            s.init_mpi(*cells)
        for f in FACES[2 * axis:2 * axis + 2]:
            s.set_domain_bc(f, "wall", (0.0, 0.0, 0.0))
        s.set_rho(1.0); s.set_mu(1.0); s.set_dt(1.0)
        X = np.meshgrid(*[np.arange(o[a], o[a] + n[a]) + 0.5 for a in range(3)], indexing="ij")
        s.set_solid(np.asfortranarray(phi(*X)), cutcell_pressure=False)
        s.add_scalar("c", diffusivity=D, cutcell=True)
        if kind == "conjugate":
            s.set_scalar_solid("c", diffusivity=DS)
        else:
            s.set_scalar_wall("c", *{"dirichlet": ("dirichlet", 1.0), "robin": ("robin", 1.0, K),
                                     "neumann": ("neumann", Q)}[kind])
        ends = (1.0, 0.0) if kind == "conjugate" else (0.0, 0.0)
        for f, v in zip(FACES[2 * axis:2 * axis + 2], ends):
            s.set_scalar_bc("c", f, "dirichlet", v)
        s.set_scalar_residual_tolerance("c", 1e-13)
        s.solve_scalar_steady("c")
        # the flux into the fluid through the two end faces and from the wall
        c = np.moveaxis(np.asarray(s.get_field("c")), axis, 0)
        g = 2.0 * D * h[0] * h[1] * h[2] / h[axis] ** 2
        q = [g * float(np.sum(ends[0] - c[0])) if o[axis] == 0 else 0.0,
             g * float(np.sum(ends[1] - c[-1])) if o[axis] + n[axis] == cells[axis] else 0.0]
        self.flux = np.array([comm.allreduce(v) if comm else v for v in q] + [float(np.sum(s.scalar_wall_flux("c")))])
        self.census = s.diagnostics.scalar_census("c")


def slab_exact(kind, h, area):
    """(low end, high end, wall) flux for fluid 8 h and 4 h thick on the two sides of a slab 4 h thick."""
    if kind == "conjugate":
        q = area / (12 * h / D + 4 * h / DS)
        return np.array([q, -q, 0.0])
    if kind == "neumann":
        return np.array([-Q, -Q, 2 * Q]) * area
    r = 0.0 if kind == "dirichlet" else 1.0 / K
    a, b = area / (8 * h / D + r), area / (4 * h / D + r)
    return np.array([-a, -b, a + b])


def check_slab(pf, comm, fail):
    worst = 0.0
    for spacing in ((1.0, 1.0, 1.0), (0.5, 1.0, 2.0)):
        for axis in range(3):
            cells = tuple(16 if a == axis else 4 for a in range(3))
            h = spacing[axis]
            area = 16.0 * spacing[0] * spacing[1] * spacing[2] / h
            for kind in KINDS:
                exact = slab_exact(kind, h, area)
                for d in OFFSETS:
                    # the offset is added to an exact distance, so 2e-15 of a cell survives the round-off
                    r = Case(pf, comm, cells, spacing, axis, kind,
                             lambda *X: h * np.maximum((8 - X[axis]) + d, (X[axis] - 12) - d))
                    e = float(np.max(np.abs(r.flux - exact)) / np.max(np.abs(exact)))
                    worst = max(worst, e)
                    if not e <= 1e-8:
                        fail(f"slab {'xyz'[axis]} h {spacing} {kind} offset {d:+.0e}: flux {r.flux} exact {exact}")
                    if r.census.get("inactive_facet_area", 0.0) != 0.0:
                        fail(f"slab {'xyz'[axis]} {kind} offset {d:+.0e}: inactive_facet_area not 0")
    return worst


def shape(name, axis, d):
    """phi in cells of a body with half size 2 + d about the centre of a 12-cell box."""
    def phi(*X):
        r = [x - 6.0 for x in X]
        if name == "box":
            return np.maximum.reduce([(np.abs(v) - 2.0) - d for v in r])
        t = [r[a] for a in range(3) if a != axis]
        return np.maximum((np.abs(r[axis]) - 2.0) - d, (np.hypot(*t) - 2.7) - d)
    return phi


def check_shapes(pf, comm, fail):
    worst = 0.0
    for name, axes in (("box", (0,)), ("cylinder", (0, 1, 2))):
        for axis in axes:
            for kind in KINDS:
                run = lambda d: Case(pf, comm, (12, 12, 12), (1.0,) * 3, 0, kind, shape(name, axis, d))
                ref = [run(1e-6).flux, run(-1e-6).flux]
                for d in OFFSETS:
                    r = run(d)
                    e = min(float(np.max(np.abs(r.flux - f)) / np.max(np.abs(f))) for f in ref)
                    worst = max(worst, e)
                    if not e <= 1e-5:
                        fail(f"{name} {'xyz'[axis]} {kind} offset {d:+.0e}: flux {r.flux}, walls just off {ref[0]} / {ref[1]}")
                    if r.census.get("inactive_facet_area", 0.0) != 0.0:
                        fail(f"{name} {'xyz'[axis]} {kind} offset {d:+.0e}: inactive_facet_area not 0")
    return worst


def check_grids(pf, fail):
    """The nominally aligned slab of tests/study/scalar_walls/wall_nominally_aligned.py: none of 29 grids loses a wall."""
    sys.path.insert(0, "tests/study/scalar_walls")
    from wall_nominally_aligned import flux
    out = []
    for lo in (0.0, 0.1):
        for kind, exact in (("conjugate", 1.0), ("dirichlet", 4.0), ("robin", 4.0)):
            # the Robin wall has k = 1e6: 4e-6 from the Dirichlet flux
            bad = [n for n in range(8, 121, 4) if not max(abs(q / exact - 1) for q in flux(n, kind, lo)) <= 1e-5]
            out.append(len(bad))
            if bad:
                fail(f"grids origin {lo} {kind}: wrong flux on {len(bad)} of 29 grids {bad[:6]}")
    return out


def check_carrier(pf, fail):
    n, out = 16, []
    x = np.arange(n) + 0.5
    for name, a, b, gated in (("box", 5, 11, True), ("plate of 2 cells", 8, 10, True), ("plate of 1 cell", 8, 9, False)):
        worst = 0.0
        for d in OFFSETS:
            s = pf.Solver((n, n, 4), extent=(float(n), float(n), 4.0))
            s.set_rho(1.0); s.set_mu(0.05); s.set_dt(0.2); s.set_body_force((1e-2, 0.6e-2, 0.0))
            X, Y = np.meshgrid(np.maximum((a - x) - d, (x - b) - d), np.maximum((5 - x) - d, (x - 11) - d), indexing="ij")
            s.set_solid(np.asfortranarray(np.repeat(np.maximum(X, Y)[:, :, None], 4, axis=2)), cutcell_pressure=True)
            s.add_scalar("c", diffusivity=1e-3, cutcell=True)
            s.set_scalar_residual_tolerance("c", 1e-13)
            s.set_field("c", np.ones((n, n, 4), order="F"))
            for _ in range(10):
                s.step()
            u = np.asarray(s.diagnostics.scalar_geometry("c")["unknown"]) > 0.5
            e = float(np.max(np.abs(np.asarray(s.get_field("c"))[u] - 1.0)))
            worst = max(worst, e)
            dropped = s.diagnostics.scalar_census("c")["guarded_flux"]
            if gated and not (e <= 1e-12 and dropped <= 1e-6):
                fail(f"carrier {name} offset {d:+.0e}: |c - 1| = {e:.1e}, dropped flux {dropped:.1e}")
            if not gated and (e > 1e-12) != (dropped > 1e-6):
                fail(f"carrier {name} offset {d:+.0e}: |c - 1| = {e:.1e}, but the census says {dropped:.1e}")
        out.append(f"{name} {worst:.1e}{'' if gated else ' (not supported; reported by the census)'}")
    return "; ".join(out)


def main():
    try:
        import peclet.flow as pf
    except ImportError as e:
        print(f"SKIP: {e}")
        return 77
    comm = None
    if hasattr(pf, "mpi_block"):
        from mpi4py import MPI
        comm = MPI.COMM_WORLD if MPI.COMM_WORLD.size > 1 else None
    fails = []
    lines = [f"slab: worst relative error {check_slab(pf, comm, fails.append):.1e}",
             f"shapes: worst relative difference {check_shapes(pf, comm, fails.append):.1e}"]
    if comm is None:
        lines.append(f"grids: wrong of 29 (origin 0, 0.1 x conjugate, dirichlet, robin) {check_grids(pf, fails.append)}")
        lines.append(f"carrier |c - 1|: {check_carrier(pf, fails.append)}")
    if comm is None or comm.rank == 0:
        print("\n".join(f"FAIL {f}" for f in fails[:40]))
        print("\n".join(lines))
        print(f"np {comm.size if comm else 1}: {'FAIL' if fails else 'PASS'} ({len(fails)} failures)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

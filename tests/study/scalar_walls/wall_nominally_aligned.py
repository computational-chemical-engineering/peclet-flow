"""How often does a wall that is meant to lie on a cell face vanish? (review REV1, finding 2)

A slab of solid, half thickness 1/4, centred in a unit box of n cells (n a multiple of 4: its faces are nominally on
cell faces). The signed distance is formed as a user would, from s.cell_centers(). One SINGLE scalar.
  conjugate: walls at c = 1 and 0, equal diffusivity: exact flux 1.
  dirichlet / robin: immersed wall at c = 1 (Robin k = 1e6), domain faces at 0: exact flux 4 per side.
A wall is lost when the flux is less than half the exact one. Run: PYTHONPATH=<build tree> python wall_nominally_aligned.py
Gate: tests/python/test_scalar_cutcell_face_walls.py.
"""
import numpy as np
import peclet.flow as pf


def flux(n, kind, lo=0.0):
    s = pf.Solver((n, 4, 4), extent=(1.0, 4.0 / n, 4.0 / n), origin=(lo, 0.0, 0.0))
    for f in ("-x", "+x"):
        s.set_domain_bc(f, "wall", (0.0, 0.0, 0.0))
    s.set_rho(1.0); s.set_mu(1.0); s.set_dt(1.0)
    x = np.asarray(s.cell_centers()[0]).ravel()[:n]
    phi = np.abs(x - (lo + 0.5)) - 0.25
    s.set_solid(np.asfortranarray(np.broadcast_to(phi[:, None, None], (n, 4, 4)).copy()), cutcell_pressure=False)
    s.add_scalar("c", diffusivity=1.0, cutcell=True)
    if kind == "conjugate":
        s.set_scalar_solid("c", diffusivity=1.0)
        s.set_scalar_bc("c", "-x", "dirichlet", 1.0); s.set_scalar_bc("c", "+x", "dirichlet", 0.0)
    else:
        s.set_scalar_wall("c", *(("dirichlet", 1.0) if kind == "dirichlet" else ("robin", 1.0, 1e6)))
        s.set_scalar_bc("c", "-x", "dirichlet", 0.0); s.set_scalar_bc("c", "+x", "dirichlet", 0.0)
    s.solve_scalar_steady("c")
    c = np.asarray(s.get_field("c"))[:, 0, 0]
    left = abs(c[0] - (1.0 if kind == "conjugate" else 0.0)) * 2 * n
    right = abs(c[-1]) * 2 * n
    return left, right


if __name__ == "__main__":
    grids = range(8, 121, 4)
    for lo in (0.0, 0.1):
        for kind, exact in (("conjugate", 1.0), ("dirichlet", 4.0), ("robin", 4.0)):
            r = {n: flux(n, kind, lo) for n in grids}
            lost = [n for n, q in r.items() if min(q) < 0.5 * exact]
            good = [abs(v / exact - 1) for n, q in r.items() if n not in lost for v in q]
            print(f"origin {lo}: {kind:9s} wall lost on {len(lost)} of {len(r)} grids {lost[:8]}; error elsewhere <= {max(good, default=float('nan')):.1e}")

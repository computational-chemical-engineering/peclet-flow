"""A conjugate wall that lies exactly on a plane of cell faces carries no flux (found by gate C1, 2026-12-22; open).

Conduction through gas, slab and gas in series, one SINGLE conjugate scalar, no group: the exact flux is 1/16. "Fluid" means
phi > 0 strictly, so the face is closed and the facet belongs to the gas cell, which holds no solid (kappa_s = 0). A
conjugate facet is active only in a cell that is an unknown of both phases, so it is dropped, silently.
Same result on 3578a9c. Run: PYTHONPATH=<build tree> python wall_on_cell_face.py
"""
import numpy as np
import peclet.flow as pf

n = 16
for shift in (0.0, 1e-12, 1e-6, 0.1, 0.5):
    s = pf.Solver((n, 4, 4), extent=(float(n), 4.0, 4.0))
    for f in ("-x", "+x"):
        s.set_domain_bc(f, "wall", (0.0, 0.0, 0.0))
    s.set_rho(1.0); s.set_mu(1.0); s.set_dt(1.0)
    phi = np.abs(np.arange(n) + 0.5 - 8.0 - shift) - 4.0
    s.set_solid(np.asfortranarray(np.broadcast_to(phi[:, None, None], (n, 4, 4)).copy()), cutcell_pressure=False)
    s.add_scalar("c", diffusivity=1.0, cutcell=True)
    s.set_scalar_solid("c", diffusivity=1.0)
    s.set_scalar_bc("c", "-x", "dirichlet", 1.0); s.set_scalar_bc("c", "+x", "dirichlet", 0.0)
    s.solve_scalar_steady("c")
    flux = (1.0 - np.asarray(s.get_field("c"))[0, 0, 0]) / 0.5
    print(f"wall {shift:g} cell off the face plane: flux {flux:.6f} (exact {1 / n:.6f}), "
          f"facet area {s.diagnostics.scalar_facets('c')['area'].sum():.3f} (exact 32)")

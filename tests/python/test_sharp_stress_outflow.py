"""The sharp viscous stress next to an outflow face: one block and several give the same flow.

The fit of the sharp interface reads the tangential velocity just beyond the outflow face. That ghost was not set:
an undivided run read an old value, a run through init_mpi (np 1 too) the image from the inflow side. The results
differed by 2.2e-5 of the inflow velocity after 6 steps. A drop 2.6 cells from the outlet, viscosity ratio 2,
density ratio 3.3. Bar 1e-10.

Run: PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_sharp_stress_outflow.py
"""
import sys

import numpy as np

try:
    import peclet.flow as flow
    from mpi4py import MPI

    flow.mpi_block
except (ImportError, AttributeError):
    print("SKIP: peclet.flow with MPI or mpi4py not available")
    sys.exit(77)

COMM = MPI.COMM_WORLD
N = (16, 6, 6)


def build(distributed, low_side):
    origin, cells = (
        (tuple(b) for b in flow.mpi_block(*N)) if distributed else ((0, 0, 0), N)
    )
    s = flow.Solver(*cells)
    if distributed:
        s.init_mpi(*N)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(0.1)
    s.diagnostics.set_velocity_solver("gauss_seidel")
    s.diagnostics.set_velocity_solver_params(4000)
    s.set_velocity_residual_tolerance(1e-13)
    sign = -1.0 if low_side else 1.0
    s.set_body_force((0.3 * sign, 0.0, 0.0))
    s.set_domain_bc("+x" if low_side else "-x", "inflow", (sign, 0.0, 0.0))
    s.set_domain_bc("-x" if low_side else "+x", "outflow", (0.0, 0.0, 0.0))
    s.set_pressure_geometry(np.full(cells, 10.0, order="F"))
    block = tuple(slice(a, a + b) for a, b in zip(origin, cells))
    x = np.meshgrid(*(np.arange(m) + 0.5 for m in N), indexing="ij")
    center = (2.6 if low_side else 13.4, 3.1, 3.1)
    r = np.sqrt(sum((a - b) ** 2 for a, b in zip(x, center)))
    s.enable_vof()
    s.set_vof(np.asfortranarray(np.clip(r - 1.1, 0, 1)[block]))
    s.set_property_model("rho", "linear", "C", [0.3, 0.7])
    s.set_property_model("mu", "linear", "C", [0.05, 0.05])
    s.set_vof_viscous_interface("sharp")
    s.set_pressure_pcg(True, 600, 1e-13)
    return s, block


def difference(low_side):
    one, _ = build(False, low_side)
    many, block = build(True, low_side)
    for _ in range(6):
        one.step()
        many.step()
    d = 0.0
    for name in ("get_u", "get_v", "get_w", "get_vof"):
        a, b = np.asarray(getattr(one, name)()), np.asarray(getattr(many, name)())
        d = max(d, float(np.abs(b - (a if b.shape == a.shape else a[block])).max()))
    return COMM.allreduce(d, MPI.MAX)


failed = False
for low_side in (False, True):
    d = difference(low_side)
    ok = d < 1e-10
    failed |= not ok
    if COMM.rank == 0:
        side = "low" if low_side else "high"
        print(f"{'PASS' if ok else 'FAIL'} outflow on the {side} side, np {COMM.size}: {d:.1e}")
sys.exit(1 if failed else 0)

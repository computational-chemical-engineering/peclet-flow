#!/usr/bin/env python
"""A rank with a thin block at a domain face: refused where the next rank would read a wrong value, else right.

The next rank reads two cells deep: momentum, scalar and VoF advection, the pressure of a cut cell, the face
velocity of the collocated grid. A block of ONE cell at a domain face that is not periodic does not hold the
second one; it lies behind the face, where no rank fills it (off by 2e-6 to 0.5). step(), advance_scalars() and
advect_vof() refuse that partition on every rank, before they change a field, whatever the options.

TWO cells are enough, but for one case: on the staggered grid the normal velocity ON a low face is a row of the
block, and momentum advection on the next rank read it before the face condition was set: at an outflow as the
projection left it (off by 1e-4 to 1e-2 where the flow enters there), at an inflow whose value changes a step late
(3e-3), at a wall after a state that does not vanish there (1e-3 to 2e-3). That is refused too; on the high side
both cells are solved rows. Across a periodic face the second cell is that of the next rank.

The partitioner makes such blocks by itself on small grids (6 x 6 x 3 cells on 8 ranks); here two ranks get
theirs from the weights of a rebalance: k and 8 - k cells along the axis. What is accepted must give the fields of
one rank.

Run: mpirun -np 2 python tests/python/test_one_cell_block_mpi.py   (PYTHONPATH = a build with MPI)
Exit 0 pass, 1 fail, 77 skipped (no module, no MPI, one rank).
"""
import sys

import numpy as np

try:
    import peclet.flow as pf
    from mpi4py import MPI
except ImportError:
    print("SKIP: peclet.flow or mpi4py not importable")
    sys.exit(77)
COMM = MPI.COMM_WORLD
if not hasattr(pf, "mpi_block") or COMM.size != 2:
    print("SKIP: needs the MPI module and two ranks")
    sys.exit(77)

STEPS = 6
LONG, WIDE = 8, 6  # cells along the cut axis, and across it
# the types of the two faces of the axis
FACES = {"wall": ("wall", "wall"), "slip": ("slip", "wall"), "inflow-outflow": ("inflow", "outflow"),
         "outflows": ("outflow", "outflow"), "periodic": ("periodic", "periodic")}


def block(s):
    return tuple(slice(o, o + n) for o, n in zip(s.block_origin(), s.cells, strict=True))


def geometry(s, ball, radius):
    """A sphere (radius 0: none)."""
    if radius:
        s.set_solid(np.asfortranarray(ball[block(s)] - radius), cutcell_pressure=True)
    else:
        s.set_pressure_geometry(np.full(tuple(s.cells), 100.0, order="F"))


def cut(s, cells, axis, thin, side):
    """Move the cut between the two ranks: `thin` cells at the end `side` of the axis."""
    weights = np.ones(cells)
    end = slice(0, thin) if side == "-" else slice(LONG - thin, LONG)
    weights[(slice(None),) * axis + (end,)] = (LONG - thin) / thin
    s.diagnostics.rebalance_by_weights(weights.ravel(order="F"))


def add_scalar(s, x, name, bc):
    s.add_scalar("T", 0.05, cutcell=True)
    s.set_field("T", np.asfortranarray((np.sin(x[0]) * np.cos(x[1] + x[2]))[block(s)]))
    if bc != "periodic":
        s.set_scalar_bc("T", "-" + name, "dirichlet", 1.0)
        s.set_scalar_bc("T", "+" + name, "dirichlet", 0.0)


def add_vof(s, ball):
    s.enable_vof()
    s.set_vof(np.asfortranarray(np.clip(ball - 1.6 + 0.5, 0, 1)[block(s)]))
    s.set_property_model("rho", "linear", "C", [0.3, 0.7])
    s.set_property_model("mu", "linear", "C", [0.05, 0.05])
    s.set_surface_tension(0.05)
    s.set_dt(0.1)


def solver(cls, axis, bc, advection, extra, radius, thin, side, distributed):
    cells = tuple(LONG if a == axis else WIDE for a in range(3))
    s = cls(*(pf.mpi_block(*cells)[1] if distributed else cells))
    if distributed:
        s.init_mpi(*cells)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(0.4)
    s.set_advection(advection)
    s.diagnostics.set_velocity_solver("gauss_seidel")
    s.diagnostics.set_velocity_solver_params(4000)
    s.set_velocity_residual_tolerance(1e-13)
    force = [0.3, 0.5, 0.2]
    if "outflow" in bc:
        force = [0.3 * (a == axis) for a in range(3)]  # between two outflows it enters at the low one
    s.set_body_force(tuple(force))
    name = "xyz"[axis]
    for face, kind in zip("-+", FACES[bc], strict=True):
        if kind == "inflow":
            s.set_domain_bc(face + name, kind, tuple(float(a == axis) for a in range(3)))
        elif kind != "periodic":
            s.set_domain_bc(face + name, kind)
    x = np.meshgrid(*(np.arange(n) + 0.5 for n in cells), indexing="ij")
    ball = np.sqrt(sum((a - n / 2 - 0.1) ** 2 for a, n in zip(x, cells, strict=True)))
    geometry(s, ball, radius)
    if distributed:
        cut(s, cells, axis, thin, side)
        geometry(s, ball, radius)
    if extra == "scalar":
        add_scalar(s, x, name, bc)
    if extra == "VoF":
        add_vof(s, ball)
    s.set_pressure_pcg(True, 600, 1e-13)
    return s


def fields(s, extra):
    f = [s.get_u(), s.get_v(), s.get_w()]
    f += [s.get_field("T")] if extra == "scalar" else [s.get_vof()] if extra == "VoF" else []
    return [np.array(a) for a in f]


def refusals(s, extra, thin):
    """The messages of the calls that must refuse, '' where one did not or changed a field."""
    calls = [s.step]
    if thin == 1:  # two cells: only the momentum advection is wrong
        calls += [s.advance_scalars] * (extra == "scalar") + [lambda: s.advect_vof(0.01)] * (extra == "VoF")
    messages = []
    for call in calls:
        before = fields(s, extra)
        try:
            call()
            messages.append("")
        except RuntimeError as e:
            same = all(np.array_equal(a, b) for a, b in zip(before, fields(s, extra), strict=True))
            messages.append(str(e) if same else "")
    return messages


def deviation(s, one, extra):
    """max|a - a of one rank| / max|a| over the fields, for the velocity over its largest component."""
    for _ in range(STEPS):
        s.step()
        one.step()
    ref = fields(one, extra)
    scale = [max(np.abs(a).max() for a in ref[:3])] * 3 + [np.abs(a).max() for a in ref[3:]]
    dev = max(np.abs(a - r[block(s)]).max() / m for a, r, m in zip(fields(s, extra), ref, scale, strict=True))
    return COMM.allreduce(dev, MPI.MAX)


def check(cls, axis, bc, advection, extra, radius, thin, side):
    case = (cls, axis, bc, advection, extra, radius, thin, side)
    face = side + "xyz"[axis]
    s = solver(*case, distributed=True)
    thinnest = COMM.allreduce(s.cells[axis], MPI.MIN)
    face_row = cls is pf.Solver and advection and side == "-"
    if bc != "periodic" and (thin == 1 or (thin == 2 and face_row)):
        holds = "a single cell" if thin == 1 else "only 2 cells"
        messages = refusals(s, extra, thin)
        ok = all(f"holds {holds} along {face[1]}" in m and f"face {face}" in m for m in messages)
        text = f"refused: {messages}" if not ok else "refused"
    else:
        dev = deviation(s, solver(*case, distributed=False), extra)
        ok, text = dev < 1e-9, f"deviation {dev:.1e}"
    ok = COMM.allreduce(ok and thinnest == thin, MPI.LAND)
    if COMM.rank == 0:
        what = ("advection" if advection else "Stokes") + (f", {extra}" if extra else "")
        print(f"  {'ok  ' if ok else 'FAIL'} {cls.__name__}, {bc}, {thin} cells at {face}, {what}, "
              f"radius {radius}: {text}", flush=True)
    return ok


BOTH = (pf.Solver, pf.SolverColocated)


def cases():
    """(grid, axis, faces, advection, scalar or VoF, radius of the sphere, cells of the thin block, side)"""
    # one cell: every axis and end, every type of face, both grids, with and without advection
    for cls in BOTH:
        for side in "-+":
            for axis in range(3):
                for bc in ("wall", "periodic"):
                    for advection in (True, False):
                        yield cls, axis, bc, advection, "", 1.4, 1, side
            for bc in ("slip", "inflow-outflow", "outflows"):
                yield cls, 0, bc, False, "", 1.4, 1, side
            yield cls, 0, "wall", False, "VoF", 0, 1, side
    yield pf.Solver, 0, "wall", False, "scalar", 1.6, 1, "-"
    yield pf.Solver, 0, "wall", False, "scalar", 1.6, 1, "+"
    # two and three cells
    for side in "-+":
        for thin in (2, 3):
            for radius in (1.4, 1.6, 2.0):
                for advection in (True, False):
                    yield pf.Solver, 0, "wall", advection, "scalar", radius, thin, side
                yield pf.SolverColocated, 0, "wall", False, "", radius, thin, side
            for cls in BOTH:
                for advection in (True, False):
                    yield cls, 2, "wall", advection, "VoF", 0, thin, side
                yield cls, 0, "outflows", True, "", 0, thin, side
            yield pf.Solver, 1, "outflows", True, "", 1.6, thin, side
            yield pf.Solver, 0, "outflows", False, "", 1.6, thin, side
            yield pf.Solver, 0, "inflow-outflow", True, "scalar", 1.6, thin, side


def main():
    every = list(cases())
    failed = sum(not check(*case) for case in every)
    if COMM.rank == 0:
        print("PASS" if not failed else f"FAIL: {failed} of {len(every)} cases")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

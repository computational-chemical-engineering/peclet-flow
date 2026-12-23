#!/usr/bin/env python
"""A constant added to the pressure changes no force and no torque, touching bodies included.

A closed surface feels no net force from a uniform pressure. `hydro_force_torque_reaction()` splits the
momentum budget over the regions of the momentum points nearest to each body, and hands the pressure at
every change of owner back to the right body. When it skipped the places with a wall point, the regions of
two bodies closer than two cells were not closed: a constant p0 pushed two touching spheres together by
(3 pi / 4) p0 D h, 0.12-0.30 of the buoyancy was left on a sphere resting on the floor of a tank, and in a
packed bed at 20 cells per diameter the force on one sphere was off by 7 % of the mean drag (rms).

Where the plane midway between two bodies holds momentum points, round-off alone decides who owns them. The
budget and the pressure transfer must then decide alike (they did not: 5.4 p0 D^2 at any gap), hence the
contacts in the middle and on the corner of the box, and the pair with a gap of four cells there.

Spheres of diameter D = 1, 16.7 cells per diameter, two steps of a flow driven by a body force. Then
p0 = 1000 is added to the stored pressure and the forces are read again:
  1. |F(p + p0) - F(p)| <= 1e-12 p0 D^2 and |T(p + p0) - T(p)| <= 1e-12 p0 D^3 for every body: a touching
     pair along each axis and along the diagonal, with the contact in the middle of the box, on the corner
     of the periodic box, at a general position and, on `mpirun`, on the inner boundary of the blocks (np 2: a
     plane, np 4: an edge, np 8: a corner); a sphere on a wall slab, three touching spheres, overlaps of
     0.02 D and 0.1 D, a gap of one cell; the same with unequal cells (1 : 1.25 : 0.8);
  2. on `mpirun`: the forces on the same stored fields equal the single-rank ones to 1e-11 of the largest;
  3. fluid at rest under gravity in a closed tank, sphere one cell above the floor: the force is the
     buoyancy to 1 % (2 % with unequal cells).

Run: OMP_NUM_THREADS=8 PYTHONPATH=<build> python tests/python/test_hydro_force_touching.py
     mpirun --bind-to none -np 4 python tests/python/test_hydro_force_touching.py mpi    (also np 1, 2)
Exit 0 pass, 1 fail, 77 skipped.
"""
import sys

import numpy as np

SPHERE, BOX = 1, 3
L = 2.4
P0 = 1000.0
X, Y, Z = np.eye(3)
DIAG = np.ones(3) / 3**0.5
MIDDLE, CORNER, GENERAL = np.full(3, L / 2), np.zeros(3), np.array([1.03, 1.217, 1.361])
CUBIC, UNEQUAL = (40, 40, 40), (40, 32, 50)


def pair(contact, along, gap=0.0):
    return [contact - 0.5 * (1 + gap) * along, contact + 0.5 * (1 + gap) * along], None


def cases(block_corner=None):
    """name: (cells, sphere centres, wall slab [y0, y1] or None). `block_corner(cells)`: the inner corner
    of the partition in cells, 0 along an axis that is not split."""
    out = {}
    for tag, n in (("", CUBIC), (", unequal cells", UNEQUAL)):
        h = L / n[0]
        contacts = [("middle", MIDDLE), ("corner", CORNER)]
        if block_corner:
            k = np.array(block_corner(n))
            contacts.append(("rank boundary", np.where(k > 0, k * L / np.array(n), GENERAL)))
        for name, x in contacts:
            for axis, e in (("x", X), ("y", Y), ("z", Z), ("xyz", DIAG)):
                out[f"pair along {axis}, {name}{tag}"] = (n, *pair(x, e))
        out[f"pair along y, general{tag}"] = (n, *pair(GENERAL, Y))
        out[f"pair, gap 1h{tag}"] = (n, *pair(GENERAL, X, h))
        out[f"pair along z, middle, gap 4h{tag}"] = (n, *pair(MIDDLE, Z, 4 * h))
        out[f"pair, overlap 0.02 D{tag}"] = (n, *pair(GENERAL, Y, -0.02))
        out[f"pair, overlap 0.1 D{tag}"] = (n, *pair(GENERAL, DIAG, -0.1))
        tri = np.array([[0, 0, 0], [1, 0, 0], [0.5, 3**0.5 / 2, 0]]) + (0.71, 0.77, 1.213)
        out[f"three touching{tag}"] = (n, list(tri), None)
        slab = (0.41, 0.83)
        out[f"sphere on a wall{tag}"] = (n, [np.array([1.217, slab[1] + 0.5, 1.193])], slab)
    return out


def scene(box, centres, slab):
    """Scene arrays: one instance per sphere, then the slab across x and z."""
    kinds = [(SPHERE, (0.5, 0.0, 0.0))]
    inst = [(0, c % box) for c in np.asarray(centres)]
    if slab is not None:
        kinds.append((BOX, (box[0], 0.5 * (slab[1] - slab[0]), box[2])))
        inst.append((1, (0.5 * box[0], 0.5 * (slab[0] + slab[1]), 0.5 * box[2])))
    ni = np.array([(k, -1, -1) for k, _ in kinds], np.int32)
    nr = np.zeros((len(kinds), 16))
    for row, (_, size) in zip(nr, kinds):
        row[:3] = size
    nr[:, 14:] = 1.0  # rotation w, scale
    ii = np.array([(k, -1) for k, _ in inst], np.int32)
    ir = np.zeros((len(inst), 18))
    ir[:, :3] = [c for _, c in inst]
    ir[:, 6:8] = 1.0
    return ni.ravel(), nr.ravel(), ii.ravel(), ir.ravel()


def solver(pf, n, box, centres, slab, force, distributed):
    box = np.asarray(box, float)
    if distributed:
        _, cells = pf.mpi_block(*n)
        s = pf.Solver(tuple(cells), extent=tuple(box), global_cells=tuple(n))
        s.init_mpi(*n)
    else:
        s = pf.Solver(tuple(n), extent=tuple(box))
    s.set_rho(1.0)
    s.set_mu(1.0)
    s.set_dt(15.0 * (box[0] / n[0]) ** 2)
    s.set_body_force(tuple(force))
    s.set_advection(False)
    s.set_pressure_pcg(True, 200, 1e-10)
    s.set_scene(*scene(box, centres, slab), periodic=True)
    s.set_solid_from_scene(cutcell_pressure=True)
    return s


def load(s):
    return np.array(s.hydro_force_torque_reaction())  # (force and torque, bodies, 3)


def field(s, name):
    return np.asfortranarray(np.array(s.get_field(name)))


def main(distributed):
    try:
        import peclet.flow as pf

        if distributed:
            from mpi4py import MPI
    except ImportError as e:
        print(f"SKIP: {e}")
        return 77
    if distributed and not hasattr(pf, "mpi_block"):
        print("SKIP: peclet.flow built without PECLET_FLOW_MPI")
        return 77
    comm = MPI.COMM_WORLD if distributed else None
    root = comm is None or comm.rank == 0
    failures = []

    def check(ok, text):
        if root:
            print(("  ok    " if ok else "  FAIL  ") + text, flush=True)
        if not ok:
            failures.append(text)

    def shift_pressure(s, p0):
        """get_p() is physical, the stored field in the solver's own units: take the factor from the data."""
        p, phys = field(s, "p"), np.array(s.get_p())
        k = np.unravel_index(np.abs(p).argmax(), p.shape)
        unit = phys[k] / p[k] if p[k] != 0 else 0.0
        if comm:
            unit = comm.allreduce(unit, MPI.MAX)
        s.set_field("p", np.asfortranarray(p + p0 / unit))

    def same_state(s, n, centres, slab, force):
        """The single-rank solver on rank 0, and its fields before and after its last step on `s`."""
        o, c = pf.mpi_block(*n)
        cut = tuple(slice(a, a + b) for a, b in zip(o, c))
        ref = solver(pf, n, (L, L, L), centres, slab, force, False) if root else None
        for last in (False, True):
            if root:
                ref.step()
            if last:
                s.step()
            for name in "uvwp":
                f = comm.bcast(field(ref, name) if root else None)
                s.set_field(name, np.asfortranarray(f[cut]))
        return comm.bcast(load(ref) if root else None)

    def block_corner(n):
        return np.max(comm.allgather(pf.mpi_block(*n)[0]), axis=0)

    force = (1.0, 0.6, -0.4)
    split = distributed and comm.size > 1
    for name, (n, centres, slab) in cases(block_corner if split else None).items():
        s = solver(pf, n, (L, L, L), centres, slab, force, distributed)
        if distributed:
            ref = same_state(s, n, centres, slab, force)
        else:
            s.step()
            s.step()
        before = load(s)
        shift_pressure(s, P0)
        d = np.abs(load(s) - before).max((1, 2)) / P0
        text = f"{name}: change by p0, force {d[0]:.1e} p0 D^2, torque {d[1]:.1e} p0 D^3"
        ok = d.max() <= 1e-12
        if distributed:
            e = np.abs(before - ref).max((1, 2)) / np.abs(ref[0]).max()
            text += f"; against one rank {e.max():.1e}"
            ok = ok and e.max() <= 1e-11
        check(ok, text)

    for n, limit in (((32, 64, 32), 0.01), ((32, 52, 40), 0.02)):
        box, slab = (2.0, 4.0, 2.0), (0.21, 0.61)
        s = solver(pf, n, box, [np.array([1.03, slab[1] + 0.5 + box[1] / n[1], 1.013])], slab,
                   (0.0, -1.0, 0.0), distributed)
        for _ in range(100):
            s.step()
        r = load(s)[0, 0, 1] / (np.pi / 6)
        check(abs(r - 1) <= limit, f"tank {n}, gap 1h: force / buoyancy {r:.4f} (within {limit})")

    def hydrostatic_pressure(s, n, box, force_y):
        """Set the exact hydrostatic pressure of a body force (0, force_y, 0) on this rank's block, in the solver's units."""
        o, c = pf.mpi_block(*n) if distributed else ((0, 0, 0), n)
        s.set_field("p", np.ones(tuple(c), order="F"))
        unit = np.array(s.get_p())[0, 0, 0]  # physical pressure per stored unit
        y = (o[1] + np.arange(c[1]) + 0.5) * (box[1] / n[1])
        p = np.broadcast_to((force_y * y)[None, :, None], tuple(c)) / unit
        s.set_field("p", np.asfortranarray(p))

    n, box, slab = (32, 64, 32), (2.0, 4.0, 2.0), (0.21, 0.61)
    for x, z in ((1.03, 1.013), (1.0131, 1.047), (0.991, 1.022), (1.0577, 0.9713), (1.021, 1.0009)):
        s = solver(pf, n, box, [np.array([x, slab[1] + 0.5, z])], slab, (0.0, 0.0, 0.0), distributed)
        s.step()
        s.set_body_force((0.0, -1.0, 0.0))
        hydrostatic_pressure(s, n, box, -1.0)
        r = load(s)[0, 0, 1] / (np.pi / 6)
        check(abs(r - 1) <= 0.02, f"tank {n}, touching the floor at ({x}, {z}): force / buoyancy {r:.4f} (within 0.02)")

    if root:
        print("FAIL" if failures else "PASS", f"({len(failures)} failures)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main("mpi" in sys.argv[1:]))

#!/usr/bin/env python
"""The AUTO scheme's fallback to 'gauge-exact' holds at the next geometry build and after a rebalance.

SolverColocated's AUTO scheme is the ghost projection; variable density and VoF fall back to 'gauge-exact'.
The next geometry build took the ghost projection again: with surface tension step() then refused to run,
and with the density mode on and off again the run went on with the other scheme (6.6e-2 of max|u| after
a rebalance). The fallback is now kept, and VoF counts also when it is enabled before the geometry.

16^3 per case (np 2: 16 x 16 x 32, cut z = 16 -> 12), 20 steps after the change, against an explicit 'gauge-exact'
solver taken through the same calls: bitwise in u, v, w, p (same kernels, same blocks). For the sphere
the ghost scheme must give another velocity. Control: an explicit 'ghost' and an AUTO scheme without a
fallback stay the ghost projection at the next geometry build.

Run: OMP_NUM_THREADS=4 PYTHONPATH=<build> [mpirun -np 2] python tests/python/test_collocated_auto_kept.py
Exit 0 pass, 1 fail, 77 skipped (no module, or a multi-rank run without MPI support).
"""
import os
import sys

import numpy as np

try:
    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow not importable")
    sys.exit(77)

COMM = None
if int(os.environ.get("OMPI_COMM_WORLD_SIZE", os.environ.get("PMI_SIZE", "1"))) > 1:
    try:
        from mpi4py import MPI
    except ImportError:
        print("SKIP: no mpi4py")
        sys.exit(77)
    if not hasattr(pf, "mpi_block"):
        print("SKIP: serial module")
        sys.exit(77)
    COMM = MPI.COMM_WORLD

SHAPE = (16, 16, 16) if COMM is None else (16, 16, 32)


def F(a):
    return np.asfortranarray(np.asarray(a, dtype=np.float64))


def gmax(a):
    m = float(np.max(np.abs(a)))
    return m if COMM is None else COMM.allreduce(m, MPI.MAX)


def everywhere(flag):
    return flag if COMM is None else COMM.allreduce(bool(flag), MPI.LAND)


def block(s=None):
    """Distance to the sphere center on the block of s (or on the first one)."""
    if COMM is None:
        origin, local = (0, 0, 0), SHAPE
    elif s is None:
        origin, local = (tuple(int(k) for k in b) for b in pf.mpi_block(*SHAPE))
    else:
        origin, local = tuple(s.block_origin()), np.asarray(s.get_u()).shape
    x, y, z = np.meshgrid(*(o + np.arange(n) + 0.5 for o, n in zip(origin, local, strict=True)), indexing="ij")
    return local, np.sqrt(sum((q - 0.5 * n) ** 2 for q, n in zip((x, y, z), SHAPE, strict=True)))


def pin(s):
    """What the density mode changes for good."""
    s.diagnostics.set_velocity_solver("gauss_seidel")
    s.set_pressure_pcg(True, 200, 1e-10)


def build(scheme):
    s = pf.SolverColocated(*block()[0])
    if COMM is not None:
        s.init_mpi(*SHAPE)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(2.0)
    s.set_advection(False)
    if scheme:
        s.set_collocated_scheme(scheme)
    return s


def again(s, geometry):
    """The geometry once more: by a rebalance at np 2, by the same call on one rank."""
    if COMM is None:
        geometry(s)
        return
    w = np.ones(SHAPE)
    w[:, :, :12] = 5.0 / 3.0
    s.diagnostics.rebalance_by_weights(w.ravel(order="F"))
    if np.asarray(s.get_u()).shape[2] == 16:
        raise SystemExit("the blocks did not move: the case tests nothing")


def sphere(scheme, density=True):
    def geometry(s):
        s.set_solid(F(block(s)[1] - 4.3), cutcell_pressure=True)

    s = build(scheme)
    geometry(s)
    s.enable_cell_force()
    s.set_body_force((1e-3, 0.0, 0.0))
    pin(s)
    if density:
        s.diagnostics.set_density_mode("variable")
        s.diagnostics.set_density_mode("constant")
        pin(s)
    again(s, geometry)
    return s


def drop(scheme, vof_first):
    def geometry(s):
        s.set_pressure_geometry(F(np.full(block(s)[0], 10.0)))

    def vof(s):
        s.enable_vof()
        s.set_vof(F(np.clip(4.5 - block(s)[1], 0.0, 1.0)))
        s.set_surface_tension(1e-3)

    s = build(scheme)
    for call in (vof, geometry) if vof_first else (geometry, vof):
        call(s)
    pin(s)
    s.step()
    if not vof_first:
        again(s, geometry)
    return s


def state(s):
    return [np.asarray(a()) for a in (s.get_u, s.get_v, s.get_w)] + [np.asarray(s.get_field("p"))]


def advance(s, n=20):
    for _ in range(n):
        s.step()
    return state(s)


CASES = [  # name, builder of (scheme), AUTO's reference, the other scheme (None: not run)
    ("sphere, density on and off, geometry again", sphere, "gauge-exact", "ghost"),
    ("sphere, no fallback, geometry again", lambda k: sphere(k, False), "ghost", "gauge-exact"),
    ("drop, geometry again", lambda k: drop(k, False), "gauge-exact", None),
    ("drop, VoF before the geometry", lambda k: drop(k, True), "gauge-exact", None),
]


def main():
    ok, root = True, COMM is None or COMM.Get_rank() == 0
    for name, make, reference, other in CASES:
        try:
            a, r = advance(make(None)), advance(make(reference))
        except (RuntimeError, ValueError) as e:  # raised on every rank: a refusal of the configuration
            ok = False
            if root:
                print(f"{name:44s} {str(e).splitlines()[0][:90]}  FAIL", flush=True)
            continue
        scale = max(gmax(x) for x in r[:3])
        d = max(gmax(x - y) for x, y in zip(a[:3], r[:3], strict=True)) / scale
        good = everywhere(all(np.array_equal(x, y) for x, y in zip(a, r, strict=True))) and scale > 0
        note = ""
        if other:
            q = advance(make(other)) if other == "gauge-exact" else advance(sphere("ghost", False))
            effect = max(gmax(x - y) for x, y in zip(q[:3], r[:3], strict=True)) / scale
            good = good and effect > 1e-4
            note = f"  '{other}' differs by {effect:.1e}"
        ok &= good
        if root:
            print(f"{name:44s} against '{reference}': max rel dU {d:.1e} (bitwise){note}  "
                  f"{'ok' if good else 'FAIL'}", flush=True)
    if root:
        print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

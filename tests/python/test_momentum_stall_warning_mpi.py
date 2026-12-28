#!/usr/bin/env python
"""The warning about a momentum solve that stops short of its tolerance, on more than one rank.

Every rank gets it at the same point of the program. Only rank 0 used to get it, so a filter that turns
warnings into errors stopped rank 0 alone, and the other ranks waited for it in the next exchange.

1. Python's default filters: rank 0 prints the warning, the other ranks print nothing.
2. simplefilter("error"): step() raises RuntimeWarning on every rank, with one text.
3. simplefilter("always"): every rank records one warning.

Run: OMP_NUM_THREADS=2 PYTHONPATH=<build> mpirun -np 2 python tests/python/test_momentum_stall_warning_mpi.py
Exit 0 pass, 1 fail, 77 skipped (no module, no MPI build, no mpi4py, or a single rank).
"""
import io
import sys
import warnings

import numpy as np

try:
    from mpi4py import MPI

    import peclet.flow as pf
except ImportError:
    print("SKIP: peclet.flow or mpi4py not importable")
    sys.exit(77)

COMM = MPI.COMM_WORLD
if COMM.size < 2 or not hasattr(pf, "mpi_block"):
    print("SKIP: needs two ranks and peclet.flow with MPI")
    sys.exit(77)

N = 32


def stalling():
    """A sphere (solid fraction 0.216) at a time step where the first V-cycles raise the residual."""
    origin, cells = pf.mpi_block(N, N, N)
    s = pf.Solver(*cells)
    s.init_mpi(N, N, N)
    s.set_rho(1.0)
    s.set_mu(1.0)
    s.set_dt(640.0)
    s.set_advection(False)
    s.set_body_force((1.0, 0.0, 0.0))
    x, y, z = np.meshgrid(*(np.arange(n) + 0.5 + o - N / 2 for n, o in zip(cells, origin)), indexing="ij")
    dist = np.sqrt(x**2 + y**2 + z**2) - N * (3 * 0.216 / (4 * np.pi)) ** (1 / 3)
    s.set_solid(np.asfortranarray(dist), cutcell_pressure=False)
    s.set_velocity_multigrid(True, levels=4, vcycles=200)
    s.set_velocity_residual_tolerance(1e-10)
    return s


def printed():
    """What a step writes to stderr with the filters of the interpreter."""
    s = stalling()
    keep, sys.stderr = sys.stderr, io.StringIO()
    try:
        s.step()
        return sys.stderr.getvalue()
    finally:
        sys.stderr = keep


def raised():
    """The error of a step where warnings are errors; the solver steps on after it."""
    s = stalling()
    text = ""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            s.step()
        except RuntimeWarning as e:
            text = str(e)
    s.step()
    return text


def recorded():
    s = stalling()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        s.step()
    return [str(w.message) for w in seen if issubclass(w.category, RuntimeWarning)]


def main():
    fail = 0
    out, err, rec = (COMM.gather(f()) for f in (printed, raised, recorded))
    if COMM.rank == 0:
        checks = [
            ("default filters", "momentum solve" in out[0] and not any(out[1:]), [len(t) for t in out],
             "characters printed per rank"),
            ("errors", "momentum solve" in err[0] and len(set(err)) == 1, [bool(t) for t in err],
             "raised per rank"),
            ("always", all(len(r) == 1 for r in rec) and rec.count(rec[0]) == len(rec), [len(r) for r in rec],
             "recorded per rank"),
        ]
        for name, ok, value, what in checks:
            fail += not ok
            print(f"  {'ok  ' if ok else 'FAIL'} {name}: {what} {value}")
        print("PASS" if not fail else f"FAIL: {fail} of the checks", flush=True)
    return COMM.bcast(int(fail > 0))


if __name__ == "__main__":
    sys.exit(main())

"""Variable density with implicit advection: the mirrored problem gives the mirrored flow.

A drop of 10 times the density in a periodic box, driven along x; the second run is the mirror image in x. On the
collocated grid the implicit matrix used to weight its upwind part with the density of the face below the cell and
the right-hand side with that of the cell. The two did not cancel, and the error depended on the direction of the
axis: a mirror defect of 4.6e-2 of max|u| after 60 steps. Bar 1e-7; without advection the defect is 1e-9.

Run: PYTHONPATH=<build> python -m pytest -q tests/python/test_density_mirror.py
"""
import numpy as np
import pytest

flow = pytest.importorskip("peclet.flow")
SHAPE = (32, 16, 16)


def run(cls, sign):
    s = cls(SHAPE, extent=tuple(map(float, SHAPE)))
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(0.2)
    s.set_implicit_advection(True)
    s.set_body_force((sign * 2e-2, 0.0, 0.0))
    s.set_pressure_pcg(True, 300, 1e-12)
    s.set_pressure_geometry(np.full(SHAPE, 10.0, order="F"))
    s.enable_vof()
    x = np.stack(np.meshgrid(*[np.arange(n) + 0.5 for n in SHAPE], indexing="ij"))
    center = (13.5 if sign > 0 else SHAPE[0] - 13.5, 8.2, 7.9)
    d = [x[i] - center[i] for i in range(3)]
    r = np.sqrt(sum((q - n * np.round(q / n)) ** 2 for q, n in zip(d, SHAPE)))
    s.set_vof(np.asfortranarray(np.clip(5.0 - r, 0, 1)))
    s.set_property_model("rho", "linear", "C", [1.0, 9.0])
    if cls is flow.SolverColocated:
        s.set_surface_tension(0.01)
    for _ in range(60):
        s.step()
    return np.stack([np.asarray(g()).copy() for g in (s.get_u, s.get_v, s.get_w)])


@pytest.mark.parametrize("cls", [flow.SolverColocated, flow.Solver], ids=["collocated", "staggered"])
def test_mirror(cls):
    plain, mirrored = run(cls, 1), run(cls, -1)[:, ::-1]
    mirrored[0] *= -1
    if cls is flow.Solver:
        mirrored[0] = np.roll(mirrored[0], 1, axis=0)  # u sits on the faces
    assert np.abs(plain).max() > 0.1
    assert np.abs(mirrored - plain).max() / np.abs(plain).max() < 1e-7

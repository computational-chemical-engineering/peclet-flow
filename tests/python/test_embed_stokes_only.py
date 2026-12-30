"""The collocated 'embed' scheme solves Stokes flow only: step() refuses momentum advection.

Its finite-volume momentum balance has no advection term. With advection on (the default) it used to return the
Stokes result bit for bit, without a message. A refused step leaves the fields as they were.

Run: PYTHONPATH=<build> python -m pytest -q tests/python/test_embed_stokes_only.py
"""
import numpy as np
import pytest

flow = pytest.importorskip("peclet.flow")
N = 12


def bed(select, advection=None):
    s = flow.SolverColocated((N, N, N), extent=(float(N),) * 3)
    s.set_rho(1.0)
    s.set_mu(0.1)
    s.set_dt(1.0)
    s.set_body_force((1e-3, 0.0, 0.0))
    if advection is not None:
        s.set_advection(advection)
    select(s)
    r = np.stack(np.meshgrid(*[np.arange(N) + 0.5 - N / 2] * 3, indexing="ij"))
    s.set_solid(np.asfortranarray(np.sqrt((r * r).sum(0)) - 3.2), cutcell_pressure=True)
    return s


SCHEMES = {
    "embed": lambda s: s.set_collocated_scheme("embed"),
    "rung 5": lambda s: s.diagnostics.set_face_interp(5),
    "rung 6": lambda s: s.diagnostics.set_face_interp(6),
}


@pytest.mark.parametrize("advection", [None, True], ids=["default", "on"])
@pytest.mark.parametrize("name", SCHEMES)
def test_advection_is_refused(name, advection):
    s = bed(SCHEMES[name], advection)
    with pytest.raises(ValueError, match="Stokes flow only"):
        s.step()
    assert not np.any(np.asarray(s.get_u()))
    s.set_advection(False)
    s.step()
    assert np.max(np.abs(np.asarray(s.get_u()))) > 0


def test_other_schemes_still_advect():
    s = bed(lambda s: s.set_collocated_scheme("gauge-exact"))
    s.step()
    assert np.max(np.abs(np.asarray(s.get_u()))) > 0

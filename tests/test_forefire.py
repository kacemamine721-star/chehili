"""ForeFire runs in the image: a synthetic fire on flat ground with one fuel and a steady west wind (synthetic only)."""

import numpy as np
import pytest

pyff = pytest.importorskip("pyforefire")


def _front_after(hours: int) -> np.ndarray:
    """Nodes (x, y in m) of the front after `hours` on a flat 4 x 4 km domain, fuel model 6, wind 5 m/s to the east."""
    from pyforefire.helpers import printToPathe

    ff = pyff.ForeFire()
    ff["propagationModel"], ff["fuelsTable"] = "Farsite", "STDfarsiteFuelsTable"
    for k, v in {"ones": 0.06, "tens": 0.07, "hundreds": 0.08, "liveh": 0.6, "livew": 0.9}.items():
        ff[f"moistures.{k}"] = v
    ff["spatialIncrement"], ff["minimalPropagativeFrontDepth"], ff["perimeterResolution"] = 2, 30, 40
    ff["minSpeed"], ff["relax"], ff["bmapLayer"] = 0, 0.5, 1
    w, s, size, n = 500000.0, 4000000.0, 4000.0, 40
    ff["SWx"], ff["SWy"], ff["Lx"], ff["Ly"] = w, s, size, size
    ff.execute(f"FireDomain[sw=({w},{s},0);ne=({w + size},{s + size},0);t=0.]")
    ff.addLayer("propagation", ff["propagationModel"], "propagationModel")
    ff.addIndexLayer("table", "fuel", w, s, 0, size, size, 0, np.full((1, 1, n, n), 6.0))
    wind = np.zeros((2, 2, 4, 4))
    wind[0, 0], wind[1, 1] = 1, 1
    ff.addScalarLayer("windScalDir", "windU", w, s, 0, size, size, 0, wind[0:1])
    ff.addScalarLayer("windScalDir", "windV", w, s, 0, size, size, 0, wind[1:2])
    ff.addScalarLayer("data", "altitude", w, s, 0, size, size, 0, np.zeros((1, 1, n, n)))
    ff.execute(f"startFire[loc=({w + 1000},{s + size / 2},0.);t=0.]")
    ff.execute("trigger[wind;loc=(0.,0.,0.);vel=(5.0,0.0,0);t=0.]")
    ff.execute(f"step[dt={hours * 3600}]")
    return np.vstack([p.vertices for p in printToPathe(ff.execute("print[]"))]) - [w + 1000, s + size / 2]


def test_fire_grows_downwind():
    one, two = _front_after(1), _front_after(2)
    assert one[:, 0].max() > 3 * -one[:, 0].min()  # head (east, downwind) much faster than back
    assert two[:, 0].max() > one[:, 0].max()       # and still moving

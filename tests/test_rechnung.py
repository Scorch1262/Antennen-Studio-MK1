"""Feldrechnung gegen Werte aus unabhängigen Programmen (NEC-2 und openEMS) und gegen die Theorie."""
import math

import numpy as np
import pytest
from shapely.geometry import MultiPolygon, box

from antennenstudio.kern import abstimmen, entwurf, material, simulation
from antennenstudio.kern.aufbau import verlustmodell
from antennenstudio.kern.feld import EPS0
from antennenstudio.kern.modell import Lage, ModellFehler, Modell, Speisung, viele


def dipol(laenge=50.0, z0=73.0, winkel=0.0):
    from shapely import affinity
    form = MultiPolygon([box(-laenge / 2, -.5, -.5, .5), box(.5, -.5, laenge / 2, .5)])
    c, s = math.cos(math.radians(winkel)), math.sin(math.radians(winkel))
    dreh = lambda g: affinity.rotate(g, winkel, origin=(0, 0))        # noqa: E731
    return Modell(dreh(box(-28, -6, 28, 6)), 1.6, material.nach_name("Luft / kein Träger"), 35, [Lage("Kupfer oben", 1.6, viele(dreh(form)))],
                  speisung=Speisung((.5 * c, .5 * s, 1.6), (-.5 * c, -.5 * s, 1.6), 1.0, z0))


def test_dipol_gegen_nec():
    """NEC-2 liefert für diesen Dipol 2,80 GHz, 72 Ohm und 2,13 dBi."""
    e = simulation.rechne(dipol(), 1.5e9, 4e9, "normal")
    r, m = e.ideal, e.muster[e.bei(e.ideal.f)]
    assert r.f == pytest.approx(2.80e9, rel=0.015)
    assert e.z_bei(r.f).real == pytest.approx(72, abs=3)
    assert 10 * math.log10(m.d_max) == pytest.approx(2.14, abs=0.08)
    assert m.wirkungsgrad > 0.97
    ebene = m.richtfaktor[18]                                               # Nullstellen liegen in Richtung der Leiter
    assert ebene[0] < 0.02 * ebene[18]


def test_schraege_platine_wird_gedreht():
    """Die Lage auf der Platine darf das Ergebnis nicht ändern, das Richtdiagramm dreht sich mit."""
    a, b = (simulation.rechne(dipol(winkel=w), 1.5e9, 4e9, "schnell", strom=False) for w in (0, 30))
    assert a.ideal.f == pytest.approx(b.ideal.f, rel=0.01)
    m = b.muster[b.bei(b.ideal.f)].richtfaktor[18]
    assert int(np.argmin(m)) * 5 % 180 == 30


REFERENZ = [   # Bauform, Platte, Material, Dicke, openEMS: Frequenz, Wirkungsgrad, Richtfaktor
    ("rundum", (60, 40), None, 2.481e9, 0.925, 2.86),
    ("einseitig", (60, 60), None, 2.433e9, 0.478, 6.52),
    ("beidseitig", (60, 20), None, 2.436e9, 0.943, 2.05),
    ("kante", (75, 75), 90, 2.433e9, 0.876, 6.80),
]


@pytest.mark.parametrize("wunsch, platte, richtung, f, eta, d", REFERENZ)
def test_bauformen_gegen_openems(wunsch, platte, richtung, f, eta, d):
    e = entwurf.schlage_vor(entwurf.Ziel(2.45e9, box(0, 0, *platte), wunsch, richtung))
    r = abstimmen.rechne_entwurf(e, "normal", strom=False)
    q = abstimmen.resonanz_nahe(r, 2.45e9)
    m = r.muster[r.bei(q.f)]
    assert q.f == pytest.approx(f, rel=0.015)
    assert m.wirkungsgrad == pytest.approx(eta, abs=0.04)
    assert 10 * math.log10(m.d_max) == pytest.approx(d, abs=0.25)


def test_verlustfaktor_bleibt_im_band_gleich():
    for a, b in ((2e9, 3e9), (0.7e9, 5e9)):
        unendlich, sigma, de, tau = verlustmodell(4.4, 0.02, a, b, (a + b) / 2)
        w = 2 * np.pi * np.geomspace(a, b, 20)
        e = unendlich + de / (1 + 1j * w * tau) - 1j * sigma / (w * EPS0)
        assert np.all(np.abs(-e.imag / e.real / 0.02 - 1) < 0.25)
        assert np.all(np.abs(e.real / 4.4 - 1) < 0.01)


def test_metallkern_ist_ungeeignet():
    m = material.nach_name("Aluminiumkern (IMS)")
    e = entwurf.schlage_vor(entwurf.Ziel(2.45e9, box(0, 0, 60, 60), "einseitig", material=m, dicke=1.5))
    r = abstimmen.rechne_entwurf(e, "schnell", strom=False, max_wellen=40)
    assert r.muster[r.bei(2.45e9)].wirkungsgrad < 0.1


def test_kupferdicke():
    assert material.eindringtiefe(2.45e9) == pytest.approx(1.33, abs=0.02)
    duenn, dick = (material.blechwiderstand(100e6, t, False) for t in (1, 35))
    assert duenn > 4 * dick                                                  # unter der Skin-Tiefe zählt die Dicke
    a, b = (material.blechwiderstand(2.45e9, t, False) for t in (18, 35))
    assert a == pytest.approx(b, rel=0.01)                                   # darüber nicht mehr
    assert material.streifen_breite(4.4, 1.6) == pytest.approx(3.06, abs=0.1)


def test_ohne_speisung_gibt_es_eine_klare_meldung():
    m = dipol()
    m.speisung = Speisung((10, 0, 1.6), (12, 0, 1.6))                        # mitten im Leiter
    with pytest.raises(ModellFehler):
        simulation.rechne(m, 1.5e9, 4e9, "schnell")

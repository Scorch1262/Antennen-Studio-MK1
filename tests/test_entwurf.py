"""Antennenvorschläge: Lage auf der Platte, Abstimmung, Export."""
import io
import math
import re
import zipfile

import pytest
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from antennenstudio.kern import abstimmen, bewertung, daten, entwurf, export_gerber, export_step, material, platine, step_lader
from antennenstudio.kern.entwurf import PasstNicht, Regler, Ziel

FORMEN = {
    "rechteck": box(0, 0, 80, 70),
    "kreis": Point(0, 0).buffer(40, 48),
    "dreieck": Polygon([(0, 0), (110, 0), (55, 95)]),
    "l-form": Polygon([(0, 0), (90, 0), (90, 45), (50, 45), (50, 90), (0, 90)]),
    "bohrungen": box(0, 0, 80, 70).difference(unary_union([Point(x, y).buffer(1.6) for x in (4, 76) for y in (4, 66)])),
}


@pytest.mark.parametrize("wunsch", list(entwurf.WUENSCHE))
@pytest.mark.parametrize("form", list(FORMEN))
@pytest.mark.parametrize("f", [2.45e9, 5.8e9])
def test_kupfer_bleibt_auf_der_platte(wunsch, form, f):
    p = FORMEN[form]
    e = entwurf.schlage_vor(Ziel(f, p, wunsch))
    innen = p.buffer(-entwurf.RAND + 0.05)
    assert innen.contains(e.oben) and (e.unten.is_empty or innen.contains(e.unten))
    assert all(p.buffer(-0.5).contains(Point(v.x, v.y).buffer(v.d / 2)) for v in e.vias)
    assert e.oben.buffer(0.02).intersects(Point(e.speisung.p[:2])) and p.contains(Point(e.anschluss))
    if wunsch == "rundum":                                                   # Kurzschluss, Speisebein und Arm hängen zusammen
        assert len(e.oben.geoms) == 1 and len(e.vias) == 1


def test_groesse_folgt_der_wellenlaenge():
    a, b = (entwurf.schlage_vor(Ziel(f, box(0, 0, 200, 200), "beidseitig")).oben.bounds for f in (1e9, 2e9))
    assert 1.8 < (a[2] - a[0] + a[3] - a[1]) / (b[2] - b[0] + b[3] - b[1]) < 2.2


def test_zu_klein_nennt_groesse_und_frequenz():
    z = Ziel(2.45e9, box(0, 0, 40, 30), "einseitig")
    with pytest.raises(PasstNicht) as e:
        entwurf.schlage_vor(z)
    b, h = e.value.braucht
    assert 25 < b < 60 and 25 < h < 60
    f = entwurf.kleinste_frequenz(z)
    assert 2.45e9 < f < 5e9
    entwurf.schlage_vor(Ziel(f * 1.03, z.platte, "einseitig"))


@pytest.mark.parametrize("z", [
    Ziel(2.442e9, box(0, 0, 60, 40)),
    Ziel(2.442e9, box(0, 0, 40, 25), "beidseitig"),
    Ziel(5.8e9, box(0, 0, 40, 40), "einseitig", material=material.nach_name("Rogers RO4350B"), dicke=0.76),
])
def test_abstimmung_trifft_die_frequenz(z):
    s = abstimmen.stimme_ab(z, guete="schnell")
    assert s.fertig and abstimmen.s11_bei(s.ergebnis, z.f) < -11
    m = s.ergebnis.muster[s.ergebnis.bei(z.f)]
    assert entwurf.uebereinstimmung(m, z.wunsch, s.entwurf.winkel) > 0.9
    assert bewertung.bewerte(s.ergebnis, s.entwurf.modell(False), z.f, 0.95, s.entwurf.hinweise)


def test_step_hin_und_zurueck(tmp_path):
    e = entwurf.schlage_vor(Ziel(2.45e9, FORMEN["bohrungen"]))
    pf = str(tmp_path / "antenne mit ä.stp")
    export_step.schreibe_step(e.modell(False), pf)
    p = platine.erkenne(step_lader.lade_im_prozess(pf), "x")
    assert p.dicke == pytest.approx(1.6, abs=0.001) and len(p.umriss.interiors) == 4 and len(p.vias) == 1
    assert p.umriss.area == pytest.approx(e.ziel.platte.area, rel=0.003)
    o, u = (next(q for q in p.lagen if q.name == n).form for n in ("Kupfer oben", "Kupfer unten"))
    assert o.symmetric_difference(e.oben).area < 0.02 * e.oben.area
    assert u.symmetric_difference(e.unten).area < 0.01 * e.unten.area


def _flaeche_aus_gerber(t):
    """Liest Regionen (G36/G37) mit Polung und liefert die Fläche."""
    form, hell, ring, an = Polygon(), False, [], False
    for z in re.findall(r"%LP[DC]\*%|G36\*|G37\*|X-?\d+Y-?\d+D0[12]\*", t):
        if z.startswith("%LP"):
            hell = z[3] == "C"
        elif z == "G36*":
            ring, an = [], True
        elif z == "G37*":
            q = Polygon(ring).buffer(0)
            form, an = (form.difference(q) if hell else form.union(q)), False
        elif an:
            x, y = re.match(r"X(-?\d+)Y(-?\d+)", z).groups()
            ring.append((int(x) / 1e6, int(y) / 1e6))
    return form


def test_gerber_entspricht_dem_entwurf(tmp_path):
    e = entwurf.schlage_vor(Ziel(2.45e9, FORMEN["bohrungen"]))
    pf = tmp_path / "g.zip"
    export_gerber.schreibe_gerber(e.modell(False), e.anschluss, str(pf), "Antenne Ä 1")
    z = zipfile.ZipFile(io.BytesIO(pf.read_bytes()))
    d = {n.rsplit("-", 1)[-1]: z.read(n).decode() for n in z.namelist()}
    assert _flaeche_aus_gerber(d["F_Cu.gtl"]).symmetric_difference(e.oben).area < 0.01
    assert _flaeche_aus_gerber(d["B_Cu.gbl"]).symmetric_difference(e.unten).area < 0.05
    assert re.findall(r"^X[\d.]+Y[\d.]+$", d["NPTH.drl"], re.M).__len__() == 4 and "T1C3.200" in d["NPTH.drl"]
    assert "T1C0.400" in d["PTH.drl"] and d["Edge_Cuts.gm1"].rstrip().endswith("M02*")
    assert all(n.isascii() for n in z.namelist())


def test_entwurf_speichern(tmp_path):
    z = Ziel(868e6, FORMEN["l-form"], "kante", 45.0, 2, material.nach_name("Rogers RO4003C"), 1.524, 18.0)
    pf = str(tmp_path / "e.antenne")
    daten.speichere_projekt(pf, z, Regler(1.1, 0.9, 3))
    q, r = daten.lade_projekt(pf)
    assert q.f == z.f and q.wunsch == z.wunsch and q.richtung == 45 and q.material.er == z.material.er and q.platte.equals(z.platte) and r == Regler(1.1, 0.9, 3)


def test_anpassnetz_rechnet_richtig():
    f = 2.45e9
    w = 2 * math.pi * f
    for zl in (20 - 35j, 160 + 40j, 30 + 80j, 8 + 2j):
        for teile in bewertung.anpassnetz(zl, f):
            z = zl
            for t in teile:
                if t[0].isdigit():
                    v = float(t.split()[0].replace(",", ".").replace("\u202f", ""))
                    x = 1j * w * v * 1e-9 if "nH" in t else 1 / (1j * w * v * 1e-12)
                    z = z + x if "Reihe" in t else 1 / (1 / z + 1 / x)
            assert abs((z - 50) / (z + 50)) < 0.2, (zl, teile, z)

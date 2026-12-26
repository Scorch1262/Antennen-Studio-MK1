"""Anschlüsse: Footprint-Maße, Platzierung, Leitung, Abstände, Export, Abstimmung."""
import json
import math
import re
import zipfile

import pytest
from shapely.geometry import Point, Polygon, box
from shapely.ops import substring, unary_union

from antennenstudio.kern import abstimmen, daten, entwurf, export_gerber, export_step, material, platine, step_lader
from antennenstudio.kern.anschluss import Anschluss, KeinPlatz, footprint
from antennenstudio.kern.entwurf import Regler, Ziel

P = box(0, 0, 60, 60)
STIFTE = Anschluss("pads", breite=1.7, laenge=1.7, bohrung=1.0)
ALLE = [Anschluss("pads"), STIFTE, Anschluss("ufl"), Anschluss("sma_kante"), Anschluss("sma_kante", "EM1"), Anschluss("sma_steck")]
name = lambda a: a.art + (a.variante if a.art == "sma_kante" else "_loch" if a.bohrung else "")      # noqa: E731


def groesse(g):
    x0, y0, x1, y1 = g.bounds
    return round(x1 - x0, 3), round(y1 - y0, 3)


def test_ufl_masse_nach_datenblatt():
    f = footprint(Anschluss("ufl"))                                          # Hirose U.FL-R-SMT-1: Signal 1,05 × 1,0, Masse 2,2 × 1,05, dazwischen 1,9, gesamt 4,0
    assert groesse(f.signal) == (1.05, 1.0) and all(groesse(g) == (2.2, 1.05) for g in f.pads_oben)
    a, b = f.pads_oben
    assert a.distance(b) == pytest.approx(1.9) and groesse(unary_union([a, b]))[1] == pytest.approx(4.0)
    assert abs(a.centroid.x - f.signal.centroid.x) == pytest.approx(1.525)
    assert f.masse_oben.distance(box(-2.6, -0.9, -0.45, 0.9)) > 0.04         # unter der Buchse bleibt die Oberseite frei


@pytest.mark.parametrize("variante,signal,masse,raster,kante", [("132289", (5.08, 1.5), (5.08, 1.5), 4.25, 2.54), ("EM1", (3.6, 1.27), (4.2, 1.35), 2.825, 1.9)])
def test_sma_kante_masse(variante, signal, masse, raster, kante):
    f = footprint(Anschluss("sma_kante", variante))
    assert groesse(f.signal) == signal and len(f.pads_oben) == len(f.pads_unten) == 2
    assert all(groesse(g) == masse and abs(g.centroid.y) == pytest.approx(raster) for g in f.pads_oben)
    assert f.kante == kante and all(g.bounds[0] == pytest.approx(-kante) for g in f.pads_oben)      # Massepads bündig mit der Kante


def test_sma_senkrecht_bohrbild():
    f = footprint(Anschluss("sma_steck"))
    assert sorted((round(abs(x), 2), round(abs(y), 2), d) for x, y, d, _ in f.loecher) == [(0, 0, 1.5)] + [(2.54, 2.54, 1.7)] * 4


@pytest.mark.parametrize("wunsch", ["rundum", "einseitig", "beidseitig", "kante"])
@pytest.mark.parametrize("a", ALLE, ids=name)
def test_platzieren(a, wunsch):
    platte = box(0, 0, 80, 72)
    e = entwurf.schlage_vor(Ziel(2.45e9, platte, wunsch, anschluss=a))
    if a.art == "sma_kante" and not e.masse_da:
        assert e.buchse is None and "Massefläche" in e.buchse_fehlt
        return
    b = e.buchse
    assert b is not None, e.buchse_fehlt
    pads = list(b.pads_oben.geoms)
    signal = next(g for g in b.oben.geoms if g.contains(pads[0].centroid.buffer(0.05)) or g.distance(pads[0].centroid) < 1e-6)
    assert all(signal.distance(g) > 0.19 for g in pads[1:]) and all(signal.distance(g) > 0.19 for g in b.oben.geoms if g != signal)
    assert platte.buffer(0.01).covers(b.oben) and (b.unten.is_empty or platte.buffer(0.01).covers(b.unten))
    assert b.maske_oben.buffer(1e-6).covers(b.pads_oben)
    m = e.modell(False)
    assert m.buchse is b and all(b.oben.contains(Point(v.x, v.y)) for v in b.vias)
    if e.masse_da:
        assert signal.buffer(0.01).covers(e.antenne)                         # die Leitung erreicht die Antenne
        l = b.leitung
        if a.art not in ("sma_steck",) and not a.bohrung and l.length > 4:
            assert b.unten.buffer(0.02).covers(substring(l, 1.0, l.length - 2.2).buffer(b.breite / 2 - 0.02, cap_style="flat"))
    s = b.speisung
    lage = b.oben if s.p[2] > 0 else b.unten
    assert lage.distance(Point(s.p[:2])) < 0.02 and s.p != s.n


def test_eigene_lage_und_drehung():
    z = lambda a: Ziel(2.45e9, box(0, 0, 90, 70), anschluss=a)               # noqa: E731
    b = entwurf.schlage_vor(z(Anschluss("ufl", ort=(20, 20)))).buchse
    assert math.dist(b.ort, (20, 20)) < 0.01 and b.laenge > 15
    b = entwurf.schlage_vor(z(Anschluss("ufl", ort=(20, 20), drehung=90.0))).buchse
    assert b.winkel == pytest.approx(90) and math.dist(b.ort, (20, 20)) < 4
    b = entwurf.schlage_vor(z(Anschluss("sma_kante", ort=(30, 8)))).buchse
    assert b.ort[1] == pytest.approx(2.54, abs=0.01) and abs(b.ort[0] - 30) < 1.1 and b.winkel == pytest.approx(90)    # rastet an der unteren Kante ein


def test_schraege_kante():
    p = Polygon([(0, 0), (90, 0), (90, 45), (45, 90), (0, 90)])
    b = entwurf.schlage_vor(Ziel(2.45e9, p, "einseitig", anschluss=Anschluss("sma_kante", ort=(68, 68)))).buchse
    assert round(b.winkel) == 225 and p.exterior.distance(Point(b.ort)) == pytest.approx(2.54, abs=0.01)
    assert unary_union(b.pads_oben.geoms).distance(p.exterior) < 0.01


def test_ohne_platz_bleibt_die_antenne():
    e = entwurf.schlage_vor(Ziel(5.8e9, box(0, 0, 12, 10), anschluss=Anschluss("sma_steck")))
    assert e.buchse is None and "kein Platz" in e.buchse_fehlt and not e.oben.is_empty
    e = entwurf.schlage_vor(Ziel(5.8e9, box(0, 0, 40, 40), "einseitig", material=next(m for m in material.MATERIALIEN if m.metallkern), dicke=1.6, anschluss=Anschluss("ufl")))
    assert e.buchse is None and "Metallkern" in e.buchse_fehlt
    with pytest.raises(KeinPlatz):
        footprint(Anschluss("pads", breite=3.0, raster=2.54))
    with pytest.raises(KeinPlatz):
        footprint(Anschluss("pads", bohrung=2.0))


def flaeche(gerber):
    """Fläche aller Regionen in mm², mit Vorzeichen der Polung."""
    s, aus = 1, 0.0
    for t in re.findall(r"%LP([DC])\*%|G36\*(.*?)G37\*", gerber, re.S):
        if t[0]:
            s = 1 if t[0] == "D" else -1
        else:
            aus += s * Polygon([(int(x) / 1e6, int(y) / 1e6) for x, y in re.findall(r"X(-?\d+)Y(-?\d+)", t[1])]).area
    return aus


@pytest.mark.parametrize("a", ALLE, ids=name)
def test_gerber(a, tmp_path):
    e = entwurf.schlage_vor(Ziel(2.45e9, P, "einseitig", anschluss=a))
    pf = tmp_path / "g.zip"
    export_gerber.schreibe_gerber(e.modell(False), e.anschluss, str(pf), "A")
    z = zipfile.ZipFile(pf)
    d = {n[2:]: z.read(n).decode() for n in z.namelist() if n.startswith("A-")}
    b = e.buchse
    pads = sum(g.area for g in b.pads_oben.geoms)
    assert flaeche(d["F_Cu.gtl"]) == pytest.approx(b.oben.area + pads, rel=2e-3)       # die Lötflächen sind zusätzlich gekennzeichnet
    assert flaeche(d["F_Mask.gts"]) == pytest.approx(b.maske_oben.area, rel=2e-3) and b.maske_oben.area > pads
    assert ("F_Paste.gtp" in d) == (a.art in ("ufl", "sma_kante"))
    if "F_Paste.gtp" in d:
        assert flaeche(d["F_Paste.gtp"]) == pytest.approx(pads, rel=2e-3)
    stifte = {"sma_steck": 5}.get(a.art, 3 if a.bohrung else 0)
    assert d["PTH.drl"].count("ComponentDrill") == (2 if a.art == "sma_steck" else 1 if stifte else 0)
    assert len(re.findall(r"^X", d["PTH.drl"], re.M)) == len(b.vias) and sum(v.stift for v in b.vias) == stifte
    auftrag = json.loads(d["job.gbrjob"])
    assert {q["Path"] for q in auftrag["FilesAttributes"]} == {"A-" + n for n in d if n[-4:] not in (".drl", "rjob")}
    assert b.name in z.read("LIESMICH.txt").decode()


@pytest.mark.parametrize("a", [Anschluss("ufl"), Anschluss("sma_kante"), Anschluss("sma_steck")], ids=name)
def test_step_mit_buchse(a, tmp_path):
    e = entwurf.schlage_vor(Ziel(2.45e9, P, "einseitig", anschluss=a))
    pf = str(tmp_path / "a.stp")
    export_step.schreibe_step(e.modell(False), pf)
    p = platine.erkenne(step_lader.lade_im_prozess(pf), "x")
    oben, unten = next(q for q in p.lagen if q.name == "Kupfer oben"), next(q for q in p.lagen if q.name == "Kupfer unten")
    assert oben.form.area == pytest.approx(e.buchse.oben.area, rel=0.02) and unten.form.area == pytest.approx(e.buchse.unten.area, rel=0.02)
    assert len(p.vias) == len(e.buchse.vias) and p.dicke == pytest.approx(1.6, abs=0.01)
    assert any(b.teil.name.startswith("SMA" if a.art != "ufl" else "U.FL") for b in p.teile)
    k = platine.speisungen_suchen(p.lagen, p.vias)                           # der Speisepunkt liegt an der Buchse
    assert k and math.dist(k[0][1].p[:2], e.buchse.ort) < 2.6


def test_projektdatei(tmp_path):
    z = Ziel(2.45e9, P, anschluss=Anschluss("sma_kante", "EM1", (12.0, 3.5), None))
    pf = str(tmp_path / "e.antenne")
    daten.speichere_projekt(pf, z, Regler())
    assert daten.lade_projekt(pf)[0].anschluss == z.anschluss
    d = json.load(open(pf, encoding="utf-8"))
    del d["anschluss"]                                                       # Datei aus Version 1.0 oder 1.1
    json.dump(d, open(pf, "w", encoding="utf-8"))
    assert daten.lade_projekt(pf)[0].anschluss == Anschluss()


@pytest.mark.parametrize("a", [Anschluss("ufl"), Anschluss("sma_kante")], ids=name)
def test_abstimmung_mit_buchse(a):
    schritte = []
    s = abstimmen.stimme_ab(Ziel(2.442e9, box(0, 0, 60, 40), anschluss=a), schritte.append, guete="schnell")
    assert s.entwurf.voll and not schritte[0].entwurf.voll
    assert abstimmen.s11_bei(s.ergebnis, 2.442e9) < -12


def test_ohne_anschluss_unveraendert():
    a, b = entwurf.schlage_vor(Ziel(2.45e9, P)), entwurf.schlage_vor(Ziel(2.45e9, P, anschluss=Anschluss("ufl")))
    assert a.buchse is None and a.oben_rechnung.equals(b.oben_rechnung) and a.modell().speisung == b.modell().speisung

"""STEP-Platinen: Erkennung von Platine, Kupfer, Durchkontaktierungen und Speisepunkt."""
import os

import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from antennenstudio.kern import export_step, material, platine, simulation, step_lader
from antennenstudio.kern.modell import ModellFehler

BEISPIELE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "beispiele")
KUPFER, H, T = (.8, .5, .2), 1.6, 0.035


def bahn(*p, w=1.0):
    return LineString(p).buffer(w / 2, quad_segs=8)


@pytest.fixture(scope="module")
def layout(tmp_path_factory):
    """Wie aus einem Layoutprogramm: jede Leiterbahn ein Körper mit runden Enden, Masse oben mit Freistellung, Lötstopplack, Bauteil."""
    masse = box(.5, .5, 39.5, 22).difference(box(5.2, 20.9, 9.2, 22.1)).difference(Point(20, 10).buffer(1))
    k = [("x_PCB", (.1, .3, .2), box(0, 0, 40, 30), 0, H), ("x_zone_oben", KUPFER, masse, H, T), ("x_zone_unten", KUPFER, box(.5, .5, 39.5, 22), -T, T),
         ("x_pad", KUPFER, Point(20, 10).buffer(.6), H, T), ("x_soldermask", (.05, .4, .1), box(0, 0, 40, 30), H + T, .01), ("C1", (.6, .5, .4), box(25, 5, 26, 7), H, .6)]
    k += [(f"x_track_{n}", KUPFER, q, H, T) for n, q in enumerate((bahn((3, 29), (23, 29)), bahn((3, 29), (3, 22)), bahn((7.2, 29), (7.2, 23.2))))]
    k += [(f"x_via_{x}_{y}", KUPFER, Point(x, y).buffer(.3).difference(Point(x, y).buffer(.2)), -T, H + 2 * T) for x in (2, 12, 38) for y in (3, 21)]
    alt = export_step.koerperliste
    export_step.koerperliste = lambda m: []
    try:
        pf = str(tmp_path_factory.mktemp("s") / "layout.stp")
        export_step.schreibe_step(None, pf, "x", k)
    finally:
        export_step.koerperliste = alt
    return step_lader.lade_step(pf)


def test_layout_erkennen(layout):
    p = platine.erkenne(layout, "x")
    assert {b.teil.name for b in p.teile if b.rolle == "platine"} == {"x_PCB"}
    assert {b.teil.name for b in p.teile if b.rolle == "aus"} == {"x_soldermask", "C1"}
    assert [q.name for q in p.lagen] == ["Kupfer oben", "Kupfer unten"] and len(p.vias) == 6 and p.dicke == pytest.approx(H)
    k = platine.speisungen_suchen(p.lagen, p.vias)
    s = k[0][1]
    assert not s.senkrecht and s.p[0] == pytest.approx(7.2, abs=.05) and abs(s.p[1] - s.n[1]) == pytest.approx(1.8, abs=.05)
    a, b = platine.bereich_schaetzen(p.lagen, p.vias, s)
    assert a < 2.2e9 < b
    m, hinweise = platine.vereinfachen(p.modell(speisung=s), 100)
    assert hinweise and len(m.lage("Kupfer oben").form.geoms) == 1


def test_schraeg_im_raum_ohne_namen(layout):
    """Gleiches Ergebnis, wenn die Platine beliebig im Raum liegt und Namen und Farben fehlen."""
    a, b = 1.1, 0.7
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    teile = [step_lader.Teil("", None, t.dreiecke @ R.T + (7, -3, 11), t.flaeche, {}) for t in layout]
    p, q = platine.erkenne(teile), platine.erkenne(layout)
    assert p.dicke == pytest.approx(H, abs=.002) and len(p.vias) == 6
    assert sorted(round(x.form.area) for x in p.lagen) == pytest.approx(sorted(round(x.form.area) for x in q.lagen), abs=2)
    assert platine.speisungen_suchen(p.lagen, p.vias)[0][2] == platine.speisungen_suchen(q.lagen, q.vias)[0][2]


def test_klick_setzt_die_speisung(layout):
    p = platine.erkenne(layout)
    s = platine.speisung_an(p.lagen, p.vias, 7.3, 21.9)
    assert not s.senkrecht and 1.7 < abs(s.p[1] - s.n[1]) < 1.9
    s = platine.speisung_an(p.lagen, p.vias, 30, 12)
    assert s.senkrecht
    with pytest.raises(ModellFehler):
        platine.speisung_an(p.lagen, p.vias, 15, 29)


@pytest.mark.parametrize("name, f, mat", [("WLAN-Modul-IFA", 2.44e9, "FR4 (Standard)"), ("Dipol-2G4", 2.44e9, "FR4 (Standard)"), ("GPS-Patch", 1.575e9, "Rogers RO4350B")])
def test_beispiele_treffen_ihre_frequenz(name, f, mat):
    p = platine.erkenne(step_lader.lade_im_prozess(os.path.join(BEISPIELE, name + ".stp")), name)
    s = platine.speisungen_suchen(p.lagen, p.vias)[0][1]
    m, _ = platine.vereinfachen(p.modell(material.nach_name(mat), 35, s), 100)
    e = simulation.rechne(m, 0.6 * f, 1.7 * f, "schnell", strom=False)
    assert e.ideal.f == pytest.approx(f, rel=0.02) and e.ideal.s11 < -10


def test_ohne_kupfer():
    p = platine.erkenne(step_lader.lade_im_prozess(os.path.join(BEISPIELE, "Platte-ohne-Kupfer.stp")))
    assert not p.hat_kupfer and len(p.umriss.interiors) == 3
    with pytest.raises(ModellFehler):
        step_lader.lade_im_prozess(__file__)

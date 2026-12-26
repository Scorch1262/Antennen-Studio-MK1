"""Drahtantennen: Rechnung gegen NEC-2, Abstimmung und Biegeplan."""
import csv
import math

import numpy as np
import pytest

from antennenstudio.kern import biegeplan, daten, export_step, step_lader
from antennenstudio.kern.drahtentwurf import FORMEN, Drahtziel, entwirf, polarisation, rechne, resonanz, stimme_ab
from antennenstudio.kern.drahtformen import C_MM
from antennenstudio.kern.drahtnetz import zirkular
from antennenstudio.kern.drahtweg import Bogen, Weg, Wendel
from antennenstudio.kern.modell import ModellFehler
from antennenstudio.kern.simulation import PHI, THETA

T, P = np.meshgrid(THETA, PHI, indexing="ij")

# Bauform, Frequenz, Vorgaben, Draht, Maße, dann NEC-2: Widerstand (über dessen Energiebilanz berichtigt), Gewinn in dBi, Achsenverhältnis in dB
NEC = [
    ("dipol", 2.45e9, {}, 1.0, {"l": 57.2}, 75.7 + 7.9j, 2.14, None),
    ("groundplane", 868e6, {}, 1.5, {"l": 78.7, "r": 86.3, "w": 39.0}, 52.2 + 1.9j, 1.81, None),
    ("yagi", 2.45e9, {"elemente": 5}, 1.0, {"l0": 59.4, "l1": 58.4, "l2": 53.7, "l3": 52.5, "l4": 51.3, "x1": 26.8, "x2": 41.2, "x3": 75.5, "x4": 108.2}, 49.9 - 2.0j, 11.15, None),
    ("yagi", 145e6, {"elemente": 5, "strahler": "falt"}, 6.0, {"l0": 1019.5, "l1": 964, "l2": 937.5, "l3": 925, "l4": 898, "x1": 462.5, "x2": 704.5, "x3": 1235, "x4": 1777.5, "h": 41.5},
     193.3 - 22j, 10.97, None),
    ("quad", 2.45e9, {"elemente": 2}, 1.0, {"s0": 34.3, "s1": 31.3, "x1": 11.5}, 51.3 + 3.0j, 7.74, None),
    ("biquad", 2.45e9, {}, 1.4, {"s": 31.8, "z": 14.8, "rb": 122.4, "rh": 97.9}, 48.4 - 1.4j, 10.19, None),
    ("kleeblatt", 5.8e9, {}, 0.8, {"r": 15.5, "bogen": 101.0, "neigung": 31.0}, 50.3 + 0.8j, 1.55, 4.52),
    ("kleeblatt", 5.8e9, {"blaetter": 4, "dreh": "L"}, 0.8, {"r": 19.7, "bogen": 75.5, "neigung": 39.5}, 49.3 + 1.8j, 0.87, 3.01),
    ("helix", 2.45e9, {"windungen": 6.0}, 1.0, {"d": 46.2, "s": 31.3, "bein": 4.0, "rb": 97.9}, 156.9 - 28.6j, 12.07, 1.36),
]


@pytest.mark.parametrize("form,f,v,d,m,z,g,ar", NEC, ids=[f"{q[0]}-{i}" for i, q in enumerate(NEC)])
def test_gegen_nec(form, f, v, d, m, z, g, ar):
    zi = Drahtziel(f, form, v, d)
    l = entwirf(zi, m).geometrie.netz(zi.lam / 40, zi.leiter).loese(f)
    assert abs((l.z - z) / (l.z + z.conjugate())) < 0.07                      # Unterschied der Widerstände als Reflexion: 0,07 = -23 dB
    assert 10 * math.log10(l.gewinn(T, P).max()) == pytest.approx(g, abs=0.2)
    if ar is not None:
        i = len(THETA) // 2 if form == "kleeblatt" else 0
        r, li = (math.sqrt((np.abs(q[i]) ** 2).mean()) for q in zirkular(*l.fern(T, P)))
        assert 20 * math.log10((r + li) / abs(r - li)) == pytest.approx(ar, abs=0.15)
        assert (r > li) == (v.get("dreh", "R") == "R")


@pytest.mark.parametrize("form", ["dipol", "groundplane", "biquad", "kleeblatt"])
def test_energiebilanz(form):
    """Abgestrahlte Leistung aus dem Fernfeld plus Verluste gleich zugeführte Leistung."""
    zi = Drahtziel(2.45e9, form)
    l = entwirf(zi).geometrie.netz(zi.lam / 40, zi.leiter).loese(zi.f)
    x, w = np.polynomial.legendre.leggauss(24)
    t, p = np.meshgrid(np.arccos(x), np.arange(36) * 2 * np.pi / 36, indexing="ij")
    assert (l.gewinn(t, p).mean(1) * w).sum() / 2 == pytest.approx(l.wirkungsgrad, abs=0.012)


def test_draht_und_isolierung():
    lang = {k: stimme_ab(Drahtziel(145e6, "dipol", d=0.8, iso=k, iso_dicke=w)).masse["l"] for k, w in (("blank", 0), ("PTFE (Teflon)", 0.25), ("PVC", 0.6))}
    assert 0.95 < lang["blank"] / (C_MM / 145e6 / 2) < 0.99
    assert lang["blank"] > lang["PTFE (Teflon)"] > lang["PVC"] > 0.92 * lang["blank"]
    n = lambda m: entwirf(Drahtziel(14e6, "dipol", d=1.0, material=m)).geometrie.netz(500, Drahtziel(14e6, d=1.0, material=m).leiter).loese(14e6).wirkungsgrad   # noqa: E731
    assert n("Kupfer") > n("Aluminium") > n("Edelstahl") > n("Stahl (Federdraht)") > 0.3


ABSTIMMEN = [("dipol", 2.45e9, {}, 1.0, 50, -14), ("dipol", 14.1e6, {"winkel": 120}, 2.0, 50, -20), ("faltdipol", 145e6, {}, 4.0, 300, -25), ("groundplane", 1090e6, {}, 1.5, 50, -30),
             ("yagi", 868e6, {"elemente": 3}, 3.0, 50, -18), ("yagi", 433.92e6, {"elemente": 6, "auslegung": "band"}, 4.0, 50, -18), ("yagi", 868e6, {"elemente": 5, "strahler": "falt"}, 3.0, 200, -18),
             ("quad", 2.45e9, {}, 1.0, 50, -20), ("biquad", 2.45e9, {}, 1.5, 50, -25), ("kleeblatt", 5.8e9, {}, 0.8, 50, -20), ("kleeblatt", 2.45e9, {"blaetter": 4, "dreh": "L"}, 1.0, 50, -20),
             ("helix", 2.45e9, {}, 1.0, 140, -10), ("eigen", 868e6, {}, 1.0, 50, -15), ("eigen", 868e6, {"biegungen": ((90, 0), (90, 0), (90, 0)), "speise": 12}, 1.0, 125, -15)]


@pytest.mark.parametrize("form,f,v,d,z0,db", ABSTIMMEN, ids=[f"{q[0]}-{i}" for i, q in enumerate(ABSTIMMEN)])
def test_abstimmung(form, f, v, d, z0, db):
    zi = Drahtziel(f, form, v, d, z0=z0)
    e = stimme_ab(zi)
    r = rechne(e, "schnell")
    s = float(np.interp(f, r.f, r.s11_db))
    assert s < db
    assert np.isfinite(r.s11).all() and 0 < r.eta.min() <= r.eta.max() <= 1
    if e.form.zirkular:
        art, ar = polarisation(r.muster[r.bei(f)], form == "kleeblatt")
        assert art.startswith("links" if v.get("dreh") == "L" else "rechts") and ar < 5.5


def test_masse_von_hand():
    """Zu lange Drähte schwingen tiefer, das Programm findet die Resonanz auch außerhalb des Wunschbereichs."""
    zi = Drahtziel(868e6, "dipol")
    m = stimme_ab(zi).masse
    r = rechne(entwirf(zi, {"l": m["l"] * 1.4}), "schnell", weit=True)
    assert resonanz(r, zi.f).f == pytest.approx(868e6 / 1.4, rel=0.03)


def nachbiegen(teil):
    """Biegt einen Draht nur nach der Tabelle: Drahtlänge, Biegewinkel, Drehung der Biegerichtung."""
    p, t, n = np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    punkte = [p]
    for g in teil.gaenge:
        if g.winkel is None:
            p = p + g.laenge * t
        else:
            d = math.radians(g.drehung or 0)
            n = math.cos(d) * n + math.sin(d) * np.cross(t, n)
            w = math.radians(g.winkel)
            r = g.laenge / w
            p = p + r * (math.sin(w) * t + (1 - math.cos(w)) * n)
            t, n = math.cos(w) * t + math.sin(w) * n, -math.sin(w) * t + math.cos(w) * n
        punkte.append(p)
    return np.array(punkte)


@pytest.mark.parametrize("form,v", [("faltdipol", {}), ("quad", {"elemente": 3}), ("biquad", {}), ("kleeblatt", {}), ("kleeblatt", {"blaetter": 4, "dreh": "L"}),
                                    ("eigen", {"biegungen": ((90, 0), (60, 90), (45, -120), (120, 180)), "speise": 30})])
def test_biegetabelle_ergibt_die_gerechnete_form(form, v):
    zi = Drahtziel(2.45e9, form, v, 1.0, 1.5)
    e = entwirf(zi)
    plan = biegeplan.erstelle(e)
    assert sum(t.anzahl for t in plan.teile) == len(e.geometrie.draehte)
    for t in plan.teile:
        q = nachbiegen(t)
        soll = np.array([a for _, a, _, _ in t.draht.weg.abschnitte()] + [t.draht.weg.ende()])
        ab = lambda x: np.linalg.norm(x[:, None] - x[None], axis=-1)           # noqa: E731   Abstände aller Punkte zueinander: unabhängig von der Lage im Raum
        assert len(q) == len(soll) and np.abs(ab(q) - ab(soll)).max() < 0.01
        assert t.zuschnitt == pytest.approx(sum(g.laenge for g in t.gaenge)) and t.gaenge[-1].bis == pytest.approx(t.zuschnitt)
        fein = t.draht.weg.punkte(0.05, winkel=1)
        assert np.linalg.norm(np.diff(fein, axis=0), axis=1).sum() == pytest.approx(t.zuschnitt, rel=2e-3)


def test_quad_zuschnitt_von_hand_gerechnet():
    """Quadrat mit vier Ecken: Umfang minus Verkürzung durch die Biegeradien minus Lücke."""
    zi = Drahtziel(2.45e9, "quad", {"elemente": 1, "spalt": 2.0}, 1.0, 1.5)
    t = biegeplan.erstelle(entwirf(zi, {"s0": 32.0})).teile[0]
    r = 1.5 + 0.5
    assert t.zuschnitt == pytest.approx(4 * 32 - 2.0 - 4 * (2 * r - math.pi / 2 * r))
    assert [round(g.winkel) for g in t.gaenge if g.winkel] == [90] * 4


def test_wendel_und_bogen():
    w = Wendel(40, 25, 5, 3)
    assert w.laenge == pytest.approx(3 + 5 * math.hypot(math.pi * 40, 25))
    assert np.linalg.norm(np.diff(w.punkte(0.2, winkel=1), axis=0), axis=1).sum() == pytest.approx(w.laenge, rel=1e-3)
    q = Weg.aus_ecken([(0, 0, 0), (10, 0, 0), (10, 10, 0), (20, 10, 0), (20, 10, 10)], 2)
    b = [s for s in q.stuecke if isinstance(s, Bogen)]
    assert [round(abs(s.drehung)) for s in b] == [0, 180, 90] and np.allclose(q.ende(), (20, 10, 10))


def test_dateien(tmp_path):
    zi = Drahtziel(5.8e9, "kleeblatt", {"dreh": "L"}, 0.8, 1.0, "Messing", "PTFE (Teflon)", 0.2)
    e = entwirf(zi)
    daten.speichere_draht(tmp_path / "a.antenne", zi, e.masse, True)
    z2, m2, hand = daten.lade_draht(tmp_path / "a.antenne")
    assert z2 == zi and m2 == e.masse and hand
    (tmp_path / "b.antenne").write_text('{"art": "draht", "form": "quatsch"}', encoding="utf-8")
    with pytest.raises(ModellFehler):
        daten.lade_draht(tmp_path / "b.antenne")
    p = biegeplan.erstelle(e)
    biegeplan.schreibe_csv(p, tmp_path / "p.csv")
    zeilen = list(csv.reader((tmp_path / "p.csv").open(encoding="utf-8-sig"), delimiter=";"))
    assert float(next(q for q in zeilen if q and q[0] == "Blatt")[2].replace(",", ".")) == pytest.approx(p.teile[0].zuschnitt, abs=0.01)
    export_step.schreibe_draht_step(entwirf(Drahtziel(2.45e9, "helix")), str(tmp_path / "h.stp"), "Helix")
    assert len(step_lader.lade_im_prozess(str(tmp_path / "h.stp"))) == 3


def test_unmoegliche_vorgaben():
    for zi in (Drahtziel(10e9, "dipol", d=5), Drahtziel(2.45e9, "dipol", {"spalt": 40.0}), Drahtziel(2.45e9, "wendel", {"d": 50.0}),
               Drahtziel(868e6, "wendel", {"steigung": 0.5}, d=1.0), Drahtziel(145e6, "eigen", {"biegungen": ()})):
        with pytest.raises(ModellFehler):
            rechne(entwirf(zi, {"l0": 5e6} if zi.form == "eigen" else None))


def test_alle_formen_haben_montagehinweise():
    for k in FORMEN:
        assert biegeplan.montage(entwirf(Drahtziel(2.45e9, k)))


@pytest.mark.parametrize("form,f,v,z0,mass", [("dipol", 868e6, {}, 50, "l"), ("groundplane", 868e6, {}, 50, "l"), ("quad", 2.45e9, {"elemente": 1}, 125, "s0"), ("biquad", 2.45e9, {}, 50, "s"),
                                              ("kleeblatt", 5.8e9, {}, 50, "r")])
def test_masshaltigkeit(form, f, v, z0, mass):
    """Die angegebene Verstimmung je Millimeter Draht gegen eine Rechnung mit wirklich längerem Draht."""
    from antennenstudio.kern.bewertung import _schwinglaenge
    zi = Drahtziel(f, form, v, 0.8, z0=z0)
    e = stimme_ab(zi, guete="schnell")

    def resonanz_und_laenge(m):
        q = entwirf(zi, m)
        fs = np.linspace(0.92, 1.08, 33) * f
        n = q.geometrie.netz(zi.lam / 30, zi.leiter)
        x = np.array([n.loese(a).z.imag for a in fs])
        k = min((i for i in range(len(fs) - 1) if x[i] <= 0 < x[i + 1]), key=lambda i: abs(fs[i] - f))      # Nulldurchgang des Blindanteils
        return fs[k] - x[k] * (fs[k + 1] - fs[k]) / (x[k + 1] - x[k]), q.geometrie.draehte[0].weg.laenge
    f0, l0 = resonanz_und_laenge(e.masse)
    f1, l1 = resonanz_und_laenge({**e.masse, mass: e.masse[mass] * 1.02})
    assert (f0 - f1) / (l1 - l0) == pytest.approx(f / _schwinglaenge(e), rel=0.2)


@pytest.mark.parametrize("form", ["biquad", "kleeblatt", "groundplane", "quad"])
def test_abstimmung_bei_jeder_drahtstaerke(form):
    """Die Speisung muss bei jeder Kombination aus Draht und Biegeradius Kontakt haben, sonst läuft die Abstimmung ins Leere."""
    for d in (0.5, 0.8, 1.2, 2.0):
        for r in (0.0, 1.5, 4.0):
            zi = Drahtziel(2.45e9, form, {}, d, r)
            l = stimme_ab(zi, guete="schnell").geometrie.netz(zi.lam / 40, zi.leiter).loese(zi.f)
            assert abs((l.z - 50) / (l.z + 50)) < 0.18, (d, r, l.z)          # besser als -15 dB

"""Erzeugt die Beispielplatinen in beispiele/ (STEP mit Platine, Kupfer, Durchkontaktierungen und Bauteilen).

Aufruf aus dem Projektordner:  python tools/beispiele_erzeugen.py [Name]
"""
import os
import sys
from dataclasses import replace

from shapely.geometry import MultiPolygon, Point, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from antennenstudio.kern import abstimmen, entwurf, export_step, material  # noqa: E402
from antennenstudio.kern.modell import viele  # noqa: E402

ORDNER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "beispiele")
SCHWARZ, SILBER, WEISS, GOLD, GRAU = (0.12, 0.12, 0.13), (0.78, 0.79, 0.8), (0.92, 0.92, 0.9), (0.85, 0.68, 0.3), (0.35, 0.37, 0.4)


def antenne(ziel):
    s = abstimmen.stimme_ab(ziel, lambda q: print("  ", q.text, f"{abstimmen.s11_bei(q.ergebnis, ziel.f):.1f} dB", flush=True))
    return s.entwurf


def gekuerzt(e, laenge=3.0):
    """Entwurf ohne lange Zuleitung: Sie endet kurz hinter der Antenne an einem Anschlusspad."""
    return replace(e.modell(False))


def pads(punkte, b, h):
    return unary_union([box(x - b / 2, y - h / 2, x + b / 2, y + h / 2) for x, y in punkte])


def mit_pads(m, form):
    """Legt zusätzliche, nicht verbundene Kupferflächen auf die Oberseite."""
    frei = m.lage("Kupfer oben").form.buffer(0.3)
    m.lagen = [replace(q, form=viele(unary_union([q.form, form.difference(frei)]))) if q.name == "Kupfer oben" else q for q in m.lagen]
    return m


def wlan_modul():
    z = entwurf.Ziel(2.44e9, box(0, 0, 24, 42).buffer(-1).buffer(1, 8), richtung=90, dicke=1.0)
    m = gekuerzt(antenne(z))
    h = 1.0
    teile = [("Funkchip", SCHWARZ, box(8, 18, 14, 24), h + 0.05, 0.9), ("Quarz", SILBER, box(16, 19, 19.2, 21.5), h + 0.05, 0.8),
             ("Stiftleiste", SCHWARZ, box(2, 1.5, 22, 4), h, 2.5)]
    reihe = [(8.4 + 0.65 * n, y) for n in range(9) for y in (17.6, 24.4)]
    m = mit_pads(m, pads(reihe, 0.35, 0.8))
    export_step.schreibe_step(m, os.path.join(ORDNER, "WLAN-Modul-IFA.stp"), "WLAN-Modul", teile)


def gps_patch():
    z = entwurf.Ziel(1575.42e6, box(0, 0, 80, 74), "einseitig", richtung=90, material=material.nach_name("Rogers RO4350B"), dicke=1.524)
    export_step.schreibe_step(gekuerzt(antenne(z)), os.path.join(ORDNER, "GPS-Patch.stp"), "GPS-Patch")


def dipol():
    z = entwurf.Ziel(2.44e9, box(0, 0, 58, 16), "beidseitig", dicke=0.8)
    export_step.schreibe_step(gekuerzt(antenne(z)), os.path.join(ORDNER, "Dipol-2G4.stp"), "Dipol")


def funkplatine():
    p = box(0, 0, 100, 50).buffer(-2).buffer(2, 12)
    for x, y in ((4, 4), (4, 46), (74, 4), (74, 46)):
        p = p.difference(Point(x, y).buffer(1.6, 24))
    z = entwurf.Ziel(868e6, p, richtung=0)
    m = gekuerzt(antenne(z))
    h = 1.6
    teile = [("Schirmhaube", SILBER, box(44, 30, 62, 46), h, 2.6), ("Mikrocontroller", SCHWARZ, box(22, 18, 32, 28), h + 0.1, 1.2),
             ("USB-Buchse", SILBER, box(-1.2, 20, 6.4, 29), h, 3.2), ("Elko", GRAU, Point(14, 38).buffer(4, 24), h, 9), ("Taster", WEISS, box(12, 6, 18, 12), h, 4)]
    reihe = [(22.5 + 0.8 * n, y) for n in range(12) for y in (17.2, 28.8)]
    m = mit_pads(m, pads(reihe, 0.45, 1.2))
    export_step.schreibe_step(m, os.path.join(ORDNER, "Funkplatine-868.stp"), "Funkplatine", teile)


def ohne_kupfer():
    p = unary_union([Point(30, 30).buffer(30, 64), box(30, 12, 82, 48)]).buffer(-3).buffer(3, 16)
    for x, y in ((12, 30), (76, 17), (76, 43)):
        p = p.difference(Point(x, y).buffer(1.6, 24))
    e = entwurf.schlage_vor(entwurf.Ziel(2.44e9, p))
    m = replace(e.modell(False), lagen=[], vias=[])
    teile = [("Chip", SCHWARZ, box(24, 24, 34, 34), 1.7, 1.2), ("Stecker", GOLD, box(48, 25, 62, 35), 1.6, 5)]
    export_step.schreibe_step(m, os.path.join(ORDNER, "Platte-ohne-Kupfer.stp"), "Platte", teile)


if __name__ == "__main__":
    os.makedirs(ORDNER, exist_ok=True)
    for f in (wlan_modul, gps_patch, dipol, funkplatine, ohne_kupfer):
        if len(sys.argv) < 2 or sys.argv[1] in f.__name__:
            print(f.__name__)
            f()
    print("Fertig:", MultiPolygon().is_empty and ORDNER)

"""Ungleichmäßiges Rechengitter: fein an Leiterkanten und Spalten, grob in der Luft."""
from __future__ import annotations

import math

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient


def kanten_sammeln(form, h_std, h_min, je_breite=3.0, reichweite=8.0):
    """Achsparallele Leiterkanten und Feinheit der schrägen Kanten.

    Liefert zwei Listen (x und y) aus (Lage, Seite, Zellgröße, Gewicht) sowie eine Liste (x0, y0, x1, y1, Zellgröße) der
    schrägen Bereiche. Seite +1: Metall liegt in Richtung steigender Koordinate, -1: umgekehrt.
    """
    kx, ky, schraeg = [], [], []
    teile = [orient(p.simplify(0.01), 1.0) for p in form.geoms if p.area > 1e-4]
    if not teile:
        return kx, ky, schraeg
    baum = STRtree(teile)
    ringe = [(p, np.asarray(r.coords)) for p in teile for r in (p.exterior, *p.interiors)]
    for p, c in ringe:
        d = np.diff(c, axis=0)
        l = np.hypot(d[:, 0], d[:, 1])
        for m in range(len(d)):
            if l[m] < 0.04:
                continue
            u = d[m] / l[m]
            innen = np.array([-u[1], u[0]])                        # linke Seite = Metall
            mitte = (c[m] + c[m + 1]) / 2
            breite = _strahl([p], mitte, innen, reichweite)
            spalt = _strahl([teile[i] for i in baum.query(LineString([mitte, mitte - innen * reichweite]))], mitte, -innen, reichweite)
            h = max(h_min, min(h_std, breite / je_breite, spalt / 2.0))
            if abs(u[0]) < 1e-3 and l[m] >= min(0.8 * h, 0.3):     # senkrechte Kante -> x-Linie
                kx.append((float(mitte[0]), 1 if innen[0] > 0 else -1, h, float(l[m])))
            elif abs(u[1]) < 1e-3 and l[m] >= min(0.8 * h, 0.3):
                ky.append((float(mitte[1]), 1 if innen[1] > 0 else -1, h, float(l[m])))
            else:
                a, b = np.minimum(c[m], c[m + 1]), np.maximum(c[m], c[m + 1])
                grob = 1.8 if breite > 6 and spalt > 6 else 1.0                  # schräger Rand einer Massefläche: dort genügt ein grobes Gitter
                schraeg.append((a[0], a[1], b[0], b[1], max(h_min, min(grob * h_std, breite / (je_breite + 0.5), spalt / 2))))
    return kx, ky, schraeg


def _strahl(teile, von, richtung, weit) -> float:
    """Abstand vom Punkt in Richtung bis zur nächsten Kante der Flächen."""
    a = von + richtung * 1e-3
    s = LineString([a, von + richtung * weit])
    best = weit
    for t in teile:
        q = s.intersection(t.boundary)
        if not q.is_empty:
            best = min(best, q.distance(LineString([von, von + richtung * 1e-9])))
    return float(best)


def achse(a, b, kanten, bereiche, h_innen, innen, h_aussen, wachstum=1.45):
    """Gitterlinien von a bis b.

    kanten: (Lage, Seite, Zellgröße, Gewicht); Seite 0 legt eine Linie genau auf die Lage, sonst gilt die Drittelregel
    (Metall reicht ein Drittel der Randzelle über die letzte Metalllinie hinaus), die die Feldspitze an der Kante ausgleicht.
    bereiche: (von, bis, Zellgröße). innen: (von, bis) mit höchstens h_innen, außerhalb h_aussen.
    """
    fest = []                                         # (Lage, Zellgröße)

    def dazu(x, h, kleinster):
        if a < x < b and all(abs(x - y) >= kleinster * min(h, g) for y, g in fest):
            fest.append((x, h))

    for x, seite, h, _ in sorted((k for k in kanten if k[1] == 0), key=lambda k: -k[3]):
        dazu(x, h, 0.45)
    metall = _zusammenfassen([k for k in kanten if k[1] != 0])
    for x, seite, h, _ in metall:
        dazu(x + seite * h / 3, h, 0.6)
    for x, seite, h, _ in metall:
        dazu(x - seite * 2 * h / 3, h, 0.6)
    fest.sort()
    stuetz = [(x, h) for x, h in fest]
    netz = np.linspace(a, b, max(400, min(6000, int((b - a) / 0.05))))
    g = np.where((netz >= innen[0]) & (netz <= innen[1]), h_innen, h_aussen).astype(float)
    k = wachstum - 1
    for x, h in stuetz:
        g = np.minimum(g, h + k * np.abs(netz - x))
    for u, v, h in bereiche:
        g = np.minimum(g, h + k * np.maximum(0, np.maximum(u - netz, netz - v)))
    dichte = np.concatenate([[0], np.cumsum(0.5 * (1 / g[1:] + 1 / g[:-1]) * np.diff(netz))])
    grenzen = [a, *(x for x, _ in fest), b]
    linien = [a]
    for u, v in zip(grenzen[:-1], grenzen[1:]):
        du, dv = np.interp([u, v], netz, dichte)
        n = max(1, int(math.ceil(dv - du - 0.25)))
        teil = np.interp(du + (dv - du) * np.arange(1, n) / n, dichte, netz)
        linien.extend(teil)
        linien.append(v)
    return np.array(linien)


def _zusammenfassen(kanten):
    """Kanten gleicher Lage und Seite zusammenlegen, lange und feine zuerst."""
    d = {}
    for x, s, h, g in kanten:
        q = (round(x, 2), s)
        if q in d:
            alt = d[q]
            d[q] = (alt[0], s, min(h, alt[2]), g + alt[3])
        else:
            d[q] = (x, s, h, g)
    return sorted(d.values(), key=lambda k: (-(k[3] / k[2])))


def maske(form, x, y) -> np.ndarray:
    """Liegt der Punkt (x[i], y[j]) in der Fläche? Ergebnis (len(x), len(y))."""
    import shapely
    if form is None or form.is_empty:
        return np.zeros((len(x), len(y)), bool)
    X, Y = np.meshgrid(x, y, indexing="ij")
    shapely.prepare(form)
    return shapely.contains_xy(form, X.ravel(), Y.ravel()).reshape(X.shape)


__all__ = ["achse", "kanten_sammeln", "maske", "Polygon"]

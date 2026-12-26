"""Anschlüsse auf der Platine: Lötpads, U.FL- und SMA-Buchsen mit Footprint, 50-Ω-Leitung, Masseanbindung und 3D-Körper.

Jeder Footprint steht in einem eigenen Koordinatensystem: Ursprung in der Mitte des Signalpads, +x zeigt dorthin, wo die
Leitung das Pad verlässt. Bauformen mit Massefläche (Inverted-F, Patch) bekommen eine Leitung vom Speisepunkt zur Buchse,
Dipol und Yagi haben keine Masse, dort sitzt der Anschluss direkt am Speisespalt.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from numba import njit
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import substring, unary_union

from .modell import Metallteil, Speisung, Via, viele

VIA = 0.4                                    # mm, Durchkontaktierung der Masse
MASKE = 0.05                                 # mm, Lötstopplack bleibt so weit vom Pad weg
ARTEN = {
    "ohne": ("Ohne", "Nur der Speisepunkt, ohne Buchse oder Lötpads"),
    "pads": ("Lötpads", "Signalpad und zwei Massepads, zum Anlöten eines Kabels oder einer Stiftleiste"),
    "ufl": ("U.FL", "Steckbuchse für dünne Antennenkabel, Hirose U.FL-R-SMT-1. Kompatible Buchsen heißen auch IPEX oder MHF1"),
    "sma_kante": ("SMA Kante", "SMA-Buchse an der Platinenkante, von oben und unten verlötet"),
    "sma_steck": ("SMA senkrecht", "SMA-Buchse mit vier Massestiften, sitzt auf der Unterseite und zeigt senkrecht weg"),
}
# Randbuchsen: Signalpad (Länge, Breite), Massepads (Breite, Abstand Mitte zu Mitte), Abstand der Signalpadmitte zur Kante,
# Reichweite der Massepads nach innen, Vias bei y, Flansch (Breite, Höhe, Dicke), Laschen (innen, außen, Länge)
KANTEN = {
    "132289": dict(name="Amphenol 132289", pad=(5.08, 1.5), masse=(1.5, 4.25), kante=2.54, innen=2.54, vias=3.05, flansch=(10.16, 7.92, 1.9), laschen=(3.81, 5.08, 4.45), rohr=9.5),
    "EM1": dict(name="Samtec SMA-J-P-X-ST-EM1", pad=(3.6, 1.27), masse=(1.35, 2.825), kante=1.9, innen=2.3, vias=3.95, flansch=(6.35, 6.35, 1.7), laschen=(2.365, 3.175, 3.8), rohr=7.8),
}
# Senkrechte Buchse mit vier Massestiften, zum Beispiel Amphenol 901-144 oder 132134: Lötauge und Bohrung, Aussparung in der Masse, Sockel
STIFT = dict(signal=(2.05, 1.5), masse=(2.25, 1.7), raster=2.54, frei=4.0, sockel=(6.35, 1.7), rohr=9.5)
FARBE_METALL, FARBE_GOLD, FARBE_ISO = (0.80, 0.68, 0.36), (0.88, 0.74, 0.34), (0.90, 0.88, 0.82)


class KeinPlatz(Exception):
    """Der Anschluss lässt sich auf dieser Platte nicht unterbringen; der Text wird dem Nutzer gezeigt."""


@dataclass(frozen=True)
class Anschluss:
    """Was der Nutzer möchte."""
    art: str = "ohne"
    variante: str = "132289"                 # nur SMA Kante
    ort: tuple | None = None                 # gewünschte Lage des Signalpads in mm, None = selbst wählen
    drehung: float | None = None             # Richtung in Grad, in der die Leitung die Buchse verlässt, None = selbst wählen
    breite: float = 1.5                      # Lötpads: Breite, Länge, Raster, Bohrung (0 = ohne)
    laenge: float = 2.5
    raster: float = 2.54
    bohrung: float = 0.0


@dataclass
class Koerper:
    """Einfacher Körper für 3D-Ansicht und STEP: Prisma über einer Fläche oder Zylinder zwischen zwei Punkten."""
    name: str
    farbe: tuple
    flaeche: Polygon | None = None
    z0: float = 0.0
    z1: float = 0.0
    p0: tuple | None = None
    p1: tuple | None = None
    r: float = 0.0

    def dreiecke(self, ecken=28) -> np.ndarray:
        """Geschlossenes Dreiecksnetz (n, 3, 3)."""
        if self.flaeche is not None:
            ringe = [np.asarray(r.coords)[:-1, :2] for r in (self.flaeche.exterior, *self.flaeche.interiors)]
            d = np.array([np.asarray(g.exterior.coords)[:3, :2] for g in shapely.constrained_delaunay_triangles(self.flaeche).geoms])
            aus = [np.dstack([d, np.full(d.shape[:2], z)]) for z in (self.z0, self.z1)]
            for a in ringe:
                b = np.roll(a, -1, 0)
                n = np.full(len(a), 0.0)
                a0, b0, a1, b1 = (np.column_stack([q, n + z]) for q, z in ((a, self.z0), (b, self.z0), (a, self.z1), (b, self.z1)))
                aus += [np.stack([a0, b0, b1], 1), np.stack([a0, b1, a1], 1)]
            return np.concatenate(aus)
        p0, p1 = np.asarray(self.p0, float), np.asarray(self.p1, float)
        t = (p1 - p0) / np.linalg.norm(p1 - p0)
        n = np.cross(t, (0, 0, 1.0) if abs(t[2]) < 0.9 else (1.0, 0, 0))
        n /= np.linalg.norm(n)
        b = np.cross(t, n)
        w = np.linspace(0, 2 * np.pi, ecken + 1)
        k = self.r * (np.cos(w)[:, None] * n + np.sin(w)[:, None] * b)
        a0, a1, b0, b1 = p0 + k[:-1], p0 + k[1:], p1 + k[:-1], p1 + k[1:]
        m0, m1 = np.broadcast_to(p0, a0.shape), np.broadcast_to(p1, a0.shape)
        return np.concatenate([np.stack(q, 1) for q in ((a0, a1, b1), (a0, b1, b0), (m0, a1, a0), (m1, b0, b1))])


@dataclass
class Footprint:
    """Ein Anschluss in seinem eigenen Koordinatensystem."""
    name: str
    signal: Polygon                          # Kupfer des Signalpads oben
    pads_oben: list                          # Lötflächen der Masse oben
    pads_unten: list                         # und unten
    masse_oben: object                       # Massekupfer oben samt Verbreiterung für die Vias
    hof: Polygon                             # belegte Fläche auf der Platte
    austritt: float                          # x, an dem die Leitung am Signalpad beginnt
    eng: tuple                               # (bis zu diesem x, höchste Leitungsbreite)
    vias: list = field(default_factory=list)             # (x, y)
    loecher: list = field(default_factory=list)          # (x, y, Bohrung, Signal ja/nein) für bedrahtete Stifte
    signal_unten: Polygon | None = None      # Kupferring des Signalstifts unten
    frei_unten: Polygon | None = None        # Aussparung in der Massefläche
    masse_unten: Polygon | None = None       # Massefläche, die bis zur Kante reichen muss
    paste: bool = False
    druck_oben: list = field(default_factory=list)       # Linienzüge des Bestückungsdrucks
    druck_unten: list = field(default_factory=list)
    port: tuple = ((0.0, 0.0), None)         # Quelle: senkrecht zur Masse an diesem Punkt, oder über den Spalt zum zweiten Punkt auf der Unterseite
    port_breite: float = 1.0
    koerper: object = None                   # Funktion (Plattendicke) -> [(Koerper, Metall ja/nein)]
    kante: float | None = None               # Abstand des Signalpads zur Platinenkante (nur Randbuchse)
    aussen: Polygon | None = None            # Platzbedarf vor der Kante


@dataclass
class Eingebaut:
    """Fertig platzierter Anschluss, alles in Plattenkoordinaten."""
    wahl: Anschluss
    name: str
    ort: tuple
    winkel: float
    oben: MultiPolygon                       # gesamtes Kupfer samt Antenne
    unten: MultiPolygon
    vias: list[Via]
    speisung: Speisung
    pads_oben: MultiPolygon
    pads_unten: MultiPolygon
    maske_oben: MultiPolygon
    maske_unten: MultiPolygon
    paste_oben: MultiPolygon
    druck_oben: MultiPolygon
    druck_unten: MultiPolygon
    koerper: list[Koerper]
    metall: list[Metallteil]
    hof: Polygon
    leitung: LineString | None = None        # Mitte der 50-Ω-Leitung
    breite: float = 0.0
    hinweise: list[str] = field(default_factory=list)
    beweglich: bool = True
    unterseite: bool = False                 # Buchse sitzt unten
    rechnung: tuple = ()                     # (Kupfer oben, Kupfer unten, Speisung) mit eckigen statt runden Lötaugen für die Feldrechnung

    @property
    def kurz(self) -> str:
        return ARTEN[self.wahl.art][0]

    @property
    def schatten(self) -> list:
        """Umriss der Buchse in der Draufsicht."""
        aus = []
        for k in self.koerper:
            if k.flaeche is not None:
                aus.append(k.flaeche)
            elif abs(k.p1[2] - k.p0[2]) > math.hypot(k.p1[0] - k.p0[0], k.p1[1] - k.p0[1]):
                aus.append(Point(k.p0[:2]).buffer(k.r, 24))
            else:
                aus.append(LineString([k.p0[:2], k.p1[:2]]).buffer(k.r, cap_style="flat"))
        return aus

    @property
    def laenge(self) -> float:
        return self.leitung.length if self.leitung is not None else 0.0


# ---------------------------------------------------------------------------------------------- Footprints
def _spiegel(p):
    return affinity.scale(p, 1, -1, origin=(0, 0))


def _rahmen(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def _pads(a: Anschluss) -> Footprint:
    b, l, r, d = a.breite, a.laenge, a.raster, a.bohrung
    if r < b + 0.3:
        raise KeinPlatz(f"Das Raster muss mindestens {_k(b + 0.3)} mm betragen, sonst berühren sich die Lötpads.")
    if d > 0 and min(b, l) < d + 0.4:
        raise KeinPlatz(f"Für eine Bohrung mit {_k(d)} mm müssen die Lötpads mindestens {_k(d + 0.4)} mm breit und lang sein.")
    sig = box(-l / 2, -b / 2, l / 2, b / 2)
    gnd = box(-l / 2, r - b / 2, l / 2, r + b / 2)
    f = Footprint("Lötpads", sig, [gnd, _spiegel(gnd)], [], None, box(-l / 2 - 0.3, -r - b / 2 - 0.3, l / 2 + 0.3, r + b / 2 + 0.3), l / 2, (l / 2 + 0.2, b), port_breite=min(b, 2.0))
    if d > 0:
        ring = d / 2 + max(0.3, min(b, l) / 2 - d / 2)
        f.loecher = [(0.0, 0.0, d, True), (0.0, r, d, False), (0.0, -r, d, False)]
        f.masse_oben = unary_union(f.pads_oben)
        f.signal_unten = Point(0, 0).buffer(ring, 24)
        spalt = min(0.5, r - 2 * ring - 0.1) if r - 2 * ring > 0.35 else 0.25
        f.frei_unten = Point(0, 0).buffer(ring + spalt, 24)
        f.pads_unten = [Point(0, y).buffer(ring, 24) for y in (r, -r)]
        f.port = ((-ring, 0.0), (-ring - spalt, 0.0))
    else:
        breit = box(-l / 2, r - b / 2, l / 2, r + b / 2 + 0.95)
        f.masse_oben = unary_union([breit, _spiegel(breit)])
        x = max(0.0, l / 2 - 0.45)
        f.vias = [(q, s * (r + b / 2 + 0.5)) for s in (1, -1) for q in ((-x, x) if x > 0.35 else (0.0,))]
        f.hof = box(-l / 2 - 0.3, -r - b / 2 - 1.1, l / 2 + 0.3, r + b / 2 + 1.1)
    f.druck_oben = [[(-l / 2 - 0.3, y - 0.4), (-l / 2 - 0.3, y + 0.4)] for y in (r, -r)]
    return f


def _ufl() -> Footprint:
    sig = box(-0.525, -0.5, 0.525, 0.5)
    gnd = box(-2.625, 0.95, -0.425, 2.0)
    breit = box(-2.625, 0.95, -0.425, 2.95)
    f = Footprint("U.FL-Buchse (Hirose U.FL-R-SMT-1)", sig, [gnd, _spiegel(gnd)], [], unary_union([breit, _spiegel(breit)]), box(-3.0, -3.1, 0.75, 3.1), 0.525, (0.75, 1.0),
                  vias=[(x, s * 2.5) for s in (1, -1) for x in (-2.05, -1.0)], paste=True)
    f.druck_oben = [[(-3.0, -0.75), (-3.0, 0.75)], [(0.1, 0.8), (0.1, 1.35)], [(0.1, -0.8), (0.1, -1.35)]]

    def koerper(h):
        m = (-1.525, 0.0)
        ring = Point(m).buffer(1.0, 24).difference(Point(m).buffer(0.8, 24))
        return [(Koerper("U.FL Sockel", FARBE_ISO, box(-2.825, -1.3, -0.225, 1.3), h + 0.02, h + 0.37), False), (Koerper("U.FL Schirm", FARBE_GOLD, ring, h + 0.37, h + 1.25), False),
                (Koerper("U.FL Kontakt", FARBE_GOLD, None, p0=(*m, h + 0.37), p1=(*m, h + 1.05), r=0.25), False)]
    f.koerper = koerper
    return f


def _sma_kante(variante: str) -> Footprint:
    v = KANTEN.get(variante) or KANTEN["132289"]
    (l, b), (mb, my), k, innen = v["pad"], v["masse"], v["kante"], v["innen"]
    sig = box(-min(l / 2, k), -b / 2, l / 2, b / 2)
    gnd = box(-k, my - mb / 2, innen, my + mb / 2)
    yv = v["vias"]
    breit = box(-k, min(my - mb / 2, yv - 0.45), innen, max(my + mb / 2, yv + 0.45))
    y = breit.bounds[3]
    f = Footprint(f"SMA-Buchse für die Kante ({v['name']})", sig, [gnd, _spiegel(gnd)], [gnd, _spiegel(gnd)], unary_union([breit, _spiegel(breit)]), box(-k, -y - 0.2, innen + 0.2, y + 0.2),
                  l / 2, (l / 2 + 0.1, b), vias=[(x, s * yv) for s in (1, -1) for x in np.linspace(-k + 0.8, innen - 0.5, 3)], paste=True, kante=k)
    f.masse_unten = box(-k, -y, innen, y)
    f.port = ((-k + 0.8, 0.0), None)
    f.port_breite = min(b, 1.2)
    f.druck_oben = f.druck_unten = [[(-k + 0.3, s * (y + 0.35)), (innen, s * (y + 0.35))] for s in (1, -1)]
    fb, fh, fd = v["flansch"]
    f.aussen = box(-k - fd - v["rohr"], -fb / 2, -k - 0.05, fb / 2)

    def koerper(h):
        za, loch = h + 0.4, 2.05                                              # Achse der Buchse, Radius der Öffnung um den Stift
        x0, x1 = -k - fd, -k
        zu, zo = za - fh / 2, za + fh / 2
        la, lb, ll = v["laschen"]
        teile = [Koerper("SMA Flansch", FARBE_METALL, box(x0, -fb / 2, x1, -loch), zu, zo), Koerper("SMA Flansch", FARBE_METALL, box(x0, loch, x1, fb / 2), zu, zo),
                 Koerper("SMA Flansch", FARBE_METALL, box(x0, -loch, x1, loch), za + loch, zo), Koerper("SMA Flansch", FARBE_METALL, box(x0, -loch, x1, loch), zu, za - loch),
                 Koerper("SMA Gewinde", FARBE_METALL, None, p0=(x0, 0, za), p1=(x0 - v["rohr"], 0, za), r=3.175)]
        for s in (1, -1):
            f1 = box(-k, min(s * la, s * lb), -k + ll, max(s * la, s * lb))
            teile += [Koerper("SMA Lasche", FARBE_METALL, f1, h, h + 1.0), Koerper("SMA Lasche", FARBE_METALL, f1, -1.0, 0.0)]
        return [(t, True) for t in teile] + [(Koerper("SMA Stift", FARBE_GOLD, None, p0=(x0, 0, za), p1=(l / 2 - 0.6, 0, za), r=0.38), False),
                                             (Koerper("SMA Isolierung", FARBE_ISO, None, p0=(x0 + 0.05, 0, za), p1=(x1 - 0.05, 0, za), r=loch), False)]
    f.koerper = koerper
    return f


def _sma_steck() -> Footprint:
    (ds, bs), (dm, bm), r = STIFT["signal"], STIFT["masse"], STIFT["raster"]
    kreis = lambda x, y, d: Point(x, y).buffer(d / 2, 24)                      # noqa: E731
    ecken = [(sx * r, sy * r) for sx in (1, -1) for sy in (1, -1)]
    p = [kreis(x, y, dm) for x, y in ecken]
    f = Footprint("SMA-Buchse, senkrecht (4 Stifte, Raster 5,08 mm)", kreis(0, 0, ds), p, p, unary_union(p), box(-r - dm / 2 - 0.3, -r - dm / 2 - 0.3, r + dm / 2 + 0.3, r + dm / 2 + 0.3),
                  ds / 2 - 0.2, (r + dm / 2 + 0.25, 2.0))
    f.loecher = [(0.0, 0.0, bs, True)] + [(x, y, bm, False) for x, y in ecken]
    f.signal_unten, f.frei_unten = kreis(0, 0, ds), kreis(0, 0, STIFT["frei"])
    f.port = ((-ds / 2, 0.0), (-STIFT["frei"] / 2, 0.0))
    q, t = STIFT["sockel"]
    f.druck_unten = [_rahmen(-q / 2, -q / 2, q / 2, q / 2)]

    def koerper(h):
        a, i = q / 2, 2.05
        teile = [Koerper("SMA Sockel", FARBE_METALL, g, -t, 0.0) for g in (box(-a, -a, -i, a), box(i, -a, a, a), box(-i, i, i, a), box(-i, -a, i, -i))]
        teile.append(Koerper("SMA Gewinde", FARBE_METALL, None, p0=(0, 0, -t), p1=(0, 0, -t - STIFT["rohr"]), r=3.175))
        return [(k, True) for k in teile] + [(Koerper("SMA Isolierung", FARBE_ISO, None, p0=(0, 0, -t + 0.05), p1=(0, 0, -0.05), r=i), False),
                                             (Koerper("SMA Stift", FARBE_GOLD, None, p0=(0, 0, -t), p1=(0, 0, h + 0.8), r=0.63), False)] + [
            (Koerper("SMA Massestift", FARBE_METALL, None, p0=(x, y, 0.0), p1=(x, y, h + 0.8), r=0.7), False) for x, y in ecken]
    f.koerper = koerper
    return f


def _eckig(g):
    """Rundes Lötauge als flächengleiches Quadrat. Kreise würden das Rechengitter unnötig fein machen."""
    if g is None or g.is_empty:
        return g
    x0, y0, x1, y1 = g.bounds
    if g.geom_type != "Polygon" or abs(g.area / ((x1 - x0) * (y1 - y0)) - math.pi / 4) > 0.01:
        return g
    r = math.sqrt(g.area) / 2
    return box((x0 + x1) / 2 - r, (y0 + y1) / 2 - r, (x0 + x1) / 2 + r, (y0 + y1) / 2 + r)


def footprint(a: Anschluss) -> Footprint:
    return {"pads": lambda: _pads(a), "ufl": _ufl, "sma_kante": lambda: _sma_kante(a.variante), "sma_steck": _sma_steck}[a.art]()


def platzbedarf(a: Anschluss | None) -> float:
    """Tiefe in mm, die ein Anschluss samt Übergang zur Leitung hinter dem Patch braucht."""
    if a is None or a.art == "ohne":
        return 0.0
    try:
        x0, _, x1, _ = footprint(a).hof.bounds
    except KeinPlatz:
        return 0.0
    return x1 - x0 + 3.0


def _k(v) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",")


# ---------------------------------------------------------------------------------------------- Lage und Leitung
class _Lage:
    """Bewegt Formen aus dem Koordinatensystem des Footprints auf die Platte."""

    def __init__(self, ort, winkel):
        self.o, self.w = (float(ort[0]), float(ort[1])), float(winkel)
        self.c, self.s = math.cos(math.radians(winkel)), math.sin(math.radians(winkel))

    def form(self, g):
        return affinity.affine_transform(g, [self.c, -self.s, self.s, self.c, *self.o])

    def punkt(self, x, y):
        return self.o[0] + self.c * x - self.s * y, self.o[1] + self.s * x + self.c * y

    def koerper(self, k: Koerper) -> Koerper:
        if k.flaeche is not None:
            return replace(k, flaeche=self.form(k.flaeche))
        return replace(k, p0=(*self.punkt(*k.p0[:2]), k.p0[2]), p1=(*self.punkt(*k.p1[:2]), k.p1[2]))


def _runden(punkte, r) -> LineString:
    """Streckenzug mit Bögen statt Ecken."""
    p = [np.asarray(q, float) for q in punkte]
    p = [p[0]] + [b for a, b in zip(p[:-1], p[1:]) if np.linalg.norm(b - a) > 1e-6]
    aus = [p[0]]
    for a, m, b in zip(p[:-2], p[1:-1], p[2:]):
        u, v = m - a, b - m
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / lu, v / lv
        w = math.acos(max(-1.0, min(1.0, float(u @ v))))
        if w < 0.01:
            continue
        t = min(r * math.tan(w / 2), 0.48 * lu, 0.48 * lv)
        n = max(2, int(w / 0.2))
        q0, q1 = m - t * u, m + t * v
        for i in range(n + 1):                                                # Bezier-Bogen: für kleine Winkelschritte vom Kreis kaum zu unterscheiden
            s = i / n
            aus.append((1 - s) ** 2 * q0 + 2 * s * (1 - s) * m + s * s * q1)
    aus.append(p[-1])
    return LineString(aus)


def _band(linie: LineString, w, w0, l0, w1, l1, keil) -> Polygon:
    """Leitung der Breite w; am Anfang auf l0 mm nur w0 breit, am Ende auf l1 mm nur w1, dazwischen Übergänge."""
    L = linie.length
    if w0 >= w:
        w0, l0 = w, 0.0
    if w1 >= w:
        w1, l1 = w, 0.0
    k0, k1 = keil if w0 < w else 0.0, keil if w1 < w else 0.0
    flach = lambda a, b, q: substring(linie, a, b).buffer(q / 2, cap_style="flat", join_style="round") if b - a > 1e-6 else Polygon()       # noqa: E731

    def uebergang(a, b, wa, wb):
        p, q = np.array(linie.interpolate(a).coords[0]), np.array(linie.interpolate(b).coords[0])
        t = (q - p) / np.linalg.norm(q - p)
        n = np.array([-t[1], t[0]])
        return Polygon([p + n * wa / 2, q + n * wb / 2, q - n * wb / 2, p - n * wa / 2])
    e = 0.02
    teile = [flach(max(0, l0 + k0 - e), min(L, L - l1 - k1 + e), w)]
    if l0 > 0:
        teile.append(flach(0, l0 + e, w0))
    if k0 > 0:
        teile.append(uebergang(l0, l0 + k0, w0, w))
    if l1 > 0:
        teile.append(flach(L - l1 - e, L, w1))
    if k1 > 0:
        teile.append(uebergang(L - l1 - k1, L - l1, w, w1))
    return unary_union([t for t in teile if not t.is_empty])


@njit(cache=True)
def _fuelle(kanten, x0, y0, d, nx, ny):
    """Rasterpunkte innerhalb eines Polygons mit Löchern (gerade-ungerade Regel, Zeile für Zeile)."""
    aus = np.zeros((nx, ny), np.bool_)
    schnitt = np.empty(len(kanten))
    for j in range(ny):
        y = y0 + j * d
        n = 0
        for k in range(len(kanten)):
            ax, ay, bx, by = kanten[k]
            if (ay > y) != (by > y):
                schnitt[n] = ax + (y - ay) * (bx - ax) / (by - ay)
                n += 1
        xs = np.sort(schnitt[:n])
        for k in range(0, n - 1, 2):
            i0 = max(0, int(math.ceil((xs[k] - x0) / d)))
            i1 = min(nx - 1, int(math.floor((xs[k + 1] - x0) / d)))
            for i in range(i0, i1 + 1):
                aus[i, j] = True
    return aus


def _kanten(form) -> np.ndarray:
    ringe = [np.asarray(r.coords)[:, :2] for g in viele(form).geoms for r in (g.exterior, *g.interiors)]
    return np.concatenate([np.hstack([r[:-1], r[1:]]) for r in ringe]) if ringe else np.zeros((0, 4))


@njit(cache=True)
def _strecke_frei(ax, ay, bx, by, S, d0, karte, x0, y0, d, von, bis, hof, prueft_hof, ex, ey, arx, ary):
    """Liegt die Strecke (Koordinaten entlang und quer zum Abgang) ab der Länge von bis zur Länge bis auf freien Rasterpunkten?"""
    l = math.hypot(bx - ax, by - ay)
    if bis < 0:
        bis = l + bis
    if bis <= von:
        return True
    n = int((bis - von) / (0.8 * d)) + 2
    for i in range(n):
        s = (von + (bis - von) * i / (n - 1)) / l
        u, v = ax + s * (bx - ax), ay + s * (by - ay)
        if prueft_hof:
            hu, hv = (u - ex) * arx + (v - ey) * ary, -(u - ex) * ary + (v - ey) * arx
            if hof[0] < hu < hof[2] and hof[1] < hv < hof[3]:
                return False
        i0 = int(round((S[0] + d0[0] * u - d0[1] * v - x0) / d))
        j0 = int(round((S[1] + d0[1] * u + d0[0] * v - y0) / d))
        if i0 < 0 or j0 < 0 or i0 >= karte.shape[0] or j0 >= karte.shape[1] or not karte[i0, j0]:
            return False
    return True


@njit(cache=True)
def _bester_weg(S, d0, l0, kopf, E, a, l1, w, boden, frei, x0, y0, d, hof):
    """Günstigster Streckenzug mit höchstens vier Ecken. Rückgabe (Kosten, Punkte, Anzahl); Kosten < 0: keiner.

    Koordinaten: u entlang des Abgangs d0, v quer dazu. boden gilt für Anfang und Ende, frei (ohne Umfeld der Antenne) dazwischen.
    kopf: Länge, auf der die Leitung am Rand der Massefläche beginnen darf.
    """
    ex, ey = (E[0] - S[0]) * d0[0] + (E[1] - S[1]) * d0[1], -(E[0] - S[0]) * d0[1] + (E[1] - S[1]) * d0[0]
    ax, ay = a[0] * d0[0] + a[1] * d0[1], -a[0] * d0[1] + a[1] * d0[0]
    best = np.zeros((5, 2))
    if abs(ey) < 0.03 and ax < -0.9999:
        if ex > l0 + l1 and _strecke_frei(0.0, 0.0, ex, 0.0, S, d0, boden, x0, y0, d, kopf, -l1, hof, False, ex, ey, ax, ay):
            best[1, 0], best[1, 1] = ex, ey
            return ex, best, 2
        return -1.0, best, 0
    m0, m1 = max(l0 + 0.7 * w, kopf), l1 + 0.7 * w
    weit = 12.0 + abs(ex) + abs(ey)
    fx, fy = ex + ax * m1, ey + ay * m1
    us = np.empty(18)
    vs = np.empty(18)
    for i in range(18):
        us[i] = (0.0, 0.5, 1.5, 3.0, 5.0)[i] if i < 5 else weit * ((i - 4) / 11) ** 1.5 if i < 15 else 0.0
        vs[i] = us[i]
    us[15], us[16], us[17] = max(0.0, fx - m0), max(0.0, (fx - m0) / 2), max(0.0, fx - m0 - abs(fy))
    vs[15], vs[16] = max(0.0, abs(ey) - m1), max(0.0, abs(ex) - m0 - m1)
    kosten = 1e30
    n_best = 0
    k = np.zeros((5, 2))
    for i in range(18):
        p1x = m0 + us[i]
        if p1x > kosten:
            continue
        ok1 = 0
        for j in range(18):
            p2x, p2y = ex + ax * (m1 + vs[j]), ey + ay * (m1 + vs[j])
            for art in range(3):
                n = 1
                k[0, 0] = k[0, 1] = 0.0
                for c in range(4):
                    if c == 0:
                        qx, qy = p1x, 0.0
                    elif c == 1:
                        if art == 0:
                            continue
                        qx, qy = (p1x, p2y) if art == 1 else (p2x, 0.0)
                    elif c == 2:
                        qx, qy = p2x, p2y
                    else:
                        qx, qy = ex, ey
                    if math.hypot(qx - k[n - 1, 0], qy - k[n - 1, 1]) > 0.05:
                        k[n, 0], k[n, 1] = qx, qy
                        n += 1
                summe, gut, vx, vy = 0.0, True, 1.0, 0.0
                for c in range(1, n):
                    rx, ry = k[c, 0] - k[c - 1, 0], k[c, 1] - k[c - 1, 1]
                    l = math.hypot(rx, ry)
                    summe += l
                    rx, ry = rx / l, ry / l
                    if 1 < c < n - 1 and l < 1.1 * w:
                        gut = False
                        break
                    if min(abs(rx), abs(ry)) > 0.02:                          # schräge Stücke nur, wenn sie sich lohnen
                        summe += 1.5
                    if c > 1:
                        cw = rx * vx + ry * vy
                        if cw < -0.03:
                            gut = False
                            break
                        if cw < 0.9998:
                            summe += 0.6 * w
                    vx, vy = rx, ry
                if not gut or summe >= kosten:
                    continue
                if ok1 == 0:
                    ok1 = 1 if _strecke_frei(0.0, 0.0, p1x, 0.0, S, d0, boden, x0, y0, d, kopf, p1x, hof, True, ex, ey, ax, ay) else 2
                if ok1 == 2:
                    break
                for c in range(1, n):
                    letzte = c == n - 1
                    if not _strecke_frei(k[c - 1, 0], k[c - 1, 1], k[c, 0], k[c, 1], S, d0, boden if c == 1 else frei, x0, y0, d, kopf if c == 1 else 0.0,
                                         -l1 if letzte else -1e-9, hof, not letzte, ex, ey, ax, ay):
                        gut = False
                        break
                if gut:
                    kosten = summe
                    n_best = n
                    best[:] = k
            if ok1 == 2:
                break
    return (kosten if n_best else -1.0), best, n_best


def einbauen(platte, dicke, masse, antenne, abgang, a: Anschluss, w50, lam, z0=50.0) -> Eingebaut:
    """Setzt den Anschluss auf eine Platte mit Massefläche und verbindet ihn mit dem Abgang der Antenne.

    abgang: (Punkt, Richtung, Leitungsbreite am Anfang, Länge des schmalen Anfangs).
    """
    f = footprint(a)
    if masse is None or masse.is_empty:
        raise KeinPlatz("Für diesen Anschluss fehlt die Massefläche.")
    grund = max(masse.geoms, key=lambda g: g.area)
    S, d0, wa, la = np.asarray(abgang[0], float), np.asarray(abgang[1], float), abgang[2], abgang[3]
    we = min(w50, f.eng[1])
    keil = float(np.clip(w50 - min(wa, we), 0.4, 2.0))
    l0 = la + keil if wa < w50 - 1e-6 else 0.5
    le = max(f.eng[0] - f.austritt, 0.1)
    l1 = le + (keil if we < w50 - 1e-6 else 0.0)
    rand = w50 / 2 + min(0.8, 0.5 * dicke + 0.2)
    boden = grund.buffer(-rand)                                               # hier darf die Leitungsmitte liegen
    abstand = float(np.clip(0.8 * dicke, 0.5, 1.5))
    x0, y0, x1, y1 = grund.bounds
    d = float(np.clip(max(x1 - x0, y1 - y0) / 500, 0.1, 0.5))
    nx, ny = int((x1 - x0) / d) + 2, int((y1 - y0) / d) + 2
    k_boden = _fuelle(_kanten(boden), x0, y0, d, nx, ny)
    k_frei = k_boden & ~_fuelle(_kanten(antenne.buffer(w50 / 2 + abstand)), x0, y0, d, nx, ny)
    hx0, hy0, hx1, hy1 = f.hof.bounds
    hof = np.array([hx0 - w50 / 2 - f.austritt, hy0 - w50 / 2, hx1 + w50 / 2 - f.austritt, hy1 + w50 / 2])       # vom Leitungsende aus gesehen
    # der Anfang der Leitung liegt an der Kante der Massefläche
    weg = lambda o, w: _bester_weg(S, d0, l0, max(l0, rand + 2 * d), np.array(_Lage(o, w).punkt(f.austritt, 0)), np.array([math.cos(math.radians(w)), math.sin(math.radians(w))]), l1, w50,   # noqa: E731
                                   k_boden, k_frei, x0, y0, d, hof)
    plaetze = _kantenplaetze(platte, f, a, S, d0, antenne, lam) if f.kante is not None else _flaechenplaetze(grund, f, a, S, d0, l0 + l1)
    ort, wi, wert = (np.array([q[i] for q in plaetze], float) for i in (1, 2, 0)) if plaetze else (np.zeros((0, 2)), np.zeros(0), np.zeros(0))
    gut = _frei(ort, wi, f, platte, grund, antenne.buffer(max(1.0, 0.012 * lam))) if len(ort) else np.zeros(0, bool)
    best = None
    for o, w, v in zip(ort[gut], wi[gut], wert[gut]):
        if best is not None and v + 0.2 * abs(o - S).max() > best[0]:
            if v > best[0]:
                break
            continue
        kosten, punkte, n = weg(o, w)
        if kosten < 0 or best is not None and v + 0.2 * kosten >= best[0]:
            continue
        linie = _runden([S + u * d0 + q * np.array([-d0[1], d0[0]]) for u, q in punkte[:n]], 1.5 * w50)
        band = _band(linie, w50, wa, la, we, le, keil)
        if _genau_frei(band, linie, w50, _Lage(o, w).form(f.masse_oben), grund, antenne, le + rand if f.kante is not None else 0.0):
            best = (v + 0.2 * kosten, o, float(w), linie, band)
    if best is None:
        was = "die Lötpads" if a.art == "pads" else f"den Anschluss „{ARTEN[a.art][0]}“"
        raise KeinPlatz(f"Für {was} samt Leitung ist auf der Massefläche kein Platz. " +
                        ("Die Buchse braucht ein gerades Stück Plattenkante über der Massefläche. " if f.kante is not None else "") + "Eine größere Platte oder ein kleinerer Anschluss hilft.")
    _, o, w, linie, band = best
    t = _Lage(o, w)
    vias = [Via(*t.punkt(x, y), VIA, 0.0, dicke) for x, y in f.vias] + [Via(*t.punkt(x, y), b, 0.0, dicke, True) for x, y, b, _ in f.loecher]

    def kupfer(form):
        signal = unary_union([band, t.form(form(f.signal)), LineString([S, S - d0 * 0.2]).buffer(wa / 2, cap_style="flat")])
        signal = signal.buffer(0.03, join_style="mitre").buffer(-0.03, join_style="mitre")
        unten = masse
        if f.masse_unten is not None:
            unten = unary_union([unten, t.form(f.masse_unten).intersection(platte)])
        if f.frei_unten is not None:
            unten = unary_union([unten.difference(t.form(form(f.frei_unten))), t.form(form(f.signal_unten))])
        gnd = [t.form(form(q)).intersection(platte) for q in viele(f.masse_oben).geoms]
        (px, py), n = f.port
        if n is None:
            sp = Speisung((*t.punkt(px, py), dicke), (*t.punkt(px, py), 0.0), f.port_breite, z0)
        else:
            sp = Speisung((*t.punkt(form(f.signal_unten).bounds[0], py), 0.0), (*t.punkt(form(f.frei_unten).bounds[0], n[1]), 0.0), 1.0, z0)
        return viele(unary_union([antenne, signal, *gnd])), viele(unten), sp
    oben, unten, sp = kupfer(lambda g: g)
    e = _fertig(a, f, t, dicke, oben, unten, vias, sp, platte)
    e.rechnung = kupfer(_eckig)
    e.leitung, e.breite = linie, w50
    if f.kante is not None and not 1.4 <= dicke <= 1.75:
        e.hinweise.append(f"Randbuchsen dieser Art sind für 1,6 mm dicke Platinen gebaut. Bei {_k(dicke)} mm sitzt sie nicht spielfrei.")
    return e


def _genau_frei(band, linie, w, masse_oben, grund, antenne, ende) -> bool:
    """Die Suche arbeitet auf einem Raster mit eckigen Wegen; hier noch einmal genau: Abstände der Leitung und Masse unter ihr."""
    if band.geom_type != "Polygon" or band.distance(masse_oben) < 0.2:
        return False
    L = linie.length
    anfang = min(1.5 * w + 1.5, 0.7 * L)                                      # neben dem Anfang liegt die Antenne selbst
    if L > 2 * anfang and substring(linie, anfang, L).buffer(w / 2, cap_style="flat").distance(antenne) < 0.35:
        return False
    a, b = 0.05, L - ende
    return b < 0.2 or grund.buffer(0.02).covers(substring(linie, a, b).buffer(w / 2, cap_style="flat"))


def _frei(ort, winkel, f, platte, grund, antenne) -> np.ndarray:
    """Passt der Platzbedarf des Anschlusses an diesen Stellen auf die Platte?"""
    c, s = np.cos(np.radians(winkel)), np.sin(np.radians(winkel))

    def rechtecke(b):
        ex, ey = np.array([b[0], b[2], b[2], b[0], b[0]]), np.array([b[1], b[1], b[3], b[3], b[1]])
        return shapely.polygons(np.dstack([ort[:, :1] + c[:, None] * ex - s[:, None] * ey, ort[:, 1:] + s[:, None] * ex + c[:, None] * ey]))
    platte, grund = platte.buffer(0.01), grund.buffer(0.02)
    for q in (platte, grund, antenne):
        shapely.prepare(q)
    x0, y0, x1, y1 = f.hof.bounds
    r = rechtecke((x0, y0, x1, y1))
    gut = shapely.covers(platte, r) & ~shapely.intersects(antenne, r)
    if f.kante is None:
        kx0, ky0, kx1, ky1 = unary_union([f.signal, f.masse_oben, *([f.frei_unten.buffer(0.3)] if f.frei_unten is not None else [])]).bounds
        return gut & shapely.covers(grund, rechtecke((kx0, ky0, kx1, ky1)))
    gut &= shapely.covers(grund, rechtecke((x0 + 0.55, y0, x1, y1)))            # bis zur Kante reicht erst das Kupfer der Buchse
    return gut & (shapely.area(shapely.intersection(platte, rechtecke(f.aussen.bounds))) < 0.05)


def _fertig(a, f: Footprint, t: _Lage, dicke, oben, unten, vias, speisung, platte) -> Eingebaut:
    flaechen = lambda formen: MultiPolygon([p for q in formen for p in viele(t.form(q).intersection(platte)).geoms])                    # noqa: E731
    auf = lambda pads: viele(unary_union([q.buffer(MASKE, join_style="mitre") for q in pads.geoms]).intersection(platte))              # noqa: E731
    druck = lambda linien: viele(unary_union([t.form(LineString(q)).buffer(0.075, join_style="mitre") for q in linien]).intersection(platte.buffer(-0.1))) if linien else MultiPolygon()   # noqa: E731
    unten_pads = list(f.pads_unten) + ([f.signal_unten] if f.signal_unten is not None else [])
    pads_oben, pads_unten = flaechen([f.signal, *f.pads_oben]), flaechen(unten_pads)
    m_oben, m_unten = auf(pads_oben), auf(pads_unten)
    koerper = [(t.koerper(k), m) for k, m in f.koerper(dicke)] if f.koerper else []
    d_oben, d_unten = druck(f.druck_oben), druck(f.druck_unten)
    return Eingebaut(a, f.name, t.o, t.w % 360, oben, unten, vias, speisung, pads_oben, pads_unten, m_oben, m_unten, pads_oben if f.paste else MultiPolygon(), viele(d_oben.difference(m_oben.buffer(0.1))), viele(d_unten.difference(m_unten.buffer(0.1))),
                     [k for k, _ in koerper], [Metallteil(k.name, k.dreiecke(16)) for k, m in koerper if m], t.form(f.hof), unterseite=a.art == "sma_steck")


def _flaechenplaetze(boden, f, a, S, d0, kurz):
    """Mögliche Lagen in der Fläche, die besten zuerst: (Wert, Ort, Winkel)."""
    grund = math.degrees(math.atan2(-d0[1], -d0[0]))                          # Leitung verlässt den Anschluss zur Antenne hin
    winkel = [grund, grund + 90, grund - 90, grund + 180] if a.drehung is None else [a.drehung]
    S = np.asarray(S, float)
    x0, y0, x1, y1 = boden.bounds
    aus = []
    q = np.array([-d0[1], d0[0]])
    if a.ort is not None:
        o = np.asarray(a.ort, float)
        if abs((o - S) @ q) < 1.5 and (o - S) @ d0 > 0:                        # fast in der Flucht der Zuleitung: genau darauf einrasten
            aus.append((-0.1, tuple(S + d0 * ((o - S) @ d0)), winkel[0]))
        for n, w in enumerate(winkel):
            aus.append((0.05 * n, tuple(o), w))
            for r in (0.5, 1, 1.5, 2, 3, 4, 5, 7, 9, 12, 15, 20, 26, 34, 45):
                for i in range(16):
                    u = 2 * math.pi * i / 16
                    aus.append((1.5 * r + 0.05 * n, (o[0] + r * math.cos(u), o[1] + r * math.sin(u)), w))
    else:
        lang = math.hypot(x1 - x0, y1 - y0)
        for n, w in enumerate(winkel):
            for l in np.arange(kurz + f.austritt, lang, 1.0):
                for v in (0, 1, -1, 2, -2, 3, -3, 5, -5, 7, -7, 10, -10, 14, -14, 19, -19, 25, -25):
                    o = S + d0 * l + q * v
                    if x0 < o[0] < x1 and y0 < o[1] < y1:
                        aus.append((l + 1.3 * abs(v) + (0 if n == 0 else 4 if n < 3 else 12), tuple(o), w))
    aus.sort(key=lambda t: t[0])
    return aus


def _kantenplaetze(platte, f, a, S, d0, antenne, lam):
    """Lagen an geraden Stücken des Umrisses."""
    ring = platte.exterior
    c = np.asarray(ring.simplify(0.02).coords)
    s = 1 if ring.is_ccw else -1
    S = np.asarray(S, float)
    y = f.hof.bounds[3]
    aus = []
    for p, q in zip(c[:-1], c[1:]):
        l = float(np.hypot(*(q - p)))
        if l < 2 * y + 0.2:
            continue
        t = (q - p) / l
        n = s * np.array([-t[1], t[0]])                                       # nach innen
        stellen = list(np.arange(y + 0.1, l - y - 0.1 + 1e-9, 1.0)) + [l / 2]
        fuss = (S - p) @ t
        stellen.append(min(max(fuss, y + 0.1), l - y - 0.1))
        if a.ort is not None:
            stellen.append(min(max((np.asarray(a.ort) - p) @ t, y + 0.1), l - y - 0.1))
        for v in stellen:
            o = p + t * v + n * f.kante
            w = math.degrees(math.atan2(n[1], n[0]))
            if a.ort is not None:
                wert = 1.5 * math.dist(o, a.ort)
                if abs(v - fuss) < 1e-6 and wert < 2.5:                       # gegenüber der Zuleitung einrasten
                    wert *= 0.1
            else:
                nah = antenne.distance(Point(p + t * v))
                wert = 0.5 * math.dist(o, S) + 3 * max(0.0, 0.13 * lam - nah) + (0.0 if n @ d0 < -0.5 else 3.0) + 0.3 * abs((o - S) @ np.array([-d0[1], d0[0]]))
            aus.append((wert, tuple(o), w))
    aus.sort(key=lambda q: q[0])
    return aus


def einbauen_spalt(platte, dicke, kupfer, speisung: Speisung, a: Anschluss, z0=50.0) -> Eingebaut:
    """Dipol und Yagi: Anschluss direkt am Spalt zwischen den beiden Hälften, ohne Massefläche."""
    if a.art == "sma_kante":
        raise KeinPlatz("Eine SMA-Buchse an der Kante braucht eine Massefläche, die es bei dieser Bauform nicht gibt. Hier passen Lötpads, U.FL oder die senkrechte SMA-Buchse.")
    f = footprint(a)
    p, n = np.asarray(speisung.p[:2]), np.asarray(speisung.n[:2])
    m, w = (p + n) / 2, math.degrees(math.atan2(*(p - n)[::-1]))
    L = _Lage(m, w)                                                           # x zeigt vom Masse- zum Signalarm
    zurueck = lambda g: affinity.affine_transform(g, [L.c, L.s, -L.s, L.c, -(L.c * m[0] + L.s * m[1]), L.s * m[0] - L.c * m[1]])      # noqa: E731
    teile = [zurueck(g) for g in kupfer.geoms]
    spalt = math.dist(p, n)
    arm_p = min(teile, key=lambda g: g.distance(Point(spalt / 2, 0)))
    arm_n = min(teile, key=lambda g: g.distance(Point(-spalt / 2, 0)))
    rest = [g for g in teile if g is not arm_p and g is not arm_n]
    schnitt = arm_p.intersection(LineString([(spalt / 2 + 0.3, -20), (spalt / 2 + 0.3, 20)]))
    b = schnitt.length or 1.0
    if arm_p.bounds[2] < 6 and a.art == "sma_steck" or arm_p.bounds[2] < 3.5:
        raise KeinPlatz("Die Antenne ist für diesen Anschluss zu klein. Eine U.FL-Buchse oder kleinere Lötpads brauchen weniger Platz.")
    loecher, u0 = [], 0.0
    if a.art == "pads":
        c = spalt / 2 + a.laenge / 2
        sig, gnd = box(c - a.laenge / 2, -a.breite / 2, c + a.laenge / 2, a.breite / 2), box(-c - a.laenge / 2, -a.breite / 2, -c + a.laenge / 2, a.breite / 2)
        f.signal, f.pads_oben, f.pads_unten, f.signal_unten, f.druck_oben = sig, [gnd], [], None, []
        f.hof = box(-c - a.laenge / 2 - 0.3, -a.breite / 2 - 0.3, c + a.laenge / 2 + 0.3, a.breite / 2 + 0.3)
        if a.bohrung > 0:
            loecher = [(c, 0.0, a.bohrung), (-c, 0.0, a.bohrung)]
            f.pads_unten = [Point(x, 0).buffer(min(a.breite, a.laenge) / 2, 24) for x in (c, -c)]
        kupfer = lambda form: ([arm_p, arm_n, sig, gnd], [form(q) for q in f.pads_unten], ((spalt / 2, 0.0), (-spalt / 2, 0.0), min(a.breite, b)))        # noqa: E731
        neu = unary_union([sig, gnd])
    elif a.art == "ufl":
        u0 = 1.1
        v = _Lage((u0, 0), 0)
        sig = v.form(f.signal)
        steg = unary_union([box(-2.5, -2.0, -1.525, 2.0), box(-2.5, 0.95, 0.675, 2.0), box(-2.5, -2.0, 0.675, -0.95)])
        neu = unary_union([sig, steg])
        rechts = arm_p.difference(box(-50, -50, 1.15, 50))
        links = arm_n.difference(box(-2.0, -50, 50, 50))
        kupfer = lambda form: ([rechts, links, neu, box(1.0, -0.5, 1.7, 0.5)], [], ((0.575, 0.0), (-1.525, 0.0), 1.0))                                   # noqa: E731
    else:
        nw, g = min(b, 2.0), 3.67
        frei = 1.7
        ring = lambda form: box(-g, -g, g, g).difference(unary_union([form(Point(0, 0).buffer(frei, 24)), box(0, -nw / 2 - 0.35, g + 1, nw / 2 + 0.35)]))      # noqa: E731
        neu = unary_union([f.signal, ring(lambda q: q)])
        rechts = unary_union([arm_p.difference(box(-50, -50, g + 0.45, 50)), box(0.3, -nw / 2, g + 0.6, nw / 2)])
        links = arm_n.difference(box(-g + 0.5, -50, 50, 50))
        loecher = [q[:3] for q in f.loecher]

        def kupfer(form):
            s, r = form(f.signal), ring(form)
            return [rechts, links, s, r], [form(q) for q in (f.signal_unten, *f.pads_unten)], ((s.bounds[0], 0.0), (form(Point(0, 0).buffer(frei, 24)).bounds[0], 0.0), 1.0)
    if rest and unary_union(rest).distance(neu) < 0.5:
        raise KeinPlatz("Der Anschluss käme den Nachbarelementen der Antenne zu nah. Eine U.FL-Buchse braucht weniger Platz.")
    if not platte.buffer(-0.2).covers(L.form(neu)):
        raise KeinPlatz("Der Anschluss ragt über die Platte hinaus. Etwas mehr Platte rund um den Speisespalt hilft.")
    t = _Lage(L.punkt(u0, 0), w)
    vias = [Via(*L.punkt(x, y), d, 0.0, dicke, True) for x, y, d in loecher]

    def fertig(form):
        oben, unten, port = kupfer(form)
        return (viele(L.form(unary_union([*oben, *rest]))), viele(L.form(unary_union(unten))) if unten else MultiPolygon(),
                Speisung((*L.punkt(*port[0]), dicke), (*L.punkt(*port[1]), dicke), port[2], z0))
    oben, unten, sp = fertig(lambda g: g)
    e = _fertig(a, f, t, dicke, oben, unten, vias, sp, platte)
    e.rechnung = fertig(_eckig)
    e.beweglich = False
    if a.art == "sma_steck":
        e.hinweise.append("Der Metallkörper der SMA-Buchse sitzt mitten in der Antenne und verschlechtert die Anpassung. Mit U.FL oder Lötpads gelingt sie besser.")
    if a.art != "pads":
        e.hinweise.append("Ein Koaxkabel direkt am Dipol strahlt über seinen Mantel mit. Ein Klappferrit oder Balun gleich hinter der Buchse verhindert das.")
    return e


__all__ = ["ARTEN", "Anschluss", "Eingebaut", "KANTEN", "KeinPlatz", "Koerper", "STIFT", "einbauen", "einbauen_spalt", "footprint", "platzbedarf"]

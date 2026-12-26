"""Bauformen der Drahtantennen: Vorgaben, Maße, Startwerte und Geometrie. Alle Längen in mm, Winkel in Grad."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .drahtweg import Blech, Bogen, Draht, Geometrie, Gerade, Weg, Wendel
from .modell import ModellFehler

C_MM = 299792458e3                # mm/s


@dataclass(frozen=True)
class Vorgabe:
    """Vom Nutzer festgelegt; das Abstimmen ändert sie nie."""
    key: str
    text: str
    wert: object
    a: float = 0
    b: float = 0
    einheit: str = ""
    auswahl: tuple = ()           # ((Wert, Text), …)
    tip: str = ""
    stellen: int = 0


@dataclass(frozen=True)
class Mass:
    """Abmessung der Antenne; das Abstimmen darf sie ändern, wenn `frei`."""
    key: str
    text: str
    einheit: str = "mm"
    frei: bool = True
    a: float = 0.7                # Grenzen gegenüber dem Startwert
    b: float = 1.4


@dataclass(frozen=True)
class Drahtdaten:
    """Alles, was der Draht selbst vorgibt."""
    d: float = 1.0                # mm, Leiter ohne Isolierung
    biegeradius: float = 1.5      # mm, innen
    iso: float = 0.0              # mm

    @property
    def r(self) -> float:         # Radius der Drahtmitte
        return self.biegeradius + self.d / 2 + self.iso


@dataclass
class Form:
    key: str
    name: str
    knopf: str
    text: str
    z0: float
    vorgaben: tuple
    masse: object                 # (vorgaben) -> [Mass]
    start: object                 # (lam, vorgaben, draht) -> {key: Wert}
    baue: object                  # (vorgaben, masse, draht) -> Geometrie
    ziele: dict = field(default_factory=dict)      # Gewichte fürs Abstimmen, siehe drahtentwurf
    zirkular: bool = False
    hinweis: str = ""
    band: float = 0.2             # halbe Breite des dargestellten Bereichs


def spalt(lam, d) -> float:
    """Abstand der Drahtenden an der Speisestelle: für das Kabel nötig, klein gegen die Wellenlänge."""
    return max(0.2, min(round(min(max(0.012 * lam, 1.5, 1.2 * d), 15.0) * 2) / 2, round(0.055 * lam, 1)))


SPALT = Vorgabe("spalt", "Abstand an der Speisung", 0.0, 0, 50, "mm", tip="Lücke zwischen den Drahtenden, an denen das Kabel angelötet wird. 0 = automatisch", stellen=1)


def _spalt(v, lam_f, d):
    return v["spalt"] if v.get("spalt") else spalt(lam_f, d.d)


def _v(*p):
    return tuple(float(x) for x in p)


# ---------------------------------------------------------------------------- Dipol
def _dipol(v, m, d):
    g, w = m["_spalt"], math.radians(v["winkel"] / 2)
    ri = np.array([math.sin(w), 0, -math.cos(w)])                            # beide Schenkel hängen bei kleinerem Winkel nach unten
    l = m["l"] / 2
    a = [Draht("Schenkel", Weg(ri * [s, 1, 1] * g / 2, ri * [s, 1, 1], None, [Gerade(l - g / 2)]), an0=_v(0, 0, 0)) for s in (1, -1)]
    return Geometrie(a, _v(0, 0, 0))


# ---------------------------------------------------------------------------- Faltdipol
def _schleife(l, h, g, x=0.0, z=0.0):
    """Faltdipol längs y: unten in der Mitte offen, oben durchgehend, an den Enden halbrund gebogen."""
    r = h / 2
    w = Weg((x, g / 2, z - r), (0, 1, 0), (0, 0, 1), [Gerade(l / 2 - r - g / 2), Bogen(r, 180), Gerade(l - 2 * r), Bogen(r, 180), Gerade(l / 2 - r - g / 2)])
    k = _v(x, 0, z - h / 2)
    return Draht("Faltdipol", w, an0=k, an1=k), k


def _faltdipol(v, m, d):
    q, k = _schleife(m["l"], m["h"], m["_spalt"])
    return Geometrie([q], k)


# ---------------------------------------------------------------------------- Groundplane
def _groundplane(v, m, d):
    g = m["_spalt"]
    n, w = int(v["radiale"]), math.radians(m["w"])
    a = [Draht("Strahler", Weg((0, 0, g), (0, 0, 1), None, [Gerade(m["l"] - g)]), an0=_v(0, 0, 0))]
    a += _radiale(n, m["r"], w)
    return Geometrie(a, _v(0, 0, 0))


def _radiale(n, l, w):
    aus = []
    for i in range(n):
        p = 2 * math.pi * i / n
        aus.append(Draht("Radial", Weg((0, 0, 0), (math.cos(w) * math.cos(p), math.cos(w) * math.sin(p), -math.sin(w)), None, [Gerade(l)]), an0=_v(0, 0, 0)))
    return aus


# ---------------------------------------------------------------------------- Yagi
def _yagi_masse(v):
    n = int(v["elemente"])
    aus = [Mass("l0", "Reflektor, Länge", a=0.85, b=1.2), Mass("l1", "Strahler, Länge", a=0.8, b=1.2)]
    aus += [Mass(f"l{i}", f"Direktor {i - 1}, Länge", a=0.8, b=1.12) for i in range(2, n)]
    aus += [Mass("x1", "Strahler, Abstand vom Reflektor", a=0.5, b=1.6)]
    aus += [Mass(f"x{i}", f"Direktor {i - 1}, Abstand vom Reflektor", a=0.4, b=1.8) for i in range(2, n)]
    if v["strahler"] == "falt":
        aus.append(Mass("h", "Faltdipol, Höhe (Mitte zu Mitte)", frei=False))
    return aus


def _yagi_start(lam, v, d):
    n, eng = int(v["elemente"]), v.get("_start", 0)                           # drei erprobte Aufteilungen als Startpunkte
    dick = math.log10(max(lam / d.d, 20))
    k = 0.022 * (dick - 2.3)                                                  # dünne Elemente sind länger
    m = {"l0": (0.485 + k * 0.5) * lam, "l1": (0.462 + k * 0.6) * lam}
    x = (0.17, 0.22, 0.14)[eng]
    lage = [x]
    for i in range(2, n):
        m[f"l{i}"] = max(0.375, 0.437 + k - 0.0045 * (i - 2)) * lam
        x += (0.09, 0.16, 0.06)[eng] if i == 2 else min(0.35, 0.17 + 0.035 * (i - 3))
        lage.append(x)
    for i, q in enumerate(lage, 1):
        m[f"x{i}"] = q * lam
    m["h"] = max(0.02 * lam, 3 * (d.d + 2 * d.iso))
    return m


def _yagi(v, m, d):
    n, g = int(v["elemente"]), m["_spalt"]
    ab = lambda l: Weg((0, -l / 2, 0), (0, 1, 0), None, [Gerade(l / 2), Gerade(l / 2)])   # noqa: E731
    a = []
    for i in range(n):
        x, l = (0.0 if i == 0 else m[f"x{i}"]), m[f"l{i}"]
        if i == 1:
            if v["strahler"] == "falt":
                q, k = _schleife(l, m["h"], g, x)
                a.append(q)
            else:
                k = _v(x, 0, 0)
                a += [Draht("Strahler, Hälfte", Weg((x, s * g / 2, 0), (0, s, 0), None, [Gerade(l / 2 - g / 2)]), an0=k) for s in (1, -1)]
        else:
            w = ab(l)
            w.p = w.p + (x, 0, 0)
            a.append(Draht("Reflektor" if i == 0 else f"Direktor {i - 1}", w))
    return Geometrie(a, k, reihe=1)


# ---------------------------------------------------------------------------- Quad
QUADNAME = ("Reflektor", "Strahler", "Direktor 1", "Direktor 2", "Direktor 3")


def _quad_namen(v):
    n = int(v["elemente"])
    return ("Strahler",) if n == 1 else QUADNAME[:n]


def _quad_masse(v):
    na = _quad_namen(v)
    return [Mass(f"s{i}", f"{t}, Seitenlänge", a=0.8, b=1.25) for i, t in enumerate(na)] + [
        Mass(f"x{i}", f"{t}, Abstand vom Reflektor", a=0.5, b=1.8) for i, t in enumerate(na) if i]


def _quad_start(lam, v, d):
    n = int(v["elemente"])
    k = 1 + 0.03 * (2.3 - math.log10(max(lam / d.d, 20)))
    if n == 1:
        return {"s0": 0.262 * k * lam}
    m = {"s0": 0.266 * k * lam, "s1": 0.253 * k * lam}
    for i in range(2, n):
        m[f"s{i}"] = (0.240 - 0.004 * (i - 2)) * k * lam
    for i in range(1, n):
        m[f"x{i}"] = (0.14 + 0.16 * (i - 1)) * lam
    return m


def _quad(v, m, d):
    a, namen, n = [], _quad_namen(v), int(v["elemente"])
    for i, t in enumerate(namen):
        x, s, g = (m[f"x{i}"] if i else 0.0), m[f"s{i}"], m["_spalt"]
        gespeist = i == min(1, n - 1)
        h = g / 2 if gespeist else 0.0
        e = [(x, h, -s / 2), (x, s / 2, -s / 2), (x, s / 2, s / 2), (x, -s / 2, s / 2), (x, -s / 2, -s / 2), (x, -h, -s / 2)]
        k = _v(x, 0, -s / 2)
        a.append(Draht(t, Weg.aus_ecken(e, d.r, not gespeist), an0=k if gespeist else None, an1=k if gespeist else None))
        if gespeist:
            ort, reihe = k, i
    return Geometrie(a, ort, reihe=reihe)


# ---------------------------------------------------------------------------- Bi-Quad
def _biquad(v, m, d):
    s, g, c = m["s"], m["_spalt"], math.sqrt(0.5)
    z = m["z"]
    r = min(d.r, s * 0.3)
    tief = r * (1 / c - 1)                                                    # so weit liegt die Bogenmitte hinter der gedachten Ecke
    o, u = g / 2, -g / 2 + tief                                               # Lötstelle oben, Biegung unten
    s1, s4 = s - o / c, s + (u - o) / (2 * c)                                 # die inneren Seiten enden vor der Mitte, alle Ecken bleiben bei 90°
    links = [(0, o), (-s1 * c, o + s1 * c), (-(s1 + s) * c, o + (s1 - s) * c), (-s4 * c, u - s4 * c), (0, u)]
    ecken = links + [(-x, y) for x, y in links[-2::-1]]
    w = Weg.aus_ecken([(x, y, z) for x, y in ecken], r, anschluss=4)
    oben, unten = _v(0, o, z), _v(0, -g / 2, z)
    return Geometrie([Draht("Doppelquad", w, an0=oben, an1=oben)], oben, [Blech("Reflektorblech", m["rb"], m["rh"], 0.0, m["rb"] / 10)], bruecke=(oben, unten))


# ---------------------------------------------------------------------------- Cloverleaf und Skew-Planar
def _kleeblatt(v, m, d):
    n = int(v["blaetter"])
    r, al, ne = m["r"], math.radians(m["bogen"]), math.radians(m["neigung"]) * (1 if v["dreh"] == "R" else -1)
    g = m["_spalt"]
    rb = min(d.r, 0.3 * r)
    de = math.asin(rb / (r - rb))                                             # Rundung zwischen Speiche und Bogen
    rho = g / 2 / max(abs(math.sin(al / 2) * math.sin(ne)), 0.05)             # hier hat die Speiche die Höhe der Lötstelle erreicht
    rho = min(rho, 0.4 * r)
    st = [Gerade((r - rb) * math.cos(de) - rho), Bogen(rb, 90 + math.degrees(de)), Bogen(r, math.degrees(al - 2 * de), rund=True), Bogen(rb, 90 + math.degrees(de)),
          Gerade((r - rb) * math.cos(de) - rho)]
    oben, unten = _v(0, 0, g / 2), _v(0, 0, -g / 2)
    a = []
    for i in range(n):
        p = 2 * math.pi * i / n
        er, ep = np.array([math.cos(p), math.sin(p), 0]), np.array([-math.sin(p), math.cos(p), 0])
        t = math.cos(ne) * ep + math.sin(ne) * np.array([0, 0, 1.0])          # Querachse des geneigten Blatts
        vz = 1 if ne > 0 else -1                                              # die Speiche nach oben gehört an den Innenleiter
        ri = math.cos(al / 2) * er + vz * math.sin(al / 2) * t
        a.append(Draht("Blatt", Weg(rho * ri, ri, -vz * t, st), an0=oben, an1=unten))
    return Geometrie(a, oben, bruecke=(oben, unten))


# ---------------------------------------------------------------------------- Helix und Wendelantenne
def _helix(v, m, d):
    q = Wendel(m["d"], m["s"], v["windungen"], m["bein"], v["dreh"] == "L")
    return Geometrie([Draht("Wendel", q, an0=_v(m["d"] / 2, 0, 0))], _v(m["d"] / 2, 0, 0), [Blech("Reflektorblech", m["rb"], m["rb"], 0.0, m["d"] / 4, 2)])


def _wickel(v, lam, d):
    """Wickeldurchmesser und Steigung; ohne Angabe passend zu Frequenz und Draht."""
    aussen = d.d + 2 * d.iso
    dm = v["d"] or max(0.016 * lam, 4 * aussen)
    s = v["steigung"] or max(0.35 * dm, 1.8 * aussen)
    komma = lambda x: f"{x:.1f}".replace(".", ",")                            # noqa: E731
    if s < 1.1 * aussen:
        raise ModellFehler(f"Die Windungen berühren sich. Die Steigung muss mindestens {komma(1.1 * aussen + 0.05)} mm betragen.")
    if dm < 2.5 * aussen:
        raise ModellFehler(f"Der Wickeldurchmesser ist für diesen Draht zu klein. Mindestens {komma(2.5 * aussen + 0.05)} mm.")
    if dm > 0.09 * lam:
        raise ModellFehler(f"Der Wickeldurchmesser ist für diese Frequenz zu groß, die Antenne wäre keine kurze Wendel mehr. Höchstens {komma(0.09 * lam)} mm.")
    return dm, s


def _wendel(v, m, d):
    dm, s = _wickel(v, m["_lam"], d)
    dm, s = round(dm, 1), round(s, 1)
    a = [Draht("Wendel", Wendel(dm, s, m["n"], m["bein"], False), an0=_v(dm / 2, 0, 0))]
    for r in _radiale(int(v["radiale"]), m["r"], 0.0):
        r.weg.p = r.weg.p + (dm / 2, 0, 0)
        r.an0 = _v(dm / 2, 0, 0)
        a.append(r)
    return Geometrie(a, _v(dm / 2, 0, 0))


def _wendel_start(lam, v, d):
    dm, s = _wickel(v, lam, d)
    return {"n": max(1.0, 0.27 * lam / math.hypot(math.pi * dm, s)), "bein": max(0.01 * lam, 1.5 * d.d), "r": 0.24 * lam}


# ---------------------------------------------------------------------------- eigene Form
def _eigen_ecken(v, m):
    """Eckpunkte aus der Biegetabelle: Länge, Biegewinkel, Drehung."""
    p, t, n = np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    ecken = [p]
    for i, (w, dreh) in enumerate(v["biegungen"]):
        p = p + m[f"l{i}"] * t
        ecken.append(p)
        dr, wi = math.radians(dreh), math.radians(w)
        n = math.cos(dr) * n + math.sin(dr) * np.cross(t, n)
        t, n = math.cos(wi) * t + math.sin(wi) * n, -math.sin(wi) * t + math.cos(wi) * n
    ecken.append(p + m[f"l{len(v['biegungen'])}"] * t)
    return ecken


def _eigen_masse(v):
    return [Mass(f"l{i}", f"Länge {i + 1}", a=0.4, b=2.5) for i in range(len(v["biegungen"]) + 1)]


def _eigen_start(lam, v, d):
    n = len(v["biegungen"]) + 1
    e = _eigen_ecken(v, {f"l{i}": 1.0 for i in range(n)})
    zu = n > 2 and np.linalg.norm(e[-1] - e[0]) < 0.02 * n                    # eine geschlossene Schleife braucht eine ganze Wellenlänge
    ges = (0.27 if v["gegen"] == "radiale" else 1.03 if zu else 0.49) * lam
    return {f"l{i}": ges / n for i in range(n)}


def _eigen(v, m, d):
    e, g = _eigen_ecken(v, m), m["_spalt"]
    if v["gegen"] == "radiale":                                               # Draht steht mit seinem Anfang senkrecht auf vier waagerechten Drähten
        dreh = lambda q: np.array([-q[2], q[1], q[0]])                         # noqa: E731
        e = [dreh(q) for q in e]
        w = Weg.aus_ecken(e, d.r)
        a = [Draht("Draht", w, an0=_v(0, 0, 0))] + _radiale(4, 0.24 * m["_lam"], 0.0)
        return Geometrie(a, _v(0, 0, 0))
    seite = np.array([np.linalg.norm(b - a) for a, b in zip(e[:-1], e[1:])])
    s = float(np.clip(v["speise"], 3, 97)) / 100 * seite.sum()
    i = int(np.searchsorted(np.cumsum(seite), s))
    i = min(i, len(seite) - 1)
    s -= seite[:i].sum()
    rand = [min(0.4 * seite[i], g / 2 + d.r * (math.tan(math.radians(min(abs(w), 170)) / 2) if 0 <= k < len(v["biegungen"]) else 0) + 0.3)
            for k, w in ((i - 1, v["biegungen"][i - 1][0] if i > 0 else 0), (i, v["biegungen"][i][0] if i < len(v["biegungen"]) else 0))]
    s = min(max(s, rand[0]), seite[i] - rand[1])                              # die Lötstelle liegt immer auf einem geraden Stück
    ri = (e[i + 1] - e[i]) / seite[i]
    k = e[i] + s * ri
    zu = len(e) > 3 and np.linalg.norm(e[-1] - e[0]) < 0.02 * seite.sum()    # Ende trifft auf den Anfang: geschlossene Schleife
    if zu:
        w = Weg.aus_ecken([k + ri * g / 2, *e[i + 1:-1], e[0], *e[1:i + 1], k - ri * g / 2], d.r)
        return Geometrie([Draht("Schleife", w, an0=_v(*k), an1=_v(*k))], _v(*k))
    a = [Draht("Draht A", Weg.aus_ecken([k - ri * g / 2, *e[:i + 1][::-1]], d.r), an0=_v(*k)), Draht("Draht B", Weg.aus_ecken([k + ri * g / 2, *e[i + 1:]], d.r), an0=_v(*k))]
    return Geometrie(a, _v(*k))


DREH = Vorgabe("dreh", "Drehsinn", "R", auswahl=(("R", "rechts (RHCP)"), ("L", "links (LHCP)")), tip="Drehrichtung der Zirkularpolarisation. Sender und Empfänger müssen denselben Drehsinn haben.")

FORMEN = {f.key: f for f in (
    Form("dipol", "Dipol", "Dipol", "Zwei gleich lange Drähte, Speisung in der Mitte. Strahlt rundum quer zum Draht.", 50,
         (Vorgabe("winkel", "Öffnungswinkel", 180, 60, 180, "°", tip="180° = gestreckt, 120° = hängende V-Form mit etwa 50 Ω"), SPALT),
         lambda v: [Mass("l", "Gesamtlänge")], lambda lam, v, d: {"l": 0.475 * lam}, _dipol, dict(resonanz=1)),
    Form("faltdipol", "Faltdipol", "Faltdipol", "Langer, in sich geschlossener Draht. Breitbandig, etwa 280 Ω, passt über einen 4:1- oder 6:1-Balun an 50 Ω.", 300,
         (SPALT,), lambda v: [Mass("l", "Gesamtlänge"), Mass("h", "Höhe (Drahtmitte zu Drahtmitte)", frei=False)],
         lambda lam, v, d: {"l": 0.465 * lam, "h": max(0.025 * lam, 3 * (d.d + 2 * d.iso))}, _faltdipol, dict(resonanz=1)),
    Form("groundplane", "Groundplane", "Groundplane", "Senkrechter Viertelwellenstrahler über schrägen Radialen. Strahlt waagerecht rundum, Kabel geht nach unten weg.", 50,
         (Vorgabe("radiale", "Anzahl Radiale", 4, 2, 8), SPALT),
         lambda v: [Mass("l", "Strahler, Länge"), Mass("r", "Radial, Länge", frei=False), Mass("w", "Radiale, Winkel nach unten", "°", a=0.35, b=1.7)],
         lambda lam, v, d: {"l": 0.237 * lam, "r": 0.25 * lam, "w": 42}, _groundplane, dict(anpassung=1)),
    Form("yagi", "Yagi-Antenne", "Yagi", "Richtantenne aus Reflektor, Strahler und Direktoren. Mehr Elemente bündeln stärker.", 50,
         (Vorgabe("elemente", "Anzahl Elemente", 5, 2, 15), Vorgabe("strahler", "Strahler", "dipol", auswahl=(("dipol", "Dipol, 50 Ω"), ("falt", "Faltdipol, 200 Ω")),
                                                              tip="Der Faltdipol braucht einen 4:1-Balun (Umwegleitung)"),
          Vorgabe("auslegung", "Auslegung", "mitte", auswahl=(("mitte", "ausgewogen"), ("gewinn", "höchster Gewinn"), ("band", "breitbandig"))), SPALT),
         _yagi_masse, _yagi_start, _yagi, dict(anpassung=1, gewinn=1, rueck=1), band=0.12,
         hinweis="Gerechnet ist ein Tragrohr aus Kunststoff oder Holz. Gehen die Elemente leitend durch ein Metallrohr, müssen sie etwas länger werden."),
    Form("quad", "Quad-Antenne", "Quad", "Quadratische Drahtschleifen, eine Wellenlänge Umfang. Mehrere Elemente ergeben eine Richtantenne.", 50,
         (Vorgabe("elemente", "Anzahl Elemente", 2, 1, 5, tip="1 = einzelne Schleife mit etwa 125 Ω"), SPALT), _quad_masse, _quad_start, _quad,
         dict(anpassung=1, gewinn=0.5, rueck=0.6), band=0.15),
    Form("biquad", "Bi-Quad mit Reflektor", "Bi-Quad", "Doppelte Raute vor einem Blech, gebogen aus einem einzigen Draht. Beliebt für WLAN.", 50, (SPALT,),
         lambda v: [Mass("s", "Seitenlänge"), Mass("z", "Abstand zum Blech (Drahtmitte)", a=0.5, b=1.9), Mass("rb", "Reflektorblech, Breite", frei=False),
                    Mass("rh", "Reflektorblech, Höhe", frei=False)],
         lambda lam, v, d: {"s": 0.252 * lam, "z": 0.125 * lam, "rb": 1.0 * lam, "rh": 0.8 * lam}, _biquad, dict(anpassung=1)),
    Form("kleeblatt", "Cloverleaf-Antenne", "Cloverleaf", "Drei oder vier geneigte Drahtblätter. Strahlt zirkular rundum, üblich für Drohnen-Video.", 50,
         (Vorgabe("blaetter", "Blätter", 3, auswahl=((3, "3, Cloverleaf"), (4, "4, Skew-Planar")), tip="Üblich: 3 Blätter am Sender, 4 Blätter am Empfänger"), DREH, SPALT),
         lambda v: [Mass("r", "Speiche, Länge ab Mitte"), Mass("bogen", "Bogenwinkel eines Blatts", "°", a=0.75, b=1.2), Mass("neigung", "Neigung der Blätter", "°", a=0.6, b=1.3)],
         lambda lam, v, d: {"r": (0.275 if v["blaetter"] == 3 else 0.31) * lam, "bogen": 104 if v["blaetter"] == 3 else 82, "neigung": 36}, _kleeblatt,
         dict(anpassung=1, zirkular=0.5), True),
    Form("helix", "Helix-Antenne", "Helix", "Gewickelte Richtantenne mit Zirkularpolarisation. Strahlt längs der Achse.", 140,
         (Vorgabe("windungen", "Windungen", 6.0, 3, 20, stellen=1), DREH),
         lambda v: [Mass("d", "Wickeldurchmesser (Drahtmitte)", a=0.88, b=1.12), Mass("s", "Steigung je Windung", a=0.88, b=1.2), Mass("bein", "Anschlussbein", a=0.3, b=2.5),
                    Mass("rb", "Reflektorblech, Kante", frei=False)],
         lambda lam, v, d: {"d": 1.06 * lam / math.pi, "s": 0.235 * lam, "bein": 0.025 * lam, "rb": 0.8 * lam}, _helix, dict(gewinn=1, zirkular=1, anpassung=1), True, band=0.25),
    Form("wendel", "Verkürzte Wendelantenne", "Wendel kurz", "Viertelwellenstrahler, zur Feder gewickelt. Sehr kurz, dafür schmalbandig und niederohmig.", 50,
         (Vorgabe("d", "Wickeldurchmesser", 0.0, 0, 500, "mm", tip="Von Drahtmitte zu Drahtmitte. 0 = automatisch", stellen=1),
          Vorgabe("steigung", "Steigung je Windung", 0.0, 0, 200, "mm", tip="Abstand von Windung zu Windung. 0 = automatisch", stellen=1),
          Vorgabe("radiale", "Gegengewicht, Drähte", 4, 2, 8)),
         lambda v: [Mass("n", "Windungen", "", a=0.3, b=3), Mass("bein", "Anschlussbein", frei=False), Mass("r", "Gegengewicht, Drahtlänge", frei=False)], _wendel_start, _wendel,
         dict(resonanz=1), hinweis="Auf einem Funkmodul übernimmt die Massefläche der Platine das Gegengewicht. Ist sie kleiner als eine Viertelwelle, verschiebt sich die Frequenz: "
                                    "mit einer Windung mehr anfangen und kürzen."),
    Form("eigen", "Eigene Drahtform", "Eigene Form", "Draht frei aus Längen und Biegungen zusammensetzen.", 50,
         (Vorgabe("gegen", "Speisung", "draht", auswahl=(("draht", "im Draht"), ("radiale", "am Anfang, gegen 4 Radiale"))),
          Vorgabe("speise", "Lage der Speisung", 50, 3, 97, "%", tip="Stelle im Draht, vom Anfang aus gemessen"), Vorgabe("biegungen", "", ((90, 0), (90, 180))), SPALT),
         _eigen_masse, _eigen_start, _eigen, dict(resonanz=1, gemeinsam=True)),
)}


def vorgaben_start(key) -> dict:
    return {v.key: v.wert for v in FORMEN[key].vorgaben}


def rundung(lam) -> float:
    """Sinnvolle Maßgenauigkeit in mm."""
    return 0.1 if lam < 1500 else 0.5 if lam < 5000 else 1.0 if lam < 30000 else 5.0


__all__ = ["C_MM", "FORMEN", "Drahtdaten", "Form", "Mass", "Vorgabe", "rundung", "vorgaben_start"]

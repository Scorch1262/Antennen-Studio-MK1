"""Verlauf eines gebogenen Drahtes: gerade Stücke, Biegungen und Wendeln. Daraus entstehen Rechennetz, Biegeplan und 3D-Körper."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .drahtnetz import Drahtnetz, Leiter
from .modell import ModellFehler

GROESST = 1000                                                                # Abschnitte, darüber wird die Rechnung zu langsam


@dataclass
class Gerade:
    l: float                      # mm


@dataclass
class Bogen:
    r: float                      # Radius der Drahtmitte in mm
    winkel: float                 # Biegewinkel in Grad (0 = gerade)
    drehung: float = 0.0          # Draht vor dem Biegen um seine Achse drehen, in Grad, gegenüber der vorigen Biegung
    rund: bool = False            # großer Bogen, der über einen Dorn oder eine Schablone gerundet wird
    anschluss: bool = False       # in der Bogenmitte wird etwas angelötet: dort muss ein Rechenpunkt liegen

    @property
    def l(self) -> float:
        return self.r * math.radians(self.winkel)


def _einheit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _senkrecht(t):
    """Irgendeine Richtung quer zu t, bevorzugt waagerecht."""
    q = np.cross((0, 0, 1), t)
    return _einheit(q) if np.linalg.norm(q) > 1e-6 else np.array([1.0, 0, 0])


class Weg:
    """Draht als Folge aus geraden Stücken und Biegungen. Startet bei p in Richtung t, die erste Biegung geht nach n."""

    def __init__(self, p, t, n=None, stuecke=(), geschlossen=False):
        self.p, self.t = np.asarray(p, float), _einheit(t)
        n = _senkrecht(self.t) if n is None else np.asarray(n, float)
        self.n = _einheit(n - (n @ self.t) * self.t)
        self.stuecke = [s for s in stuecke if s.l > 1e-6]
        self.geschlossen = geschlossen

    @staticmethod
    def aus_ecken(ecken, radius, geschlossen=False, anschluss=None) -> "Weg":
        """Streckenzug mit gerundeten Ecken. radius: Biegeradius der Drahtmitte; wird kleiner, wenn eine Seite zu kurz ist.
        anschluss: Nummer der Ecke (ab 1), an der das Kabel angelötet wird."""
        e = [np.asarray(q, float) for q in ecken]
        e = [e[0]] + [b for a, b in zip(e[:-1], e[1:]) if np.linalg.norm(b - a) > 1e-6]
        seite = [np.linalg.norm(b - a) for a, b in zip(e[:-1], e[1:])]
        ri = [(b - a) / l for a, b, l in zip(e[:-1], e[1:], seite)]
        w = [math.acos(max(-1.0, min(1.0, float(a @ b)))) for a, b in zip(ri[:-1], ri[1:])]
        kurz = []
        for i, v in enumerate(w):                                             # von jeder Seite darf eine Ecke höchstens ihren Anteil verbrauchen
            frei = min(seite[i] * (0.49 if i else 0.95), seite[i + 1] * (0.49 if i + 1 < len(w) else 0.95))
            tan = math.tan(min(v, math.radians(178)) / 2)
            kurz.append(0.0 if v < 1e-4 else min(radius * tan, frei))
        stuecke, t, n, erstes = [], ri[0], None, None
        for i, l in enumerate(seite):
            vor = kurz[i - 1] if i else 0.0
            nach = kurz[i] if i < len(w) else 0.0
            stuecke.append(Gerade(l - vor - nach))
            if i < len(w) and w[i] >= 1e-4:
                m = _einheit(ri[i + 1] - (ri[i + 1] @ ri[i]) * ri[i])
                if n is None:
                    erstes, dreh = m, 0.0
                else:
                    dreh = math.degrees(math.atan2(np.cross(ri[i], n) @ m, n @ m))
                stuecke.append(Bogen(kurz[i] / math.tan(w[i] / 2), math.degrees(w[i]), 0.0 if abs(dreh) < 0.01 else dreh, anschluss=anschluss == i + 1))
                n = -math.sin(w[i]) * ri[i] + math.cos(w[i]) * m
        zus = []                                                              # gerade Stücke ohne Biegung dazwischen zusammenfassen
        for s in stuecke:
            if zus and isinstance(s, Gerade) and isinstance(zus[-1], Gerade):
                zus[-1] = Gerade(zus[-1].l + s.l)
            else:
                zus.append(s)
        return Weg(e[0], t, erstes, zus, geschlossen)

    @property
    def laenge(self) -> float:
        return sum(s.l for s in self.stuecke)

    def abschnitte(self):
        """Lage jedes Stücks im Raum: (Stück, Anfangspunkt, Richtung, Biegerichtung)."""
        p, t, n = self.p.copy(), self.t.copy(), self.n.copy()
        for s in self.stuecke:
            if isinstance(s, Gerade):
                yield s, p.copy(), t.copy(), n.copy()
                p = p + s.l * t
            else:
                d = math.radians(s.drehung)
                n = math.cos(d) * n + math.sin(d) * np.cross(t, n)
                yield s, p.copy(), t.copy(), n.copy()
                w = math.radians(s.winkel)
                p = p + s.r * (math.sin(w) * t + (1 - math.cos(w)) * n)
                t, n = math.cos(w) * t + math.sin(w) * n, -math.sin(w) * t + math.cos(w) * n

    def punkte(self, h, kleinst=0.0, winkel=15.0) -> np.ndarray:
        """Stützpunkte im Abstand von höchstens h mm; Bögen höchstens alle `winkel` Grad, aber nicht kürzer als `kleinst`."""
        aus = []
        for s, p, t, n in self.abschnitte():
            m = max(1, math.ceil(s.l / h - 1e-9))
            if isinstance(s, Gerade):
                u = np.arange(m) / m
                aus.append(p + (u * s.l)[:, None] * t)
            else:
                m = max(m, math.ceil(s.winkel / (winkel if s.rund else 2 * winkel) - 1e-9))
                if kleinst > 0 and not s.rund:
                    m = max(1, min(m, int(s.l / kleinst)))
                if m % 2 and (s.anschluss or s.winkel > 45 and s.l / (m + 1) > kleinst):
                    m += 1                                                    # Punkt in der Bogenmitte
                w = np.arange(m) / m * math.radians(s.winkel)
                aus.append(p + s.r * (np.sin(w)[:, None] * t + (1 - np.cos(w))[:, None] * n))
        aus.append(self.ende()[None])
        q = np.concatenate(aus)
        if self.geschlossen:
            q[-1] = q[0]
        return q

    def ende(self) -> np.ndarray:
        p = self.p
        for s, p0, t, n in self.abschnitte():
            w = 0 if isinstance(s, Gerade) else math.radians(s.winkel)
            p = p0 + s.l * t if isinstance(s, Gerade) else p0 + s.r * (math.sin(w) * t + (1 - math.cos(w)) * n)
        return p

    @property
    def eben(self) -> bool:
        return all(abs(math.sin(math.radians(s.drehung))) < 0.003 for s in self.stuecke if isinstance(s, Bogen))

    def flach(self, h) -> np.ndarray:
        """Draht in der Zeichenebene (x, y): ebene Drähte unverzerrt, räumliche als Ansicht auf ihre Hauptebene."""
        q = self.punkte(h, winkel=4) - self.p
        if self.eben:
            return np.stack([q @ self.t, q @ np.asarray(self.n)], 1)
        q = q - q.mean(0)
        _, _, v = np.linalg.svd(q, full_matrices=False)
        return q @ v[:2].T


class Wendel(Weg):
    """Gewickelter Draht um die z-Achse, unten mit einem geraden Anschlussbein."""

    def __init__(self, d, steigung, windungen, bein=0.0, links=False, z0=0.0):
        self.d, self.steigung, self.windungen, self.bein, self.links, self.z0 = d, steigung, windungen, bein, links, z0
        self.geschlossen = False
        self.p, self.t = np.array([d / 2, 0, z0]), np.array([0, 0, 1.0])
        self.stuecke = [Gerade(bein), Gerade(self.wickellaenge)]

    @property
    def wickellaenge(self) -> float:
        return self.windungen * math.hypot(math.pi * self.d, self.steigung)

    @property
    def steigungswinkel(self) -> float:
        return math.degrees(math.atan2(self.steigung, math.pi * self.d))

    @property
    def laenge(self) -> float:
        return self.bein + self.wickellaenge

    @property
    def eben(self) -> bool:
        return False

    def bei(self, w) -> np.ndarray:
        """Punkte zum Wickelwinkel w in rad."""
        s = -1 if self.links else 1
        return np.stack([self.d / 2 * np.cos(w), s * self.d / 2 * np.sin(w), self.z0 + self.bein + self.steigung * w / (2 * math.pi)], -1)

    def punkte(self, h, kleinst=0.0, winkel=20.0) -> np.ndarray:
        je = 360 / winkel if self.windungen < 40 else 9
        n = max(2, math.ceil(self.wickellaenge / h), math.ceil(self.windungen * je))
        if kleinst > 0:
            n = max(2, min(n, int(self.wickellaenge / kleinst)))
        q = self.bei(np.linspace(0, 2 * math.pi * self.windungen, n + 1))
        if self.bein > 1e-6:
            m = max(1, math.ceil(self.bein / h))
            q = np.concatenate([self.p + np.linspace(0, 1, m + 1)[:-1, None] * np.array([0, 0, self.bein]), q])
        return q

    def ende(self):
        return self.bei(np.array([2 * math.pi * self.windungen]))[0]

    def flach(self, h):
        q = self.punkte(h, winkel=8)
        return np.stack([q[:, 0], q[:, 2]], 1)


@dataclass
class Draht:
    """Ein Drahtstück an seinem Platz. an0, an1: Knoten, an dem das Ende angelötet ist (sonst liegt es frei)."""
    name: str
    weg: Weg
    an0: tuple | None = None
    an1: tuple | None = None


@dataclass
class Blech:
    """Ebenes Reflektorblech, waagerecht in der Höhe z, Mitte auf der z-Achse."""
    name: str
    b: float
    h: float
    z: float
    teilung: float                # Maschenweite des Rechengitters in mm
    grob: int = 1                 # beim Abstimmen so viel gröber


@dataclass
class Geometrie:
    draehte: list
    speise: tuple                 # Ort der Einspeisung in mm
    bleche: list = field(default_factory=list)
    bruecke: tuple | None = None  # (Punkt a, Punkt b): Lücke, in der die Quelle liegt; ohne Angabe liegt sie am Knoten
    reihe: int = 0                # Nummer des Drahtes, zu dem die Quelle in Reihe liegt

    def netz(self, h, leiter: Leiter, grob=False) -> Drahtnetz:
        """Rechennetz mit Abschnitten von höchstens h mm."""
        n = Drahtnetz()
        kl = 2.2 * leiter.radius * 1000                                       # kürzer als der Drahtradius darf kein Abschnitt werden, sonst gilt die Näherung für dünne Drähte nicht
        h = max(h, kl)
        if sum(q.weg.laenge / max(h, kl) + (8 * q.weg.windungen if isinstance(q.weg, Wendel) else 0) for q in self.draehte) > GROESST:
            raise ModellFehler("Die Antenne ist zum Rechnen zu groß: zu viel Draht oder zu viele Windungen für diese Frequenz.")
        erster = []
        for q in self.draehte:
            p = q.weg.punkte(h, kl)
            if q.an0 is not None:
                p[0] = q.an0
            if q.an1 is not None:
                p[-1] = q.an1
            erster.append(n.zug(p, leiter))
        n.drahtabschnitte = erster
        for b in self.bleche:
            te = b.teilung * (b.grob if grob else 1)
            gl = Leiter(te / math.pi, leiter.sigma)                           # Drahtumfang gleich Maschenweite: wirkt wie geschlossenes Blech
            i, j = max(1, round(b.b / 2 / te)), max(1, round(b.h / 2 / te))
            for a in range(-i, i + 1):
                n.zug([(a * te, c * te, b.z) for c in range(-j, j + 1)], gl)
            for c in range(-j, j + 1):
                n.zug([(a * te, c * te, b.z) for a in range(-i, i + 1)], gl)
        if self.bruecke is not None:
            vorher = len(n.punkte)
            k = n.zug(self.bruecke, leiter)
            if len(n.punkte) != vorher:                                       # beide Enden müssen auf vorhandenen Drähten liegen
                raise ModellFehler("Die Speisung hat keinen Kontakt zum Draht. Bitte einen kleineren Biegeradius oder dünneren Draht wählen.")
            n.speise(self.bruecke[0], k[0])
        else:
            nr = erster[self.reihe]
            k = n.knoten(self.speise)
            n.speise(self.speise, next(i for i in nr if k in n.abschnitte[i][:2]))
        return n.fertig()

    @property
    def grenzen(self):
        q = [d.weg.punkte(1e9, winkel=10) for d in self.draehte]
        q += [np.array([[-b.b / 2, -b.h / 2, b.z], [b.b / 2, b.h / 2, b.z]]) for b in self.bleche]
        q = np.concatenate(q)
        return q.min(0), q.max(0)

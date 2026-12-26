"""Beschreibung einer Platine: Umriss, Kupferlagen, Durchkontaktierungen, Speisung. Alle Maße in Millimetern."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from .material import MATERIALIEN, Material


class ModellFehler(Exception):
    """Fehler, dessen Text dem Nutzer gezeigt wird."""


@dataclass
class Lage:
    name: str
    z: float                      # Höhe der Kupferlage über der Unterseite der Platine
    form: MultiPolygon


@dataclass
class Via:
    x: float
    y: float
    d: float
    z0: float
    z1: float
    stift: bool = False           # Bohrung für einen bedrahteten Anschluss, keine reine Durchkontaktierung


@dataclass
class Speisung:
    """Anschlusspunkte von Signal (p) und Masse (n). Gleiche x/y: senkrecht zwischen zwei Lagen, sonst über einen Spalt."""
    p: tuple[float, float, float]
    n: tuple[float, float, float]
    breite: float = 1.0
    z0: float = 50.0

    @property
    def senkrecht(self) -> bool:
        return abs(self.p[2] - self.n[2]) > 1e-6


@dataclass
class Metallteil:
    """Räumliches Metallteil (Schirmblech, Drahtantenne …) als geschlossenes Dreiecksnetz."""
    name: str
    dreiecke: np.ndarray          # (n, 3, 3)


@dataclass
class Modell:
    platte: Polygon
    dicke: float = 1.6
    material: Material = MATERIALIEN[0]
    kupfer_um: float = 35.0
    lagen: list[Lage] = field(default_factory=list)
    vias: list[Via] = field(default_factory=list)
    speisung: Speisung | None = None
    metall: list[Metallteil] = field(default_factory=list)
    name: str = ""
    buchse: object | None = None  # anschluss.Eingebaut: Lötflächen, Bestückungsdruck und Körper des Anschlusses

    def lage(self, name) -> Lage | None:
        return next((q for q in self.lagen if q.name == name), None)

    @property
    def grenzen(self):
        x0, y0, x1, y1 = self.platte.bounds
        z0, z1 = 0.0, self.dicke
        for q in self.lagen:
            if not q.form.is_empty:
                a = q.form.bounds
                x0, y0, x1, y1 = min(x0, a[0]), min(y0, a[1]), max(x1, a[2]), max(y1, a[3])
                z0, z1 = min(z0, q.z), max(z1, q.z)
        for m in self.metall:
            p = m.dreiecke.reshape(-1, 3)
            a, b = p.min(0), p.max(0)
            x0, y0, z0 = min(x0, a[0]), min(y0, a[1]), min(z0, a[2])
            x1, y1, z1 = max(x1, b[0]), max(y1, b[1]), max(z1, b[2])
        return (float(x0), float(y0), float(z0)), (float(x1), float(y1), float(z1))


def viele(form) -> MultiPolygon:
    """Beliebige Flächenform als MultiPolygon, ohne Linien und Krümel."""
    if form is None or form.is_empty:
        return MultiPolygon()
    if isinstance(form, Polygon):
        return MultiPolygon([form])
    if isinstance(form, MultiPolygon):
        return form
    teile = [g for g in getattr(form, "geoms", []) if isinstance(g, (Polygon, MultiPolygon)) and g.area > 1e-6]
    return viele(unary_union(teile)) if teile else MultiPolygon()


def rechteck(x0, y0, x1, y1) -> Polygon:
    return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

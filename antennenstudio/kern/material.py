"""Platinenmaterialien und Kupfer.

Permittivität (εr) und Verlustfaktor (tan δ) sind Richtwerte für den unteren GHz-Bereich. Bei Rogers steht der vom
Hersteller für den Schaltungsentwurf genannte Wert („Design Dk“), nicht der Prozesswert.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .feld import MU0

SIGMA_CU = 5.8e7           # S/m, blankes Kupfer
RAUHEIT = 1.25             # Zuschlag auf den Oberflächenwiderstand für die raue Folie


@dataclass(frozen=True)
class Material:
    name: str
    er: float
    tand: float
    hinweis: str = ""
    metallkern: bool = False          # Alu- oder Kupferträger unter einer dünnen Isolierschicht
    isolierung: float = 0.1           # mm, nur mit Metallkern
    dicke: float = 1.6                # mm, übliche Dicke

    def mit(self, **k) -> "Material":
        return replace(self, **k)


MATERIALIEN = [
    Material("FR4 (Standard)", 4.4, 0.020, "Üblich bis etwa 3 GHz. εr schwankt je nach Hersteller zwischen 4,2 und 4,7."),
    Material("FR4 High-Tg (IS410, 370HR)", 4.2, 0.018, "Wie FR4, etwas gleichmäßiger."),
    Material("Rogers RO4003C", 3.55, 0.0021, "Verlustarm, wie FR4 verarbeitbar.", dicke=1.524),
    Material("Rogers RO4350B", 3.66, 0.0031, "Verlustarm, wie FR4 verarbeitbar.", dicke=1.524),
    Material("Rogers RT/duroid 5880 (PTFE)", 2.20, 0.0009, "Sehr verlustarm, große Antennen mit hohem Wirkungsgrad.", dicke=1.575),
    Material("Rogers RO3010 (Keramik-PTFE)", 11.2, 0.0022, "Hohe Permittivität, kleine Antennen.", dicke=1.28),
    Material("PTFE (Teflon) mit Glasgewebe", 2.55, 0.0018, "Verlustarm, weich.", dicke=1.6),
    Material("CEM-1", 4.5, 0.028, "Günstiges Hartpapier-Verbundmaterial, höhere Verluste."),
    Material("Polyimid (Flex)", 3.4, 0.006, "Flexible Leiterplatte.", dicke=0.1),
    Material("Keramik Al2O3 96 %", 9.4, 0.0004, "Dickschicht-Keramik.", dicke=0.635),
    Material("Aluminiumkern (IMS)", 4.5, 0.020, "Metall direkt unter dem Kupfer: für Antennen ungeeignet, nur für Kühlung.", True, 0.1, 1.5),
    Material("Kupferkern (IMS)", 4.5, 0.020, "Metall direkt unter dem Kupfer: für Antennen ungeeignet, nur für Kühlung.", True, 0.1, 1.5),
    Material("Luft / kein Träger", 1.0, 0.0, "Freistehende Leiter, zum Vergleich."),
]

KUPFER = [(9, "9 µm (¼ oz)"), (18, "18 µm (½ oz)"), (35, "35 µm (1 oz)"), (70, "70 µm (2 oz)"), (105, "105 µm (3 oz)"), (140, "140 µm (4 oz)")]


def nach_name(name: str) -> Material:
    return next((m for m in MATERIALIEN if m.name == name), MATERIALIEN[0])


def eindringtiefe(f: float) -> float:
    """Skin-Tiefe in Kupfer in µm."""
    return 1e6 / math.sqrt(math.pi * f * MU0 * SIGMA_CU)


def blechwiderstand(f: float, dicke_um: float, beidseitig: bool) -> float:
    """Wirkwiderstand einer Kupferfläche in Ohm je Quadrat.

    Fließt der Strom auf beiden Seiten (Leiter ohne Fläche darunter), halbiert sich der Wert gegenüber dem
    Strom auf nur einer Seite (Leiter über einer Massefläche).
    """
    import cmath
    d = eindringtiefe(f) * 1e-6
    t = max(dicke_um, 0.5) * 1e-6
    zs = (1 + 1j) / (SIGMA_CU * d)
    if beidseitig:
        r = (zs / 2 / cmath.tanh((1 + 1j) * t / (2 * d))).real
    else:
        r = (zs / cmath.tanh((1 + 1j) * t / d)).real
    return r * (RAUHEIT if d < t else 1.0)


def eps_effektiv(er: float, w: float, h: float) -> float:
    """Wirksame Permittivität einer Mikrostreifenleitung (Hammerstad)."""
    u = w / h
    f = 1 / math.sqrt(1 + 12 / u) + (0.04 * (1 - u) ** 2 if u < 1 else 0)
    return (er + 1) / 2 + (er - 1) / 2 * f


def streifen_z0(er: float, w: float, h: float) -> float:
    """Wellenwiderstand einer Mikrostreifenleitung (Hammerstad)."""
    u, e = w / h, eps_effektiv(er, w, h)
    if u <= 1:
        return 60 / math.sqrt(e) * math.log(8 / u + u / 4)
    return 120 * math.pi / math.sqrt(e) / (u + 1.393 + 0.667 * math.log(u + 1.444))


def streifen_breite(er: float, h: float, z0: float = 50.0) -> float:
    """Breite einer Mikrostreifenleitung mit dem Wellenwiderstand z0 in mm (h in mm)."""
    a, b = 0.01 * h, 40 * h
    for _ in range(60):
        m = math.sqrt(a * b)
        a, b = (m, b) if streifen_z0(er, m, h) > z0 else (a, m)
    return math.sqrt(a * b)

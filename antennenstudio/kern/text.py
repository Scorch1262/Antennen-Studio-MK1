"""Zahlen und Einheiten in deutscher Schreibweise."""
from __future__ import annotations

import math


def z(v, stellen=1) -> str:
    """Zahl mit Komma, echtem Minus und schmalem Tausendertrenner."""
    if v is None or not math.isfinite(v):
        return "–"
    t = f"{abs(v):,.{stellen}f}".replace(",", "\u202f").replace(".", ",")
    null = float(f"{abs(v):.{stellen}f}") == 0
    return ("−" if v < 0 and not null else "") + t


def frequenz(f, stellen=None) -> str:
    """Hz als MHz oder GHz."""
    if f >= 0.9995e9:
        return z(f / 1e9, 3 if stellen is None else stellen) + " GHz"
    return z(f / 1e6, 1 if stellen is None else stellen) + " MHz"


def bandbreite(b) -> str:
    return z(b / 1e6, 0 if b >= 1e7 else 1) + " MHz" if b < 1e9 else z(b / 1e9, 2) + " GHz"


def mm(v) -> str:
    return z(v, 2 if v < 10 else 1) + " mm"


def mass(v) -> str:
    """Einzelmaß oder Breite × Höhe."""
    if isinstance(v, tuple):
        return f"{z(v[0], 1)} × {z(v[1], 1)} mm"
    return mm(v)


def prozent(v, stellen=0) -> str:
    return z(100 * v, stellen) + " %"

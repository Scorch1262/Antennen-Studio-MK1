"""Bewertet ein Rechenergebnis in verständlichen Sätzen und schlägt bei Bedarf ein Anpassnetzwerk vor."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .material import eindringtiefe
from .text import bandbreite, frequenz, prozent, z

GUT, ACHTUNG, KRITISCH, INFO = "gut", "achtung", "kritisch", "info"

# Funkbänder (Name, von, bis) in Hz
BAENDER = [
    ("ISM 433", 433.05e6, 434.79e6), ("SRD 868", 863e6, 870e6), ("ISM 915", 902e6, 928e6), ("GPS/Galileo L1", 1573.4e6, 1577.4e6),
    ("DECT", 1880e6, 1900e6), ("WLAN/Bluetooth 2,4 GHz", 2400e6, 2483.5e6), ("WLAN 5 GHz", 5150e6, 5850e6), ("UWB Kanal 5", 6240e6, 6739e6),
    ("UWB Kanal 9", 7737e6, 8237e6),
]


@dataclass
class Punkt:
    stand: str
    titel: str
    wert: str
    text: str


def band_zu(f):
    return next((b for b in BAENDER if b[1] * 0.995 <= f <= b[2] * 1.005), None)


def anpassnetz(zl: complex, f: float, z0=50.0) -> list[tuple[str, str]]:
    """Zwei Bauteile zwischen 50-Ohm-Leitung und Antenne (L-Glied). Liefert Lösungen als (Bauteil an der Antenne, Bauteil zur Leitung)."""
    w = 2 * math.pi * f
    r, x = max(zl.real, 0.1), zl.imag

    def reihe(xs):
        return f"{z(xs / w * 1e9, 1)} nH in Reihe" if xs > 0 else f"{z(-1 / (w * xs) * 1e12, 1)} pF in Reihe"

    def quer(b):
        return f"{z(b / w * 1e12, 1)} pF nach Masse" if b > 0 else f"{z(-1 / (w * b) * 1e9, 1)} nH nach Masse"

    aus = []
    if r < z0:                                                      # Reihenbauteil an der Antenne, Querbauteil zur Leitung
        q = math.sqrt(r * (z0 - r))
        for s in (1, -1):
            xs = s * q - x
            b = s * q / (r * r + q * q)
            if abs(xs) > 0.3:
                aus.append((reihe(xs), quer(b)))
            else:
                aus.append(("direkt verbunden", quer(b)))
    y = 1 / complex(r, x)
    if y.real < 1 / z0:                                             # Querbauteil an der Antenne, Reihenbauteil zur Leitung
        q = math.sqrt(y.real * (1 / z0 - y.real))
        for s in (1, -1):
            b = s * q - y.imag
            zz = 1 / complex(y.real, s * q)
            if abs(b) > 1e-5:
                aus.append((quer(b), reihe(-zz.imag)))
            else:
                aus.append(("direkt verbunden", reihe(-zz.imag)))
    # brauchbare Bauteilwerte und Tiefpassform zuerst
    def wert(p):
        s = 0
        for t in p:
            if t[0].isdigit():
                v = float(t.split()[0].replace(",", ".").replace("\u202f", ""))
                g = (0.6, 60) if "nH" in t else (0.4, 60)
                s += 0 if g[0] <= v <= g[1] else 5
        return s + (0 if any("nH in Reihe" in t for t in p) and any("pF nach" in t for t in p) else 1)
    return sorted(aus, key=wert)


def bewerte(e, modell, ziel_f=None, passt=None, hinweise=()) -> list[Punkt]:
    """e: Ergebnis, ziel_f: Wunschfrequenz (nur im Entwurf), passt: Übereinstimmung mit der gewünschten Abstrahlung 0..1."""
    aus = []
    r = e.ideal if ziel_f is None else _nahe(e, ziel_f)
    f = r.f
    if ziel_f is not None:
        a = f / ziel_f - 1
        s = float(np.interp(ziel_f, e.f, e.s11_db))
        ok = s < -10
        aus.append(Punkt(GUT if ok else ACHTUNG if s < -6 else KRITISCH, "Wunschfrequenz getroffen" if ok else "Wunschfrequenz noch nicht getroffen",
                         frequenz(ziel_f), f"Die Antenne schwingt bei {frequenz(f)} ({z(a * 100, 1)} % Abweichung). "
                         f"Bei der Wunschfrequenz werden {prozent(1 - 10 ** (s / 10))} der Leistung aufgenommen (S11 {z(s, 1)} dB)."))
    b = band_zu(ziel_f or f)
    if b:
        q = (e.f >= b[1]) & (e.f <= b[2])
        s = float(e.s11_db[q].max()) if q.any() else float(np.interp((b[1] + b[2]) / 2, e.f, e.s11_db))
        aus.append(Punkt(GUT if s < -10 else ACHTUNG if s < -6 else KRITISCH, f"Band {b[0]}", f"S11 höchstens {z(s, 1)} dB",
                         f"Im ganzen Band von {z(b[1] / 1e6, 0)} bis {z(b[2] / 1e6, 0)} MHz " + ("ist die Anpassung gut." if s < -10 else
                         "ist die Anpassung brauchbar, am Bandrand geht etwas Reichweite verloren." if s < -6 else "reicht die Bandbreite nicht aus.")))
    zl = e.z_bei(ziel_f or f)
    s = float(np.interp(ziel_f or f, e.f, e.s11_db))
    if s > -10:
        n = anpassnetz(zl, ziel_f or f, e.z0)
        t = f"Eingangswiderstand {z(zl.real, 0)} {'+' if zl.imag >= 0 else '−'} j{z(abs(zl.imag), 0)} Ω statt {z(e.z0, 0)} Ω."
        if n:
            t += f" Zwei Bauteile gleichen das aus: an der Antenne {n[0][0]}, zur Leitung hin {n[0][1]}."
        aus.append(Punkt(ACHTUNG if s < -4 else KRITISCH, "Anpassung verbessern", f"S11 {z(s, 1)} dB", t))
    m = e.muster[e.bei(ziel_f or f)]
    eta = m.wirkungsgrad
    ma = modell.material
    if ma.metallkern:
        t = "Der Metallkern liegt direkt unter dem Kupfer und schließt das Feld fast kurz. Für die Antenne ein Trägermaterial ohne Metallkern nehmen."
    elif eta < 0.6 and ma.tand >= 0.01 and modell.lage("Kupfer unten") is not None:
        t = f"Der größte Teil der Verluste entsteht im Träger. Mit {ma.name.split(' (')[0]} geht das kaum besser, ein verlustarmes Material wie RO4350B hebt den Wert deutlich."
    elif eta < 0.6:
        t = "Die Antenne ist klein gegenüber der Wellenlänge, dadurch steigen die Verluste in Kupfer und Träger."
    else:
        t = f"Von der aufgenommenen Leistung werden {prozent(eta)} abgestrahlt, der Rest wird im Kupfer und im Träger zu Wärme."
    aus.append(Punkt(GUT if eta >= 0.65 else ACHTUNG if eta >= 0.35 else KRITISCH, "Wirkungsgrad", prozent(eta), t))
    if passt is not None:
        aus.append(Punkt(GUT if passt > 0.9 else ACHTUNG if passt > 0.8 else KRITISCH, "Abstrahlung wie gewünscht", prozent(passt),
                         f"Übereinstimmung des Richtdiagramms mit der gewünschten Form. Stärkste Richtung: {richtung_text(m)}."))
    d = eindringtiefe(f)
    t = modell.kupfer_um
    aus.append(Punkt(GUT if t > 3 * d else ACHTUNG, "Kupferdicke", f"{z(t, 0)} µm",
                     f"Bei {frequenz(f)} fließt der Strom nur in den äußeren {z(d, 1)} µm. " + ("Dickeres Kupfer bringt der Antenne nichts." if t > 5 * d else
                     "Etwas dickeres Kupfer senkt die Verluste.")))
    for h in hinweise:
        aus.append(Punkt(INFO, "Hinweis", "", h))
    if not e.vollstaendig:
        aus.append(Punkt(ACHTUNG, "Rechnung vorzeitig beendet", f"{z(e.abfall_db, 0)} dB", "Das Feld war noch nicht ganz abgeklungen. Schmale Resonanzen können ungenau sein."))
    return aus


def _nahe(e, f):
    from .abstimmen import resonanz_nahe
    return resonanz_nahe(e, f)


def richtung_text(m) -> str:
    t, p = m.hauptrichtung
    if t <= 25:
        return "senkrecht nach oben (Bestückungsseite)"
    if t >= 155:
        return "senkrecht nach unten (Rückseite)"
    lage = "in der Plattenebene" if 70 <= t <= 110 else "schräg nach oben" if t < 70 else "schräg nach unten"
    return f"{lage}, {z(p, 0)}° gegen die x-Achse"


__all__ = ["BAENDER", "Punkt", "anpassnetz", "bandbreite", "bewerte", "richtung_text"]

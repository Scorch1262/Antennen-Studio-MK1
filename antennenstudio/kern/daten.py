"""Ergebnisse als CSV und Touchstone, Entwürfe als Projektdatei."""
from __future__ import annotations

import json

import numpy as np
from shapely.geometry import mapping, shape

from .. import APP_NAME, __version__
from .entwurf import Regler, Ziel
from .material import Material
from .modell import ModellFehler

ENDUNG = ".antenne"


def schreibe_csv(e, pfad):
    """Frequenzgang mit Semikolon und Dezimalkomma, wie deutsches Excel ihn direkt öffnet."""
    zi = e.zin
    d = np.interp(e.f, e.f_rad, [m.d_max for m in e.muster])
    g = 10 * np.log10(np.maximum(d * e.eta_fein, 1e-9))
    spalten = [("Frequenz [MHz]", e.f / 1e6, 3), ("S11 [dB]", e.s11_db, 2), ("SWR", e.vswr, 2), ("R [Ohm]", zi.real, 1), ("X [Ohm]", zi.imag, 1),
               ("abgestrahlt [%]", 100 * e.abgestrahlt, 1), ("Wirkungsgrad [%]", 100 * e.eta_fein, 1), ("Gewinn [dBi]", g, 2),
               ("Empfang bei 1 V/m [dBm]", e.empfangen_dbm(), 1)]
    with open(pfad, "w", encoding="utf-8-sig", newline="") as f:
        f.write(";".join(n for n, *_ in spalten) + "\r\n")
        for i in range(len(e.f)):
            f.write(";".join(f"{v[i]:.{s}f}".replace(".", ",") for _, v, s in spalten) + "\r\n")


def schreibe_s1p(e, pfad):
    """Touchstone-Datei für Schaltungssimulatoren und VNA-Programme."""
    with open(pfad, "w", encoding="ascii", newline="\n") as f:
        f.write(f"! {APP_NAME} {__version__}\n# Hz S RI R {e.z0:g}\n")
        for a, s in zip(e.f, e.s11):
            f.write(f"{a:.0f} {s.real:.6f} {s.imag:.6f}\n")


def speichere_projekt(pfad, ziel: Ziel, regler: Regler):
    m = ziel.material
    d = {"programm": APP_NAME, "version": __version__, "frequenz_hz": ziel.f, "wunsch": ziel.wunsch, "richtung": ziel.richtung, "buendelung": ziel.buendelung,
         "material": {"name": m.name, "er": m.er, "tand": m.tand, "metallkern": m.metallkern, "isolierung": m.isolierung}, "dicke": ziel.dicke,
         "kupfer_um": ziel.kupfer_um, "z0": ziel.z0, "platte": mapping(ziel.platte), "regler": [regler.laenge, regler.koppel, regler.falten]}
    with open(pfad, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def lade_projekt(pfad) -> tuple[Ziel, Regler]:
    try:
        with open(pfad, encoding="utf-8") as f:
            d = json.load(f)
        m = d["material"]
        p = shape(d["platte"])
        if p.geom_type != "Polygon" or not p.is_valid:
            raise ValueError("Umriss")
        z = Ziel(float(d["frequenz_hz"]), p, d["wunsch"], d["richtung"], int(d["buendelung"]),
                 Material(m["name"], float(m["er"]), float(m["tand"]), "", bool(m["metallkern"]), float(m["isolierung"]), float(d["dicke"])),
                 float(d["dicke"]), float(d["kupfer_um"]), float(d["z0"]))
        r = d["regler"]
        return z, Regler(float(r[0]), float(r[1]), None if r[2] is None else int(r[2]))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
        raise ModellFehler(f"Die Datei ist keine gültige Entwurfsdatei ({e}).") from None

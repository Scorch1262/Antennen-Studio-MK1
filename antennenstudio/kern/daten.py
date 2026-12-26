"""Ergebnisse als CSV und Touchstone, Entwürfe als Projektdatei."""
from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
from shapely.geometry import mapping, shape

from .. import APP_NAME, __version__
from .anschluss import ARTEN, KANTEN, Anschluss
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
         "kupfer_um": ziel.kupfer_um, "z0": ziel.z0, "anschluss": asdict(ziel.anschluss), "platte": mapping(ziel.platte), "regler": [regler.laenge, regler.koppel, regler.falten]}
    with open(pfad, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def speichere_draht(pfad, ziel, masse: dict, von_hand: bool):
    d = {"programm": APP_NAME, "version": __version__, "art": "draht", "frequenz_hz": ziel.f, "form": ziel.form, "vorgaben": ziel.vorgaben, "masse": masse, "von_hand": von_hand,
         "draht": {"durchmesser": ziel.d, "biegeradius": ziel.biegeradius, "material": ziel.material, "isolierung": ziel.iso, "isolierdicke": ziel.iso_dicke}, "z0": ziel.z0}
    with open(pfad, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def lade_draht(pfad):
    """Drahtantenne aus einer Entwurfsdatei: (Ziel, Maße, von Hand) oder None, wenn die Datei einen Platinenentwurf enthält."""
    from .drahtentwurf import DRAHTMATERIAL, FORMEN, ISOLIERUNG, Drahtziel, entwirf
    try:
        with open(pfad, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("art") != "draht":
            return None
        form, v, w = d["form"], dict(d["vorgaben"]), d["draht"]
        if form not in FORMEN or w["material"] not in [q[0] for q in DRAHTMATERIAL] or w["isolierung"] not in [q[0] for q in ISOLIERUNG]:
            raise ValueError("unbekannte Bauform oder unbekanntes Material")
        if "biegungen" in v:
            v["biegungen"] = tuple((float(a), float(b)) for a, b in v["biegungen"])
        z = Drahtziel(float(d["frequenz_hz"]), form, v, float(w["durchmesser"]), float(w["biegeradius"]), w["material"], w["isolierung"], float(w["isolierdicke"]), float(d["z0"]))
        m = {k: float(x) for k, x in d["masse"].items()}
        entwirf(z, m)
        return z, m, bool(d["von_hand"])
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
        raise ModellFehler(f"Die Datei ist keine gültige Entwurfsdatei ({e}).") from None


def _anschluss(d) -> Anschluss:
    if not d:                                                                # Entwurf aus einer Version vor 1.2
        return Anschluss()
    if d["art"] not in ARTEN or d["variante"] not in KANTEN:
        raise ValueError("unbekannter Anschluss")
    return Anschluss(d["art"], d["variante"], None if d["ort"] is None else (float(d["ort"][0]), float(d["ort"][1])),
                     None if d["drehung"] is None else float(d["drehung"]), *(float(d[k]) for k in ("breite", "laenge", "raster", "bohrung")))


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
                 float(d["dicke"]), float(d["kupfer_um"]), float(d["z0"]), _anschluss(d.get("anschluss")))
        r = d["regler"]
        return z, Regler(float(r[0]), float(r[1]), None if r[2] is None else int(r[2]))
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
        raise ModellFehler(f"Die Datei ist keine gültige Entwurfsdatei ({e}).") from None

"""Schreibt Fertigungsdaten: Gerber RS-274X mit X2-Angaben, Bohrdaten (Excellon) und Auftragsdatei, zusammen als ZIP."""
from __future__ import annotations

import datetime
import json
import math
import re
import zipfile

import numpy as np
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from .. import APP_NAME, __version__
from .export_step import _kreis
from .modell import Modell, ModellFehler, viele


def _k(v) -> str:
    return str(int(round(v * 1e6)))


def _kopf(funktion, polung="Positive"):
    zeit = datetime.datetime.now().astimezone().replace(microsecond=0).isoformat()
    return [f"%TF.GenerationSoftware,{APP_NAME},{APP_NAME},{__version__}*%", f"%TF.CreationDate,{zeit}*%", "%TF.SameCoordinates,Original*%",
            f"%TF.FileFunction,{funktion}*%", f"%TF.FilePolarity,{polung}*%", "%FSLAX46Y46*%", "%MOMM*%", "%LPD*%", "G01*"]


def _region(ring, aus):
    c = np.asarray(ring.coords)
    aus.append("G36*")
    aus.append(f"X{_k(c[0, 0])}Y{_k(c[0, 1])}D02*")
    letzt = (_k(c[0, 0]), _k(c[0, 1]))
    for x, y in c[1:]:
        p = (_k(x), _k(y))
        if p != letzt:
            aus.append(f"X{p[0]}Y{p[1]}D01*")
            letzt = p
    aus.append("G37*")


def flaechen_gerber(form: MultiPolygon, funktion: str, polung="Positive", attribut="Conductor", pads=None, pad_art="SMDPad,CuDef") -> str:
    """Füllt Flächen als Regionen; Löcher werden mit umgekehrter Polung ausgestanzt. pads: Lötflächen, die zusätzlich als solche gekennzeichnet sind."""
    aus = _kopf(funktion, polung)
    if attribut:
        aus.append(f"%TA.AperFunction,{attribut}*%")
    _flaechen(form, aus)
    if pads is not None and not pads.is_empty:
        aus.append(f"%TA.AperFunction,{pad_art}*%")
        _flaechen(pads, aus)
    aus += ["%TD*%", "M02*"] if attribut else ["M02*"]
    return "\n".join(aus) + "\n"


def _flaechen(form, aus):
    for p in sorted(form.geoms, key=lambda g: -g.area):
        _region(p.exterior, aus)
        if p.interiors:
            aus.append("%LPC*%")
            for r in p.interiors:
                _region(r, aus)
            aus.append("%LPD*%")


def umriss_gerber(platte: Polygon, ringe) -> str:
    """Plattenkontur als Linie; Kreise als echte Bögen."""
    aus = _kopf("Profile,NP") + ["%TA.AperFunction,Profile*%", "%ADD10C,0.100000*%", "%TD*%", "D10*"]
    for r in ringe:
        if k := _kreis(r):
            x, y, rad = k
            aus += ["G75*", f"X{_k(x + rad)}Y{_k(y)}D02*", f"G03*X{_k(x + rad)}Y{_k(y)}I{_k(-rad)}J0D01*".replace("G03*X", "G03X"), "G01*"]
            continue
        c = np.asarray(r.coords)
        aus.append(f"X{_k(c[0, 0])}Y{_k(c[0, 1])}D02*")
        aus += [f"X{_k(x)}Y{_k(y)}D01*" for x, y in c[1:]]
    aus.append("M02*")
    return "\n".join(aus) + "\n"


def bohrdatei(loecher, durchkontaktiert: bool, lagen=2) -> str:
    """loecher: Liste (x, y, Durchmesser, für einen Bauteilstift ja/nein)."""
    loecher = [(x, y, round(d, 3), stift) for x, y, d, stift in loecher]
    art = f"Plated,1,{lagen},PTH" if durchkontaktiert else f"NonPlated,1,{lagen},NPTH"
    groessen = sorted({(d, stift) for *_, d, stift in loecher})
    aus = ["M48", f"; #@! TF.GenerationSoftware,{APP_NAME},{APP_NAME},{__version__}", f"; #@! TF.FileFunction,{art}", "FMAT,2", "METRIC"]
    for n, (d, stift) in enumerate(groessen, 1):
        if durchkontaktiert:
            aus.append(f"; #@! TA.AperFunction,Plated,PTH,{'ComponentDrill' if stift else 'ViaDrill'}")
        aus.append(f"T{n}C{d:.3f}")
    aus += ["%", "G90", "G05"]
    for n, g in enumerate(groessen, 1):
        aus.append(f"T{n}")
        aus += [f"X{x:.4f}Y{y:.4f}" for x, y, *q in loecher if tuple(q) == g]
    aus += ["M30"]
    return "\n".join(aus) + "\n"


def loetflaechen(modell: Modell, anschluss) -> tuple[MultiPolygon, MultiPolygon]:
    """Öffnungen im Lötstopplack: Lötflächen von Buchse oder Lötpads, sonst am Anschlusspunkt oben und auf der Masse darunter, beim Dipol auf beiden Hälften."""
    if modell.buchse is not None:
        return modell.buchse.maske_oben, modell.buchse.maske_unten
    oben, unten = modell.lage("Kupfer oben"), modell.lage("Kupfer unten")
    s = modell.speisung
    r = max(0.6, min(s.breite, 3.0) / 2 + 0.1) if s else 1.0
    punkte = [anschluss] if s is None or s.senkrecht else [(s.p[0] + (s.p[0] - s.n[0]) * 0.6, s.p[1] + (s.p[1] - s.n[1]) * 0.6),
                                                          (s.n[0] + (s.n[0] - s.p[0]) * 0.6, s.n[1] + (s.n[1] - s.p[1]) * 0.6)]
    o = viele(unary_union([Point(p).buffer(r, 16) for p in punkte]).intersection(oben.form.buffer(0.05))) if oben else MultiPolygon()
    u = MultiPolygon()
    if unten is not None and s is not None and s.senkrecht:
        u = viele(Point(anschluss).buffer(max(1.5, r), 24).intersection(unten.form.buffer(0.05)))
    return o, u


def dateien(modell: Modell, anschluss, name="Antenne") -> dict[str, str]:
    """Alle Fertigungsdateien als {Dateiname: Inhalt}."""
    if modell.material.metallkern:
        lagen = 1
    else:
        lagen = 2
    n = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "Antenne"
    oben, unten = modell.lage("Kupfer oben"), modell.lage("Kupfer unten")
    if oben is None:
        raise ModellFehler("Es gibt kein Kupfer zum Exportieren.")
    auf, ab = loetflaechen(modell, anschluss)
    kreise, konturen = [], [modell.platte.exterior]
    for r in modell.platte.interiors:
        k = _kreis(r)
        if k and k[2] <= 3.3:
            kreise.append((k[0], k[1], round(2 * k[2], 3), False))
        else:
            konturen.append(r)
    leer = MultiPolygon()
    b = modell.buchse
    pad_art = "ComponentPad" if any(v.stift for v in modell.vias) else "SMDPad,CuDef"
    d = {f"{n}-F_Cu.gtl": flaechen_gerber(oben.form, "Copper,L1,Top", pads=b and b.pads_oben, pad_art=pad_art)}
    if lagen == 2:
        d[f"{n}-B_Cu.gbl"] = flaechen_gerber(unten.form if unten else leer, f"Copper,L{lagen},Bot", pads=b and b.pads_unten, pad_art=pad_art)
    d[f"{n}-F_Mask.gts"] = flaechen_gerber(auf, "Soldermask,Top", "Negative", None)
    if lagen == 2:
        d[f"{n}-B_Mask.gbs"] = flaechen_gerber(ab, "Soldermask,Bot", "Negative", None)
    for form, datei, funktion in ((b.paste_oben, "F_Paste.gtp", "Paste,Top"), (b.druck_oben, "F_Silkscreen.gto", "Legend,Top"), (b.druck_unten, "B_Silkscreen.gbo", "Legend,Bot")) if b else ():
        if not form.is_empty:
            d[f"{n}-{datei}"] = flaechen_gerber(form, funktion, attribut=None)
    d[f"{n}-Edge_Cuts.gm1"] = umriss_gerber(modell.platte, konturen)
    if modell.vias:
        d[f"{n}-PTH.drl"] = bohrdatei([(v.x, v.y, v.d, v.stift) for v in modell.vias], True, lagen)
    if kreise:
        d[f"{n}-NPTH.drl"] = bohrdatei(kreise, False, lagen)
    d[f"{n}-job.gbrjob"] = _auftrag(modell, n, d, lagen)
    d["LIESMICH.txt"] = _liesmich(modell, n, d)
    return d


def _auftrag(m: Modell, n, d, lagen) -> str:
    x0, y0, x1, y1 = m.platte.bounds
    art = {".gtl": "Copper,L1,Top", ".gbl": f"Copper,L{lagen},Bot", ".gts": "SolderMask,Top", ".gbs": "SolderMask,Bot", ".gm1": "Profile",
           ".gtp": "SolderPaste,Top", ".gto": "Legend,Top", ".gbo": "Legend,Bot"}
    return json.dumps({
        "Header": {"GenerationSoftware": {"Vendor": APP_NAME, "Application": APP_NAME, "Version": __version__},
                   "CreationDate": datetime.datetime.now().astimezone().replace(microsecond=0).isoformat()},
        "GeneralSpecs": {"ProjectId": {"Name": n, "GUID": "00000000-0000-0000-0000-000000000000", "Revision": "1"},
                         "Size": {"X": round(x1 - x0, 3), "Y": round(y1 - y0, 3)}, "LayerNumber": lagen, "BoardThickness": round(m.dicke, 3)},
        "FilesAttributes": [{"Path": p, "FileFunction": art[p[-4:]], "FilePolarity": "Negative" if "Mask" in p else "Positive"} for p in d if p[-4:] in art],
        "MaterialStackup": [{"Type": "Copper", "Thickness": m.kupfer_um / 1000, "Name": "F.Cu"},
                            {"Type": "Dielectric", "Thickness": round(m.dicke, 3), "Material": m.material.name, "Name": "F.Cu/B.Cu",
                             "DielectricConstant": f"{m.material.er:g}", "LossTangent": f"{m.material.tand:g}"},
                            {"Type": "Copper", "Thickness": m.kupfer_um / 1000, "Name": "B.Cu"}][:2 if lagen == 1 else 3],
    }, indent=2, ensure_ascii=False)


def _liesmich(m: Modell, n, d) -> str:
    x0, y0, x1, y1 = m.platte.bounds
    komma = lambda v: f"{v:g}".replace(".", ",")                             # noqa: E731
    return (f"Fertigungsdaten „{n}“, erzeugt mit {APP_NAME} {__version__}\n\n"
            f"Platte:    {komma(round(x1 - x0, 2))} x {komma(round(y1 - y0, 2))} mm, Dicke {komma(round(m.dicke, 3))} mm\n"
            f"Material:  {m.material.name} (εr {komma(m.material.er)}, tan δ {komma(m.material.tand)})\n"
            f"Kupfer:    {komma(m.kupfer_um)} µm je Lage\n\n"
            "Diese Angaben bei der Bestellung eintragen. Eine andere Dicke oder ein anderes Material verstimmt die Antenne.\n"
            + _liesmich_anschluss(m) + "\nDateien:\n" + "".join(f"  {k}\n" for k in d)).replace("\n", "\r\n")


def _liesmich_anschluss(m: Modell) -> str:
    b = m.buchse
    if b is None:
        return "Der Lötstopplack ist am Anschlusspunkt offen.\n"
    komma = lambda v: f"{v:.2f}".replace(".", ",")                           # noqa: E731
    t = f"\nAnschluss: {b.name}\n           Signalpad bei X {komma(b.ort[0])} mm, Y {komma(b.ort[1])} mm, Leitung geht unter {b.winkel % 360:.0f}° ab\n"
    if b.wahl.art == "sma_kante":
        t += "           Kupfer und Lötflächen reichen dort bis an die Plattenkante. Das bei der Bestellung angeben, sonst zieht der Hersteller das Kupfer zurück.\n"
    if b.unterseite:
        t += "           Die Buchse wird von unten eingesteckt und oben verlötet.\n"
    return t


def schreibe_gerber(modell: Modell, anschluss, pfad: str, name="Antenne"):
    """Alle Dateien in eine ZIP-Datei, wie sie Leiterplattenhersteller annehmen."""
    with zipfile.ZipFile(pfad, "w", zipfile.ZIP_DEFLATED) as z:
        for n, t in dateien(modell, anschluss, name).items():
            z.writestr(n, t.encode("utf-8"))


__all__ = ["dateien", "math", "schreibe_gerber"]

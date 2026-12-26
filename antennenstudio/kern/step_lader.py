"""STEP-Dateien einlesen (Open CASCADE): alle Körper mit Namen, Farbe und Dreiecksnetz.

Das Einlesen läuft in einem eigenen Prozess (``lade_im_prozess``): Der CAD-Kern blockiert sonst die Oberfläche, und eine
beschädigte Datei darf das Programm nicht mitreißen.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass

import numpy as np

from .modell import ModellFehler

ENDUNGEN = (".stp", ".step")


@dataclass
class Teil:
    """Ein Körper der STEP-Datei, Maße in mm wie in der Datei."""
    name: str
    farbe: tuple | None                 # r, g, b 0..1
    dreiecke: np.ndarray                # (n, 3, 3)
    flaeche: np.ndarray                 # (n,) Nummer der CAD-Fläche je Dreieck
    flaechenfarben: dict                # Nummer -> Farbe, nur wenn einzelne Flächen gefärbt sind
    fest: bool = True                   # Volumenkörper (False: nur Flächen)

    @property
    def grenzen(self):
        p = self.dreiecke.reshape(-1, 3)
        return p.min(0), p.max(0)


def _name(label) -> str:
    from OCP.TDataStd import TDataStd_Name
    n = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), n):
        return n.Get().ToExtString().strip()
    return ""


def _farbe(werkzeug, was):
    from OCP.Quantity import Quantity_Color
    from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_ColorTool
    c = Quantity_Color()
    for art in (XCAFDoc_ColorType.XCAFDoc_ColorSurf, XCAFDoc_ColorType.XCAFDoc_ColorGen, XCAFDoc_ColorType.XCAFDoc_ColorCurv):
        try:
            ok = XCAFDoc_ColorTool.GetColor_s(was, art, c) if type(was).__name__ == "TDF_Label" else werkzeug.GetColor(was, art, c)
        except TypeError:
            ok = False
        if ok:
            from OCP.Quantity import Quantity_TypeOfColor
            return tuple(round(v, 4) for v in c.Values(Quantity_TypeOfColor.Quantity_TOC_sRGB)) if hasattr(c, "Values") else (c.Red(), c.Green(), c.Blue())
    return None


def _netz(form, abweichung):
    """Dreiecke und Flächennummern einer Form."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.StlAPI import StlAPI_Writer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    BRepMesh_IncrementalMesh(form, abweichung, False, 0.35, True)
    flaechen, netze = [], []
    exp = TopExp_Explorer(form, TopAbs_FACE)
    while exp.More():
        f = TopoDS.Face(exp.Current())
        exp.Next()
        o = TopLoc_Location()
        n = BRep_Tool.Triangulation_s(f, o)
        flaechen.append(f)
        netze.append((f, o, n) if n is not None and n.NbTriangles() else None)
    nr = np.concatenate([np.zeros(0, np.int32)] + [np.full(q[2].NbTriangles(), i, np.int32) for i, q in enumerate(netze) if q])
    if len(nr) > 3000:                                      # der Umweg über eine STL-Datei ist viel schneller als Punkt für Punkt
        with tempfile.TemporaryDirectory(prefix="antenne_", ignore_cleanup_errors=True) as o:
            datei = os.path.join(o, "n.stl")
            w = StlAPI_Writer()
            w.ASCIIMode = False
            if w.Write(form, datei) and os.path.getsize(datei) == 84 + 50 * len(nr):
                roh = np.fromfile(datei, np.dtype([("n", "<f4", 3), ("p", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
                return roh["p"].astype(np.float64), nr, flaechen
    aus = [np.zeros((0, 3, 3))]
    for q in netze:
        if not q:
            continue
        f, o, n = q
        t, gleich = o.Transformation(), o.IsIdentity()
        p = np.empty((n.NbNodes(), 3))
        for i in range(1, len(p) + 1):
            k = n.Node(i)
            if not gleich:
                k = k.Transformed(t)
            p[i - 1] = k.X(), k.Y(), k.Z()
        i = np.array([n.Triangle(m).Get() for m in range(1, n.NbTriangles() + 1)], np.int64) - 1
        if f.Orientation() == TopAbs_REVERSED:
            i = i[:, [0, 2, 1]]
        aus.append(p[i])
    return np.concatenate(aus), nr, flaechen


def lade_step(pfad: str) -> list[Teil]:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.collections import Sequence_TDF_Label
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDF import TDF_Label
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

    doc = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
    leser = STEPCAFControl_Reader()
    leser.SetColorMode(True)
    leser.SetNameMode(True)
    if leser.ReadFile(pfad) != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise ModellFehler("Die Datei ist keine lesbare STEP-Datei.")
    if not leser.Transfer(doc):
        raise ModellFehler("Die STEP-Datei enthält keine verwertbare Geometrie.")
    formen, farben = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()), XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    aus = []

    def sammeln(form, name, farbe):
        """Volumenkörper einzeln, lose Flächen zusammen."""
        exp = TopExp_Explorer(form, TopAbs_SOLID)
        stuecke = []
        while exp.More():
            stuecke.append((exp.Current(), True))
            exp.Next()
        lose = TopExp_Explorer(form, TopAbs_FACE, TopAbs_SOLID)
        if lose.More():
            from OCP.BRep import BRep_Builder
            from OCP.TopoDS import TopoDS_Compound
            k = TopoDS_Compound()
            BRep_Builder().MakeCompound(k)
            while lose.More():
                BRep_Builder().Add(k, lose.Current())
                lose.Next()
            stuecke.append((k, False))
        for s, fest in stuecke:
            b = Bnd_Box()
            BRepBndLib.Add_s(s, b, True)
            if b.IsVoid():
                continue
            gross = float(b.CornerMin().Distance(b.CornerMax()))
            try:
                d, nr, fl = _netz(s, float(np.clip(gross * 4e-4, 0.004, 0.05)))
            except Exception:  # noqa: BLE001  (ein defekter Körper darf den Rest nicht verhindern)
                continue
            if not len(d):
                continue
            eigene = _farbe(farben, s) or farbe
            fz = {}
            if len(fl) <= 4000:
                for i, f in enumerate(fl):
                    if (c := _farbe(farben, f)) is not None:
                        fz[i] = c
            aus.append(Teil(name, eigene, d, nr, fz, fest))

    def gehe(label, ort, name, farbe):
        ziel = label
        if XCAFDoc_ShapeTool.IsReference_s(label):
            ziel = TDF_Label()
            XCAFDoc_ShapeTool.GetReferredShape_s(label, ziel)
            ort = ort.Multiplied(XCAFDoc_ShapeTool.GetLocation_s(label))
        eigener = _name(ziel) if ziel is not label else ""
        n = _name(label) or eigener or name
        if eigener and (n.startswith("NAUO") or n.isdigit() or n.startswith("=>")):
            n = eigener
        c = _farbe(farben, label) or _farbe(farben, ziel) or farbe
        if XCAFDoc_ShapeTool.IsAssembly_s(ziel):
            folge = Sequence_TDF_Label()
            XCAFDoc_ShapeTool.GetComponents_s(ziel, folge)
            for i in range(1, folge.Length() + 1):
                gehe(folge.Value(i), ort, n, c)
            return
        form = XCAFDoc_ShapeTool.GetShape_s(ziel)
        if form is not None and not form.IsNull():
            sammeln(form.Moved(ort) if not ort.IsIdentity() else form, n, c)

    oben = Sequence_TDF_Label()
    formen.GetFreeShapes(oben)
    for i in range(1, oben.Length() + 1):
        gehe(oben.Value(i), TopLoc_Location(), "", None)
    if not aus:
        raise ModellFehler("Die STEP-Datei enthält keine Geometrie.")
    return aus


# ------------------------------------------------------------------ eigener Prozess
def arbeiter(quelle: str, ziel: str) -> int:
    """Wird als Unterprozess aufgerufen: ``--step-lesen quelle ziel``."""
    try:
        teile = lade_step(quelle)
        kopf = [dict(name=t.name, farbe=t.farbe, fest=t.fest, ff={str(k): v for k, v in t.flaechenfarben.items()}, n=len(t.dreiecke)) for t in teile]
        np.savez(ziel, kopf=np.array(json.dumps(kopf)), d=np.concatenate([t.dreiecke for t in teile]), f=np.concatenate([t.flaeche for t in teile]))
        return 0
    except ModellFehler as e:
        meldung = str(e)
    except Exception as e:  # noqa: BLE001
        meldung = f"Unerwarteter Fehler beim Einlesen: {e}"
    with open(ziel + ".fehler.txt", "w", encoding="utf-8") as f:
        f.write(meldung)
    return 1


def _aufruf(*argumente) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, *argumente]
    wurzel = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return [sys.executable, os.path.join(wurzel, "run.py"), *argumente]


def lade_im_prozess(pfad: str, abbruch=None) -> list[Teil]:
    if not pfad.lower().endswith(ENDUNGEN):
        raise ModellFehler("Bitte eine STEP-Datei (.stp oder .step) wählen.")
    if not os.path.isfile(pfad):
        raise ModellFehler("Die Datei wurde nicht gefunden.")
    with tempfile.TemporaryDirectory(prefix="antenne_", ignore_cleanup_errors=True) as ordner:
        ziel = os.path.join(ordner, "netz.npz")
        quelle = os.path.join(ordner, "modell.stp")          # Kopie ohne Sonderzeichen im Pfad
        import shutil
        shutil.copyfile(pfad, quelle)
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        p = subprocess.Popen(_aufruf("--step-lesen", quelle, ziel), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, creationflags=flags, env={**os.environ, "PYINSTALLER_SUPPRESS_SPLASH_SCREEN": "1"})
        while True:
            try:
                p.wait(0.1)
                break
            except subprocess.TimeoutExpired:
                if abbruch is not None and abbruch():
                    p.kill()
                    p.wait()
                    raise ModellFehler("Abgebrochen.") from None
        if os.path.isfile(ziel + ".fehler.txt"):
            with open(ziel + ".fehler.txt", encoding="utf-8") as f:
                raise ModellFehler(f.read())
        if p.returncode != 0 or not os.path.isfile(ziel):
            raise ModellFehler("Die STEP-Datei konnte nicht verarbeitet werden (Einlesen abgestürzt).")
        with np.load(ziel) as d:
            kopf, dr, fl = json.loads(str(d["kopf"])), d["d"], d["f"]
    aus, a = [], 0
    for k in kopf:
        b = a + k["n"]
        aus.append(Teil(k["name"], tuple(k["farbe"]) if k["farbe"] else None, dr[a:b], fl[a:b], {int(i): tuple(v) for i, v in k["ff"].items()}, k["fest"]))
        a = b
    return aus

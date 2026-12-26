"""Schreibt Platine und Kupfer als STEP-Datei mit Namen und Farben je Körper."""
from __future__ import annotations

import math

import numpy as np

from .modell import Modell, ModellFehler

FARBEN = {"Platine": (0.10, 0.36, 0.25), "Kupfer": (0.85, 0.50, 0.22), "Metallkern": (0.72, 0.74, 0.77), "Isolierung": (0.93, 0.92, 0.86)}


def _kreis(ring) -> tuple[float, float, float] | None:
    """Mittelpunkt und Radius, wenn der Ring ein angenäherter Kreis ist."""
    c = np.asarray(ring.coords)[:-1]
    if len(c) < 16:
        return None
    m = (c.min(0) + c.max(0)) / 2
    r = np.hypot(*(c - m).T)
    if r.max() - r.min() > 0.004 * r.max() + 1e-6:
        return None
    return float(m[0]), float(m[1]), float(r.max())


def _draht(ring, z):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeWire
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt
    if k := _kreis(ring):
        return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(gp_Pnt(k[0], k[1], z), gp_Dir(0, 0, 1)), k[2])).Edge()).Wire()
    c = np.asarray(ring.coords)[:-1]
    n = np.roll(c, -1, 0)
    c = c[np.hypot(*(n - c).T) > 1e-5]
    m = BRepBuilderAPI_MakePolygon()
    for x, y in c:
        m.Add(gp_Pnt(float(x), float(y), z))
    m.Close()
    return m.Wire()


def _koerper(flaeche, z0, dicke):
    """Zieht eine Fläche mit Löchern von z0 um die Dicke nach oben."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Vec
    from OCP.ShapeFix import ShapeFix_Face
    m = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, z0), gp_Dir(0, 0, 1)), _draht(flaeche.exterior, z0), True)
    for r in flaeche.interiors:
        m.Add(_draht(r, z0))
    f = ShapeFix_Face(m.Face())
    f.FixOrientation()
    return BRepPrimAPI_MakePrism(f.Face(), gp_Vec(0, 0, dicke)).Shape()


def _buchse(k):
    """Körper eines Anschlusses: Prisma oder Zylinder."""
    if k.flaeche is not None:
        return _koerper(k.flaeche, k.z0, k.z1 - k.z0)
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    p, q = np.asarray(k.p0, float), np.asarray(k.p1, float)
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*map(float, p)), gp_Dir(*map(float, q - p))), float(k.r), float(np.linalg.norm(q - p))).Shape()


def _rohr(v, lochwand=0.025):
    """Durchkontaktierung als Kupferhülse."""
    from shapely.geometry import Point
    return Point(v.x, v.y).buffer(v.d / 2, 32).difference(Point(v.x, v.y).buffer(max(v.d / 2 - lochwand, 0.05), 32))


def koerperliste(modell: Modell):
    """Alle Körper als (Name, Farbe, Fläche, z unten, Dicke). Kupferlagen liegen außen auf der Platine auf."""
    from shapely.geometry import Point
    from shapely.ops import unary_union
    h, t = modell.dicke, modell.kupfer_um * 1e-3
    loch = unary_union([Point(v.x, v.y).buffer(v.d / 2, 32) for v in modell.vias]) if modell.vias else None
    ohne = lambda g: g.difference(loch) if loch is not None else g           # noqa: E731
    teile = []

    def dazu(name, farbe, form, z0, d):
        for n, p in enumerate(getattr(form, "geoms", [form])):
            if not p.is_empty and p.area > 1e-4:
                teile.append((name, farbe, p.simplify(0.0005), z0, d))

    if modell.material.metallkern:
        iso = modell.material.isolierung
        dazu("Metallkern", "Metallkern", ohne(modell.platte), 0, h - iso)
        dazu("Isolierung", "Isolierung", ohne(modell.platte), h - iso, iso)
    else:
        dazu("Platine", "Platine", ohne(modell.platte), 0, h)
    for q in modell.lagen:
        unten = q.z < h / 2
        dazu(q.name, "Kupfer", ohne(q.form), q.z - t if unten and q.z < 1e-6 else q.z, t)
    for v in modell.vias:
        dazu("Durchkontaktierung", "Kupfer", _rohr(v), v.z0 - (t if v.z0 < 1e-6 else 0), v.z1 - v.z0 + (t if v.z0 < 1e-6 else 0) + t)
    return teile


def schreibe_step(modell: Modell, pfad: str, name: str = "Antennenplatine", zusatz=()):
    """zusatz: weitere Körper (Name, Farbe rgb, Fläche, z unten, Höhe), zum Beispiel Bauteile."""
    teile = [(n, farbe, _koerper(f, float(a), float(b))) for n, farbe, f, a, b in [(n, FARBEN[c], f, a, b) for n, c, f, a, b in koerperliste(modell)] + list(zusatz)]
    if modell is not None and modell.buchse is not None:
        teile += [(k.name, k.farbe, _buchse(k)) for k in modell.buchse.koerper]
    _dokument(teile, pfad, name)


def _dokument(koerper, pfad, name):
    """Schreibt Körper (Name, Farbe rgb, Form) als Baugruppe."""
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.Interface import Interface_Static
    from OCP.Quantity import Quantity_Color, Quantity_TypeOfColor
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_StepModelType
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool

    doc = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
    formen, farben = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()), XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    wurzel = formen.NewShape()
    TDataStd_Name.Set_s(wurzel, TCollection_ExtendedString(name))
    for n, farbe, form in koerper:
        k = formen.AddShape(form, False)
        TDataStd_Name.Set_s(k, TCollection_ExtendedString(n))
        farben.SetColor(k, Quantity_Color(*farbe, Quantity_TypeOfColor.Quantity_TOC_sRGB), XCAFDoc_ColorType.XCAFDoc_ColorSurf)
        b = formen.AddComponent(wurzel, k, TopLoc_Location())
        TDataStd_Name.Set_s(b, TCollection_ExtendedString(n))
    formen.UpdateAssemblies()
    w = STEPCAFControl_Writer()
    w.SetColorMode(True)
    w.SetNameMode(True)
    Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
    Interface_Static.SetCVal_s("write.step.product.name", name)
    if not w.Transfer(doc, STEPControl_StepModelType.STEPControl_AsIs):
        raise ModellFehler("Die STEP-Datei konnte nicht erzeugt werden.")
    _schreiben(w, pfad, IFSelect_ReturnStatus.IFSelect_RetDone)


def _schreiben(w, pfad, gut):
    """Erst in einen Ordner ohne Sonderzeichen schreiben: Der CAD-Kern verträgt unter Windows nicht jeden Pfad."""
    import os
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory(prefix="antenne_", ignore_cleanup_errors=True) as o:
        t = os.path.join(o, "p.stp")
        if w.Write(t) != gut or not os.path.isfile(t):
            raise ModellFehler("Die STEP-Datei konnte nicht geschrieben werden.")
        shutil.move(t, pfad)


def _rohrkoerper(weg, radius):
    """Zieht einen Kreis entlang des Drahtes."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipe
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.GeomAPI import GeomAPI_Interpolate
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt
    from OCP.collections import HArray1_gp_Pnt

    from .drahtweg import Gerade, Wendel
    pkt = lambda q: gp_Pnt(*(float(c) for c in q))                             # noqa: E731
    kanten = []
    if isinstance(weg, Wendel):
        if weg.bein > 1e-3:
            kanten.append(BRepBuilderAPI_MakeEdge(pkt(weg.p), pkt(weg.p + (0, 0, weg.bein))).Edge())
        n = max(8, math.ceil(weg.windungen * 24))
        q = weg.bei(np.linspace(0, 2 * math.pi * weg.windungen, n + 1))
        a = HArray1_gp_Pnt(1, n + 1)
        for i, x in enumerate(q, 1):
            a.SetValue(i, pkt(x))
        k = GeomAPI_Interpolate(a, False, 1e-6)
        k.Perform()
        kanten.append(BRepBuilderAPI_MakeEdge(k.Curve()).Edge())
    else:
        for s, p, t, n in weg.abschnitte():
            if s.l < 1e-4:
                continue
            if isinstance(s, Gerade):
                kanten.append(BRepBuilderAPI_MakeEdge(pkt(p), pkt(p + s.l * t)).Edge())
            else:
                f = lambda w: pkt(p + s.r * (math.sin(w) * t + (1 - math.cos(w)) * n))   # noqa: E731, B023
                w = math.radians(s.winkel)
                kanten.append(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(pkt(p), f(w / 2), f(w)).Value()).Edge())
    teile = []
    # Wendel und Anschlussbein stoßen im Winkel aneinander, gebogene Drähte laufen überall tangential weiter
    gruppen = [[k] for k in kanten] if isinstance(weg, Wendel) else [kanten]
    if len(kanten) > 3 and np.linalg.norm(weg.ende() - weg.p) < 1e-3 and not weg.geschlossen:      # Anfang und Ende treffen sich mit einem Knick
        gruppen = [kanten[:len(kanten) // 2], kanten[len(kanten) // 2:]]
    for g in gruppen:
        m = BRepBuilderAPI_MakeWire()
        for k in g:
            m.Add(k)
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.gp import gp_Vec
        c, a, v = BRepAdaptor_Curve(g[0]), gp_Pnt(), gp_Vec()
        c.D1(c.FirstParameter(), a, v)
        kreis = BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(a, gp_Dir(v)), radius)).Edge()
        teile.append(BRepOffsetAPI_MakePipe(m.Wire(), BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(kreis).Wire()).Face()).Shape())
    return teile


def schreibe_draht_step(entwurf, pfad: str, name: str):
    """Drahtantenne als STEP: jeder Draht als runder Körper, Reflektorblech 1 mm dick."""
    from shapely.geometry import box
    zi = entwurf.ziel
    koerper = []
    farbe = FARBEN["Kupfer"] if zi.material.startswith(("Kupfer", "Messing", "Bronze")) else FARBEN["Metallkern"]
    for q in entwurf.geometrie.draehte:
        koerper += [(q.name, farbe, k) for k in _rohrkoerper(q.weg, zi.d / 2)]
    for b in entwurf.geometrie.bleche:
        koerper.append((b.name, FARBEN["Metallkern"], _koerper(box(-b.b / 2, -b.h / 2, b.b / 2, b.h / 2), b.z - 1.0, 1.0)))
    _dokument(koerper, pfad, name)


__all__ = ["koerperliste", "schreibe_draht_step", "schreibe_step"]

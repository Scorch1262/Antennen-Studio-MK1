"""Erkennt in den Körpern einer STEP-Datei die Platine, Kupferlagen, Durchkontaktierungen und mögliche Speisepunkte."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import polygonize, unary_union

from .material import MATERIALIEN, Material
from .modell import Lage, Metallteil, Modell, ModellFehler, Speisung, Via, viele
from .step_lader import Teil

ROLLEN = {"platine": "Platine", "kupfer": "Kupfer", "metall": "Metallteil", "aus": "nicht mitrechnen"}
_PLATINE = re.compile(r"pcb|board|platine|leiterplatte|substrat|laminat|fr-?4|dielectric|dielektri|core|träger", re.I)
_KUPFER = re.compile(r"copper|kupfer|leiterbahn|track|trace|(^|[_\W])pads?([_\W]|$)|zone|(^|[_\W\d])vias?([_\W\d]|$)|durchkontakt|antenn|(^|[_\W])cu([_\W]|$)|patch|"
                     r"conductor|signal|gnd|ground|masse", re.I)
_NICHT = re.compile(r"mask|lack|silk|legend|bestück|paste|coverlay|overlay|glue|kleber|solder", re.I)


def _kupferfarbig(c) -> bool:
    """Kupfer-, Gold- oder Bronzeton (nicht grün, nicht grau)."""
    if c is None:
        return False
    r, g, b = c[:3]
    return r > 0.45 and r > g * 1.08 and g > b * 1.12 and r - b > 0.2


@dataclass
class Bauteil:
    """Körper im Koordinatensystem der Platine (z = 0 an der Unterseite)."""
    teil: Teil
    rolle: str
    d: np.ndarray                         # Dreiecke im Platinensystem
    grund: str = ""

    @property
    def grenzen(self):
        p = self.d.reshape(-1, 3)
        return p.min(0), p.max(0)


@dataclass
class Platine:
    """Eingelesene Platine mit änderbaren Rollen."""
    name: str
    teile: list[Bauteil]
    drehung: np.ndarray                   # 3×3, Datei -> Platinensystem
    versatz: np.ndarray
    dicke: float = 1.6
    umriss: Polygon | None = None
    lagen: list[Lage] = field(default_factory=list)
    vias: list[Via] = field(default_factory=list)
    metall: list[Metallteil] = field(default_factory=list)
    hinweise: list[str] = field(default_factory=list)

    @property
    def hat_kupfer(self) -> bool:
        return any(not q.form.is_empty for q in self.lagen) or bool(self.metall)

    def modell(self, material: Material = MATERIALIEN[0], kupfer_um=35.0, speisung=None) -> Modell:
        return Modell(self.umriss, self.dicke, material, kupfer_um, self.lagen, self.vias, speisung, self.metall, self.name)


def _normalen(d):
    n = np.cross(d[:, 1] - d[:, 0], d[:, 2] - d[:, 0]) / 2
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-15)[:, None], a


def _plattenrichtung(d):
    """Richtung mit der größten ebenen Fläche, dazu Dicke und Fläche."""
    n, a = _normalen(d)
    v = n * np.sign(n[np.arange(len(n)), np.abs(n).argmax(1)])[:, None]     # Vorder- und Rückseite zusammen zählen
    arten, nr = np.unique(np.round(v, 2), axis=0, return_inverse=True)
    nr = nr.ravel()
    s = np.bincount(nr, a)
    i = int(np.argmax(s))
    m = v @ (arten[i] / np.linalg.norm(arten[i])) > 0.9998                  # Rundungsgrenzen verschmelzen, dann genau mitteln
    s[i] = a[m].sum()
    r = (v[m] * a[m, None]).sum(0)
    r /= np.linalg.norm(r)
    p = d.reshape(-1, 3) @ r
    return r, float(np.ptp(p)), float(s[i] / 2), float(s[i] / max(a.sum(), 1e-12))


def erkenne(teile: list[Teil], name="") -> Platine:
    """Sucht die Platine und verteilt die Rollen."""
    best, wert = None, 0.0
    infos = []
    for t in teile:
        r, dicke, flaeche, anteil = _plattenrichtung(t.dreiecke)
        infos.append((r, dicke, flaeche, anteil))
        if anteil < 0.55 or not 0.04 <= dicke <= 8:
            continue
        w = flaeche * (1.0 if dicke >= 0.2 else 0.05)
        w *= 4 if _PLATINE.search(t.name) else 1
        w *= 0.05 if _NICHT.search(t.name) else 1
        w *= 0.2 if _KUPFER.search(t.name) and not _PLATINE.search(t.name) else 1
        w *= 0.3 if _kupferfarbig(t.farbe) else 1
        if w > wert:
            best, wert = t, w
    if best is None:
        raise ModellFehler("In der Datei ist keine Platine zu erkennen. Gesucht wird ein flacher Körper mit höchstens 8 mm Dicke.")
    return _aufbauen(teile, infos, teile.index(best), name)


def _aufbauen(teile, infos, nr, name) -> Platine:
    r = infos[nr][0]
    if r[np.abs(r).argmax()] < 0:
        r = -r
    if abs(r[2]) < 0.99:                                                     # Platine liegt nicht flach: oben ist die Seite mit mehr Teilen
        mitte = float((teile[nr].dreiecke.reshape(-1, 3) @ r).mean())
        seite = sum(np.sign(float((t.dreiecke.reshape(-1, 3) @ r).mean()) - mitte) for n, t in enumerate(teile) if n != nr and infos[n][1] < 0.95 * infos[nr][1] or n != nr and infos[n][1] > 3)
        if seite < 0:
            r = -r
    x = np.array([1.0, 0, 0]) if abs(r[0]) < 0.9 else np.array([0, 1.0, 0])
    x = x - r * (x @ r)
    x /= np.linalg.norm(x)
    M = np.stack([x, np.cross(r, x), r])
    z0 = float((teile[nr].dreiecke.reshape(-1, 3) @ r).min())
    v = np.array([0, 0, -z0])
    alle = [Bauteil(t, "aus", t.dreiecke @ M.T + v) for t in teile]
    p = Platine(name, alle, M, v)
    alle[nr].rolle = "platine"
    p.dicke = float(np.ptp(alle[nr].d[..., 2]))
    # zweiteilige Träger (Metallkern + Isolierung, Kern + Prepreg): benachbarte Platten gleicher Größe zählen zur Platine
    lo, hi = 0.0, p.dicke
    fl = infos[nr][2]
    for _ in range(4):
        for b, i in zip(alle, infos):
            a, e = b.grenzen
            if b.rolle == "aus" and i[3] > 0.55 and abs(abs(i[0] @ r) - 1) < 1e-3 and i[2] > 0.8 * fl and not _NICHT.search(b.teil.name) \
                    and not _KUPFER.search(b.teil.name) and not _kupferfarbig(b.teil.farbe) and e[2] - a[2] > 0.045 and (abs(a[2] - hi) < 0.01 or abs(e[2] - lo) < 0.01):
                b.rolle = "platine"
                lo, hi = min(lo, float(a[2])), max(hi, float(e[2]))
    if lo < 0:
        p.versatz = p.versatz - np.array([0, 0, lo])
        for b in alle:
            b.d = b.d - np.array([0, 0, lo])
    p.dicke = hi - lo
    umriss = _draufsicht([b.d for b in alle if b.rolle == "platine"])
    for b, i in zip(alle, infos):
        if b.rolle == "aus":
            b.rolle, b.grund = _rolle(b, i, r, p.dicke, umriss)
    auswerten(p)
    return p


def _draufsicht(netze) -> Polygon:
    """Umriss der Platte mit Löchern über 0,9 mm."""
    form = unary_union([_schatten(d) for d in netze])
    form = max(viele(form).geoms, key=lambda g: g.area)
    return Polygon(form.exterior, [q for q in form.interiors if Polygon(q).area > math.pi * 0.45 ** 2])


def _schatten(d, oben=True):
    """Vereinigung aller nach oben (unten) zeigenden waagerechten Dreiecke."""
    n, a = _normalen(d)
    m = (n[:, 2] > 0.999) if oben else (n[:, 2] < -0.999)
    m &= a > 1e-9
    if not m.any():
        return Polygon()
    return unary_union(shapely.set_precision(shapely.polygons(d[m][:, :, :2]), 1e-5))


def _rolle(b: Bauteil, info, r, h, umriss) -> tuple[str, str]:
    a, e = b.grenzen
    t = b.teil
    dick = float(e[2] - a[2])
    ragt = e[2] < -0.4 or a[2] > h + 0.4
    if _NICHT.search(t.name):
        return "aus", "Name"
    flach = abs(abs(info[0] @ r) - 1) < 1e-3 and info[3] > 0.5
    beruehrt = abs(a[2] - h) < 0.12 or abs(e[2]) < 0.12 or (a[2] > -0.12 and e[2] < h + 0.12)
    m = (a + e) / 2
    drin = umriss.buffer(3).contains(Point(m[0], m[1]))
    if ragt or not drin:
        return ("kupfer", "Name") if _KUPFER.search(t.name) and dick < 0.6 and drin else ("aus", "")
    kupfern = _kupferfarbig(t.farbe) or bool(_KUPFER.search(t.name))
    if flach and dick <= (0.6 if kupfern else 0.25) and beruehrt:
        if not kupfern:
            c = t.farbe
            if info[2] > 0.9 * umriss.area and (dick < 0.03 or dick < 0.06 and c is not None and c[1] > max(c[0], c[2]) * 1.2):
                return "aus", "Lötstopplack"
        return "kupfer", "Form"
    quer = math.hypot(e[0] - a[0], e[1] - a[1])
    if kupfern and a[2] < 0.12 + 0.3 * h and e[2] > 0.7 * h - 0.12 and dick < h + 0.8 and (quer < 6 or bool(_KUPFER.search(t.name))):
        return "kupfer", "Durchkontaktierung"
    if kupfern and bool(_KUPFER.search(t.name)) and dick < h + 0.8:
        return "kupfer", "Name"
    if a[2] < 0.05 and e[2] > h - 0.05 and dick < h + 0.3 and max(e[0] - a[0], e[1] - a[1]) < 1.3:      # Hülse ohne Namen und Farbe
        return "kupfer", "Durchkontaktierung"
    return "aus", ""


# ------------------------------------------------------------------------------------------------ Kupfer
def auswerten(p: Platine):
    """Bildet aus den Rollen Umriss, Kupferlagen, Durchkontaktierungen und Metallteile."""
    h = p.dicke
    platten = [b for b in p.teile if b.rolle == "platine"]
    if not platten:
        raise ModellFehler("Es muss mindestens ein Körper die Rolle „Platine“ haben.")
    p.umriss = _draufsicht([b.d for b in platten])
    p.hinweise = []
    stuecke, vias = [], []                                                   # (z Mitte, Fläche), Via
    for b in p.teile:
        if b.rolle != "kupfer":
            continue
        s, v = _zerlegen(b.d, h)
        stuecke += s
        vias += v
    if not stuecke:                                                          # Kupfer nur als eingefärbte Fläche auf der Platine
        for b in platten:
            stuecke += _gefaerbte_flaechen(b, h)
        if stuecke:
            p.hinweise.append("Kupfer aus den eingefärbten Flächen der Platine übernommen.")
    p.lagen = _lagen(stuecke, h)
    p.vias = _vias_ordnen(vias, p.lagen, h)
    p.lagen = _loecher_schliessen(p.lagen, p.vias)
    p.metall = [Metallteil(b.teil.name, b.d) for b in p.teile if b.rolle == "metall"]
    if p.metall and any(not b.teil.fest for b in p.teile if b.rolle == "metall"):
        p.hinweise.append("Ein Metallteil besteht nur aus Flächen und kann in der Rechnung fehlen.")


def _zerlegen(d, h):
    """Waagerechte Kupferstücke eines Körpers und seine senkrechten Verbindungen."""
    n, a = _normalen(d)
    auf = (n[:, 2] > 0.999) & (a > 1e-9)
    ab = (n[:, 2] < -0.999) & (a > 1e-9)
    z = d[:, :, 2].mean(1)
    lo, hi = float(d[..., 2].min()), float(d[..., 2].max())
    stuecke, vias = [], []
    if hi - lo <= 0.65:                                                      # einfache flache Lage
        f = _schatten(d) if auf.any() else _schatten(d, False)
        if not f.is_empty:
            stuecke.append(((lo + hi) / 2, f))
        return stuecke, vias
    stufen = sorted({round(float(v), 3) for v in z[auf]})
    for s in stufen:                                                         # Oberseiten, unter denen in höchstens 0,25 mm eine Unterseite liegt
        unten = z[ab & (z < s - 1e-4) & (z > s - 0.25)]
        if len(unten):
            f = unary_union(shapely.set_precision(shapely.polygons(d[auf & (np.abs(z - s) < 1e-3)][:, :, :2]), 1e-5))
            stuecke.append(((s + float(unten.max())) / 2, f))
    for g in _schnitt(d, min(max((lo + hi) / 2, 0.02 * h), 0.98 * h)):
        q = Polygon(g.exterior)
        x0, y0, x1, y1 = q.bounds
        c = q.centroid
        if max(x1 - x0, y1 - y0) < 8:
            vias.append(Via(c.x, c.y, min(x1 - x0, y1 - y0), max(lo, 0.0), min(hi, h)))
    return stuecke, vias


def _schnitt(d, z):
    """Querschnitt eines Netzes in der Höhe z als Flächen."""
    s = d[..., 2] - z
    s = np.where(np.abs(s) < 1e-7, 1e-7, s)
    m = (s.min(1) < 0) & (s.max(1) > 0)
    linien = []
    for t, q in zip(d[m], s[m]):
        p = []
        for i in range(3):
            j = (i + 1) % 3
            if (q[i] > 0) != (q[j] > 0):
                w = q[i] / (q[i] - q[j])
                p.append(tuple(np.round(t[i, :2] + w * (t[j, :2] - t[i, :2]), 5)))
        if len(p) == 2 and p[0] != p[1]:
            linien.append(LineString(p))
    if not linien:
        return []
    fl = list(polygonize(unary_union(linien)))
    aus = []
    for f in sorted(fl, key=lambda f: -Polygon(f.exterior).area):            # nur äußere Umrisse
        if not any(a.contains(f.representative_point()) for a in aus):
            aus.append(Polygon(f.exterior))
    return aus


def _gefaerbte_flaechen(b: Bauteil, h):
    ff = {n for n, c in b.teil.flaechenfarben.items() if _kupferfarbig(c)}
    if not ff:
        return []
    m = np.isin(b.teil.flaeche, list(ff))
    z = b.d[..., 2].mean(1)
    aus = []
    for lage, seite in ((h, True), (0.0, False)):
        k = m & (np.abs(z - lage) < 0.02)
        if k.any():
            aus.append((lage, _schatten(b.d[k], seite)))
    return aus


def _lagen(stuecke, h) -> list[Lage]:
    gruppen = []
    for z, f in sorted(stuecke, key=lambda q: q[0]):
        z = h if z > h - 0.08 else 0.0 if z < 0.08 else z
        if gruppen and abs(gruppen[-1][0] - z) < 0.06:
            gruppen[-1][1].append(f)
        else:
            gruppen.append([z, [f]])
    aus, innen = [], 0
    for z, fl in gruppen:
        form = viele(unary_union([f.buffer(0.002, join_style="mitre") for f in fl]).buffer(-0.002, join_style="mitre").simplify(0.004))
        if form.is_empty:
            continue
        if z == h:
            n = "Kupfer oben"
        elif z == 0:
            n = "Kupfer unten"
        else:
            innen += 1
            n = f"Innenlage {innen}"
        aus.append(Lage(n, float(z), form))
    return aus[::-1]


def _loecher_schliessen(lagen, vias) -> list[Lage]:
    """Füllt die Bohrungen der Durchkontaktierungen im Kupfer. Elektrisch ändert das nichts, denn die Hülse ist aus Metall; das
    Rechengitter braucht dann aber keine feinen Kreise und verliert schmale Lötaugen nicht."""
    aus = []
    for q in lagen:
        dazu = [Point(v.x, v.y).buffer(v.d / 2 + 0.03, 16) for v in vias if v.z0 - 0.05 <= q.z <= v.z1 + 0.05]
        if dazu and not q.form.is_empty:
            baum = STRtree(dazu)
            treffer = sorted({int(i) for g in q.form.geoms for i in baum.query(g, predicate="intersects")})
            q = Lage(q.name, q.z, viele(unary_union([q.form, *(dazu[i] for i in treffer)]))) if treffer else q
        aus.append(q)
    return aus


def _vias_ordnen(vias, lagen, h) -> list[Via]:
    """Doppelte zusammenlegen und Enden auf die berührten Lagen legen."""
    aus = []
    for v in vias:
        if any(math.hypot(v.x - w.x, v.y - w.y) < 0.15 for w in aus):
            continue
        zs = [q.z for q in lagen if v.z0 - 0.1 <= q.z <= v.z1 + 0.1 and q.form.distance(Point(v.x, v.y)) < v.d / 2 + 0.2]
        if len(zs) >= 2:
            aus.append(Via(v.x, v.y, v.d, min(zs), max(zs)))
        elif not zs or v.z1 - v.z0 > 0.5 * h:
            aus.append(Via(v.x, v.y, v.d, v.z0, v.z1))
    return aus


# ------------------------------------------------------------------------------------------------ Netze
def netze(lagen, vias):
    """Zusammenhängende Leiter. Liefert Liste von Listen aus (Lagennummer, Polygon), größte Fläche zuerst."""
    stuecke = [(n, p) for n, q in enumerate(lagen) for p in q.form.geoms]
    vater = list(range(len(stuecke)))

    def finde(i):
        while vater[i] != i:
            vater[i] = vater[vater[i]]
            i = vater[i]
        return i

    baeume = {n: (STRtree([p for m, p in stuecke if m == n]), [i for i, (m, _) in enumerate(stuecke) if m == n]) for n in range(len(lagen))}
    for v in vias:
        kreis = Point(v.x, v.y).buffer(v.d / 2 + 0.05)
        erste = None
        for n, q in enumerate(lagen):
            if not v.z0 - 0.05 <= q.z <= v.z1 + 0.05 or not baeume[n][1]:
                continue
            for i in baeume[n][0].query(kreis, predicate="intersects"):
                j = baeume[n][1][i]
                if erste is None:
                    erste = j
                else:
                    vater[finde(j)] = finde(erste)
    gr = {}
    for i, s in enumerate(stuecke):
        gr.setdefault(finde(i), []).append(s)
    return sorted(gr.values(), key=lambda g: -sum(p.area for _, p in g))


def _enden(form, w_max=3.6, tol=0.06):
    """Enden schmaler Leiterbahnen, eckig oder rund: (Punkt am Ende, Richtung nach außen, Breite)."""
    aus = []
    for p in form.geoms:
        s = p.simplify(tol)
        if s.is_empty or s.geom_type != "Polygon":
            continue
        c = np.asarray(shapely.geometry.polygon.orient(s, 1.0).exterior.coords)[:-1]
        n = len(c)
        if n < 4:
            continue
        d = np.roll(c, -1, 0) - c
        l = np.maximum(np.hypot(*d.T), 1e-9)
        u = d / l[:, None]
        for i in range(n):
            if l[i] < 0.3:
                continue
            weg, j = 0.0, i
            for _ in range(min(n - 2, 40)):                                  # von einer Längsseite um das Ende herum zur anderen: nur Linkskurven
                k = (j + 1) % n
                if u[j][0] * u[k][1] - u[j][1] * u[k][0] < -0.02:
                    break
                j = k
                if u[i] @ u[j] < -0.95 and l[j] >= 0.3:
                    a, b = c[(i + 1) % n], c[j]
                    breite = abs(u[i][0] * (b - a)[1] - u[i][1] * (b - a)[0])
                    if 0.12 < breite <= w_max and l[i] > 0.5 * breite and l[j] > 0.5 * breite:
                        kappe = c[[(i + 1 + q) % n for q in range((j - i - 1) % n + 1)]]
                        vor = float(((kappe - a) @ u[i]).max())
                        quer = np.array([-u[i][1], u[i][0]])
                        m = a + quer * breite / 2 + u[i] * vor
                        if p.contains(Point(m - u[i] * min(0.3, breite / 2))):
                            aus.append((m, u[i].copy(), float(breite)))
                    break
                weg += l[j]
                if weg > 1.7 * w_max:
                    break
    return aus


def speisungen_suchen(lagen, vias, grenze=2.6) -> list[tuple[float, Speisung, str]]:
    """Mögliche Speisepunkte, der wahrscheinlichste zuerst: (Güte, Speisung, Beschreibung)."""
    aus = []
    nz = netze(lagen, vias)
    netz_von, klein = {}, set()
    for n, g in enumerate(nz):
        x0, y0, x1, y1 = MultiPolygon([p for _, p in g]).bounds
        for m, p in g:
            netz_von[id(p)] = n
            if math.hypot(x1 - x0, y1 - y0) < 3.5:                            # einzelne Lötflächen sind keine Antennen
                klein.add(id(p))
    for n, q in enumerate(lagen):
        teile = [t for g in nz for m, t in g if m == n]                       # dieselben Objekte wie in netz_von
        netz = lambda x: next((netz_von.get(id(t)) for t in teile if t.buffer(1e-3).contains(x)), None)   # noqa: B023,E731
        for m, r, w in _enden(MultiPolygon([t for t in teile if id(t) not in klein])):
            innen = m - r * min(0.4, w / 2)
            mein = netz(Point(innen))
            # Spalt zu anderem Kupfer in derselben Lage
            strahl = LineString([m + r * 0.02, m + r * grenze])
            t = strahl.intersection(q.form)
            if not t.is_empty:
                g = t.distance(Point(m))
                if g < 0.06:
                    continue
                gegen = m + r * (g + 0.02)
                anderes = netz(Point(gegen + r * 0.02))
                p1, p2 = m - r * 0.01, m + r * g
                guete = 3.0 / (0.4 + g) * (1.6 if anderes != mein else 1.0) * (1.5 if anderes == 0 else 0.8)
                aus.append((guete, Speisung((*map(float, p1), q.z), (*map(float, p2), q.z), w), f"Spalt {g:.2f} mm in „{q.name}“".replace(".", ",")))
            # Leiterende über einer anderen Lage (Mikrostreifen)
            for k, a in enumerate(lagen):
                if k == n or not a.form.contains(Point(innen).buffer(min(0.3, w / 3))):
                    continue
                if any(math.hypot(v.x - innen[0], v.y - innen[1]) < max(v.d, w) for v in vias):
                    continue                                                 # Ende auf einer Durchkontaktierung ist ein Kurzschluss
                anderes = next((netz_von[id(t)] for g in nz for m2, t in g if m2 == k and t.contains(Point(innen))), None)
                guete = 4.0 * (1.5 if anderes == 0 or mein == 0 else 0.8) * (1.0 if anderes != mein else 0.8) / (1 + 0.15 * abs(a.z - q.z))
                aus.append((guete, Speisung((*map(float, innen), q.z), (*map(float, innen), a.z), min(w, 3.0)), f"Leiterende über „{a.name}“"))
        # Signalstift einer bedrahteten Buchse: kleines Lötauge mit Bohrung in einer runden Aussparung der Massefläche
        for t in teile:
            v = next((v for v in vias if v.d >= 0.6 and Polygon(t.exterior).contains(Point(v.x, v.y))), None)
            if t.area > 25 or v is None or t.distance(Point(v.x, v.y)) > v.d:
                continue
            for m in teile:
                if m is t or not any(Polygon(r).contains(t) for r in m.interiors):
                    continue
                stifte = sum(1 for w in vias if w is not v and 1.5 < math.hypot(w.x - v.x, w.y - v.y) < 6 and m.distance(Point(w.x, w.y)) < w.d / 2 + 0.1)
                if stifte < 3:
                    continue
                spalte = []
                for rx, ry in ((-1, 0), (1, 0), (0, -1), (0, 1)):                # waagerecht oder senkrecht über die Aussparung
                    s = LineString([(v.x, v.y), (v.x + 12 * rx, v.y + 12 * ry)])
                    a = max((math.hypot(x - v.x, y - v.y) for x, y in shapely.get_coordinates(s.intersection(t))), default=0.0)
                    b = s.intersection(m).distance(Point(v.x, v.y))
                    if a > 0 and 0.1 < b - a <= grenze:
                        spalte.append((round(b - a, 2), Speisung((v.x + a * rx, v.y + a * ry, q.z), (v.x + b * rx, v.y + b * ry, q.z), 1.0)))
                if spalte:
                    aus.append((5.5, min(spalte, key=lambda k: k[0])[1], f"Buchse mit Stiften in „{q.name}“"))
    aus.sort(key=lambda t: -t[0])
    fertig = []
    for g in aus:
        if all(math.dist(g[1].p, f[1].p) > 0.8 for f in fertig):
            fertig.append(g)
    return fertig[:6]


def speisung_an(lagen, vias, x, y, bevorzugt=None) -> Speisung:
    """Speisung zu einem Klick: über den nächsten Spalt, am nächsten Leiterende oder senkrecht zwischen zwei Lagen."""
    p = Point(x, y)
    kand = [(math.dist((x, y), s.p[:2]), s) for _, s, _ in speisungen_suchen(lagen, vias, 4.0)]
    kand = [k for k in kand if k[0] < 1.6]
    if kand:
        return min(kand, key=lambda k: k[0])[1]
    reihenfolge = sorted(lagen, key=lambda q: (q.name != bevorzugt, -q.z))
    for q in reihenfolge:                                                    # Klick in einen Spalt
        if q.form.is_empty or q.form.contains(p):
            continue
        a, _ = shapely.ops.nearest_points(q.form, p)
        d = a.distance(p)
        if d > 3 or d < 1e-6:
            continue
        r = np.array([x - a.x, y - a.y]) / d
        t = LineString([(x, y), (x + r[0] * 6, y + r[1] * 6)]).intersection(q.form)
        if t.is_empty:
            continue
        b = shapely.ops.nearest_points(t, p)[0]
        if a.distance(b) < 6:
            klein, gross = sorted((a, b), key=lambda k: next((g.area for g in q.form.geoms if g.buffer(1e-3).contains(k)), 0))
            return Speisung((klein.x, klein.y, q.z), (gross.x, gross.y, q.z), 1.0)
    treffer = [q for q in reihenfolge if q.form.contains(p)]
    if len(treffer) >= 2:
        o, u = max(treffer, key=lambda q: q.z), min(treffer, key=lambda q: q.z)
        rand = min(o.form.boundary.distance(p) * 2, 3.0)
        return Speisung((x, y, o.z), (x, y, u.z), max(min(rand, 2.0), 0.4))
    raise ModellFehler("Hier liegt nur ein Leiter. Bitte den Spalt zwischen Antenne und Masse anklicken oder eine Stelle, an der oben und unten Kupfer liegt.")


# ------------------------------------------------------------------------------------------------ Vereinfachen
def vereinfachen(m: Modell, lam_mm: float) -> tuple[Modell, list[str]]:
    """Lässt Kleinteile weg, die für die Antenne keine Rolle spielen, damit das Gitter nicht unnötig fein wird."""
    from dataclasses import replace
    if m.speisung is None:
        return m, []
    nz = netze(m.lagen, m.vias)
    pp, pn = Point(m.speisung.p[:2]), Point(m.speisung.n[:2])
    zl = {q.z: n for n, q in enumerate(m.lagen)}
    grenze = max(4.0, lam_mm / 25)
    behalten, weg = [], 0
    for g in nz:
        x0, y0, x1, y1 = MultiPolygon([p for _, p in g]).bounds
        dran = any((zl.get(m.speisung.p[2]) == n and p.distance(pp) < 0.3) or (zl.get(m.speisung.n[2]) == n and p.distance(pn) < 0.3) for n, p in g)
        if dran or math.hypot(x1 - x0, y1 - y0) > grenze:
            behalten.append(g)
        else:
            weg += 1
    lagen = []
    for n, q in enumerate(m.lagen):
        teile = [[p for k, p in g if k == n] for g in behalten]
        fl = [unary_union(t) for t in teile if t]
        neu = []
        for i, f in enumerate(fl):
            rest = unary_union([a for j, a in enumerate(fl) if j != i])
            s = 0.22
            g = f.buffer(s, join_style="mitre").buffer(-s, join_style="mitre") if f.area > 60 else f          # Freistellungen in Masseflächen schließen
            g = unary_union([Polygon(p.exterior, [r for r in p.interiors if Polygon(r).area > 5.0 or Polygon(r).distance(pp) < 2.0 or
                                                  (not rest.is_empty and Polygon(r).intersects(rest))]) for p in viele(g).geoms])
            if not rest.is_empty:
                g = g.difference(rest.buffer(0.12, join_style="mitre")).union(f)
            if m.speisung is not None and not m.speisung.senkrecht:         # der Spalt der Speisung bleibt offen
                sp = LineString([m.speisung.p[:2], m.speisung.n[:2]]).buffer(max(0.6, m.speisung.breite), cap_style="flat")
                g = g.difference(sp).union(f)
            neu.append(g)
        lagen.append(replace(q, form=viele(unary_union(neu).simplify(0.015)) if neu else MultiPolygon()))
    hinweise = [f"{weg} kleine, nicht verbundene Kupferteile bleiben in der Rechnung unberücksichtigt."] if weg else []
    kupfer = [q for q in lagen if not q.form.is_empty]
    vias = [v for v in m.vias if any(q.form.distance(Point(v.x, v.y)) < v.d / 2 + 0.2 for q in kupfer)]
    return replace(m, lagen=kupfer, vias=vias), hinweise


def bereich_schaetzen(lagen, vias, s: Speisung) -> tuple[float, float]:
    """Frequenzbereich, in dem die Antenne am Speisepunkt vermutlich schwingt (Hz), aus der Ausdehnung ihrer Leiter."""
    from .feld import C0
    p = Point(s.p[:2])
    lage = min(lagen, key=lambda q: abs(q.z - s.p[2]))
    netz = min(lage.form.geoms, key=lambda g: g.distance(p), default=None)
    if netz is None:
        return 0.5e9, 6e9
    gross = max((g.area for q in lagen for g in q.form.geoms), default=0)
    if netz.area > 0.6 * gross and len(lagen) + len(lage.form.geoms) > 1 or netz.area > 150 and netz.area >= gross:
        kern = netz.buffer(-1.8).buffer(2.4)                                 # große Fläche: nur die schmalen Teile an der Speisung zählen
        rest = [g for g in viele(netz.difference(kern)).geoms if g.area > 1.0]
        if rest:
            netz = min(rest, key=lambda g: g.distance(p))
    x0, y0, x1, y1 = netz.bounds
    d = max(x1 - x0, y1 - y0, 0.7 * math.hypot(x1 - x0, y1 - y0), 3.0)
    f = C0 / d * 1e3
    a, b = max(0.11 * f, 0.2e9), min(0.62 * f, 15e9)
    return a, max(b, 2 * a)

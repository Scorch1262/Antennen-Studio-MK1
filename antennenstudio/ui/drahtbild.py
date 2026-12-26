"""Bemaßte Zeichnungen der Drahtantennen: Aufbau der ganzen Antenne und Biegeform einzelner Drähte, für Bildschirm und Papier."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..kern.biegeplan import grad, mm
from ..kern.drahtweg import Bogen, Gerade, Wendel
from . import theme
from .diagramm import schrift

DUNKEL = dict(draht=theme.KUPFER, linie=theme.TEXT_GEDAEMPFT, text=theme.TEXT, grund=theme.FELD, marke=theme.TEAL, markentext=theme.DUNKEL_SCHRIFT, blech="#59626E", speise=theme.AMBER)
PAPIER = dict(draht="#B5662A", linie="#6B7480", text="#14171C", grund="#FFFFFF", marke="#12806F", markentext="#FFFFFF", blech="#A9B1BB", speise="#9A6200")


class _Blatt:
    """Zeichenfläche in Millimetern der Antenne: (0, 0) Mitte, y nach oben. s: Bildpunkte je Millimeter, e: Größe einer Schriftzeile."""

    def __init__(self, p: QPainter, mitte: QPointF, m0, s, farben, e):
        self.p, self.m, self.m0, self.s, self.f, self.e = p, mitte, np.asarray(m0, float), s, farben, e
        self.belegt: list[QRectF] = []

    def pkt(self, q) -> QPointF:
        return QPointF(self.m.x() + (q[0] - self.m0[0]) * self.s, self.m.y() - (q[1] - self.m0[1]) * self.s)

    def zug(self, q, farbe, breite, zu=False):
        p = QPainterPath(self.pkt(q[0]))
        for x in q[1:]:
            p.lineTo(self.pkt(x))
        if zu:
            p.closeSubpath()
        self.p.setPen(QPen(QColor(farbe), breite, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.RoundJoin))
        self.p.setBrush(Qt.BrushStyle.NoBrush)
        self.p.drawPath(p)

    def text(self, mitte: QPointF, t, farbe=None, winkel=0.0, frei=True):
        """Schrift mit Hintergrund, mittig auf dem Punkt. Rückgabe: False, wenn dort schon etwas steht."""
        fm = self.p.fontMetrics()
        b, h = fm.horizontalAdvance(t) + 0.5 * self.e, fm.height()
        c, s = abs(math.cos(math.radians(winkel))), abs(math.sin(math.radians(winkel)))
        r = QRectF(mitte.x() - (b * c + h * s) / 2, mitte.y() - (b * s + h * c) / 2, b * c + h * s, b * s + h * c)
        if frei and any(r.intersects(x) for x in self.belegt):
            return False
        self.belegt.append(r)
        self.p.save()
        self.p.translate(mitte)
        self.p.rotate(winkel)
        k = QRectF(-b / 2, -h / 2, b, h)
        self.p.fillRect(k, QColor(self.f["grund"]))
        self.p.setPen(QColor(farbe or self.f["text"]))
        self.p.drawText(k, Qt.AlignmentFlag.AlignCenter, t)
        self.p.restore()
        return True

    def mass(self, a, b, ab, t):
        """Maßlinie zwischen a und b (in mm), um `ab` Bildpunkte nach links der Richtung a→b versetzt."""
        a, b = self.pkt(a), self.pkt(b)
        l = math.hypot(b.x() - a.x(), b.y() - a.y())
        if l < 1:
            return
        ex, ey = (b.x() - a.x()) / l, (b.y() - a.y()) / l
        n = QPointF(ey * ab, -ex * ab)
        u = QPointF(ey, -ex) * (math.copysign(0.35 * self.e, ab))
        c, d = a + n, b + n
        self.p.setPen(QPen(QColor(self.f["linie"]), max(1.0, self.e * 0.06)))
        for x, y in ((a + u * 0.6, c + u), (b + u * 0.6, d + u), (c, d)):
            self.p.drawLine(x, y)
        k = 0.28 * self.e
        for q, v in ((c, 1), (d, -1)):
            self.p.setBrush(QColor(self.f["linie"]))
            self.p.setPen(Qt.PenStyle.NoPen)
            self.p.drawPolygon(QPolygonF([q, q + QPointF(ex * v * 1.8 * k - ey * k * 0.45, ey * v * 1.8 * k + ex * k * 0.45),
                                          q + QPointF(ex * v * 1.8 * k + ey * k * 0.45, ey * v * 1.8 * k - ex * k * 0.45)]))
        w = math.degrees(math.atan2(ey, ex))
        w = w - 180 if w > 90.5 else w + 180 if w < -89.5 else w
        m = (c + d) / 2
        breite = self.p.fontMetrics().horizontalAdvance(t) + self.e
        if breite > l:                                                        # Zahl passt nicht zwischen die Pfeile: daneben setzen
            m = m + n * (0.75 * self.e / max(abs(ab), 1))
        self.text(m, t, None, w, False)

    def punkt(self, q, t):
        r = 0.72 * self.e
        m = self.pkt(q)
        self.p.setPen(QPen(QColor(self.f["grund"]), 0.12 * self.e))
        self.p.setBrush(QColor(self.f["marke"]))
        self.p.drawEllipse(m, r, r)
        self.belegt.append(QRectF(m.x() - r, m.y() - r, 2 * r, 2 * r))
        self.p.setPen(QColor(self.f["markentext"]))
        self.p.drawText(QRectF(m.x() - 2 * r, m.y() - r, 4 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, t)

    def speise(self, q):
        m, r = self.pkt(q), 0.42 * self.e
        self.p.setPen(QPen(QColor(self.f["speise"]), 0.16 * self.e))
        self.p.setBrush(QColor(self.f["grund"]))
        self.p.drawEllipse(m, r, r)


def _passend(r: QRectF, lo, hi, rand, fest=None) -> float:
    b, h = max(hi[0] - lo[0], 1e-6), max(hi[1] - lo[1], 1e-6)
    return fest or min(max(r.width() - 2 * rand[0], 20) / b, max(r.height() - 2 * rand[1], 20) / h)


# ---------------------------------------------------------------------------- einzelner Draht
def zeichne_teil(p: QPainter, r: QRectF, teil, d, farben, massstab=None, zeile=None):
    """Biegeform mit Längen, Winkeln und den Nummern der Biegeschritte. massstab: Bildpunkte je mm, sonst eingepasst."""
    e = zeile or p.fontMetrics().height()
    w = teil.draht.weg
    if isinstance(w, Wendel):
        _wendel(p, r, w, d, farben, massstab, e)
        return
    q = w.flach(1e9)
    lo, hi = q.min(0), q.max(0)
    s = _passend(r, lo, hi, (4.6 * e, 3.4 * e), massstab)
    b = _Blatt(p, r.center(), (lo + hi) / 2, s, farben, e)
    b.zug(q, farben["draht"], max(d * s, 2.0), teil.geschlossen)
    mitte = (lo + hi) / 2
    # Lage der Schritte in der Zeichenebene
    if w.eben:
        ebene = lambda x: np.array([(x - w.p) @ w.t, (x - w.p) @ w.n])        # noqa: E731
    else:
        roh = w.punkte(1e9, winkel=4)
        m0 = (roh - w.p).mean(0)
        achsen = np.linalg.svd(roh - w.p - m0, full_matrices=False)[2][:2]
        ebene = lambda x: achsen @ (x - w.p - m0)                              # noqa: E731
    gang = 0
    laengen, marken = [], []
    for st, a, t, n in w.abschnitte():
        if st.l < 1e-6:
            continue
        g = teil.gaenge[gang]
        if isinstance(st, Gerade):
            laengen.append((ebene(a), ebene(a + st.l * t), g))
        elif isinstance(st, Bogen):
            v = math.radians(st.winkel) / 2
            marken.append((ebene(a + st.r * (math.sin(v) * t + (1 - math.cos(v)) * n)), g, st))
        gang += 1
    for x, g, st in marken:
        b.punkt(x, str(g.nr))
    for x, g, st in marken:
        pm = b.pkt(x)
        aus = np.array([x[0] - mitte[0], -(x[1] - mitte[1])])
        l = np.linalg.norm(aus)
        aus = aus / l if l > 1e-6 else np.array([0, -1.0])
        t = grad(st.winkel) + (f", Radius {mm(g.radius)}" if st.rund else "")
        breite = p.fontMetrics().horizontalAdvance(t) + 0.5 * e
        ab = 0.95 * e + abs(aus[0]) * breite / 2 + abs(aus[1]) * e * 0.55
        for vz in (1, -1):
            if b.text(QPointF(pm.x() + vz * aus[0] * ab, pm.y() + vz * aus[1] * ab), t, farben["marke"]):
                break
    for u, v, g in laengen:
        pu, pv = b.pkt(u), b.pkt(v)
        dx, dy = pv.x() - pu.x(), pv.y() - pu.y()
        l = math.hypot(dx, dy)
        t = mm(g.laenge)
        if l < 0.5 * e:
            continue
        nx, ny = (-dy / l, dx / l) if l > 0 else (0, -1)
        m = (pu + pv) / 2
        c = b.pkt(mitte)
        vz = 1 if (m.x() - c.x()) * nx + (m.y() - c.y()) * ny >= 0 else -1    # Zahl außen anschreiben
        wi = math.degrees(math.atan2(dy, dx))
        wi = wi - 180 if wi > 90.5 else wi + 180 if wi < -89.5 else wi
        ab = 0.75 * e + max(d * s, 2) / 2
        if not b.text(m + QPointF(nx, ny) * (vz * ab), t, None, wi):
            b.text(m - QPointF(nx, ny) * (vz * ab), t, None, wi)
    if not teil.geschlossen and marken:
        a = b.pkt(q[0])
        z0 = q[min(1, len(q) - 1)] - q[0]
        z0 = z0 / max(np.linalg.norm(z0), 1e-9)
        for vz in (1, -1):
            if b.text(a + QPointF(-z0[1] * vz * 1.0 * e - z0[0] * 1.6 * e, -z0[0] * vz * 1.0 * e + z0[1] * 1.6 * e), "Anfang", farben["linie"]):
                break


def zeichne_schablone(p: QPainter, mitte: QPointF, teil, d, farben, s):
    """Nur der Umriss des Drahtes in wahrer Größe, zum Auflegen. s: Bildpunkte je mm."""
    q = teil.draht.weg.flach(1e9)
    b = _Blatt(p, mitte, (q.min(0) + q.max(0)) / 2, s, farben, 1)
    b.zug(q, farben["draht"], d * s, teil.geschlossen)
    b.zug(q, farben["grund"], max(d * s - 0.5 * s, 0.5 * d * s), teil.geschlossen)
    b.zug(q, farben["linie"], 0.12 * s, teil.geschlossen)


def _wendel(p, r, w, d, farben, massstab, e):
    q = w.flach(1e9)
    lo, hi = q.min(0), q.max(0)
    s = _passend(r, lo, hi, (6.5 * e, 3.2 * e), massstab)
    b = _Blatt(p, r.center(), (lo + hi) / 2, s, farben, e)
    raum = w.punkte(1e9, winkel=8)
    for vorn in (False, True):                                                # hintere Halbwindungen zuerst und blasser
        k = 0
        while k < len(q) - 1:
            n = k
            while n < len(q) - 1 and (raum[n:n + 2, 1].mean() <= 0) == vorn:
                n += 1
            if n > k:
                f = QColor(farben["draht"])
                f.setAlpha(255 if vorn else 110)
                b.zug(q[k:n + 1], f, max(d * s, 2.0))
            k = max(n, k + 1)
    _wendelmasse(b, w, e)


def _wendelmasse(b, w, e):
    x, u, o = w.d / 2, w.z0 + w.bein, w.z0 + w.bein + w.steigung * w.windungen
    b.mass((-x, o), (x, o), 1.6 * e, f"Ø {mm(w.d)}")
    b.mass((-x, w.z0), (-x, o), 2.0 * e, mm(o - w.z0))
    if w.steigung * b.s > 1.2 * e:
        b.mass((x, u + w.steigung), (x, u), 1.4 * e, mm(w.steigung))


# ---------------------------------------------------------------------------- ganze Antenne
def _ansicht(e):
    """Blickrichtung für die Aufbauzeichnung: zwei Achsen und eine Beschreibung."""
    f = e.ziel.form
    if f in ("yagi", "biquad", "kleeblatt"):
        return np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), "von vorn" if f == "biquad" else "von oben"
    if f == "faltdipol":
        return np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), "von vorn"
    if f == "quad" and e.ziel.werte["elemente"] == 1:
        return np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), "von vorn"
    if f == "eigen":
        q = np.concatenate([d.weg.punkte(1e9) for d in e.geometrie.draehte])
        _, _, v = np.linalg.svd(q - q.mean(0), full_matrices=False)
        return v[0], v[1], "Ansicht"
    return np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), "von der Seite"


def zeichne_aufbau(p: QPainter, r: QRectF, ent, farben, zeile=None):
    """Ganze Antenne mit den Hauptmaßen."""
    e = zeile or p.fontMetrics().height()
    a, c, blick = _ansicht(ent)
    ab = lambda q: np.stack([np.asarray(q) @ a, np.asarray(q) @ c], -1)        # noqa: E731
    form, m, g = ent.ziel.form, ent.masse, ent.geometrie
    zuege = [(d, ab(d.weg.punkte(1e9, winkel=6))) for d in g.draehte]
    flaechen = []
    for b in g.bleche:
        ecken = ab([(x * b.b / 2, y * b.h / 2, b.z) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        flaechen.append(ecken)
    alles = np.concatenate([q for _, q in zuege] + flaechen)
    lo, hi = alles.min(0), alles.max(0)
    rand = {"yagi": (3.2 * e, 6.2 * e), "quad": (5.0 * e, 4.4 * e), "groundplane": (4.5 * e, 2.6 * e), "helix": (4.6 * e, 4.6 * e), "wendel": (4.6 * e, 4.6 * e)}.get(form, (4.6 * e, 3.4 * e))
    s = _passend(r, lo, hi, rand)
    b = _Blatt(p, r.center() + QPointF(0, (0.9 if form == "yagi" else 0.3) * e), (lo + hi) / 2, s, farben, e)
    for f in flaechen:
        if np.ptp(f[:, 1]) < 1e-6:
            b.zug(f[:2], farben["blech"], max(2.5, s))
        else:
            k = QColor(farben["blech"])
            k.setAlpha(60)
            p.setPen(QPen(QColor(farben["blech"]), 1.2))
            p.setBrush(k)
            p.drawPolygon(QPolygonF([b.pkt(x) for x in f]))
    d = max(ent.ziel.d * s, 2.0)
    if form == "yagi":                                                        # Träger andeuten
        b.zug([(lo[0], 0), (hi[0], 0)], farben["blech"], max(1.5, 0.25 * e))
    for q, z in zuege:
        if np.ptp(z, axis=0).max() * s < 1.5:                                 # Draht zeigt auf den Betrachter
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(farben["draht"]))
            p.drawEllipse(b.pkt(z[0]), d, d)
        else:
            b.zug(z, farben["draht"], d, q.weg.geschlossen)
    b.speise(ab(np.asarray(g.speise)))
    _hauptmasse(b, ent, form, m, lo, hi, e, ab)
    p.setPen(QColor(farben["linie"]))
    p.drawText(QRectF(r.left() + 2, r.top(), r.width() - 4, 1.4 * e), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"Aufbau {blick}, ○ Speisung" if blick != "Ansicht" else "○ Speisung")


def _hauptmasse(b, ent, form, m, lo, hi, e, ab):
    v = ent.ziel.werte
    if form == "dipol":
        l, w = m["l"] / 2, math.radians(v["winkel"] / 2)
        x, z = l * math.sin(w), -l * math.cos(w)
        g = abs(float(ent.geometrie.draehte[0].weg.p[0]))                     # halbe Lücke an der Speisung: bemaßt ist der Draht selbst
        gz = float(ent.geometrie.draehte[0].weg.p[2])
        s1 = mm(ent.geometrie.draehte[0].weg.laenge)
        b.mass((-x, z), (-g, gz), 1.8 * e, s1)
        b.mass((g, gz), (x, z), 1.8 * e, s1)
        b.mass((-x, min(z, 0)), (x, min(z, 0)), -1.8 * e, mm(2 * x))
        if v["winkel"] < 179:
            b.text(b.pkt((0, 0)) + QPointF(0, 1.5 * e), grad(v["winkel"]), b.f["marke"])
    elif form == "faltdipol":
        b.mass((-m["l"] / 2, hi[1]), (m["l"] / 2, hi[1]), 1.6 * e, mm(m["l"]))
        b.mass((hi[0], hi[1]), (hi[0], lo[1]), 1.4 * e, mm(m["h"]))
    elif form == "groundplane":
        w = math.radians(m["w"])
        w0 = ent.geometrie.draehte[0].weg
        b.mass((0, float(w0.p[2])), (0, m["l"]), 1.5 * e, mm(w0.laenge))
        b.mass((0, 0), (m["r"] * math.cos(w), -m["r"] * math.sin(w)), 1.3 * e, mm(m["r"]))
        b.p.setPen(QPen(QColor(b.f["linie"]), 1, Qt.PenStyle.DashLine))
        b.p.drawLine(b.pkt((-0.95 * m["r"] * math.cos(w), 0)), b.pkt((0, 0)))
        b.text(b.pkt((-0.7 * m["r"] * math.cos(w), -0.3 * m["r"] * math.sin(w))), grad(m["w"]), b.f["marke"])
    elif form == "yagi":
        n = int(v["elemente"])
        x = [0.0] + [m[f"x{i}"] for i in range(1, n)]
        l = [m[f"l{i}"] for i in range(n)]
        # Beschriftung unter 60° gestellt, damit auch eng stehende Elemente lesbar bleiben
        letzt = -1e9
        for i in range(n):
            o, u = b.pkt((x[i], l[i] / 2)), b.pkt((x[i], -max(l) / 2))
            px = max(o.x(), letzt + 1.15 * e)
            letzt = px
            for y, t, f in ((o.y() - 0.4 * e, mm(l[i]), b.f["text"]), (u.y() + 0.4 * e, mm(x[i]) if i else "0", b.f["marke"])):
                b.p.save()
                b.p.translate(px, y)
                b.p.rotate(-90)
                br = 6 * e
                b.p.setPen(QColor(f))
                b.p.drawText(QRectF(0, -e / 2, br, e) if y < o.y() else QRectF(-br, -e / 2, br, e),
                             (Qt.AlignmentFlag.AlignLeft if y < o.y() else Qt.AlignmentFlag.AlignRight) | Qt.AlignmentFlag.AlignVCenter, t)
                b.p.restore()
    elif form == "quad":
        n = int(v["elemente"])
        if n == 1:
            b.mass((-m["s0"] / 2, hi[1]), (m["s0"] / 2, hi[1]), 1.6 * e, mm(m["s0"]))
            b.mass((hi[0], hi[1]), (hi[0], lo[1]), 1.5 * e, mm(m["s0"]))
        else:
            b.mass((0, -m["s0"] / 2), (0, m["s0"] / 2), 2.0 * e, mm(m["s0"]))
            b.mass((m[f"x{n - 1}"], m[f"s{n - 1}"] / 2), (m[f"x{n - 1}"], -m[f"s{n - 1}"] / 2), 2.0 * e, mm(m[f"s{n - 1}"]))
            for i in range(1, n):
                b.mass((m[f"x{i}"] if i else 0, lo[1]), (m[f"x{i - 1}"] if i > 1 else 0, lo[1]), 1.6 * e, mm(m[f"x{i}"] - (m[f"x{i - 1}"] if i > 1 else 0)))
            for i in range(1, n - 1):
                b.text(b.pkt((m[f"x{i}"], m[f"s{i}"] / 2)) - QPointF(0, 0.9 * e), mm(m[f"s{i}"]))
    elif form == "biquad":
        c = math.sqrt(0.5)
        s = m["s"]
        b.mass((-m["rb"] / 2, -m["rh"] / 2), (m["rb"] / 2, -m["rh"] / 2), -1.5 * e, mm(m["rb"]))
        b.mass((m["rb"] / 2, m["rh"] / 2), (m["rb"] / 2, -m["rh"] / 2), 1.5 * e, mm(m["rh"]))
        b.mass((s * c, s * c), (2 * s * c, 0), 1.3 * e, mm(s))
    elif form == "kleeblatt":
        b.mass((lo[0], lo[1]), (hi[0], lo[1]), -1.6 * e, mm(hi[0] - lo[0]))
        n = int(v["blaetter"])
        for i in range(n):                                                    # Mittellinien der Blätter
            w = 2 * math.pi * i / n
            b.p.setPen(QPen(QColor(b.f["linie"]), 1, Qt.PenStyle.DashDotLine))
            b.p.drawLine(b.pkt((0, 0)), b.pkt((1.12 * m["r"] * math.cos(w), 1.12 * m["r"] * math.sin(w))))
        b.text(b.pkt((0.62 * m["r"] * math.cos(math.pi / n), 0.62 * m["r"] * math.sin(math.pi / n))), f"{360 // n}°", b.f["marke"])
        b.text(b.pkt((0.6 * m["r"], 0)), f"{grad(m['neigung'])} geneigt", b.f["marke"])
    elif form in ("helix", "wendel"):
        _wendelmasse(b, ent.geometrie.draehte[0].weg, e)
        if form == "helix":
            b.mass((-m["rb"] / 2, 0), (m["rb"] / 2, 0), -1.5 * e, mm(m["rb"]))
        else:
            b.mass((0, lo[1]), (hi[0], lo[1]), -1.5 * e, mm(m["r"]))
    else:
        b.mass((lo[0], lo[1]), (hi[0], lo[1]), -1.8 * e, mm(hi[0] - lo[0]))
        if hi[1] - lo[1] > 1:
            b.mass((hi[0], hi[1]), (hi[0], lo[1]), 1.8 * e, mm(hi[1] - lo[1]))


class Drahtbild(QWidget):
    """Zeichnung im Arbeitsfeld; Klick schaltet zum nächsten Teil."""
    weiter = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(200, 160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.entwurf, self.plan, self.nummer = None, None, 0

    def setze(self, entwurf, plan, nummer=0):
        self.entwurf, self.plan, self.nummer = entwurf, plan, nummer
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.FELD))
        self.zeichne(p, QRectF(self.rect()).adjusted(6, 6, -6, -6), DUNKEL)

    def zeichne(self, p, r, farben, groesse=8.5, zeile=None):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(schrift(groesse))
        if self.entwurf is None or self.plan is None:
            p.setPen(QColor(farben["linie"]))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, "Noch kein Entwurf")
            return
        if self.nummer == 0:
            zeichne_aufbau(p, r, self.entwurf, farben, zeile)
        else:
            t = self.plan.teile[self.nummer - 1]
            zeichne_teil(p, r, t, self.plan.d_aussen, farben, None, zeile)
            p.setPen(QColor(farben["linie"]))
            if not t.draht.weg.eben and not isinstance(t.draht.weg, Wendel):
                p.drawText(QRectF(r.left() + 2, r.top(), r.width() - 4, p.fontMetrics().height() * 1.3), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "räumlich gebogen, verkürzt gezeichnet")

"""Diagramme im Dashboard-Design: Linien mit Fadenkreuz und Richtdiagramme in Polarform."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..kern.simulation import PHI, THETA, Muster
from ..kern.text import z
from . import theme


def teilung(a, b, n=5):
    """Runde Achsenteilung: (Werte, Nachkommastellen)."""
    if b - a <= 0:
        b = a + 1
    roh = (b - a) / n
    p = 10 ** math.floor(math.log10(roh))
    k = next(k for k in (1, 2, 2.5, 5, 10) if k * p >= roh * 0.999)
    s = k * p
    w = np.arange(math.ceil(a / s - 1e-9), math.floor(b / s + 1e-9) + 1) * s
    return w, max(0, -math.floor(math.log10(s) + 1e-9) + (1 if k == 2.5 else 0))


def schrift(groesse, fett=False) -> QFont:
    f = QFont(theme.SCHRIFT)
    f.setPointSizeF(groesse * theme.PT)
    f.setBold(fett)
    return f


class Diagramm(QWidget):
    """Liniendiagramm mit einer y-Achse und höchstens zwei Reihen."""
    gewaehlt = Signal(float)                    # x-Wert unter dem Mausklick

    def __init__(self, titel, xname="Frequenz", yname="", xeinheit="GHz", yeinheit="", stellen=(3, 1)):
        super().__init__()
        self.titel, self.xname, self.yname, self.xe, self.ye, self.stellen = titel, xname, yname, xeinheit, yeinheit, stellen
        self.leer = "Noch kein Ergebnis"
        self.maus = None
        self.setMouseTracking(True)
        self.setMinimumSize(250, 170)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.leeren()

    def leeren(self):
        self.reihen, self.punkte, self.linien, self.bereiche, self.grenzen = [], [], [], [], []
        self.xlim = self.ylim = None
        self.flaeche = False
        self.blass = False
        self.update()

    def linie(self, x, y, name, farbe=theme.REIHE_1):
        self.reihen.append((np.asarray(x, float), np.asarray(y, float), name, farbe))

    def punkt(self, x, y, name):
        self.punkte.append((float(x), float(y), name))

    def senkrechte(self, x, name):
        self.linien.append((float(x), name))

    def bereich(self, a, b, name):
        """Hinterlegter x-Bereich, zum Beispiel die nutzbare Bandbreite."""
        self.bereiche.append((float(a), float(b), name))

    def grenze(self, y, name):
        self.grenzen.append((float(y), name))

    # --------------------------------------------------------------------- Zeichnen
    def paintEvent(self, _):
        self.zeichne(QPainter(self), QRectF(self.rect()))

    def zeichne(self, p: QPainter, r: QRectF, maus=True):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(schrift(9.5, True))
        p.setPen(QColor(theme.TEXT))
        oben = r.top()
        if self.titel:
            p.drawText(QRectF(r.left() + 2, r.top(), r.width(), 20), Qt.AlignmentFlag.AlignVCenter, self.titel)
            oben += 24
        p.setFont(schrift(8))
        fm = p.fontMetrics()
        if not self.reihen:
            p.setPen(QColor(theme.TEXT_GEDAEMPFT))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.leer)
            return
        if len(self.reihen) > 1:                       # Legende nur bei zwei Reihen
            x = r.left() + 2
            for _, _, name, farbe in self.reihen:
                p.setPen(QPen(QColor(farbe), 2))
                p.drawLine(QPointF(x, oben + 8), QPointF(x + 14, oben + 8))
                p.setPen(QColor(theme.TEXT_GEDAEMPFT))
                p.drawText(QPointF(x + 19, oben + 12), name)
                x += 19 + fm.horizontalAdvance(name) + 16
            oben += 20
        x0, x1 = self.xlim or (min(a.min() for a, *_ in self.reihen), max(a.max() for a, *_ in self.reihen))
        y0, y1 = self.ylim or (min(np.nanmin(b) for _, b, *_ in self.reihen), max(np.nanmax(b) for _, b, *_ in self.reihen))
        if not self.ylim:
            d = (y1 - y0) or 1
            y0, y1 = (0 if 0 <= y0 < 0.4 * y1 else y0 - 0.05 * d), y1 + 0.15 * d
        ty, sty = teilung(y0, y1, max(3, min(6, int((r.height() - 70) / 30))))
        breit = max(fm.horizontalAdvance(z(t, sty)) for t in ty) + 8
        a = QRectF(r.left() + breit, oben + 14, max(r.width() - breit - 10, 10), max(r.bottom() - oben - 14 - 34, 10))
        X = lambda v: a.left() + (v - x0) / (x1 - x0) * a.width()          # noqa: E731
        Y = lambda v: a.bottom() - (v - y0) / (y1 - y0) * a.height()       # noqa: E731
        for u, v, name in self.bereiche:
            q = QRectF(QPointF(max(X(u), a.left()), a.top()), QPointF(min(X(v), a.right()), a.bottom()))
            if q.width() > 0:
                p.fillRect(q, QColor(53, 208, 186, 26))
        p.setPen(QColor(theme.TEXT_GEDAEMPFT))
        p.drawText(QPointF(r.left() + 2, oben + 8), self.yname + (f" [{self.ye}]" if self.ye else ""))
        for t in ty:
            p.setPen(QPen(QColor(theme.LINIE), 1))
            p.drawLine(QPointF(a.left(), Y(t)), QPointF(a.right(), Y(t)))
            p.setPen(QColor(theme.TEXT_GEDAEMPFT))
            p.drawText(QRectF(r.left(), Y(t) - 8, breit - 6, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, z(t, sty))
        tx, stx = teilung(x0, x1, max(3, int(a.width() / 62)))
        for t in tx:
            p.drawText(QRectF(X(t) - 30, a.bottom() + 4, 60, 14), Qt.AlignmentFlag.AlignHCenter, z(t, stx))
        p.drawText(QRectF(a.left(), a.bottom() + 18, a.width(), 15), Qt.AlignmentFlag.AlignHCenter, self.xname + (f" [{self.xe}]" if self.xe else ""))
        for v, name in self.grenzen:
            if y0 < v < y1:
                p.setPen(QPen(QColor(theme.TEXT_GEDAEMPFT), 1, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(a.left(), Y(v)), QPointF(a.right(), Y(v)))
                p.setPen(QColor(theme.TEXT_GEDAEMPFT))
                p.drawText(QPointF(a.right() - fm.horizontalAdvance(name) - 4, Y(v) - 4), name)
        belegt = []
        for v, name in sorted(self.linien):
            if not x0 <= v <= x1:
                continue
            p.setPen(QPen(QColor(theme.AMBER), 1.4, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(X(v), a.top()), QPointF(X(v), a.bottom()))
            w = fm.horizontalAdvance(name)
            lx = X(v) + 5 if X(v) + w + 6 < a.right() else X(v) - w - 5
            ly = a.top() + 11
            while any(abs(ly - q) < 12 and lx < e and lx + w > s for q, s, e in belegt):
                ly += 13
            belegt.append((ly, lx, lx + w))
            p.setPen(QColor(theme.TEXT))
            p.drawText(QPointF(lx, ly), name)
        p.save()
        p.setClipRect(a.adjusted(-2, -2, 2, 2))
        for xs, ys, _, farbe in self.reihen:
            w, neu = QPainterPath(), True
            for u, v in zip(xs, ys):
                if not np.isfinite(v):
                    neu = True
                    continue
                q = QPointF(X(u), Y(v))
                w.moveTo(q) if neu else w.lineTo(q)
                neu = False
            c = QColor(farbe)
            if self.blass:
                c.setAlpha(130)
            if self.flaeche and len(self.reihen) == 1:
                voll = QPainterPath(w)
                voll.lineTo(X(xs[-1]), a.bottom())
                voll.lineTo(X(xs[0]), a.bottom())
                voll.closeSubpath()
                f = QColor(farbe)
                f.setAlpha(38)
                p.fillPath(voll, f)
            p.setPen(QPen(c, 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(w)
        p.restore()
        for u, v, name in self.punkte:
            if not x0 <= u <= x1:
                continue
            q = QPointF(X(u), min(max(Y(v), a.top()), a.bottom()))
            p.setPen(QPen(QColor(theme.KARTE), 2))
            p.setBrush(QColor(theme.TEXT))
            p.drawEllipse(q, 5, 5)
            w = fm.horizontalAdvance(name)
            lx = q.x() + 9 if q.x() + w + 12 < a.right() else q.x() - w - 9
            ly = min(max(q.y() + 4, a.top() + 9), a.bottom() - 4)
            if any(abs(ly - b) < 12 and lx < e and lx + w > s for b, s, e in belegt):
                ly += 14
            h = QPainterPath()                                            # Kontur, damit die Schrift über der Linie lesbar bleibt
            h.addText(QPointF(lx, ly), p.font(), name)
            p.strokePath(h, QPen(QColor(theme.KARTE), 3))
            p.fillPath(h, QColor(theme.TEXT))
        if maus and self.maus is not None and a.left() <= self.maus.x() <= a.right():
            self._fadenkreuz(p, a, X, Y, x0, x1)
        self._x = lambda px: x0 + (px - a.left()) / a.width() * (x1 - x0)

    def _fadenkreuz(self, p, a, X, Y, x0, x1):
        v = x0 + (self.maus.x() - a.left()) / a.width() * (x1 - x0)
        p.setPen(QPen(QColor(theme.TEXT_GEDAEMPFT), 1))
        p.drawLine(QPointF(self.maus.x(), a.top()), QPointF(self.maus.x(), a.bottom()))
        zeilen = [f"{self.xname}: {z(v, self.stellen[0])} {self.xe}".strip()]
        for xs, ys, name, farbe in self.reihen:
            if xs[0] <= v <= xs[-1]:
                w = float(np.interp(v, xs, ys))
                zeilen.append(f"{name}: {z(w, self.stellen[1])} {self.ye}".strip())
                p.setPen(QPen(QColor(theme.KARTE), 2))
                p.setBrush(QColor(farbe))
                p.drawEllipse(QPointF(X(v), min(max(Y(w), a.top()), a.bottom())), 4.5, 4.5)
        fm = p.fontMetrics()
        b, h = max(fm.horizontalAdvance(t) for t in zeilen) + 16, 15 * len(zeilen) + 8
        x = self.maus.x() + 12 if self.maus.x() + b + 14 < a.right() else self.maus.x() - b - 12
        k = QRectF(x, max(a.top(), min(self.maus.y() - h / 2, a.bottom() - h)), b, h)
        p.setPen(QPen(QColor(theme.LINIE), 1))
        p.setBrush(QColor(theme.FELD))
        p.drawRoundedRect(k, 5, 5)
        p.setPen(QColor(theme.TEXT))
        for i, t in enumerate(zeilen):
            p.drawText(QPointF(k.left() + 8, k.top() + 15 + 15 * i), t)

    def mouseMoveEvent(self, ev):
        self.maus = ev.position()
        self.update()

    def mousePressEvent(self, ev):
        if self.reihen and hasattr(self, "_x"):
            self.gewaehlt.emit(float(self._x(ev.position().x())))

    def leaveEvent(self, _):
        self.maus = None
        self.update()


SCHNITTE = {"ebene": ("In der Plattenebene", "0° = x-Richtung"), "xz": ("Schnitt längs x", "0° = nach oben"), "yz": ("Schnitt längs y", "0° = nach oben")}

SCHNITTE_DRAHT = {"ebene": ("Waagerecht rundum", "0° = x-Richtung"), "xz": ("Senkrecht, längs x", "0° = nach oben"), "yz": ("Senkrecht, längs y", "0° = nach oben")}

def schnitt(richtfaktor, art):
    """Winkel (rad, im Uhrzeigersinn von oben bei xz/yz, gegen den Uhrzeigersinn von rechts in der Ebene) und Werte."""
    n = len(PHI)
    if art == "ebene":
        return np.append(PHI, 2 * np.pi), np.append(richtfaktor[len(THETA) // 2], richtfaktor[len(THETA) // 2, 0])
    j = 0 if art == "xz" else n // 4
    v, h = richtfaktor[:, j], richtfaktor[:, (j + n // 2) % n]
    return np.concatenate([THETA, 2 * np.pi - THETA[::-1][1:]]), np.concatenate([v, h[::-1][1:]])


class Richtdiagramm(QWidget):
    """Gewinn über dem Winkel in einer Schnittebene, auf Wunsch mit dem gewünschten Verlauf."""

    def __init__(self, art="ebene", titel=True):
        super().__init__()
        self.art, self.mit_titel = art, titel
        self.namen = SCHNITTE
        self.muster: Muster | None = None
        self.wunsch = None                       # gleiche Form wie richtfaktor
        self.maus = None
        self.setMouseTracking(True)
        self.setMinimumSize(150, 160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def setze(self, muster, wunsch=None):
        self.muster, self.wunsch = muster, wunsch
        self.update()

    def paintEvent(self, _):
        self.zeichne(QPainter(self), QRectF(self.rect()))

    def zeichne(self, p, r: QRectF, maus=True):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        oben = r.top()
        if self.mit_titel:
            p.setFont(schrift(9.5, True))
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(r.left() + 2, oben, r.width(), 20), Qt.AlignmentFlag.AlignVCenter, self.namen[self.art][0])
            oben += 20
        p.setFont(schrift(8))
        fm = p.fontMetrics()
        if self.muster is None:
            p.setPen(QColor(theme.TEXT_GEDAEMPFT))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, "Noch kein Ergebnis")
            return
        R = min(r.width() / 2 - 26, (r.bottom() - oben) / 2 - 17)
        if R < 20:
            return
        m = QPointF(r.center().x(), oben + (r.bottom() - oben) / 2)
        g = 10 ** (self.muster.gewinn / 10) / self.muster.d_max
        spitze = 5 * math.ceil(self.muster.gewinn / 5 + 0.05)
        unten = spitze - 30
        rad = lambda db: R * float(np.clip((db - unten) / (spitze - unten), 0, 1))          # noqa: E731
        ebene = self.art == "ebene"

        def ort(w, q):
            return QPointF(m.x() + q * math.cos(w), m.y() - q * math.sin(w)) if ebene else QPointF(m.x() + q * math.sin(w), m.y() - q * math.cos(w))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for db in range(unten + 10, spitze + 1, 10):
            p.setPen(QPen(QColor(theme.LINIE), 1))
            p.drawEllipse(m, rad(db), rad(db))
        for w in range(0, 360, 30):
            p.setPen(QPen(QColor(theme.LINIE), 1))
            p.drawLine(m, ort(math.radians(w), R))
            if w % 90 == 0:
                t = f"{w}°"
                q = ort(math.radians(w), R + 11)
                p.setPen(QColor(theme.TEXT_GEDAEMPFT))
                p.drawText(QRectF(q.x() - 20, q.y() - 8, 40, 16), Qt.AlignmentFlag.AlignCenter, t)
        if self.wunsch is not None:
            w, v = schnitt(self.wunsch / self.wunsch.max(), self.art)
            k = QPainterPath()
            for i, (a, b) in enumerate(zip(w, v)):
                q = ort(a, rad(self.muster.gewinn + 10 * math.log10(max(b, 1e-6))))
                k.lineTo(q) if i else k.moveTo(q)
            p.setPen(QPen(QColor(theme.TEXT_GEDAEMPFT), 1.4, Qt.PenStyle.DashLine))
            p.drawPath(k)
        w, v = schnitt(self.muster.richtfaktor, self.art)
        db = 10 * np.log10(np.maximum(v * g, 1e-9))
        k = QPainterPath()
        for i, (a, b) in enumerate(zip(w, db)):
            q = ort(a, rad(b))
            k.lineTo(q) if i else k.moveTo(q)
        k.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        f = QColor(theme.REIHE_1)
        f.setAlpha(46)
        p.setBrush(f)
        p.drawPath(k)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(theme.REIHE_1), 2))
        p.drawPath(k)
        for q in range(unten + 10, spitze + 1, 10):                         # Beschriftung der Kreise auf 45 Grad, über der Kurve
            o = ort(math.radians(45 if ebene else 45), rad(q))
            t = z(q, 0) + (" dBi" if q == spitze else "")
            b = fm.horizontalAdvance(t)
            p.fillRect(QRectF(o.x() - b / 2 - 2, o.y() - 7, b + 4, 13), QColor(15, 18, 22, 190))
            p.setPen(QColor(theme.TEXT_GEDAEMPFT))
            p.drawText(QRectF(o.x() - b / 2 - 2, o.y() - 8, b + 4, 15), Qt.AlignmentFlag.AlignCenter, t)
        if maus and self.maus is not None:
            d = self.maus - m
            if math.hypot(d.x(), d.y()) < R + 14:
                a = math.atan2(-d.y(), d.x()) if ebene else math.atan2(d.x(), -d.y())
                a %= 2 * math.pi
                b = float(np.interp(a, w, db))
                p.setPen(QPen(QColor(theme.TEXT_GEDAEMPFT), 1))
                p.drawLine(m, ort(a, R))
                p.setPen(QPen(QColor(theme.KARTE), 2))
                p.setBrush(QColor(theme.REIHE_1))
                p.drawEllipse(ort(a, rad(b)), 4.5, 4.5)
                t = f"{math.degrees(a):.0f}°: {z(b, 1)} dBi"
                br = fm.horizontalAdvance(t) + 14
                q = QRectF(min(max(self.maus.x() + 10, r.left()), r.right() - br), max(self.maus.y() - 24, r.top()), br, 19)
                p.setPen(QPen(QColor(theme.LINIE), 1))
                p.setBrush(QColor(theme.FELD))
                p.drawRoundedRect(q, 5, 5)
                p.setPen(QColor(theme.TEXT))
                p.drawText(q, Qt.AlignmentFlag.AlignCenter, t)

    def mouseMoveEvent(self, ev):
        self.maus = ev.position()
        self.update()

    def leaveEvent(self, _):
        self.maus = None
        self.update()

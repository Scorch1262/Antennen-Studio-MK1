"""Zeichenfläche: Umriss der Platte zeichnen und bearbeiten, Kupfer und Stromverteilung anzeigen, Speisepunkt anklicken."""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget
from shapely.geometry import LineString, Point, Polygon

from ..kern.text import z
from . import theme
from .ansicht3d import skala_farben
from .bausteine import legende_malen
from .diagramm import schrift

WAHL, POLYGON, FREIHAND, RECHTECK, KREIS, BOHRUNG = "wahl", "polygon", "freihand", "rechteck", "kreis", "bohrung"
HILFE = {
    WAHL: "Punkte ziehen, Doppelklick auf eine Kante fügt einen Punkt ein, Entf löscht den gewählten",
    POLYGON: "Ecken nacheinander anklicken, Doppelklick oder Klick auf den ersten Punkt schließt den Umriss, Esc bricht ab",
    FREIHAND: "Umriss mit gedrückter Maustaste in einem Zug zeichnen",
    RECHTECK: "Von einer Ecke zur gegenüberliegenden ziehen",
    KREIS: "Vom Mittelpunkt nach außen ziehen",
    BOHRUNG: "Klick setzt eine Bohrung, Klick auf eine vorhandene entfernt sie",
}


def pfad_aus(form) -> QPainterPath:
    p = QPainterPath()
    p.setFillRule(Qt.FillRule.OddEvenFill)
    if form is None or form.is_empty:
        return p
    for g in getattr(form, "geoms", [form]):
        for r in (g.exterior, *g.interiors):
            p.addPolygon(QPolygonF([QPointF(x, y) for x, y in np.asarray(r.coords)[:, :2]]))
            p.closeSubpath()
    return p


class Plattenfeld(QWidget):
    umriss_geaendert = Signal(bool)              # True: Bearbeitung abgeschlossen, False: noch beim Ziehen
    geklickt = Signal(float, float)              # Speisepunkt setzen (mm)
    anschluss_gezogen = Signal(float, float, bool)       # neue Lage der Buchse (mm), True: losgelassen
    meldung = Signal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(260, 220)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.bearbeiten = True                   # Entwurf: Umriss änderbar
        self.werkzeug = WAHL
        self.raster = 1.0                        # mm, 0 = frei
        self.punkte: list[tuple[float, float]] = []
        self.kreis = None                        # (x, y, r), wenn der Umriss ein Kreis ist
        self.loecher: list[tuple[float, float, float]] = []
        self.ausschnitte: list = []              # nicht runde Aussparungen (Punktlisten)
        self.bohrung = 3.2
        self.umriss = None                       # nur Anzeige (Platine prüfen)
        self.lagen = []                          # (Pfad, Farbe, Name, z)
        self.rechenpfad = None
        self.vias, self.speisung, self.anschluss = [], None, None
        self.buchse = None                       # anschluss.Eingebaut
        self._buchse_zug = None                  # Abstand Maus zu Signalpad beim Verschieben
        self._buchse_ziel = None
        self._ueber = False                      # Maus steht über der Buchse
        self.unterseite = False
        self.ergebnis, self.nummer, self.strom_an, self.laeuft = None, 0, False, True
        self.bemassung = True
        self.speisewahl = False                  # nächster Klick setzt den Speisepunkt
        self.k, self.mx, self.my = 6.0, 0.0, 0.0
        self._entwurf, self._zug, self._gewaehlt, self._maus, self._pan = [], None, None, None, None
        self._j = self._skala = None
        self._eingepasst = False
        self._takt = QTimer(self)
        self._takt.timeout.connect(self.update)
        self._t0 = time.time()

    # ------------------------------------------------------------------ Umriss
    def polygon(self) -> Polygon | None:
        """Aktueller Umriss mit Bohrungen; None, wenn er nicht geschlossen ist."""
        if not self.bearbeiten:
            return self.umriss
        if self.kreis:
            p = Point(self.kreis[0], self.kreis[1]).buffer(self.kreis[2], 32)
        elif len(self.punkte) >= 3:
            p = Polygon(self.punkte)
        else:
            return None
        if not p.is_valid or p.area < 1:
            return None
        for x, y, d in self.loecher:
            p = p.difference(Point(x, y).buffer(d / 2, 16))
        for a in self.ausschnitte:
            p = p.difference(Polygon(a))
        if p.geom_type != "Polygon":
            p = max(p.geoms, key=lambda g: g.area)
        return p

    def setze_umriss(self, p: Polygon, einpassen=True):
        """Übernimmt einen fremden Umriss (Datei, Vorlage) zum Bearbeiten."""
        from ..kern.export_step import _kreis
        k = _kreis(p.exterior)
        self.kreis = k
        self.punkte = [] if k else [(round(x, 3), round(y, 3)) for x, y in np.asarray(p.exterior.simplify(0.02).coords)[:-1]]
        self.loecher, self.ausschnitte = [], []
        for r in p.interiors:
            q = _kreis(r)
            if q:
                self.loecher.append((q[0], q[1], round(2 * q[2], 3)))
            else:
                self.ausschnitte.append([tuple(c) for c in np.asarray(r.simplify(0.02).coords)[:-1]])
        self._gewaehlt = None
        if einpassen:
            self.einpassen()
        self.update()

    def groesse_setzen(self, b, h):
        """Skaliert den Umriss auf Breite × Höhe; ein Kreis wird dabei zum Vieleck, wenn die Maße ungleich sind."""
        p = self.polygon()
        if p is None:
            return
        x0, y0, x1, y1 = p.bounds
        if self.kreis:
            if abs(b - h) < 1e-6 or abs(b - (x1 - x0)) < 1e-6 or abs(h - (y1 - y0)) < 1e-6:
                d = b if abs(b - (x1 - x0)) > 1e-6 else h
                self.kreis = (self.kreis[0], self.kreis[1], d / 2)
        else:
            fx, fy = b / (x1 - x0), h / (y1 - y0)
            f = lambda q: (round(x0 + (q[0] - x0) * fx, 4), round(y0 + (q[1] - y0) * fy, 4))           # noqa: E731
            self.punkte = [f(q) for q in self.punkte]
            self.loecher = [(*f(q), q[2]) for q in self.loecher]
            self.ausschnitte = [[f(q) for q in a] for a in self.ausschnitte]
        self.einpassen()
        self.umriss_geaendert.emit(True)

    # ------------------------------------------------------------------ Anzeige
    def setze_kupfer(self, lagen, vias=(), speisung=None, anschluss=None, dicke=1.6, rechnung=None, buchse=None):
        """rechnung: oberes Kupfer, wie es in die Rechnung eingeht (ohne verlängerte Zuleitung); nur dort gibt es Ströme."""
        self.lagen = []
        self.rechenpfad = pfad_aus(rechnung) if rechnung is not None else None
        innen = 0
        for q in lagen:
            if q.z > dicke / 2 and q.name == "Kupfer oben" or q.name == "Kupfer oben":
                farbe = theme.KUPFER
            elif q.name == "Kupfer unten":
                farbe = theme.KUPFER_UNTEN
            else:
                farbe = theme.KUPFER_INNEN
                innen += 1
            self.lagen.append((pfad_aus(q.form), farbe, q.name, q.z))
        self.vias, self.speisung, self.anschluss, self.buchse = list(vias), speisung, anschluss, buchse
        self.update()

    def setze_ergebnis(self, e, nummer=0):
        self.ergebnis, self.nummer, self._j = e, nummer, None
        self._skala = None
        self._takt_pruefen()
        self.update()

    def zeige_strom(self, an, laeuft=True):
        self.strom_an, self.laeuft = an, laeuft
        self._takt_pruefen()
        self.update()

    def _takt_pruefen(self):
        if self.strom_an and self.laeuft and self.ergebnis is not None and self.isVisible():
            self._takt.start(40)
        else:
            self._takt.stop()

    def showEvent(self, _):
        self._takt_pruefen()

    def hideEvent(self, _):
        self._takt.stop()

    def einpassen(self):
        p = self.polygon() if self.bearbeiten else self.umriss
        if p is None or p.is_empty:
            b = (0, 0, 60, 40)
        else:
            b = p.bounds
        w, h = max(b[2] - b[0], 1), max(b[3] - b[1], 1)
        self.k = max(0.2, min((self.width() - 90) / w, (self.height() - 84) / h))
        self.mx, self.my = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        self.update()

    def resizeEvent(self, _):
        self.einpassen()

    # ------------------------------------------------------------------ Umrechnung
    def _bild(self, x, y) -> QPointF:
        s = -1 if self.unterseite else 1
        return QPointF(self.width() / 2 + s * (x - self.mx) * self.k, self.height() / 2 - (y - self.my) * self.k)

    def _welt(self, p) -> tuple[float, float]:
        s = -1 if self.unterseite else 1
        return self.mx + s * (p.x() - self.width() / 2) / self.k, self.my - (p.y() - self.height() / 2) / self.k

    def _fang(self, p, frei=False) -> tuple[float, float]:
        x, y = self._welt(p)
        if self.raster and not frei:
            return round(x / self.raster) * self.raster, round(y / self.raster) * self.raster
        return round(x, 2), round(y, 2)

    # ------------------------------------------------------------------ Zeichnen
    def paintEvent(self, _):
        self.zeichne(QPainter(self))

    def zeichne(self, p):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(theme.FELD))
        self._rasterlinien(p)
        platte = self.polygon()
        p.save()
        p.translate(self.width() / 2, self.height() / 2)
        s = -1 if self.unterseite else 1
        p.scale(s * self.k, -self.k)
        p.translate(-self.mx, -self.my)
        duenn = 1 / self.k
        rand = pfad_aus(platte)
        p.fillPath(rand, QColor(theme.PLATTE))
        reihenfolge = sorted(self.lagen, key=lambda q: q[3], reverse=self.unterseite)
        for n, (pf, farbe, name, _) in enumerate(reihenfolge):
            oben = n == len(reihenfolge) - 1
            c = QColor(farbe)
            c.setAlpha(255 if oben and len(reihenfolge) > 1 or len(reihenfolge) == 1 else 120)
            p.fillPath(pf, c)
            if self.strom_an and self.ergebnis is not None and name in self.ergebnis.stroeme:
                self._strom_malen(p, self.rechenpfad if name == "Kupfer oben" and self.rechenpfad is not None else pf, name, 1.0 if oben else 0.55)
        self._pads_malen(p, duenn)
        for v in self.vias:
            p.setPen(QPen(QColor("#E8C49A"), 0.12))
            p.setBrush(QColor(theme.FELD))
            p.drawEllipse(QPointF(v.x, v.y), v.d / 2, v.d / 2)
        if platte is not None:
            p.setPen(QPen(QColor(theme.TEAL if self.bearbeiten else theme.TEXT_GEDAEMPFT), 1.6 * duenn))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(rand)
        p.restore()
        self._speisung_malen(p)
        if self.bearbeiten:
            self._bearbeitung_malen(p, platte)
        if platte is not None and self.bemassung:
            self._masse_malen(p, platte)
        self._beschriften(p)

    def _pads_malen(self, p, duenn):
        """Lötflächen, Bestückungsdruck und Umriss der Buchse (Koordinaten in mm)."""
        b = self.buchse
        if b is None:
            return
        gegen, vorn = (b.maske_oben, b.maske_unten) if self.unterseite else (b.maske_unten, b.maske_oben)
        gold = QColor(theme.LOETFLAECHE)
        gold.setAlpha(70)
        p.fillPath(pfad_aus(gegen), gold)
        gold.setAlpha(235)
        p.fillPath(pfad_aus(vorn), gold)
        p.fillPath(pfad_aus(b.druck_unten if self.unterseite else b.druck_oben), QColor("#F2F4F5"))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(theme.TEXT_GEDAEMPFT), 1.1 * duenn, Qt.PenStyle.SolidLine if b.unterseite == self.unterseite else Qt.PenStyle.DashLine))
        for f in b.schatten:
            p.drawPath(pfad_aus(f))
        if self.bearbeiten and b.beweglich and (self._ueber or self._buchse_zug is not None):
            p.setPen(QPen(QColor(theme.AMBER), 1.8 * duenn))
            p.drawPath(pfad_aus(b.hof))

    def _rasterlinien(self, p):
        schritt = next(s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if s * self.k >= 12)
        x0, y1 = self._welt(QPointF(0, 0))
        x1, y0 = self._welt(QPointF(self.width(), self.height()))
        x0, x1 = min(x0, x1), max(x0, x1)
        for n in range(math.floor(x0 / schritt), math.ceil(x1 / schritt) + 1):
            q = self._bild(n * schritt, 0).x()
            p.setPen(QPen(QColor(255, 255, 255, 22 if n % 5 == 0 else 9), 1))
            p.drawLine(QPointF(q, 0), QPointF(q, self.height()))
        for n in range(math.floor(y0 / schritt), math.ceil(y1 / schritt) + 1):
            q = self._bild(0, n * schritt).y()
            p.setPen(QPen(QColor(255, 255, 255, 22 if n % 5 == 0 else 9), 1))
            p.drawLine(QPointF(0, q), QPointF(self.width(), q))

    def _strom_feld(self, name):
        """Rasterbild der Stromdichte (komplex, je 0,3 bis 1 mm), einmal je Frequenz berechnet."""
        if self._j is None:
            self._j, self._skala = {}, None
        if name not in self._j:
            e = self.ergebnis
            jx, jy = (q[self.nummer] for q in e.stroeme[name])
            p = self.polygon()
            if p is None:
                return None
            x0, y0, x1, y1 = p.bounds
            d = max((x1 - x0), (y1 - y0)) / 320
            X, Y = np.meshgrid(np.arange(x0, x1, d) + d / 2, np.arange(y0, y1, d) + d / 2)
            a = math.radians(-e.drehung)
            u = e.mitte[0] + math.cos(a) * (X - e.mitte[0]) - math.sin(a) * (Y - e.mitte[1])
            v = e.mitte[1] + math.sin(a) * (X - e.mitte[0]) + math.cos(a) * (Y - e.mitte[1])
            xm, ym = (e.x[1:] + e.x[:-1]) / 2, (e.y[1:] + e.y[:-1]) / 2
            i, j = (np.clip(np.searchsorted(g, w) - 1, 0, len(g) - 2) for g, w in ((xm, u), (ym, v)))
            fu, fv = np.clip((u - xm[i]) / (xm[i + 1] - xm[i]), 0, 1), np.clip((v - ym[j]) / (ym[j + 1] - ym[j]), 0, 1)
            glatt = lambda q: (1 - fu) * ((1 - fv) * q[i, j] + fv * q[i, j + 1]) + fu * ((1 - fv) * q[i + 1, j] + fv * q[i + 1, j + 1])     # noqa: E731
            self._j[name] = (glatt(jx), glatt(jy), (x0, y0, X.shape[1] * d, X.shape[0] * d))
        return self._j[name]

    def strom_skala(self) -> float:
        """Vollausschlag der Farbskala in A/m, bezogen auf 1 W Sendeleistung."""
        if self._j is None:
            for n in self.ergebnis.stroeme:
                self._strom_feld(n)
        if self._skala is None:
            w = [np.sqrt(np.abs(a) ** 2 + np.abs(b) ** 2).ravel() for a, b, _ in (q for q in self._j.values() if q)]
            w = np.concatenate(w) if w else np.array([1.0])
            self._skala = 0.9 * float(w.max())
        return self._skala or 1.0

    def _strom_malen(self, p, pfad, name, deck):
        q = self._strom_feld(name)
        if q is None:
            return
        jx, jy, (x0, y0, b, h) = q
        if self.laeuft:
            w = np.exp(1j * 2 * math.pi * 0.5 * (time.time() - self._t0))
            a = np.sqrt((jx * w).real ** 2 + (jy * w).real ** 2)
        else:
            a = np.sqrt(np.abs(jx) ** 2 + np.abs(jy) ** 2)
        if not hasattr(self, "_lut"):
            self._lut = (skala_farben(theme.SKALA_STROM, np.linspace(0, 1, 256)) * 255).astype(np.uint8)
        n = np.clip(np.sqrt(a / self.strom_skala()) * 255, 0, 255).astype(np.uint8)
        rgb = np.empty((*n.shape, 4), np.uint8)
        rgb[..., :3] = self._lut[n][..., ::-1]
        rgb[..., 3] = 255
        rgb = np.ascontiguousarray(rgb[::-1])
        bild = QImage(rgb.data, n.shape[1], n.shape[0], 4 * n.shape[1], QImage.Format.Format_ARGB32).copy()
        p.save()
        p.setClipPath(pfad)
        p.setOpacity(deck)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.translate(x0, y0 + h)
        p.scale(1, -1)
        p.drawImage(QRectF(0, 0, b, h), bild)
        p.restore()

    def _speisung_malen(self, p):
        if self.speisung is None:
            return
        s = self.speisung
        a, b = self._bild(*s.p[:2]), self._bild(*s.n[:2])
        m = (a + b) / 2
        if self.buchse is not None:                                          # die Buchse zeigt selbst, wo eingespeist wird
            q = self.buchse
            x0, y0, x1, y1 = q.hof.bounds
            c, s = math.cos(math.radians(q.winkel)), math.sin(math.radians(q.winkel))
            p.setFont(schrift(8))
            b = p.fontMetrics().horizontalAdvance(q.kurz) + 10
            if q.wahl.art == "sma_kante":                                    # vor der Kante ragt die Buchse hinaus, das Schild kommt daneben
                o = self._bild((x0 + x1) / 2, y1) + QPointF(-b / 2, -14) if abs(c) > 0.7 else self._bild(x0 if self.unterseite else x1, (y0 + y1) / 2) + QPointF(6, 0)
            elif abs(c) > 0.7:                                               # Schild auf die Seite, zu der keine Leitung geht
                o = self._bild(x0 if c > 0 else x1, (y0 + y1) / 2)
                o += QPointF(-b - 6 if (c > 0) != self.unterseite else 6, 0)
            else:
                o = self._bild((x0 + x1) / 2, y0 if s > 0 else y1) + QPointF(-b / 2, 14 if s > 0 else -14)
            self._schild(p, o, q.kurz, theme.AMBER if self._ueber else theme.TEAL)
            return
        p.setPen(QPen(QColor(theme.DUNKEL_SCHRIFT), 4.5))
        p.drawEllipse(m, 9, 9)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(theme.TEAL), 2.2))
        p.drawEllipse(m, 9, 9)
        p.drawLine(m + QPointF(-4, 0), m + QPointF(4, 0))
        p.drawLine(m + QPointF(0, -4), m + QPointF(0, 4))
        self._schild(p, m + QPointF(15, -15), "Speisung", theme.TEAL)

    def _schild(self, p, o, t, farbe=theme.TEXT):
        p.setFont(schrift(8))
        b = p.fontMetrics().horizontalAdvance(t) + 10
        q = QRectF(min(max(o.x(), 2), self.width() - b - 2), min(max(o.y() - 9, 2), self.height() - 20), b, 17)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(15, 18, 22, 210))
        p.drawRoundedRect(q, 4, 4)
        p.setPen(QColor(farbe))
        p.drawText(q, Qt.AlignmentFlag.AlignCenter, t)

    def _bearbeitung_malen(self, p, platte):
        for x, y, d in self.loecher:
            p.setPen(QPen(QColor(theme.TEAL), 1.2))
            p.setBrush(QColor(theme.FELD))
            p.drawEllipse(self._bild(x, y), d / 2 * self.k, d / 2 * self.k)
        if self.werkzeug == WAHL:
            for n, q in enumerate(self._griffe()):
                if not self._ist_ecke(n):
                    continue
                p.setPen(QPen(QColor(theme.FELD), 1.5))
                p.setBrush(QColor(theme.AMBER if n == self._gewaehlt else theme.TEAL))
                p.drawEllipse(self._bild(*q), 5.5, 5.5)
        if platte is None and len(self.punkte) >= 3:
            p.setPen(QPen(QColor(theme.ROT), 1.8))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolygon(QPolygonF([self._bild(*q) for q in self.punkte]))
            self._schild(p, QPointF(self.width() / 2 - 100, 30), "Der Umriss überschneidet sich selbst", theme.ROT)
        if self._entwurf:
            e = [self._bild(*q) for q in self._entwurf]
            if self.werkzeug == POLYGON and self._maus is not None:
                e.append(self._bild(*self._fang(self._maus)))
            p.setPen(QPen(QColor(theme.AMBER), 1.8))
            p.setBrush(Qt.BrushStyle.NoBrush)
            if self.werkzeug == KREIS and len(self._entwurf) == 2:
                r = math.dist(*self._entwurf) * self.k
                p.drawEllipse(e[0], r, r)
                self._schild(p, e[1] + QPointF(12, 0), f"Ø {z(2 * math.dist(*self._entwurf), 1)} mm")
            elif self.werkzeug == RECHTECK and len(self._entwurf) == 2:
                p.drawRect(QRectF(e[0], e[1]).normalized())
                a, b = self._entwurf
                self._schild(p, e[1] + QPointF(12, 0), f"{z(abs(a[0] - b[0]), 1)} × {z(abs(a[1] - b[1]), 1)} mm")
            else:
                p.drawPolyline(QPolygonF(e))
                if self.werkzeug == POLYGON:
                    p.setBrush(QColor(theme.AMBER))
                    p.drawEllipse(e[0], 5, 5)
                    if len(e) >= 2:
                        a, b = self._entwurf[-1], self._fang(self._maus) if self._maus is not None else self._entwurf[-1]
                        self._schild(p, e[-1] + QPointF(12, -12), f"{z(math.dist(a, b), 1)} mm")
        if self._zug is not None and self._gewaehlt is not None and self._gewaehlt < len(self._griffe()):
            q = self._griffe()[self._gewaehlt]
            self._schild(p, self._bild(*q) + QPointF(12, -14), f"x {z(q[0], 1)}   y {z(q[1], 1)}")

    def _masse_malen(self, p, platte):
        """Außenmaße mit Maßlinien."""
        x0, y0, x1, y1 = platte.bounds
        a, b = self._bild(x0, y0), self._bild(x1, y1)
        l, r, o, u = min(a.x(), b.x()), max(a.x(), b.x()), min(a.y(), b.y()), max(a.y(), b.y())
        p.setFont(schrift(8.5))
        fm = p.fontMetrics()
        p.setPen(QPen(QColor(theme.TEXT_GEDAEMPFT), 1))
        y = min(u + 16, self.height() - 22)
        p.drawLine(QPointF(l, y), QPointF(r, y))
        x = max(l - 16, 20)
        p.drawLine(QPointF(x, o), QPointF(x, u))
        for q in (l, r):
            p.drawLine(QPointF(q, y - 4), QPointF(q, y + 4))
        for q in (o, u):
            p.drawLine(QPointF(x - 4, q), QPointF(x + 4, q))
        t = z(x1 - x0, 1)
        w = fm.horizontalAdvance(t) + 8
        f = QRectF((l + r) / 2 - w / 2, y - 8, w, 16)
        p.fillRect(f, QColor(theme.FELD))
        p.setPen(QColor(theme.TEXT))
        p.drawText(f, Qt.AlignmentFlag.AlignCenter, t)
        t = z(y1 - y0, 1)
        w = fm.horizontalAdvance(t) + 8
        p.save()
        p.translate(x, (o + u) / 2)
        p.rotate(-90)
        f = QRectF(-w / 2, -8, w, 16)
        p.fillRect(f, QColor(theme.FELD))
        p.drawText(f, Qt.AlignmentFlag.AlignCenter, t)
        p.restore()

    def _beschriften(self, p):
        p.setFont(schrift(8))
        if self.lagen:
            x = 10
            for _, farbe, name, _ in self.lagen:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(QColor(farbe)))
                p.drawRoundedRect(QRectF(x, 10, 10, 10), 2, 2)
                p.setPen(QColor(theme.TEXT_GEDAEMPFT))
                p.drawText(QPointF(x + 15, 19), name)
                x += 15 + p.fontMetrics().horizontalAdvance(name) + 14
        if self.strom_an and self.ergebnis is not None and self._j:
            b = min(190, self.width() - 30)
            legende_malen(p, QRectF(self.width() - b - 8, 26, b, 38), ("Stromdichte bei 1 W", theme.SKALA_STROM, [
                (0, "0"), (1, z(self.strom_skala(), 0) + " A/m")]))
        if self.speisewahl:
            self._schild(p, QPointF(10, 36), "Speisepunkt anklicken", theme.AMBER)

    # ------------------------------------------------------------------ Maus
    def _griffe(self):
        if self.kreis:
            x, y, r = self.kreis
            return [(x, y), (x + r, y)]
        return self.punkte

    def _ist_ecke(self, n) -> bool:
        """Bei Umrissen mit vielen Punkten (Bögen aus einer Datei) bekommen nur echte Ecken einen Griff."""
        q = self._griffe()
        if len(q) <= 48:
            return True
        a, b, c = q[n - 1], q[n], q[(n + 1) % len(q)]
        w = math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(b[1] - a[1], b[0] - a[0])
        return abs(math.degrees((w + math.pi) % (2 * math.pi) - math.pi)) > 14

    def werkzeug_setzen(self, w):
        self.werkzeug, self._entwurf, self._zug = w, [], None
        self.setCursor(Qt.CursorShape.ArrowCursor if w == WAHL else Qt.CursorShape.CrossCursor)
        self.meldung.emit(HILFE[w])
        self.update()

    def _griff_bei(self, p):
        best, d = None, 11.0
        for n, q in enumerate(self._griffe()):
            if not self._ist_ecke(n):
                continue
            e = self._bild(*q) - p
            if (w := math.hypot(e.x(), e.y())) < d:
                best, d = n, w
        return best

    def mousePressEvent(self, ev):
        p = ev.position()
        self.setFocus()
        if ev.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan = p
            return
        if self.speisewahl:
            self.geklickt.emit(*self._welt(p))
            return
        if not self.bearbeiten:
            self._pan = p
            return
        q = self._fang(p)
        if self.werkzeug == WAHL and self._griff_bei(p) is None and self._auf_buchse(p):
            w = self._welt(p)
            self._buchse_zug = (self.buchse.ort[0] - w[0], self.buchse.ort[1] - w[1])
            self._gewaehlt = None
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self.werkzeug == WAHL:
            self._gewaehlt = self._griff_bei(p)
            self._zug = p if self._gewaehlt is not None else None
            if self._gewaehlt is None:
                self._pan = p
        elif self.werkzeug == POLYGON:
            if len(self._entwurf) >= 3 and math.hypot(*(self._bild(*self._entwurf[0]) - p).toTuple()) < 12:
                self._abschliessen(self._entwurf)
            elif not self._entwurf or math.dist(self._entwurf[-1], q) > 0.05:
                self._entwurf.append(q)
        elif self.werkzeug == FREIHAND:
            self._entwurf = [self._welt(p)]
        elif self.werkzeug in (RECHTECK, KREIS):
            self._entwurf = [q, q]
        elif self.werkzeug == BOHRUNG:
            x, y = self._welt(p)
            for n, l in enumerate(self.loecher):
                if math.dist((x, y), l[:2]) < max(l[2] / 2, 6 / self.k):
                    self.loecher.pop(n)
                    break
            else:
                self.loecher.append((*q, self.bohrung))
            self.umriss_geaendert.emit(True)
        self.update()

    def mouseMoveEvent(self, ev):
        p = self._maus = ev.position()
        if self._pan is not None:
            d = p - self._pan
            self.mx -= (-1 if self.unterseite else 1) * d.x() / self.k
            self.my += d.y() / self.k
            self._pan = p
        elif self._buchse_zug is not None:
            w = self._welt(p)
            self._buchse_ziel = (w[0] + self._buchse_zug[0], w[1] + self._buchse_zug[1])
            self.anschluss_gezogen.emit(*self._buchse_ziel, False)
        elif self._zug is not None and self._gewaehlt is not None:
            q = self._fang(p, bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier))
            if self.kreis:
                x, y, r = self.kreis
                self.kreis = (*q, r) if self._gewaehlt == 0 else (x, y, max(1.0, math.dist((x, y), q)))
            else:
                self.punkte[self._gewaehlt] = q
            self.umriss_geaendert.emit(False)
        elif self._entwurf and ev.buttons() & Qt.MouseButton.LeftButton:
            if self.werkzeug == FREIHAND:
                q = self._welt(p)
                if math.dist(q, self._entwurf[-1]) * self.k > 3:
                    self._entwurf.append(q)
            elif self.werkzeug in (RECHTECK, KREIS):
                self._entwurf[1] = self._fang(p)
        elif self.werkzeug == WAHL and self.bearbeiten:
            u = self._griff_bei(p) is None and self._auf_buchse(p)
            if u != self._ueber:
                self._ueber = u
                self.setCursor(Qt.CursorShape.OpenHandCursor if u else Qt.CursorShape.ArrowCursor)
        self.update()

    def _auf_buchse(self, p) -> bool:
        b = self.buchse
        return b is not None and b.beweglich and self.bearbeiten and b.hof.buffer(3 / self.k).contains(Point(self._welt(p)))

    def mouseReleaseEvent(self, ev):
        self._pan = None
        if self._buchse_zug is not None:
            self._buchse_zug = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            if self._buchse_ziel is not None:
                w, self._buchse_ziel = self._buchse_ziel, None
                self.anschluss_gezogen.emit(*w, True)
        elif self._zug is not None:
            self._zug = None
            self.umriss_geaendert.emit(True)
        elif self._entwurf and self.werkzeug == FREIHAND:
            e, self._entwurf = self._entwurf, []
            if len(e) > 8:
                l = LineString(e + [e[0]])
                glatt = Polygon(l.simplify(max(0.35, l.length / 400)).coords).buffer(0)
                if glatt.geom_type == "MultiPolygon":
                    glatt = max(glatt.geoms, key=lambda g: g.area)
                if glatt.area > 4:
                    self._abschliessen([(round(x, 2), round(y, 2)) for x, y in np.asarray(glatt.exterior.coords)[:-1]])
        elif len(self._entwurf) == 2 and self.werkzeug in (RECHTECK, KREIS):
            (x0, y0), (x1, y1) = self._entwurf
            self._entwurf = []
            if self.werkzeug == KREIS and math.dist((x0, y0), (x1, y1)) >= 1:
                self.kreis, self.punkte = (x0, y0, math.dist((x0, y0), (x1, y1))), []
                self._fertig()
            elif self.werkzeug == RECHTECK and abs(x1 - x0) >= 1 and abs(y1 - y0) >= 1:
                a, b, c, d = min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)
                self._abschliessen([(a, b), (c, b), (c, d), (a, d)])
        self.update()

    def _abschliessen(self, punkte):
        p = Polygon(punkte)
        self._entwurf = []
        if not p.is_valid or p.area < 1:
            self.meldung.emit("Der Umriss überschneidet sich selbst. Bitte noch einmal zeichnen.")
            return
        self.kreis, self.punkte = None, list(punkte)
        self._fertig()

    def _fertig(self):
        """Neuer Umriss steht: alte Bohrungen außerhalb verwerfen und zurück zum Bearbeiten."""
        self.ausschnitte = []
        roh = Point(*self.kreis[:2]).buffer(self.kreis[2]) if self.kreis else Polygon(self.punkte)
        self.loecher = [q for q in self.loecher if roh.buffer(-q[2] / 2).contains(Point(q[:2]))]
        self.werkzeug_setzen(WAHL)
        self.einpassen()
        self.umriss_geaendert.emit(True)

    def mouseDoubleClickEvent(self, ev):
        if not self.bearbeiten or ev.button() != Qt.MouseButton.LeftButton:
            return
        if self.werkzeug == POLYGON and len(self._entwurf) >= 3:
            self._abschliessen(self._entwurf)
        elif self.werkzeug == WAHL and self.punkte and self._griff_bei(ev.position()) is None and not self._auf_buchse(ev.position()):
            q = self._welt(ev.position())
            n = len(self.punkte)
            d = [LineString([self.punkte[i], self.punkte[(i + 1) % n]]).distance(Point(q)) for i in range(n)]
            i = int(np.argmin(d))
            if d[i] * self.k < 10:
                self.punkte.insert(i + 1, self._fang(ev.position()))
                self._gewaehlt = i + 1
                self.umriss_geaendert.emit(True)
        self.update()

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key.Key_Escape:
            self._entwurf = []
            self.speisewahl = False
        elif ev.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.bearbeiten and self._gewaehlt is not None and not self.kreis and len(self.punkte) > 3:
            self.punkte.pop(self._gewaehlt)
            self._gewaehlt = None
            self.umriss_geaendert.emit(True)
        else:
            super().keyPressEvent(ev)
        self.update()

    def wheelEvent(self, ev):
        a = self._welt(ev.position())
        self.k = min(400.0, max(0.2, self.k * 1.0016 ** ev.angleDelta().y()))
        b = self._welt(ev.position())
        self.mx += a[0] - b[0]
        self.my += a[1] - b[1]
        self.update()
        ev.accept()

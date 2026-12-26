"""Biegeplan als PDF: Übersicht mit Zuschnittliste, dann je Draht eine Zeichnung (wenn möglich 1:1 als Schablone) und die Biegetabelle."""
from __future__ import annotations

import datetime

from PySide6.QtCore import QMarginsF, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPageLayout, QPageSize, QPainter, QPdfWriter, QPen

from .. import APP_NAME, __version__
from ..kern.biegeplan import mm, tabelle
from ..kern.drahtweg import Wendel
from ..kern.text import z
from . import theme
from .drahtbild import PAPIER, zeichne_aufbau, zeichne_schablone, zeichne_teil

DPI = 300
MM = DPI / 25.4
B, H = 210 - 32, 297 - 30                                                     # nutzbare Seite in mm
TINTE, GRAU, LINIE, ZEBRA, TEAL = "#14171C", "#5A6370", "#C9CFD6", "#F3F5F7", "#12806F"


class _Seite:
    def __init__(self, pfad, titel):
        self.w = QPdfWriter(pfad)
        self.w.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
        self.w.setPageMargins(QMarginsF(16, 14, 16, 16), QPageLayout.Unit.Millimeter)
        self.w.setResolution(DPI)
        self.w.setTitle(titel)
        self.w.setCreator(f"{APP_NAME} {__version__}")
        self.p = QPainter()
        if not self.p.begin(self.w):
            raise OSError("Datei ist gesperrt oder der Ordner ist schreibgeschützt")
        self.p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.y, self.nr, self.fuss = 0.0, 1, titel
        self._fuss()

    def schrift(self, pt, fett=False):
        f = QFont(theme.SCHRIFT)
        f.setPointSizeF(pt)
        f.setBold(fett)
        self.p.setFont(f)

    def _fuss(self):
        self.schrift(7.5)
        self.p.setPen(QColor(GRAU))
        r = QRectF(0, (H + 1.5) * MM, B * MM, 5 * MM)
        self.p.drawText(r, Qt.AlignmentFlag.AlignLeft, f"{self.fuss} · {APP_NAME} {__version__}")
        self.p.drawText(r, Qt.AlignmentFlag.AlignRight, f"Seite {self.nr}")

    def neu(self):
        self.w.newPage()
        self.nr += 1
        self.y = 0.0
        self._fuss()

    def platz(self, h):
        if self.y + h > H:
            self.neu()

    def text(self, t, pt=9, fett=False, farbe=TINTE, x=0.0, breite=None, nach=1.2, einzug=0.0):
        self.schrift(pt, fett)
        r = QRectF(x * MM, 0, (breite or B - x) * MM, 1e5)
        fl = Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap
        h = self.p.boundingRect(r, fl, t).height() / MM
        self.platz(h)
        self.schrift(pt, fett)
        self.p.setPen(QColor(farbe))
        self.p.drawText(QRectF(x * MM, self.y * MM, (breite or B - x) * MM, h * MM + 2), fl, t)
        self.y += h + nach

    def tabelle(self, kopf, zeilen, breiten, x=0.0, rechts=()):
        """Tabelle mit umbrechenden Zellen; die Kopfzeile wiederholt sich auf jeder Seite."""
        fl = Qt.TextFlag.TextWordWrap

        def reihe(werte, fett, grund):
            self.schrift(8.2, fett)
            hoch = max(self.p.boundingRect(QRectF(0, 0, (b - 3) * MM, 1e5), Qt.AlignmentFlag.AlignLeft | fl, str(t)).height() for t, b in zip(werte, breiten)) / MM + 2.2
            if self.y + hoch > H:
                self.neu()
                if not fett:
                    reihe(kopf, True, "#E3E8EC")
                self.schrift(8.2, fett)
            if grund:
                self.p.fillRect(QRectF(x * MM, self.y * MM, sum(breiten) * MM, hoch * MM), QColor(grund))
            self.p.setPen(QColor(TINTE))
            l = x
            for n, (t, b) in enumerate(zip(werte, breiten)):
                self.p.drawText(QRectF((l + 1.5) * MM, (self.y + 1.1) * MM, (b - 3) * MM, hoch * MM),
                                (Qt.AlignmentFlag.AlignRight if n in rechts else Qt.AlignmentFlag.AlignLeft) | fl, str(t))
                l += b
            self.y += hoch
        self.platz(14)
        if kopf:
            reihe(kopf, True, "#E3E8EC")
        for n, q in enumerate(zeilen):
            reihe(q, False, ZEBRA if n % 2 else None)
        self.y += 3

    def rahmen(self, h):
        self.platz(h)
        r = QRectF(0, self.y * MM, B * MM, h * MM)
        self.p.setPen(QPen(QColor(LINIE), 0.25 * MM))
        self.p.setBrush(QColor("#FFFFFF"))
        self.p.drawRect(r)
        self.y += h + 3
        return r

    def lineal(self, x, y, l=50):
        """Kontrollmaß zum Nachmessen des Ausdrucks."""
        self.p.setPen(QPen(QColor(TINTE), 0.2 * MM))
        self.p.drawLine(QPointF(x * MM, y * MM), QPointF((x + l) * MM, y * MM))
        for i in range(l + 1):
            h = 2.4 if i % 10 == 0 else 1.7 if i % 5 == 0 else 1.0
            self.p.drawLine(QPointF((x + i) * MM, y * MM), QPointF((x + i) * MM, (y - h) * MM))
        self.schrift(7.5)
        self.p.drawText(QRectF(x * MM, (y + 0.4) * MM, 90 * MM, 4 * MM), Qt.AlignmentFlag.AlignLeft, f"Kontrollmaß {l} mm")


def schreibe_biegeplan(entwurf, plan, pfad, ergebnis_text=""):
    s = _Seite(pfad, plan.titel)
    s.text("Biegeplan", 9, True, TEAL, nach=0)
    s.text(plan.titel, 16, True, nach=0.8)
    aussen = f", mit Isolierung {z(plan.d_aussen, 2)} mm" if plan.d_aussen > plan.d + 1e-6 else ""
    s.text(f"Draht: {plan.material}, {z(plan.d, 2)} mm Durchmesser{aussen}. Biegeradius innen {z(plan.radius, 1)} mm. Drahtbedarf {mm(plan.drahtbedarf)} ohne Verschnitt.", 9, nach=0.6)
    s.text(f"{datetime.date.today():%d.%m.%Y}" + (f" · {ergebnis_text}" if ergebnis_text else ""), 8.5, farbe=GRAU, nach=2)
    r = s.rahmen(88)
    s.schrift(8.5)
    s.p.save()
    s.p.setClipRect(r)
    zeichne_aufbau(s.p, r.adjusted(2 * MM, 1.5 * MM, -2 * MM, -1.5 * MM), entwurf, PAPIER, 3.6 * MM)
    s.p.restore()
    s.text("Zuschnitt", 11, True, nach=1)
    zeilen = [(t.name, f"{t.anzahl} ×", mm(t.zuschnitt), "biegen, siehe Folgeseite" if t.gebogen else "gerade", t.lage or "–") for t in plan.teile]
    zeilen += [(b.name, "1 ×", f"{mm(b.b)} × {mm(b.h)}", "Blech, etwa 1 mm", "–") for b in plan.bleche]
    s.tabelle(("Teil", "Anzahl", "Länge gestreckt", "Form", "Lage"), zeilen, (34, 15, 38, 39, 52), rechts=(1, 2))
    if plan.masse and entwurf.ziel.form != "yagi":                             # bei der Yagi steht alles schon in der Liste darüber
        s.text("Maße der Antenne", 11, True, nach=1)
        s.tabelle((), plan.masse, (75, 35), rechts=(1,))
    s.platz(20)
    s.text("Zusammenbau", 11, True, nach=1)
    for n, t in enumerate(plan.montage, 1):
        s.text(f"{n}.", 9, x=0, breite=6, nach=0)
        s.y -= 9 * 0.3528 * 1.2 * _zeilenfaktor(s)
        s.text(t, 9, x=6, nach=1)
    for t in plan.teile:
        if t.gebogen:
            _teilseite(s, plan, t)
    s.p.end()


def _zeilenfaktor(s) -> float:
    s.schrift(9)
    return s.p.fontMetrics().height() / MM / (9 * 0.3528 * 1.2)


def _teilseite(s: _Seite, plan, t):
    s.neu()
    s.text(f"{t.name}, {t.anzahl} Stück" if t.anzahl > 1 else t.name, 14, True, nach=0.6)
    s.text(f"Zuschnitt {mm(t.zuschnitt)}" + (f" · {t.lage}" if t.lage else ""), 10, nach=1.5)
    w = t.draht.weg
    q = w.flach(1e9)
    b, h = q.max(0) - q.min(0)
    r = s.rahmen(min(110.0, max(62.0, 24 + 135 * h / max(b, 1e-6))) if not isinstance(w, Wendel) else 100.0)
    s.schrift(8.5)
    s.p.save()
    s.p.setClipRect(r)
    zeichne_teil(s.p, r.adjusted(2 * MM, 2 * MM, -2 * MM, -5 * MM), t, plan.d_aussen, PAPIER, None, 3.6 * MM)
    s.p.restore()
    s.schrift(7.5)
    s.p.setPen(QColor(GRAU))
    s.p.drawText(QRectF(2 * MM, (s.y - 3 - 4.8) * MM, (B - 4) * MM, 4 * MM), Qt.AlignmentFlag.AlignRight,
                 ("nicht maßstäblich" if w.eben or isinstance(w, Wendel) else "räumlich gebogen, verkürzt gezeichnet") + ", es gelten die Zahlen")
    s.tabelle(("Nr.", "Schritt", "Draht­länge", "Marke von", "Marke bis", "Biege­winkel", "Radius innen"), [q[:7] for q in tabelle(t)], (10, 70, 20, 20, 20, 18, 20), rechts=(2, 3, 4, 5, 6))
    if any(g.art == "biegen" for g in t.gaenge):
        s.text("Marken zählen vom Drahtanfang auf dem noch geraden Draht. Zwischen „von“ und „bis“ liegt die Biegung, die Mitte gehört an den Biegedorn. "
               "Die Längen gelten für die Drahtmitte. Zum Einspannen etwas länger zuschneiden und am Ende kürzen.", 8.5, farbe=GRAU)
    if w.eben and b + 8 <= B and h + 22 <= H - 20:                           # passt in wahrer Größe aufs Blatt
        hoch = h + 24
        s.y += 2.5
        s.platz(hoch + 8)
        s.text(f"{t.name}, Schablone 1:1", 11, True, nach=0.8)
        r = s.rahmen(hoch)
        zeichne_schablone(s.p, QPointF(r.center().x(), r.top() + (4 + plan.d_aussen + h / 2) * MM), t, plan.d_aussen, PAPIER, MM)
        s.lineal(3, s.y - 3 - 5.2)
        s.schrift(7.5)
        s.p.setPen(QColor(GRAU))
        s.p.drawText(QRectF(60 * MM, (s.y - 3 - 4.8) * MM, (B - 62) * MM, 4 * MM), Qt.AlignmentFlag.AlignRight, "Beim Drucken „Tatsächliche Größe“ wählen und das Kontrollmaß nachmessen")

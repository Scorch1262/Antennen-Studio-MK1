"""Karte „Anschluss“ im Platinenentwurf: Art der Buchse oder Lötpads, Maße, Lage und Drehung."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QButtonGroup, QComboBox, QGridLayout, QPushButton, QSizePolicy, QWidget

from ..kern.anschluss import ARTEN, KANTEN, Anschluss
from ..kern.text import z
from . import theme
from .bausteine import Karte, reihe, text

DREHUNGEN = (("automatisch", None), ("Leitung nach rechts", 0.0), ("Leitung nach oben", 90.0), ("Leitung nach links", 180.0), ("Leitung nach unten", 270.0))


def anschluss_symbol(art, g=34) -> QIcon:
    """Footprint in klein: Signal bernstein, Masse türkis, Buchse grau."""
    pm = QPixmap(2 * g, 2 * g)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(2, 2)
    p.translate(g / 2, g / 2)
    amber, teal, grau = QColor(theme.AMBER), QColor(theme.TEAL), QPen(QColor(theme.TEXT_GEDAEMPFT), 1.3)
    p.setPen(Qt.PenStyle.NoPen)

    def eck(farbe, *r):
        p.setBrush(farbe)
        p.drawRoundedRect(QRectF(*r), 0.8, 0.8)

    def rund(farbe, x, y, r):
        p.setBrush(farbe)
        p.drawEllipse(QPointF(x, y), r, r)
        p.setBrush(QColor(theme.FELD))
        p.drawEllipse(QPointF(x, y), 0.45 * r, 0.45 * r)
    if art == "ohne":
        eck(amber, -2.5, -12, 5, 24)
    elif art == "pads":
        for x, f in ((-9, teal), (0, amber), (9, teal)):
            eck(f, x - 2.8, -6, 5.6, 12)
    elif art == "ufl":
        eck(teal, -11, -7, 5, 11)
        eck(teal, 6, -7, 5, 11)
        eck(amber, -2.5, 5, 5, 6)
        p.setPen(grau)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(0, -2), 5.2, 5.2)
    elif art == "sma_kante":
        eck(teal, -11, 0, 4, 12)
        eck(teal, 7, 0, 4, 12)
        eck(amber, -2, 0, 4, 12)
        p.setPen(grau)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(-12, -4, 24, 3.5))
        p.drawRect(QRectF(-7, -13, 14, 9))
        p.drawLine(QPointF(-7, -10), QPointF(7, -10))
        p.drawLine(QPointF(-7, -7), QPointF(7, -7))
    else:
        for x in (-8, 8):
            for y in (-8, 8):
                rund(teal, x, y, 3.4)
        rund(amber, 0, 0, 3.2)
        p.setPen(grau)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(0, 0), 6.4, 6.4)
    p.end()
    pm.setDevicePixelRatio(2)
    return QIcon(pm)


class Anschlusskarte(Karte):
    geaendert = Signal(bool)                     # True: andere Art oder Maße, False: nur Lage oder Drehung

    def __init__(self, titel, zahl, knopf, raster):
        super().__init__(titel)
        self.ort = None
        self._still = False
        g = QGridLayout()
        g.setSpacing(6)
        self.gruppe, self.knoepfe = QButtonGroup(self), {}
        for n, (a, (t, tip)) in enumerate(ARTEN.items()):
            q = QPushButton(" " + t)
            q.setToolTip(tip)
            q.setObjectName("Wunsch")
            q.setCheckable(True)
            q.setIcon(anschluss_symbol(a))
            q.setIconSize(QSize(30, 30))
            q.clicked.connect(lambda _=False: self._art())
            self.gruppe.addButton(q)
            self.knoepfe[a] = q
            g.addWidget(q, n // 2, n % 2)
        self.knoepfe["ohne"].setChecked(True)
        self.dazu(g)
        self.t_art = self.dazu(text(ARTEN["ohne"][1]))

        self.variante = QComboBox()
        self.variante.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.variante.setMinimumContentsLength(8)
        for a, v in KANTEN.items():
            self.variante.addItem(v["name"], a)
        self.variante.currentIndexChanged.connect(lambda _: self._melde(True))
        self.z_variante = self._zeile(raster([("Footprint", self.variante)]))

        self.p_b, self.p_l = zahl(0.6, 6, 1.5, 2, "mm", schritt=0.1), zahl(0.6, 10, 2.5, 2, "mm", schritt=0.1)
        self.p_r, self.p_d = zahl(1, 12, 2.54, 2, "mm", schritt=0.1), zahl(0, 3, 0, 2, "mm", "ohne", 0.1)
        self.p_d.setToolTip("Bohrungen für Stiftleiste oder Kabel, zum Beispiel 1,0 mm. 0 = nur Lötflächen auf der Oberseite")
        self.p_r.setToolTip("Abstand von Padmitte zu Padmitte. Stiftleisten haben 2,54 mm.")
        for q in (self.p_b, self.p_l, self.p_r, self.p_d):
            q.valueChanged.connect(lambda _: self._melde(True))
        self.z_pads = self._zeile(raster([("Pad Breite × Länge", self.p_b, self.p_l), ("Raster", self.p_r), ("Bohrung", self.p_d)]))

        self.dreh = QComboBox()
        self.dreh.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.dreh.setMinimumContentsLength(8)
        for t, w in DREHUNGEN:
            self.dreh.addItem(t, w)
        self.dreh.currentIndexChanged.connect(lambda _: self._melde(False))
        self.z_dreh = self._zeile(raster([("Ausrichtung", self.dreh)]))
        self.t_lage = text("")
        self.k_auto = knopf("Automatisch platzieren", "Eigene Lage und Ausrichtung verwerfen", self._auto)
        self.z_lage = self._zeile(self.t_lage, reihe((self.k_auto, 1)))
        self.t_fehlt = self.dazu(text("", "Hinweis"))
        self._sichtbar()
        self.zeige(None)

    def _zeile(self, *inhalt) -> QWidget:
        from PySide6.QtWidgets import QVBoxLayout
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        for q in inhalt:
            v.addWidget(q) if isinstance(q, QWidget) else v.addLayout(q)
        w.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        return self.dazu(w)

    # ------------------------------------------------------------------ Werte
    @property
    def art(self) -> str:
        return next(a for a, q in self.knoepfe.items() if q.isChecked())

    def wahl(self) -> Anschluss:
        return Anschluss(self.art, self.variante.currentData(), self.ort, self.dreh.currentData(), self.p_b.value(), self.p_l.value(), self.p_r.value(), self.p_d.value())

    def setze(self, a: Anschluss):
        """Übernimmt Werte aus einer Projektdatei, ohne eine Änderung zu melden."""
        self._still = True
        self.knoepfe[a.art].setChecked(True)
        self.variante.setCurrentIndex(max(0, self.variante.findData(a.variante)))
        for q, w in ((self.p_b, a.breite), (self.p_l, a.laenge), (self.p_r, a.raster), (self.p_d, a.bohrung)):
            q.setValue(w)
        self.dreh.setCurrentIndex(next((n for n, (_, w) in enumerate(DREHUNGEN) if w == a.drehung), 0))
        self.ort = a.ort
        self._still = False
        self._sichtbar()

    def verschiebe(self, x, y):
        """Der Nutzer zieht den Anschluss im Zeichenfeld."""
        self.ort = (round(x, 2), round(y, 2))

    # ------------------------------------------------------------------ Anzeige
    def zeige(self, e):
        """Zeigt, was der Entwurf aus der Wahl gemacht hat."""
        b = e.buchse if e is not None else None
        frei = b is not None and b.beweglich
        self.z_lage.setVisible(b is not None)
        self.z_dreh.setVisible(self.art in ("pads", "ufl", "sma_steck") and (frei or b is None and e is not None and e.masse_da))
        self.k_auto.setVisible(frei)
        self.k_auto.setEnabled(self.ort is not None or self.dreh.currentData() is not None)
        if b is not None:
            t = f"Signalpad bei x {z(b.ort[0], 1)}, y {z(b.ort[1], 1)} mm."
            if b.leitung is not None:
                t += f" Leitung {z(b.breite, 2)} mm breit, {z(b.laenge, 1)} mm lang."
            t += " Im Feld „Platte“ mit der Maus verschiebbar." if frei else " Der Anschluss sitzt direkt am Speisespalt der Antenne."
            self.t_lage.setText(t)
        self.t_fehlt.setText(e.buchse_fehlt if e is not None else "")
        self.t_fehlt.setVisible(bool(self.t_fehlt.text()))

    def _sichtbar(self):
        self.t_art.setText(ARTEN[self.art][1])
        self.z_variante.setVisible(self.art == "sma_kante")
        self.z_pads.setVisible(self.art == "pads")

    # ------------------------------------------------------------------ Bedienung
    def _art(self):
        self.ort = None                          # eine andere Bauform braucht einen anderen Platz
        self._still = True
        self.dreh.setCurrentIndex(0)
        self._still = False
        self._sichtbar()
        self._melde(True)

    def _auto(self):
        self.ort = None
        self._still = True
        self.dreh.setCurrentIndex(0)
        self._still = False
        self._melde(False)

    def _melde(self, neu):
        if not self._still:
            self.geaendert.emit(neu)


__all__ = ["Anschlusskarte", "anschluss_symbol"]

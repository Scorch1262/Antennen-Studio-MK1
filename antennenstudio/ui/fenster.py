"""Hauptfenster."""
from __future__ import annotations

import math
import os
import time
import traceback
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSplitter,
                               QStackedWidget, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout, QWidget)
from shapely.geometry import box

from .. import APP_NAME, __version__
from ..kern import abstimmen, bewertung, biegeplan, daten, drahtentwurf, entwurf, platine, simulation, step_lader
from ..kern.entwurf import WUENSCHE, PasstNicht, Regler, Ziel
from ..kern.feld import C0
from ..kern.material import KUPFER, MATERIALIEN, eindringtiefe
from ..kern.modell import ModellFehler
from ..kern.simulation import PHI, THETA, Abgebrochen
from ..kern.text import bandbreite, frequenz, mass, prozent, z
from . import theme
from .anschlusskarte import Anschlusskarte
from .ansicht3d import Ansicht3D
from .bausteine import Ablage, Kachel, Karte, Umbruchleiste, Umschalter, Werteliste, Zeile, reihe, text
from .diagramm import SCHNITTE, SCHNITTE_DRAHT, Diagramm, Richtdiagramm
from .drahtseite import DRAHT, KURZ, Drahtseite
from .plattenfeld import BOHRUNG, FREIHAND, HILFE, KREIS, POLYGON, RECHTECK, WAHL, Plattenfeld

ENTWURF, PRUEFEN = "entwurf", "pruefen"
EIGENES = "eigene Werte"
BAENDER = [("433 MHz (ISM)", 433.92), ("868 MHz (SRD, LoRa)", 868.0), ("915 MHz (ISM USA)", 915.0), ("1575 MHz (GPS, Galileo)", 1575.42),
           ("2450 MHz (WLAN, Bluetooth, Zigbee)", 2442.0), ("5500 MHz (WLAN 5 GHz)", 5500.0), ("6490 MHz (UWB Kanal 5)", 6489.6)]
GUETE_TEXT = [("schnell", "schnell, grob"), ("normal", "normal"), ("genau", "genau, dauert länger")]


def fehlertext(e: BaseException) -> str:
    """Meldung für einen Fehler, mit dem niemand gerechnet hat. Die Stelle im Programm hilft beim Beheben."""
    if isinstance(e, (ModellFehler, PasstNicht)):
        return str(e)
    stellen = [s for s in traceback.extract_tb(e.__traceback__) if "antennenstudio" in s.filename.replace("\\", "/").lower()]
    ort = f"\n\nStelle: {os.path.basename(stellen[-1].filename)}, Zeile {stellen[-1].lineno} ({stellen[-1].name}), Version {__version__}" if stellen else ""
    return f"Das Programm ist auf einen unerwarteten Fehler gestoßen:\n{type(e).__name__}: {e}{ort}"


class Arbeit(QThread):
    """Führt eine Aufgabe im Hintergrund aus: aufgabe(self) -> Ergebnis."""
    fortschritt = Signal(float, str)
    zwischen = Signal(str, object)
    fertig = Signal(object)
    fehler = Signal(str)

    def __init__(self, aufgabe, parent=None):
        super().__init__(parent)
        self.aufgabe, self.stopp = aufgabe, False

    def melde(self, a, t):
        self.fortschritt.emit(float(a), t)

    def abbruch(self) -> bool:
        return self.stopp

    def run(self):
        try:
            self.fertig.emit(self.aufgabe(self))
        except Abgebrochen:
            self.fehler.emit("")
        except (ModellFehler, PasstNicht) as e:
            self.fehler.emit("" if self.stopp else str(e))
        except MemoryError:
            self.fehler.emit("Der Arbeitsspeicher reicht nicht. Bitte eine gröbere Genauigkeit oder einen kleineren Frequenzbereich wählen.")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.fehler.emit(fehlertext(e))


def wunsch_symbol(art, g=34) -> QIcon:
    """Kleines Richtdiagramm für die Wunsch-Knöpfe: Platine als Strich, Abstrahlung als Keule."""
    pm = QPixmap(2 * g, 2 * g)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(2, 2)
    m = QPointF(g / 2, g / 2 + (6 if art == "einseitig" else 0))
    k = QPainterPath()
    for n in range(121):
        w = 2 * math.pi * n / 120
        if art == "rundum":
            r = 0.36
        elif art == "einseitig":
            r = 0.62 * max(math.cos(w), 0) ** 1.2 + 0.03
        elif art == "beidseitig":
            r = 0.44 * abs(math.cos(w)) ** 1.1 + 0.02
        else:
            r = 0.46 * max(math.sin(w), 0) ** 1.3 + 0.05
        q = m + QPointF(math.sin(w), -math.cos(w)) * (r * g)
        k.lineTo(q) if n else k.moveTo(q)
    k.closeSubpath()
    c = QColor(theme.TEAL)
    c.setAlpha(70)
    p.setPen(QPen(QColor(theme.TEAL), 1.4))
    p.setBrush(c)
    p.drawPath(k)
    p.setPen(QPen(QColor(theme.AMBER), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    x = -8 if art == "kante" else 0
    p.drawLine(m + QPointF(-7 + x / 2, 0), m + QPointF(7 + x, 0))
    p.end()
    pm.setDevicePixelRatio(2)
    return QIcon(pm)


class Feld(QFrame):
    """Rahmen eines der vier Arbeitsfelder mit Titelzeile und Vergrößern-Knopf."""
    gross = Signal(object)

    def __init__(self, titel, inhalt, *werkzeuge):
        super().__init__()
        self.setObjectName("Karte")
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 6, 8, 8)
        v.setSpacing(5)
        self.k_gross = QToolButton()
        self.k_gross.setObjectName("Klein")
        self.k_gross.setText("⤢")
        self.k_gross.setToolTip("Dieses Feld groß anzeigen oder wieder verkleinern")
        self.k_gross.clicked.connect(lambda: self.gross.emit(self))
        t = text(titel.upper(), "KartenTitel", False)
        t.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.titel = t
        v.addLayout(reihe((t, 1), *werkzeuge, self.k_gross, abstand=4))
        self.inhalt = inhalt
        v.addWidget(inhalt, 1)


class Hauptfenster(Drahtseite, QMainWindow):
    def __init__(self, symbol: str = "", beispiele: str = ""):
        super().__init__()
        self.beispiele = beispiele
        self.setWindowTitle(APP_NAME)
        if symbol and os.path.isfile(symbol):
            self.setWindowIcon(QIcon(symbol))
        self.setAcceptDrops(True)
        self.einst = QSettings(APP_NAME, APP_NAME)
        self.modus = ENTWURF
        self.arbeit, self._danach = None, None
        self._still = False
        self.bereit = True                    # False, solange der Rechenkern beim ersten Start übersetzt wird
        self.stand = {ENTWURF: dict(erg=None, alt=True), PRUEFEN: dict(erg=None, alt=True), DRAHT: dict(erg=None, alt=True)}
        self.entw, self.regler = None, Regler()
        self.pl, self.pl_pfad, self.speisung, self.kandidaten = None, "", None, []
        self.bew, self._braucht, self._f_min = [], None, None
        self._live = QTimer(self)
        self._live.setSingleShot(True)
        self._live.timeout.connect(self._live_start)
        self._draht_anlegen()
        haupt = QWidget()
        haupt.setObjectName("Hauptflaeche")
        self.setCentralWidget(haupt)
        v = QVBoxLayout(haupt)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self._kopf())
        teiler = QSplitter(Qt.Orientation.Horizontal)
        teiler.addWidget(self._links())
        teiler.addWidget(self._mitte())
        teiler.addWidget(self._rechts())
        teiler.setStretchFactor(1, 1)
        teiler.setSizes([352, 822, 376])
        teiler.setCollapsible(1, False)
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(10, 10, 10, 10)
        h.addWidget(teiler)
        v.addWidget(w, 1)
        self.balken = QProgressBar()
        self.balken.setRange(0, 1000)
        self.balken.setFixedWidth(210)
        self.balken.setTextVisible(False)
        self.balken.hide()
        self.status = text("Bereit", "Untertitel", False)
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().addPermanentWidget(self.balken)
        frei = QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(1560, frei.width() - 20), min(930, frei.height() - 40))
        if (g := self.einst.value("fenster")) is not None:
            self.restoreGeometry(g)
        self._still = True
        self.feld.setze_umriss(box(0, 0, 60, 40))
        self._still = False
        self._material_zeigen()
        self._modus_setzen(ENTWURF)

    # ======================================================================== Aufbau
    def _kopf(self):
        k = QFrame()
        k.setObjectName("Kopf")
        h = QHBoxLayout(k)
        h.setContentsMargins(16, 9, 16, 9)
        h.setSpacing(10)
        h.addWidget(text("●", "Punkt", False))
        h.addWidget(text(APP_NAME, "Titel", False))
        h.addWidget(text(f"v{__version__}  ·  Antennen auf Platinen und aus Draht simulieren und entwerfen", "Untertitel", False))
        h.addStretch(1)
        self.chip_modell = text("", "Chip", False)
        self.chip_status = text("bereit", "Chip", False)
        h.addWidget(self.chip_modell)
        h.addWidget(self.chip_status)
        return k

    def _chip(self, q, t, art="Chip"):
        q.setText(t)
        if q.objectName() != art:
            q.setObjectName(art)
            q.style().unpolish(q)
            q.style().polish(q)

    def _rollbar(self, breite):
        s = QScrollArea()
        s.setWidgetResizable(True)
        s.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        s.setMinimumWidth(breite)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(10)
        s.setWidget(w)
        return s, lay

    @staticmethod
    def _zahl(a, b, wert, stellen=0, einheit="", leer="", schritt=None):
        q = QDoubleSpinBox()
        q.setRange(a, b)
        q.setDecimals(stellen)
        if schritt:
            q.setSingleStep(schritt)
        q.setValue(wert)
        if einheit:
            q.setSuffix(" " + einheit)
        if leer:
            q.setSpecialValueText(leer)
        q.setKeyboardTracking(False)
        q.setMinimumWidth(56)
        q.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        return q

    @staticmethod
    def _knopf(t, tip="", an=None, klein=False, umschalten=False, name=""):
        q = QToolButton() if klein else QPushButton()
        q.setText(t)
        q.setToolTip(tip)
        q.setCheckable(umschalten)
        if name or klein:
            q.setObjectName(name or "Klein")
        if an:
            (q.toggled if umschalten else q.clicked).connect(an)
        return q

    def _raster(self, zeilen):
        """Bezeichnung links, Feld rechts."""
        g = QGridLayout()
        g.setContentsMargins(0, 0, 0, 0)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(6)
        for n, (t, *f) in enumerate(zeilen):
            q = text(t, umbruch=False)
            g.addWidget(q, n, 0)
            if len(f) == 1:
                g.addWidget(f[0], n, 1)
            else:
                g.addLayout(reihe(*[(x, 1) for x in f], abstand=6), n, 1)
        g.setColumnStretch(1, 1)
        return g

    # ------------------------------------------------------------------------ linke Spalte
    def _links(self):
        s, lay = self._rollbar(352)
        self.k_modus = Umschalter(((ENTWURF, "Platine entwerfen", "Aus Frequenz, Plattenform und Abstrahlung eine Leiterplattenantenne vorschlagen lassen"),
                                   (PRUEFEN, "Platine prüfen", "Eine fertige Platine aus einer STEP-Datei simulieren"),
                                   (DRAHT, "Drahtantenne", "Dipol, Yagi, Quad, Cloverleaf, Helix und andere Antennen aus Draht berechnen und biegen")))
        self.k_modus.geaendert.connect(self._modus_setzen)
        for q in self.k_modus.knoepfe.values():
            q.setObjectName("Modus")
        lay.addWidget(self.k_modus)

        # ---- Entwurf: Frequenz, Abstrahlung, Platte
        self.nur_entwurf, self.nur_pruefen = [], []
        k = Karte("1 · Frequenz")
        self.f_wahl = QComboBox()
        self.f_wahl.addItem("Funkband wählen …")
        for n, f in BAENDER:
            self.f_wahl.addItem(n, f)
        self.f_wahl.activated.connect(self._band_gewaehlt)
        self.f_ziel = self._zahl(300, 12000, 2442, 1, "MHz", schritt=10)
        self.f_ziel.valueChanged.connect(lambda _: self._ziel_geaendert())
        k.dazu(self.f_wahl)
        k.dazu(self._raster([("Wunschfrequenz", self.f_ziel)]))
        lay.addWidget(k)
        self.nur_entwurf.append(k)

        k = Karte("2 · Abstrahlung")
        g = QGridLayout()
        g.setSpacing(6)
        self.w_gruppe = QButtonGroup(self)
        self.w_knopf = {}
        for n, (a, (t, tip)) in enumerate(WUENSCHE.items()):
            q = self._knopf(" " + t, tip, name="Wunsch")
            q.setCheckable(True)
            q.setIcon(wunsch_symbol(a))
            q.setIconSize(QSize(34, 34))
            q.clicked.connect(lambda _=False: self._ziel_geaendert())
            self.w_gruppe.addButton(q)
            self.w_knopf[a] = q
            g.addWidget(q, n // 2, n % 2)
        self.w_knopf["rundum"].setChecked(True)
        k.dazu(g)
        self.t_wunsch = k.dazu(text(WUENSCHE["rundum"][1]))
        self.richtung = self._zahl(-1, 359, -1, 0, "°", "automatisch", 5)
        self.richtung.setMinimumWidth(110)
        self.richtung.setToolTip("Zu welcher Seite die Antenne zeigt: 0° = rechts, 90° = oben, 180° = links, 270° = unten")
        self.richtung.valueChanged.connect(lambda _: self._ziel_geaendert())
        pf = [self._knopf(t, tip, lambda _=False, w=w: self.richtung.setValue(w), True) for t, w, tip in
              (("→", 0, "nach rechts"), ("↑", 90, "nach oben"), ("←", 180, "nach links"), ("↓", 270, "nach unten"), ("auto", -1, "Seite automatisch wählen"))]
        self.l_richtung = text("Antennenseite", umbruch=False)
        k.dazu(reihe(self.l_richtung, (self.richtung, 1)))
        k.dazu(reihe(*[(q, 1) for q in pf], abstand=4))
        for q in pf:
            q.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.buendelung = QComboBox()
        for t in ("breite Keule, kurz", "mittlere Keule", "schmale Keule, lang"):
            self.buendelung.addItem(t)
        self.buendelung.setCurrentIndex(1)
        self.buendelung.currentIndexChanged.connect(lambda _: self._ziel_geaendert())
        self.z_buendel = QWidget()
        self.z_buendel.setLayout(reihe(text("Bündelung", umbruch=False), (self.buendelung, 1)))
        k.dazu(self.z_buendel)
        lay.addWidget(k)
        self.nur_entwurf.append(k)

        k = Karte("3 · Platte")
        k.dazu(text("Form im Feld „Platte“ frei zeichnen oder hier vorgeben."))
        self.p_b, self.p_h = self._zahl(5, 1000, 60, 1, "mm"), self._zahl(5, 1000, 40, 1, "mm")
        for q in (self.p_b, self.p_h):
            q.valueChanged.connect(self._groesse_geaendert)
        k.dazu(self._raster([("Breite × Höhe", self.p_b, self.p_h)]))
        k.dazu(reihe((self._knopf("Umriss aus STEP …", "Nur die Plattenform einer STEP-Datei übernehmen", self.umriss_laden), 1)))
        lay.addWidget(k)
        self.nur_entwurf.append(k)

        self._draht_links(lay)

        # ---- Prüfen: Datei, Körper
        k = Karte("1 · Platine")
        self.ablage = k.dazu(Ablage())
        self.ablage.geklickt.connect(self.datei_waehlen)
        q = self._knopf("Beispielplatine laden ▾")
        m = QMenu(q)
        for n, t in (("WLAN-Modul-IFA", "WLAN-Modul mit Inverted-F-Antenne"), ("GPS-Patch", "GPS-Patchantenne, 1575 MHz"),
                     ("Dipol-2G4", "Dipol, 2,4 GHz"), ("Funkplatine-868", "868-MHz-Funkplatine mit Bauteilen"), ("Platte-ohne-Kupfer", "Platine ohne Kupfer (nur Umriss)")):
            pf = os.path.join(self.beispiele, n + ".stp")
            if os.path.isfile(pf):
                m.addAction(t, lambda x=pf: self.lade(x, merken=False))
        q.setMenu(m)
        k.dazu(q)
        self.w_platine = k.dazu(Werteliste((("gr", "Größe"), ("di", "Dicke"), ("ku", "Kupferlagen"), ("vi", "Durchkontaktierungen"))))
        self.t_platine = k.dazu(text("", "Hinweis"))
        self.k_uebernehmen = k.dazu(self._knopf("Umriss in den Entwurf übernehmen", "Auf dieser Plattenform eine Antenne vorschlagen lassen", self._in_entwurf))
        lay.addWidget(k)
        self.nur_pruefen.append(k)
        k = Karte("Körper der Datei", klappbar=True, offen=False)
        k.dazu(text("Stimmt eine Zuordnung nicht, hier ändern."))
        self.t_koerper = QTableWidget(0, 2)
        self.t_koerper.setHorizontalHeaderLabels(["Körper", "Rolle"])
        self.t_koerper.verticalHeader().hide()
        self.t_koerper.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.t_koerper.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.t_koerper.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.t_koerper.setColumnWidth(1, 138)
        self.t_koerper.setMinimumHeight(210)
        k.dazu(self.t_koerper)
        lay.addWidget(k)
        self.nur_pruefen.append(k)

        # ---- gemeinsam: Material
        self.karte_material = k = Karte("4 · Material")
        self.material = QComboBox()
        for m in MATERIALIEN:
            self.material.addItem(m.name)
        self.material.addItem(EIGENES)
        self.material.currentIndexChanged.connect(self._material_gewaehlt)
        self.er, self.tand = self._zahl(1, 30, 4.4, 2, schritt=0.1), self._zahl(0, 0.2, 0.02, 4, schritt=0.001)
        self.er.setToolTip("Relative Permittivität εr. Der Wert steht im Datenblatt des Trägermaterials (Dk).")
        self.tand.setToolTip("Verlustfaktor tan δ aus dem Datenblatt (Df)")
        self.dicke = self._zahl(0.05, 10, 1.6, 3, "mm", schritt=0.1)
        self.iso = self._zahl(20, 500, 100, 0, "µm", schritt=10)
        self.kupfer = QComboBox()
        for d, t in KUPFER:
            self.kupfer.addItem(t, float(d))
        for q in (self.material, self.f_wahl, self.kupfer):
            q.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            q.setMinimumContentsLength(8)
        self.kupfer.addItem("anderer Wert", 0.0)
        self.kupfer.setCurrentIndex(2)
        self.kupfer_um = self._zahl(1, 500, 35, 0, "µm")
        for q in (self.er, self.tand):
            q.valueChanged.connect(self._materialwert_geaendert)
        for q in (self.dicke, self.iso, self.kupfer_um):
            q.valueChanged.connect(lambda _: self._material_geaendert())
        self.kupfer.currentIndexChanged.connect(self._kupfer_gewaehlt)
        k.dazu(self.material)
        k.dazu(self._raster([("εr und tan δ", self.er, self.tand), ("Dicke der Platine", self.dicke)]))
        self.z_iso = QWidget()
        self.z_iso.setLayout(reihe(text("Isolierschicht", umbruch=False), (self.iso, 1)))
        k.dazu(self.z_iso)
        k.dazu(self._raster([("Kupferschicht", self.kupfer)]))
        self.z_kupfer = QWidget()
        self.z_kupfer.setLayout(reihe(text("Kupferdicke", umbruch=False), (self.kupfer_um, 1)))
        k.dazu(self.z_kupfer)
        self.t_material = k.dazu(text(""))
        lay.addWidget(k)

        self.karte_an = Anschlusskarte("5 · Anschluss", self._zahl, self._knopf, self._raster)
        self.karte_an.geaendert.connect(lambda neu: self._ziel_geaendert(regler=None if neu else self.regler))
        lay.addWidget(self.karte_an)
        self.nur_entwurf.append(self.karte_an)

        # ---- Prüfen: Speisung und Bereich
        k = Karte("3 · Speisepunkt")
        k.dazu(text("Hier wird das Funksignal eingespeist: zwischen Antenne und Masse."))
        self.sp_wahl = QComboBox()
        self.sp_wahl.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.sp_wahl.setMinimumContentsLength(8)
        self.sp_wahl.activated.connect(self._speisung_gewaehlt)
        k.dazu(self.sp_wahl)
        self.k_speise = k.dazu(self._knopf("Im Bild anklicken", "Danach auf den Spalt zwischen Antenne und Masse klicken", self._speisewahl, umschalten=True))
        self.sp_z0 = self._zahl(5, 1000, 50, 0, "Ω")
        self.sp_z0.valueChanged.connect(lambda _: self._z0_geaendert())
        k.dazu(self._raster([("Quellwiderstand", self.sp_z0)]))
        lay.addWidget(k)
        self.nur_pruefen.append(k)
        k = Karte("4 · Frequenzbereich")
        self.f_von, self.f_bis = self._zahl(100, 15000, 1000, 0, "MHz", schritt=100), self._zahl(200, 20000, 6000, 0, "MHz", schritt=100)
        for q in (self.f_von, self.f_bis):
            q.valueChanged.connect(lambda _: self._veraltet())
        k.dazu(self._raster([("von", self.f_von), ("bis", self.f_bis)]))
        k.dazu(self._knopf("Bereich aus der Antennengröße schätzen", "", self._bereich_schaetzen))
        lay.addWidget(k)
        self.nur_pruefen.append(k)

        # ---- Rechnen
        k = Karte("Rechnung")
        self.guete = QComboBox()
        for a, t in GUETE_TEXT:
            self.guete.addItem(t, a)
        self.guete.setCurrentIndex(max(0, self.guete.findData(self.einst.value("guete", "normal"))))
        self.guete.currentIndexChanged.connect(self._guete_geaendert)
        self.live = QCheckBox("Live: nach jeder Änderung neu abstimmen")
        self.live.setChecked(self.einst.value("live", "true") != "false")
        self.live.toggled.connect(self._live_umgeschaltet)
        k.dazu(self._raster([("Genauigkeit", self.guete)]))
        k.dazu(self.live)
        self.k_start = k.dazu(self._knopf("Simulation starten", an=self._start_gedrueckt, name="Primaer"))
        lay.addWidget(k)
        lay.addStretch(1)
        return s

    # ------------------------------------------------------------------------ Mitte
    def _mitte(self):
        self.tabs = QTabWidget()
        self.tabs.addTab(self._arbeitsflaeche(), "Arbeitsfläche")
        self.tab_plan = self.tabs.addTab(self._draht_planseite(), "Biegeplan")
        self.tabs.addTab(self._diagrammseite(), "Diagramme")
        self.tabs.addTab(self._kennwertseite(), "Kennwerte")
        w = QWidget()
        h = reihe(self._knopf("Bild …", "Aktuelle Ansicht als PNG speichern", self.bild_speichern))
        h.setContentsMargins(0, 0, 2, 4)
        w.setLayout(h)
        self.tabs.setCornerWidget(w)
        return self.tabs

    def _arbeitsflaeche(self):
        self.feld = Plattenfeld()
        self.feld.umriss_geaendert.connect(self._umriss_geaendert)
        self.feld.anschluss_gezogen.connect(self._anschluss_gezogen)
        self.feld.geklickt.connect(self._speisung_geklickt)
        self.feld.meldung.connect(lambda t: self.status.setText(t))
        self.wz_gruppe = QButtonGroup(self)
        self.wz = {}
        for a, t, tip in ((WAHL, "Bearbeiten", HILFE[WAHL]), (FREIHAND, "Freihand", HILFE[FREIHAND]), (POLYGON, "Vieleck", HILFE[POLYGON]),
                          (RECHTECK, "Rechteck", HILFE[RECHTECK]), (KREIS, "Kreis", HILFE[KREIS]), (BOHRUNG, "Bohrung", HILFE[BOHRUNG])):
            q = self._knopf(t, tip, klein=True)
            q.setCheckable(True)
            q.clicked.connect(lambda _=False, a=a: self._werkzeug(a))
            self.wz_gruppe.addButton(q)
            self.wz[a] = q
        self.wz[WAHL].setChecked(True)
        self.bohr_d = self._zahl(0.5, 50, 3.2, 1, "mm")
        self.bohr_d.setToolTip("Durchmesser der nächsten Bohrung")
        self.bohr_d.setFixedWidth(84)
        self.bohr_d.valueChanged.connect(lambda v: setattr(self.feld, "bohrung", v))
        self.bohr_d.hide()
        self.fang = QComboBox()
        for t, v in (("Raster 1 mm", 1.0), ("0,5 mm", 0.5), ("0,1 mm", 0.1), ("5 mm", 5.0), ("ohne Raster", 0.0)):
            self.fang.addItem(t, v)
        self.fang.setObjectName("Klein")
        self.fang.currentIndexChanged.connect(lambda _: setattr(self.feld, "raster", self.fang.currentData()))
        self.k_strom = self._knopf("Strom", "Stromverteilung im Kupfer als Animation zeigen", self._strom_umgeschaltet, True, True)
        self.k_unten = self._knopf("Unterseite", "Platine von unten zeigen", self._seite, True, True)
        self.wz_leiste = QWidget()
        self.wz_leiste.setLayout(Umbruchleiste(*self.wz.values(), self.bohr_d, self.fang, abstand=4))
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(5)
        v.addWidget(self.wz_leiste)
        v.addWidget(self.feld, 1)
        self.stapel = QStackedWidget()
        self.stapel.addWidget(w)
        self.stapel.addWidget(self._draht_feld())
        self.k_einpassen = self._knopf("Einpassen", "Ganze Platine zeigen", self.feld.einpassen, True)
        a = Feld("Platte", self.stapel, self.k_strom, self.k_unten, self.k_einpassen)
        self.ansicht = Ansicht3D()
        self.k_keule = self._knopf("Keule", "Abstrahlung ein- oder ausblenden", self.ansicht.zeige_keule, True, True)
        self.k_keule.setChecked(True)
        bl = [self._knopf(t, tip, lambda _=False, q=q: self.ansicht.blick(*q), True) for t, tip, q in
              (("Oben", "Senkrecht von oben", (-90, 89)), ("Seite", "Waagerecht von der Seite", (-90, 0)), ("Schräg", "Schräg von oben", (-58, 26)))]
        self.k_dstrom = self._knopf("Strom", "Drähte nach der Stromstärke färben", lambda _: self._drahtansicht(), True, True)
        b = Feld("Abstrahlung", self.ansicht, self.k_dstrom, self.k_keule, *bl)
        self.spektrum = Diagramm("")
        self.spektrum.gewaehlt.connect(self._frequenz_geklickt)
        self.sp_art = Umschalter((("senden", "Senden", "Anteil der Sendeleistung, der als Funkwelle abgeht"),
                                  ("empfang", "Empfangen", "Leistung am Empfänger bei einer Feldstärke von 1 V/m"),
                                  ("s11", "Anpassung", "Zurückgeworfener Anteil (S11), je tiefer desto besser")))
        self.sp_art.setze("senden")
        self.sp_art.geaendert.connect(lambda _: self._spektrum_fuellen())
        for q in self.sp_art.knoepfe.values():
            q.setObjectName("Schmal")
        c = Feld("Spektrum", self.spektrum, self.sp_art)
        self.polar = Richtdiagramm("ebene", False)
        self.pol_art = Umschalter((("ebene", "Ebene", "Rundum in der Plattenebene"), ("xz", "Längs x", "Senkrechter Schnitt in x-Richtung"),
                                   ("yz", "Längs y", "Senkrechter Schnitt in y-Richtung")))
        self.pol_art.setze("xz")
        self.polar.art = "xz"
        for q in self.pol_art.knoepfe.values():
            q.setObjectName("Schmal")
        self.pol_art.geaendert.connect(self._polar_art)
        d = Feld("Richtdiagramm", self.polar, self.pol_art)
        self.felder = (a, b, c, d)
        w = QWidget()
        self.gitter = QGridLayout(w)
        self.gitter.setContentsMargins(0, 6, 0, 0)
        self.gitter.setSpacing(8)
        for n, q in enumerate(self.felder):
            self.gitter.addWidget(q, n // 2, n % 2)
            q.gross.connect(self._feld_gross)
        for n in (0, 1):
            self.gitter.setColumnStretch(n, 1)
        self.gitter.setRowStretch(0, 11)
        self.gitter.setRowStretch(1, 9)
        self._gross = None
        self.f_regler = QSlider(Qt.Orientation.Horizontal)
        self.f_regler.setEnabled(False)
        self.f_regler.valueChanged.connect(self._muster_waehlen)
        self.t_regler = text("–", "Wert", False)
        self.t_regler.setMinimumWidth(92)
        self.k_ideal = self._knopf("Ideal", "Zur idealen Frequenz springen", self._zur_idealen, True)
        z2 = QWidget()
        h = reihe(text("Richtdiagramm und Strom bei", umbruch=False), self.t_regler, (self.f_regler, 1), self.k_ideal)
        h.setContentsMargins(6, 6, 4, 0)
        z2.setLayout(h)
        self.gitter.addWidget(z2, 2, 0, 1, 2)
        return w

    def _diagrammseite(self):
        s, lay = self._rollbar(300)
        self.diag = {
            "senden": Diagramm("Abgestrahlte Leistung", yname="Anteil der Sendeleistung", yeinheit="%"),
            "s11": Diagramm("Anpassung (S11)", yname="zurückgeworfen", yeinheit="dB"),
            "empfang": Diagramm("Empfangene Leistung bei 1 V/m", yname="am Empfänger", yeinheit="dBm"),
            "eta": Diagramm("Wirkungsgrad der Antenne", yname="abgestrahlt von aufgenommen", yeinheit="%"),
            "z": Diagramm("Eingangswiderstand", yname="Widerstand", yeinheit="Ω", stellen=(3, 0)),
            "gewinn": Diagramm("Gewinn in der stärksten Richtung", yname="Gewinn", yeinheit="dBi"),
        }
        self.pol3 = {a: Richtdiagramm(a) for a in ("ebene", "xz", "yz")}
        g = QGridLayout()
        g.setSpacing(8)

        def karte(q, hoch):
            f = QFrame()
            f.setObjectName("Karte")
            v = QVBoxLayout(f)
            v.setContentsMargins(12, 10, 12, 10)
            q.setMinimumHeight(hoch)
            v.addWidget(q)
            return f
        for n, q in enumerate(self.diag.values()):
            g.addWidget(karte(q, 236), n // 2, 3 * (n % 2), 1, 3)
        for n, q in enumerate(self.pol3.values()):
            g.addWidget(karte(q, 250), 3, 2 * n, 1, 2)
        for n in range(6):
            g.setColumnStretch(n, 1)
        lay.setContentsMargins(0, 8, 6, 0)
        lay.addLayout(g)
        lay.addStretch(1)
        return s

    def _kennwertseite(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 8, 0, 0)
        self.t_kenn = QTableWidget(0, 2)
        self.t_kenn.setHorizontalHeaderLabels(["Kennwert", "Wert"])
        self.t_kenn.verticalHeader().hide()
        self.t_kenn.setAlternatingRowColors(True)
        self.t_kenn.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.t_kenn.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.t_kenn.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.t_kenn.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        v.addWidget(self.t_kenn)
        return w

    # ------------------------------------------------------------------------ rechte Spalte
    def _rechts(self):
        s, lay = self._rollbar(376)
        k = Karte("Ergebnis")
        self.t_ideal_titel = k.dazu(text("Ideale Frequenz", "KachelTitel", False))
        self.t_ideal = k.dazu(text("–", "Gross", False))
        self.t_ideal_sub = k.dazu(text("Noch keine Simulation"))
        g = QGridLayout()
        g.setSpacing(7)
        self.kach = {}
        for n, (a, t) in enumerate((("ab", "Abgestrahlt"), ("s11", "Anpassung S11"), ("bb", "Bandbreite (−10 dB)"), ("gew", "Gewinn"),
                                    ("eta", "Wirkungsgrad"), ("z", "Eingangswiderstand"))):
            self.kach[a] = Kachel(t)
            g.addWidget(self.kach[a], n // 2, n % 2)
        k.dazu(g)
        self.t_weitere = k.dazu(text(""))
        lay.addWidget(k)

        self.karte_nein = k = Karte("Passt nicht auf die Platte")
        self.t_nein = k.dazu(text("", "Hinweis"))
        self.k_nein_platte = k.dazu(self._knopf("Platte vergrößern", an=self._platte_vergroessern))
        self.k_nein_f = k.dazu(self._knopf("Frequenz erhöhen", an=self._frequenz_erhoehen))
        self.k_nein_art = k.dazu(self._knopf("Stattdessen rundum strahlen", "Die Inverted-F-Antenne braucht am wenigsten Platz",
                                             lambda: (self.w_knopf["rundum"].setChecked(True), self._ziel_geaendert())))
        lay.addWidget(k)

        self.karte_vorschlag = k = Karte("Vorschlag")
        self.t_art = k.dazu(text("–", "Wert", False))
        self.b_masse = k.dazu(QWidget())
        self.b_masse.setLayout(QGridLayout())
        self.b_masse.layout().setContentsMargins(0, 0, 0, 0)
        self.b_masse.layout().setVerticalSpacing(4)
        k.dazu(reihe((self._knopf("STEP …", "Platine mit Antenne als STEP-Datei speichern", self.export_step), 1),
                     (self._knopf("Gerber …", "Fertigungsdaten (Gerber und Bohrdaten) als ZIP speichern", self.export_gerber), 1)))
        k.dazu(reihe((self._knopf("Entwurf speichern …", an=self.projekt_speichern), 1), (self._knopf("Entwurf öffnen …", an=self.projekt_oeffnen), 1)))
        lay.addWidget(k)

        self._draht_rechts(lay)

        self.karte_bew = k = Karte("Bewertung")
        self.b_bew = k.dazu(QWidget())
        q = QVBoxLayout(self.b_bew)
        q.setContentsMargins(0, 0, 0, 0)
        q.setSpacing(0)
        lay.addWidget(k)
        self.karte_aus = k = Karte("Ergebnis speichern")
        k.dazu(reihe((self._knopf("Bericht (PDF) …", an=self.bericht), 1), (self._knopf("Werte (CSV) …", an=self.csv), 1),
                     (self._knopf("S1P …", "Touchstone-Datei für VNA-Programme und Schaltungssimulatoren", self.s1p), 1), abstand=6))
        lay.addWidget(k)
        lay.addStretch(1)
        return s

    # ======================================================================== Modus und Eingaben
    def _modus_setzen(self, m, starten=True):
        self._abbrechen()
        self.modus = m
        self.k_modus.setze(m)
        e, dr = m == ENTWURF, m == DRAHT
        for q in self.nur_entwurf:
            q.setVisible(e)
        for q in self.nur_pruefen:
            q.setVisible(m == PRUEFEN)
        for q in self.nur_draht:
            q.setVisible(dr)
        self.karte_masse.setVisible(dr and self.d_form != "eigen")
        self.karte_material.setVisible(not dr)
        self.karte_draht.setVisible(dr)
        self.stapel.setCurrentIndex(1 if dr else 0)
        self.felder[0].titel.setText("BIEGEPLAN" if dr else "PLATTE")
        self.felder[1].titel.setText("3D" if dr else "ABSTRAHLUNG")
        for q in (self.k_strom, self.k_unten, self.k_einpassen):
            q.setVisible(not dr)
        self.k_dstrom.setVisible(dr)
        self.tabs.setTabVisible(self.tab_plan, dr)
        for q in self.pol3.values():
            q.namen = SCHNITTE_DRAHT if dr else SCHNITTE
        self.karte_material.findChild(QLabel).setText("4 · MATERIAL" if e else "2 · MATERIAL")
        self.live.setVisible(e or dr)
        self.wz_leiste.setVisible(e)
        self.karte_vorschlag.setVisible(e)
        self.dicke.setEnabled(e)
        self.feld.bearbeiten = e
        self.feld.speisewahl = False
        self.k_speise.setChecked(False)
        self.spektrum.leeren()
        if dr:
            self.karte_nein.hide()
            if not self.b_vorg.layout().count():
                self._form_gewaehlt(self.d_form, False)
            if starten and self.dent is None:
                self._draht_geaendert(neu=True)
            elif self.dent is not None:
                self._draht_zeigen()
                self._chip(self.chip_modell, frequenz(self.dent.ziel.f, 3 if self.dent.ziel.f >= 1e9 else 1), "ChipAktiv")
                if starten and self.stand[DRAHT]["alt"]:
                    self._d_uhr.start(250)
            self.status.setText("Bauform wählen, Maße abstimmen lassen oder von Hand eintragen")
        elif e:
            self._ziel_geaendert(neu=self.stand[ENTWURF]["erg"] is None)
            self.status.setText(HILFE[WAHL])
        else:
            self.karte_nein.hide()
            self._platine_zeigen()
            self.status.setText("STEP-Datei laden, Speisepunkt prüfen und die Simulation starten" if self.pl is None else self.pl.name)
        self.feld.einpassen()
        self._ergebnis_zeigen()
        self._knoepfe()

    def _band_gewaehlt(self, n):
        if n > 0:
            self.f_ziel.setValue(self.f_wahl.itemData(n))
            self.f_wahl.setCurrentIndex(0)

    def material_jetzt(self):
        n = self.material.currentText()
        m = next((q for q in MATERIALIEN if q.name == n), None)
        basis = m or MATERIALIEN[0]
        return replace(basis, name=n if m else "eigenes Material", er=self.er.value(), tand=self.tand.value(), isolierung=self.iso.value() / 1000,
                       metallkern=bool(m and m.metallkern))

    def _material_gewaehlt(self, n):
        if n < len(MATERIALIEN):
            m = MATERIALIEN[n]
            self._still = True
            self.er.setValue(m.er)
            self.tand.setValue(m.tand)
            if self.modus == ENTWURF:
                self.dicke.setValue(m.dicke)
            self.iso.setValue(m.isolierung * 1000)
            self._still = False
        self._material_geaendert()

    def _materialwert_geaendert(self, _=None):
        if self._still:
            return
        m = MATERIALIEN[self.material.currentIndex()] if self.material.currentIndex() < len(MATERIALIEN) else None
        if m is not None and (abs(m.er - self.er.value()) > 1e-6 or abs(m.tand - self.tand.value()) > 1e-6) and not m.metallkern:
            self.material.blockSignals(True)
            self.material.setCurrentText(EIGENES)
            self.material.blockSignals(False)
        self._material_geaendert()

    def _kupfer_gewaehlt(self, _):
        v = self.kupfer.currentData()
        if v:
            self._still = True
            self.kupfer_um.setValue(v)
            self._still = False
        self._material_geaendert()

    def _material_geaendert(self):
        if self._still:
            return
        self._material_zeigen()
        if self.modus == ENTWURF:
            self._ziel_geaendert()
        else:
            self._veraltet()
            self._platine_zeigen()

    def _material_zeigen(self):
        m = self.material_jetzt()
        self.z_iso.setVisible(m.metallkern)
        self.z_kupfer.setVisible(not self.kupfer.currentData())
        if self.modus == ENTWURF:
            f = self.f_ziel.value() * 1e6
        else:      # nach der Rechnung zählt die gefundene Frequenz, vorher die Mitte des Bereichs
            e = self.ergebnis()
            r = e.ideal if e is not None else None
            f = r.f if r is not None else (self.f_von.value() + self.f_bis.value()) / 2 * 1e6
        d = eindringtiefe(f)
        t = m.hinweis + (" " if m.hinweis else "") + f"Bei {frequenz(f, 2 if f >= 1e9 else 0)} fließt der Strom nur {z(d, 1)} µm tief im Kupfer."
        self.t_material.setText(t)
        self.t_material.setObjectName("Hinweis" if m.metallkern else "Gedaempft")
        self.t_material.style().unpolish(self.t_material)
        self.t_material.style().polish(self.t_material)

    def _guete_geaendert(self, _):
        self.einst.setValue("guete", self.guete.currentData())
        self._veraltet()
        if self.modus == ENTWURF:
            self._ziel_geaendert()
        elif self.modus == DRAHT:
            self._draht_geaendert()

    def _live_umgeschaltet(self, an):
        self.einst.setValue("live", "true" if an else "false")
        if self.modus == DRAHT:
            if an and self.stand[DRAHT]["alt"]:
                self._d_uhr.start(100)
            elif not an:
                self._d_uhr.stop()
                self._abbrechen()
            return
        if an and self.stand[ENTWURF]["alt"]:
            self._live.start(100)
        elif not an:
            self._live.stop()
            self._abbrechen()

    # ======================================================================== Entwurf
    def ziel(self) -> Ziel | None:
        p = self.feld.polygon()
        if p is None:
            return None
        w = next(a for a, q in self.w_knopf.items() if q.isChecked())
        r = self.richtung.value()
        return Ziel(self.f_ziel.value() * 1e6, p, w, None if r < 0 else r, self.buendelung.currentIndex(), self.material_jetzt(), self.dicke.value(), self.kupfer_um.value(),
                    anschluss=self.karte_an.wahl())

    def _anschluss_gezogen(self, x, y, fertig):
        """Der Anschluss folgt der Maus und rastet an der nächsten freien Stelle ein. Die Antenne bleibt, wie sie ist."""
        self.karte_an.verschiebe(x, y)
        self._ziel_geaendert(fertig, regler=self.regler)

    def _werkzeug(self, a):
        self.wz[a].setChecked(True)
        self.bohr_d.setVisible(a == BOHRUNG)
        self.feld.werkzeug_setzen(a)

    def _umriss_geaendert(self, fertig):
        if self._still or self.modus != ENTWURF:
            return
        if self.feld.werkzeug == WAHL:
            self.wz[WAHL].setChecked(True)
            self.bohr_d.hide()
        p = self.feld.polygon()
        if p is not None:
            self._still = True
            x0, y0, x1, y1 = p.bounds
            self.p_b.setValue(x1 - x0)
            self.p_h.setValue(y1 - y0)
            self._still = False
        self._ziel_geaendert(fertig)

    def _groesse_geaendert(self, _):
        if not self._still:
            self.feld.groesse_setzen(self.p_b.value(), self.p_h.value())

    def _ziel_geaendert(self, fertig=True, neu=True, regler=None):
        """Neuer Vorschlag sofort; die Feldrechnung folgt nach einer kurzen Pause."""
        if self._still or self.modus != ENTWURF:
            return
        w = next(a for a, q in self.w_knopf.items() if q.isChecked())
        self.t_wunsch.setText(WUENSCHE[w][1])
        self.z_buendel.setVisible(w == "kante")
        self.l_richtung.setText("Strahlrichtung" if w == "kante" else "Antennenseite")
        self._material_zeigen()
        self._chip(self.chip_modell, frequenz(self.f_ziel.value() * 1e6, 3 if self.f_ziel.value() >= 1000 else 1), "ChipAktiv")
        if not neu and self.entw is not None:
            self._entwurf_zeigen()
            return
        self._abbrechen()
        self._live.stop()
        st = self.stand[ENTWURF]
        st["alt"] = True
        self.regler = regler or Regler()
        q = self.ziel()
        if q is None:
            self.entw = None
            self.karte_nein.hide()
            self._entwurf_zeigen()
            self._ergebnis_zeigen()
            return
        vorher = (self.entw.ziel.wunsch if self.entw else None)
        try:
            self.entw = entwurf.schlage_vor(q, self.regler)
            self.karte_nein.hide()
            if self.entw.ziel.wunsch != vorher:
                a = "ebene" if self.entw.ziel.wunsch == "kante" else "xz"
                self.pol_art.setze(a)
                self._polar_art(a)
            if self.entw.ziel.wunsch != vorher:                               # andere Bauform: das alte Ergebnis hat damit nichts mehr zu tun
                st["erg"] = None
        except PasstNicht as e:
            self.entw, st["erg"] = None, None
            self._passt_nicht(q, e, fertig)
        self._entwurf_zeigen()
        self._ergebnis_zeigen()
        if fertig and self.entw is not None and self.live.isChecked():
            self._live.start(450)
        self._knoepfe()

    def _passt_nicht(self, q: Ziel, e: PasstNicht, fertig):
        self.karte_nein.show()
        t = str(e)
        self._braucht = None
        x0, y0, x1, y1 = q.platte.bounds
        b, h = x1 - x0, y1 - y0
        if e.braucht and e.braucht[0] and e.braucht[1]:
            n = (e.braucht[0] * 1.02, e.braucht[1] * 1.02)
            if (b > h) != (n[0] > n[1]):
                n = n[::-1]
            self._braucht = (math.ceil(max(n[0], b)), math.ceil(max(n[1], h)))
            t += f" Nötig sind etwa {z(math.ceil(n[0]), 0)} × {z(math.ceil(n[1]), 0)} mm."
        elif e.braucht and e.braucht[0]:
            self._braucht = (math.ceil(b * 1.2), math.ceil(h * 1.2))
        self.k_nein_platte.setVisible(self._braucht is not None)
        if self._braucht:
            self.k_nein_platte.setText(f"Platte auf {self._braucht[0]} × {self._braucht[1]} mm vergrößern")
        self._f_min = entwurf.kleinste_frequenz(q) if fertig else None
        self.k_nein_f.setVisible(self._f_min is not None)
        if self._f_min:
            t += f" Auf diese Platte passt die Bauform ab {frequenz(self._f_min, 2)}."
            self.k_nein_f.setText(f"Frequenz auf {frequenz(self._f_min * 1.02, 2)} erhöhen")
        self.k_nein_art.setVisible(q.wunsch != "rundum")
        self.t_nein.setText(t)

    def _platte_vergroessern(self):
        self._still = True
        self.p_b.setValue(self._braucht[0])
        self.p_h.setValue(self._braucht[1])
        self._still = False
        self.feld.groesse_setzen(*self._braucht)

    def _frequenz_erhoehen(self):
        self.f_ziel.setValue(math.ceil(self._f_min * 1.02 / 1e6))

    def _entwurf_zeigen(self):
        e = self.entw
        g = self.b_masse.layout()
        while g.count():
            q = g.takeAt(0).widget()
            q.setParent(None)
            q.deleteLater()
        self.karte_an.zeige(e)
        if e is None:
            self.t_art.setText("–")
            self.feld.setze_kupfer([])
            m = None
            if (p := self.feld.polygon()) is not None:
                from ..kern.modell import Modell
                m = Modell(p, self.dicke.value(), self.material_jetzt(), self.kupfer_um.value())
            self.ansicht.setze_modell(m)
            return
        self.t_art.setText(e.name)
        for n, (t, v) in enumerate(e.masse):
            a, b = text(t, umbruch=False), text(mass(v), "Klein", False)
            b.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            b.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            g.addWidget(a, n, 0)
            g.addWidget(b, n, 1)
        m = e.modell(False)
        self.feld.setze_kupfer(m.lagen, m.vias, m.speisung, e.anschluss, m.dicke, e.buchse.rechnung[0] if e.voll else e.oben_rechnung, e.buchse)
        self.ansicht.setze_modell(m)

    def _live_start(self):
        """Startet die Feinabstimmung des aktuellen Vorschlags."""
        if self.modus != ENTWURF or self.entw is None:
            return
        if not self.bereit:
            self._live.start(400)
            return
        q, g = self.ziel(), self.guete.currentData()
        r = self.regler

        def aufgabe(a: Arbeit):
            letzt = [0.0]

            def zwischen(f, s):
                if time.time() - letzt[0] > 0.3:
                    letzt[0] = time.time()
                    a.zwischen.emit("spektrum", (f, s))
            return abstimmen.stimme_ab(q, lambda s: a.zwischen.emit("schritt", s), a.melde, a.abbruch, g, zwischen, r)
        self._starte(aufgabe, self._abgestimmt, "stimmt ab")

    def _abgestimmt(self, s):
        self._schritt(s)
        self.stand[ENTWURF]["alt"] = False
        self._ergebnis_zeigen()
        self.status.setText(f"Abstimmung fertig nach {s.nummer} Schritten")

    def _schritt(self, s):
        """Zwischenstand der Abstimmung: Kupfer und Kurven wandern sichtbar zum Ziel."""
        self.entw, self.regler = s.entwurf, s.entwurf.regler
        self.stand[ENTWURF]["erg"] = s.ergebnis
        self._entwurf_zeigen()
        self._ergebnis_zeigen()

    # ======================================================================== Platine prüfen
    def lade(self, pfad, merken=True):
        if self.modus != PRUEFEN:
            self._modus_setzen(PRUEFEN)
        self._abbrechen()
        if merken:
            self.einst.setValue("ordner", os.path.dirname(pfad))
        self.pl_pfad = pfad
        name = os.path.basename(pfad)
        self.ablage.titel.setText(name)
        self.ablage.unter.setText("andere Datei: hierher ziehen oder klicken")
        self._chip(self.chip_modell, name, "ChipAktiv")

        def aufgabe(a: Arbeit):
            a.melde(0.2, "STEP-Datei wird gelesen")
            t = step_lader.lade_im_prozess(pfad, a.abbruch)
            a.melde(0.8, "Kupfer und Platine werden gesucht")
            return platine.erkenne(t, os.path.splitext(name)[0])
        self._starte(aufgabe, self._geladen, "liest Datei")

    def _geladen(self, p):
        self.pl = p
        self.stand[PRUEFEN] = dict(erg=None, alt=True)
        self._still = True
        self.dicke.setValue(p.dicke)
        self._still = False
        self._koerper_fuellen()
        self._kupfer_neu(True)
        self._ergebnis_zeigen()
        if self.kandidaten:
            self.status.setText("Speisepunkt gefunden. Bitte prüfen und die Simulation starten.")
        elif p.hat_kupfer:
            self.status.setText("Bitte den Speisepunkt im Bild anklicken: den Spalt zwischen Antenne und Masse.")
        else:
            self.status.setText("Die Datei enthält kein Kupfer. Der Umriss lässt sich in den Entwurf übernehmen.")

    def _kupfer_neu(self, einpassen=False):
        """Nach dem Laden oder einer geänderten Rolle: Speisepunkte suchen und alles neu zeigen."""
        p = self.pl
        self.kandidaten = platine.speisungen_suchen(p.lagen, p.vias) if p.hat_kupfer else []
        self.speisung = self.kandidaten[0][1] if self.kandidaten else None
        if self.speisung:
            self.speisung.z0 = self.sp_z0.value()
        self._speisung_liste(0)
        if self.speisung:
            self._bereich_schaetzen()
        self.feld.umriss = p.umriss
        self._platine_zeigen()
        if einpassen:
            self.feld.einpassen()
        self._veraltet()

    def _platine_zeigen(self):
        p = self.pl
        self.k_uebernehmen.setVisible(p is not None)
        if p is None:
            self.feld.umriss = None
            self.feld.setze_kupfer([])
            self.ansicht.leer = "STEP-Datei laden, um die Platine zu sehen"
            self.ansicht.setze_modell(None)
            for k in self.w_platine.werte:
                self.w_platine.setze(k, "–")
            self.t_platine.hide()
            self._chip(self.chip_modell, "keine Platine", "Chip")
            return
        x0, y0, x1, y1 = p.umriss.bounds
        self.w_platine.setze("gr", f"{z(x1 - x0, 1)} × {z(y1 - y0, 1)} mm")
        self.w_platine.setze("di", f"{z(p.dicke, 2)} mm")
        self.w_platine.setze("ku", str(len(p.lagen)) if p.lagen else "keine")
        self.w_platine.setze("vi", str(len(p.vias)))
        t = " ".join(p.hinweise)
        if not p.hat_kupfer:
            t = ("Die Datei enthält keine Kupferflächen, nur Platine und Bauteile. Ohne Leiterbahnen lässt sich keine Antenne berechnen. "
                 "Beim STEP-Export im Layoutprogramm die Leiterbahnen mit ausgeben (KiCad: „Leiterbahnen, Pads, Zonen exportieren“).")
        elif self.speisung is None:
            t = (t + " Es wurde kein Speisepunkt gefunden, bitte im Bild anklicken.").strip()
        self.t_platine.setText(t)
        self.t_platine.setVisible(bool(t))
        self.feld.umriss = p.umriss
        self.feld.setze_kupfer(p.lagen, p.vias, self.speisung, None, p.dicke)
        m = p.modell(self.material_jetzt(), self.kupfer_um.value(), self.speisung)
        extra = [(b.d, theme.rgb("#5C6673") if b.teil.farbe is None else b.teil.farbe, 1.0) for b in p.teile
                 if b.rolle == "aus" and len(b.d) < 60000 and not platine._NICHT.search(b.teil.name)]
        self.ansicht.setze_modell(m, extra[:400])
        self._chip(self.chip_modell, os.path.basename(self.pl_pfad), "ChipAktiv")

    def _koerper_fuellen(self):
        t = self.t_koerper
        t.setRowCount(0)
        for n, b in enumerate(self.pl.teile[:300]):
            t.insertRow(n)
            a, e = b.grenzen
            q = QTableWidgetItem(b.teil.name or f"Körper {n + 1}")
            q.setToolTip(f"{z(e[0] - a[0], 2)} × {z(e[1] - a[1], 2)} × {z(e[2] - a[2], 3)} mm")
            t.setItem(n, 0, q)
            w = QComboBox()
            for k, x in platine.ROLLEN.items():
                w.addItem(x, k)
            w.setCurrentIndex(w.findData(b.rolle))
            w.setStyleSheet("border: none; border-radius: 0; padding: 2px 6px;")
            w.activated.connect(lambda _, w=w, b=b: self._rolle_geaendert(b, w))
            t.setCellWidget(n, 1, w)

    def _rolle_geaendert(self, b, w):
        alt, b.rolle = b.rolle, w.currentData()
        try:
            platine.auswerten(self.pl)
        except ModellFehler as e:
            b.rolle = alt
            w.setCurrentIndex(w.findData(alt))
            platine.auswerten(self.pl)
            self._meldung(str(e))
            return
        self._kupfer_neu()

    def _speisung_liste(self, nr):
        self.sp_wahl.clear()
        for _, _, t in self.kandidaten:
            self.sp_wahl.addItem(t)
        self.sp_wahl.setEnabled(bool(self.kandidaten))
        if self.kandidaten:
            self.sp_wahl.setCurrentIndex(nr)
        else:
            self.sp_wahl.addItem("kein Speisepunkt gefunden")

    def _speisung_gewaehlt(self, n):
        if n < len(self.kandidaten):
            self.speisung = self.kandidaten[n][1]
            self.speisung.z0 = self.sp_z0.value()
            self._veraltet()
            self._platine_zeigen()

    def _speisewahl(self, an):
        self.feld.speisewahl = an and self.pl is not None and self.pl.hat_kupfer
        if self.feld.speisewahl:
            self.status.setText("Auf den Spalt zwischen Antenne und Masse klicken oder auf eine Stelle, an der oben und unten Kupfer liegt")
        self.feld.update()

    def _speisung_geklickt(self, x, y):
        try:
            s = platine.speisung_an(self.pl.lagen, self.pl.vias, x, y, "Kupfer unten" if self.k_unten.isChecked() else "Kupfer oben")
        except ModellFehler as e:
            self.status.setText(str(e))
            return
        s.z0 = self.sp_z0.value()
        self.speisung = s
        t = "gewählt: " + ("senkrecht zwischen zwei Lagen" if s.senkrecht else f"Spalt {z(math.dist(s.p[:2], s.n[:2]), 2)} mm")
        self.kandidaten = [q for q in self.kandidaten if not q[2].startswith("gewählt")] + [(0.0, s, t)]
        self._speisung_liste(len(self.kandidaten) - 1)
        self.feld.speisewahl = False
        self.k_speise.setChecked(False)
        self._bereich_schaetzen()
        self._veraltet()
        self._platine_zeigen()
        self.status.setText("Speisepunkt gesetzt")

    def _z0_geaendert(self):
        if self.speisung:
            self.speisung.z0 = self.sp_z0.value()
        self._veraltet()

    def _bereich_schaetzen(self):
        if self.pl is None or self.speisung is None:
            return
        a, b = platine.bereich_schaetzen(self.pl.lagen, self.pl.vias, self.speisung)
        self._still = True
        self.f_von.setValue(round(a / 1e8) * 100)
        self.f_bis.setValue(round(b / 1e8) * 100)
        self._still = False
        self._material_zeigen()

    def _pruefen_start(self):
        if self.pl is None:
            self.datei_waehlen()
            return
        if self.speisung is None:
            self._meldung("Bitte zuerst den Speisepunkt festlegen: „Im Bild anklicken“ und dann auf den Spalt zwischen Antenne und Masse klicken.")
            return
        if self.f_bis.value() < 1.1 * self.f_von.value():
            self._meldung("Die obere Frequenz muss mindestens 10 % über der unteren liegen.")
            return
        m = self.pl.modell(self.material_jetzt(), self.kupfer_um.value(), self.speisung)
        a0, b0, g = self.f_von.value() * 1e6, self.f_bis.value() * 1e6, self.guete.currentData()

        def aufgabe(a: Arbeit):
            a.melde(0, "Kupfer wird vereinfacht")
            einfach, hinweise = platine.vereinfachen(m, C0 / math.sqrt(a0 * b0) * 1e3)
            e = simulation.rechne_platine(einfach, a0, b0, g, 31, a.melde, a.abbruch, lambda f, s: a.zwischen.emit("spektrum", (f, s)))
            e.hinweise = hinweise
            return e
        self._starte(aufgabe, self._geprueft, "rechnet")

    def _geprueft(self, e):
        self.stand[PRUEFEN] = dict(erg=e, alt=False)
        self._ergebnis_zeigen()
        self.status.setText(f"Simulation fertig: {z(e.zellen / 1000, 0)} Tsd. Zellen, {z(e.schritte, 0)} Zeitschritte, {z(e.dauer, 1)} s")

    def _in_entwurf(self):
        if self.pl is None:
            return
        self._umriss_uebernehmen(self.pl)

    def _umriss_uebernehmen(self, p):
        self._still = True
        self.feld.bearbeiten = True
        self.feld.setze_umriss(p.umriss)
        x0, y0, x1, y1 = p.umriss.bounds
        self.p_b.setValue(x1 - x0)
        self.p_h.setValue(y1 - y0)
        self.dicke.setValue(p.dicke)
        self._still = False
        self.stand[ENTWURF] = dict(erg=None, alt=True)
        self._modus_setzen(ENTWURF)

    # ======================================================================== Rechnen
    def _starte(self, aufgabe, fertig, chip):
        """Startet eine Aufgabe; läuft noch eine, wird sie abgebrochen und die neue folgt danach."""
        if self.arbeit is not None:
            self.arbeit.stopp = True
            self._danach = (aufgabe, fertig, chip)
            return
        a = Arbeit(aufgabe, self)
        self.arbeit = a
        a.fortschritt.connect(lambda v, t: self._fortschritt(a, v, t))
        a.zwischen.connect(lambda k, d: self._zwischen(a, k, d))
        a.fertig.connect(lambda d: self._ende(a, fertig, d))
        a.fehler.connect(lambda t: self._ende(a, None, t))
        self._chip(self.chip_status, chip, "ChipArbeit")
        self.balken.setValue(0)
        self.balken.show()
        self._knoepfe()
        a.start()

    def _fortschritt(self, a, v, t):
        if a is self.arbeit and not a.stopp:
            self.balken.setValue(int(1000 * v))
            self.status.setText(t)

    def _zwischen(self, a, k, d):
        if a is not self.arbeit or a.stopp:
            return
        if k == "schritt":
            self._schritt(d)
        elif k == "spektrum":
            self._vorlaeufig(*d)
        elif k == "draht" and self.modus == DRAHT:
            self._draht_zwischen(d)

    def _ende(self, a, fertig, d):
        a.wait()
        a.deleteLater()
        self.arbeit = None
        self.balken.hide()
        self._chip(self.chip_status, "bereit", "Chip")
        naechste, self._danach = self._danach, None
        if naechste is not None:
            self._starte(*naechste)
            return
        if not a.stopp:
            if fertig is not None:
                fertig(d)
            elif d:
                self._chip(self.chip_status, "Fehler", "ChipFehler")
                self._meldung(d)
        self._knoepfe()

    def _abbrechen(self):
        self._live.stop()
        self._d_uhr.stop()
        self._danach = None
        if self.arbeit is not None:
            self.arbeit.stopp = True

    def _start_gedrueckt(self):
        if self.arbeit is not None and not self.arbeit.stopp:
            self._abbrechen()
            self.status.setText("Abgebrochen")
            self._knoepfe()
        elif self.modus == ENTWURF:
            self.regler = Regler()
            self._live_start()
        elif self.modus == DRAHT:
            self._draht_abstimmen()
        else:
            self._pruefen_start()

    def _knoepfe(self):
        laeuft = self.arbeit is not None and not self.arbeit.stopp
        self.k_start.setText("Abbrechen" if laeuft else "Antenne abstimmen" if self.modus == ENTWURF else "Auf Wunschfrequenz abstimmen" if self.modus == DRAHT else "Simulation starten")
        self.k_start.setEnabled(laeuft or self.modus == PRUEFEN or (self.dent if self.modus == DRAHT else self.entw) is not None)

    def _veraltet(self):
        if self._still:
            return
        self.stand[self.modus]["alt"] = True
        self._abbrechen()
        self._ergebnis_zeigen()
        self._knoepfe()

    # ======================================================================== Ergebnis
    def ergebnis(self):
        return self.stand[self.modus]["erg"]

    def _resonanz(self, e):
        """Die Resonanz, um die es geht: im Entwurf die zur Wunschfrequenz, sonst die beste."""
        if self.modus == DRAHT and self.dent:
            return drahtentwurf.resonanz(e, self.dent.ziel.f, -9 if self.d_form == "helix" else -14)      # eine Helix ist von Natur aus breitbandig
        return abstimmen.resonanz_nahe(e, self.entw.ziel.f) if self.modus == ENTWURF and self.entw else e.ideal

    def _ergebnis_zeigen(self):
        e, alt = self.ergebnis(), self.stand[self.modus]["alt"]
        draht = self.modus == DRAHT
        if not draht:
            self._material_zeigen()
        self.karte_bew.setVisible(e is not None)
        self.karte_aus.setVisible(e is not None)
        self.f_regler.setEnabled(e is not None)
        self.feld.setze_ergebnis(None if draht else e)
        lay = self.b_bew.layout()
        while lay.count():
            q = lay.takeAt(0).widget()
            q.setParent(None)
            q.deleteLater()
        self._spektrum_fuellen()
        self._diagramme_fuellen()
        if e is None:
            self.t_ideal.setText("–")
            self.t_ideal_sub.setText("Noch keine Simulation")
            for k in self.kach.values():
                k.setze("–")
            self.t_weitere.hide()
            self.ansicht.setze_muster(None)
            self.polar.setze(None)
            self.t_regler.setText("–")
            self.t_kenn.setRowCount(0)
            return
        r = self._resonanz(e)
        m = e.muster[e.bei(r.f)]
        self.t_ideal.setText(frequenz(r.f))
        self.t_ideal.setStyleSheet(f"color: {theme.TEXT_GEDAEMPFT};" if alt else "")
        laeuft = self.arbeit is not None and not self.arbeit.stopp
        self.t_ideal_sub.setText(("Zwischenstand, die Abstimmung läuft" if laeuft and not draht else "Stand vor der letzten Änderung") if alt else
                                 "Auf die Wunschfrequenz abgestimmt." if draht and abs(r.f / self.dent.ziel.f - 1) < 5e-4 else
                                 "Bei dieser Frequenz sendet und empfängt die Antenne am besten.")
        k = self.kach
        k["ab"].setze(prozent(r.anteil), "der Sendeleistung", theme.TEAL if r.anteil > 0.6 and not alt else None)
        k["s11"].setze(f"{z(r.s11, 1)} dB", f"SWR {z(float(np.interp(r.f, e.f, e.vswr)), 2)} : 1", theme.ROT if r.s11 > -6 else theme.AMBER if r.s11 > -10 else None)
        b = r.band[1] - r.band[0]
        k["bb"].setze(bandbreite(b) if b > 0 else "–", f"{z(r.band[0] / 1e6, 0)} bis {z(r.band[1] / 1e6, 0)} MHz" if b > 0 else "S11 bleibt über −10 dB")
        k["gew"].setze(f"{z(m.gewinn, 1)} dBi", f"Richtfaktor {z(10 * math.log10(m.d_max), 1)} dBi")
        k["eta"].setze(prozent(m.wirkungsgrad), "ohne Fehlanpassung")
        zl = e.z_bei(r.f)
        k["z"].setze(f"{z(zl.real, 0)} Ω", f"{'+' if zl.imag >= 0 else '−'}j{z(abs(zl.imag), 0)} Ω Blindanteil")
        w = [q for q in e.resonanzen if q is not r and q.s11 < -4 and q.anteil > 0.1]
        self.t_weitere.setText("Weitere nutzbare Frequenzen: " + ", ".join(f"{frequenz(q.f, 2)} ({prozent(q.anteil)})" for q in w[:4]))
        self.t_weitere.setVisible(bool(w) and self.modus == PRUEFEN)
        passt = ziel_f = None
        hinweise = list(getattr(e, "hinweise", []))
        if self.modus == ENTWURF and self.entw:
            ziel_f = self.entw.ziel.f
            passt = entwurf.uebereinstimmung(e.muster[e.bei(ziel_f)], self.entw.ziel.wunsch, self.entw.winkel)
            hinweise += self.entw.hinweise + ([self.entw.buchse_fehlt] if self.entw.buchse_fehlt else [])
        mo = self.modell_jetzt()
        if draht:
            ziel_f = self.dent.ziel.f
            self.bew = bewertung.bewerte_draht(e, self.dent, r, self.d_hand)
        else:
            self.bew = bewertung.bewerte(e, mo, ziel_f, passt, hinweise) if mo else []
        for q in self.bew:
            lay.addWidget(Zeile(theme.STATUS_ZEICHEN[q.stand], theme.STATUS[q.stand], q.titel, q.wert, q.text))
        self._still = True
        self.f_regler.setRange(0, len(e.f_rad) - 1)
        n = e.bei(ziel_f if ziel_f else r.f)
        self.f_regler.setValue(n)
        self._still = False
        self._muster_waehlen(n)
        self._kennwerte_fuellen(e, r, m, mo)

    def modell_jetzt(self):
        if self.modus == DRAHT:
            return None
        if self.modus == ENTWURF:
            return self.entw.modell(False) if self.entw else None
        return self.pl.modell(self.material_jetzt(), self.kupfer_um.value(), self.speisung) if self.pl else None

    def _muster_waehlen(self, n):
        e = self.ergebnis()
        if self._still or e is None:
            return
        m = e.muster[n]
        self.t_regler.setText(frequenz(m.f, 2 if m.f >= 1e9 or m.f < 1e8 else 0))
        w = None
        if self.modus == ENTWURF and self.entw:
            w = entwurf.wunschmuster(self.entw.ziel.wunsch, self.entw.winkel, THETA, PHI)
        self.ansicht.setze_muster(m)
        if self.modus == DRAHT and self.k_dstrom.isChecked():
            self._drahtansicht()
        self.polar.setze(m, w)
        for q in self.pol3.values():
            q.setze(m, w)
        self.feld.nummer, self.feld._j = n, None
        self.feld.update()
        for d in (self.spektrum, *self.diag.values()):
            d.update()

    def _zur_idealen(self):
        if (e := self.ergebnis()) is not None:
            self.f_regler.setValue(e.bei(self._resonanz(e).f))

    def _frequenz_geklickt(self, x):
        if (e := self.ergebnis()) is not None:
            self.f_regler.setValue(e.bei(x * (1e9 if self.spektrum.xe == "GHz" else 1e6)))

    def _polar_art(self, a):
        self.polar.art = a
        self.polar.update()

    # ------------------------------------------------------------------------ Kurven
    @staticmethod
    def _achse(d, f_max) -> float:
        """Stellt die Frequenzachse auf MHz oder GHz und liefert den Teiler."""
        mega = f_max < 1.2e9
        d.xe, d.stellen = "MHz" if mega else "GHz", (2 if f_max < 1e8 else 1 if mega else 3, d.stellen[1])
        return 1e6 if mega else 1e9

    def _kurve(self, d: Diagramm, art, e, blass=False):
        d.leeren()
        if e is None:
            return
        fe = self._achse(d, e.f[-1])
        f = e.f / fe
        r = self._resonanz(e)
        d.blass = blass
        if art == "senden":
            y = 100 * e.abgestrahlt
            d.linie(f, y, "abgestrahlt")
            d.ylim, d.flaeche = (0, 105), True
            d.yname, d.ye = "abgestrahlter Anteil", "%"
            d.punkt(r.f / fe, 100 * r.anteil, f"ideal {frequenz(r.f, 3 if r.f >= 1e9 else 1)}")
        elif art == "empfang":
            y = e.empfangen_dbm()
            d.linie(f, y, "am Empfänger")
            o = math.ceil(y.max() / 5) * 5 + 3
            d.ylim, d.flaeche = (max(o - 45, math.floor(y.min() / 5) * 5), o), True
            d.yname, d.ye = "am Empfänger bei 1 V/m", "dBm"
            d.punkt(r.f / fe, float(np.interp(r.f, e.f, y)), f"ideal {frequenz(r.f, 3 if r.f >= 1e9 else 1)}")
        elif art == "s11":
            y = e.s11_db
            d.linie(f, y, "S11")
            d.ylim = (min(-20, 5 * math.floor(max(y.min(), -45) / 5) - 2), 1)
            d.yname, d.ye = "zurückgeworfen (S11)", "dB"
            d.grenze(-10, "−10 dB")
            d.punkt(r.f / fe, r.s11, f"{z(r.s11, 1)} dB")
        elif art == "eta":
            d.linie(e.f_rad / fe, 100 * e.eta, "Wirkungsgrad")
            d.ylim, d.flaeche = (0, 105), True
        elif art == "z":
            zi = e.zin
            d.linie(f, zi.real, "Wirkanteil R")
            d.linie(f, zi.imag, "Blindanteil X", theme.REIHE_2)
            g = min(300, max(120, float(np.percentile(np.abs(np.concatenate([zi.real, zi.imag])), 90)) * 1.2))
            d.ylim = (-g, g)
            d.grenze(e.z0, f"{e.z0:.0f} Ω")
        elif art == "gewinn":
            d.linie(e.f_rad / fe, [m.gewinn for m in e.muster], "Gewinn")
            y = np.array([m.gewinn for m in e.muster])
            d.ylim = (max(-20, math.floor(y.min()) - 1), math.ceil(y.max()) + 1)
        d.xlim = (f[0], f[-1])
        if r.band[1] > r.band[0] and art in ("senden", "s11", "empfang"):
            d.bereich(r.band[0] / fe, r.band[1] / fe, "")
        if self.modus == ENTWURF and self.entw:
            d.senkrechte(self.entw.ziel.f / fe, "Wunsch")
        elif self.modus == DRAHT and self.dent:
            d.senkrechte(self.dent.ziel.f / fe, "" if abs(r.f / self.dent.ziel.f - 1) < 5e-4 and d.punkte else "Wunsch")
        d.update()

    def _spektrum_fuellen(self):
        self._kurve(self.spektrum, self.sp_art.wert(), self.ergebnis(), self.stand[self.modus]["alt"])

    def _diagramme_fuellen(self):
        for a, d in self.diag.items():
            self._kurve(d, a, self.ergebnis())
        if self.ergebnis() is None:
            for q in self.pol3.values():
                q.setze(None)

    def _vorlaeufig(self, f, s):
        """Spektrum während der laufenden Rechnung (noch ohne Abstrahlung)."""
        d = self.spektrum
        d.leeren()
        d.blass = True
        fe = self._achse(d, f[-1])
        a = np.clip(1 - np.abs(s) ** 2, 0, 1)
        if self.sp_art.wert() == "s11":
            d.linie(f / fe, 20 * np.log10(np.clip(np.abs(s), 1e-3, 1)), "S11 (vorläufig)")
            d.ylim, d.yname, d.ye = (-30, 1), "zurückgeworfen (S11), vorläufig", "dB"
        else:
            d.linie(f / fe, 100 * a, "aufgenommen (vorläufig)")
            d.ylim, d.yname, d.ye, d.flaeche = (0, 105), "aufgenommener Anteil, vorläufig", "%", True
        if self.modus == ENTWURF and self.entw:
            d.senkrechte(self.entw.ziel.f / fe, "Wunsch")
        d.update()

    def _kennwerte_fuellen(self, e, r, m, mo):
        zl = e.z_bei(r.f)
        t, p = m.hauptrichtung
        i, j = np.unravel_index(int(np.argmax(m.richtfaktor)), m.richtfaktor.shape)
        gegen = m.richtfaktor[len(THETA) - 1 - i, (j + len(PHI) // 2) % len(PHI)]
        zeilen = [("Ideale Frequenz", frequenz(r.f, 4 if r.f >= 1e9 else 2)), ("Anpassung S11", f"{z(r.s11, 1)} dB"),
                  ("Stehwellenverhältnis (SWR)", f"{z(float(np.interp(r.f, e.f, e.vswr)), 2)} : 1"),
                  ("Eingangswiderstand", f"{z(zl.real, 1)} {'+' if zl.imag >= 0 else '−'} j{z(abs(zl.imag), 1)} Ω"),
                  ("Bandbreite bei −10 dB", bandbreite(r.band[1] - r.band[0]) if r.band[1] > r.band[0] else "–"),
                  ("Bandbreite bei −6 dB", bandbreite(r.band6[1] - r.band6[0]) if r.band6[1] > r.band6[0] else "–"),
                  ("Abgestrahlter Anteil der Sendeleistung", prozent(r.anteil, 1)), ("Wirkungsgrad (ohne Fehlanpassung)", prozent(m.wirkungsgrad, 1)),
                  ("Gewinn", f"{z(m.gewinn, 2)} dBi"), ("Gewinn mit Fehlanpassung", f"{z(m.gewinn_real, 2)} dBi"),
                  ("Richtfaktor", f"{z(10 * math.log10(m.d_max), 2)} dBi"), ("Stärkste Richtung", bewertung.richtung_text(m, self.modus == DRAHT)),
                  ("Vorn zu hinten", f"{z(10 * math.log10(m.d_max / max(gegen, 1e-6)), 1)} dB"),
                  ("Empfang bei 1 V/m", f"{z(float(np.interp(r.f, e.f, e.empfangen_dbm())), 1)} dBm")]
        for q in e.resonanzen:
            if q is not r and q.s11 < -3 and not r.band[0] <= q.f <= r.band[1]:
                zeilen.append(("Weitere Resonanz", f"{frequenz(q.f)}, S11 {z(q.s11, 1)} dB, abgestrahlt {prozent(q.anteil)}"))
        if self.modus == ENTWURF and self.entw:
            zeilen += [("Bauform", self.entw.name)] + [(a, mass(b)) for a, b in self.entw.masse]
            if b := self.entw.buchse:
                zeilen += [("Anschluss", b.name), ("Signalpad bei x / y", f"{z(b.ort[0], 2)} / {z(b.ort[1], 2)} mm")]
        if self.modus == DRAHT:
            name, ar = drahtentwurf.polarisation(m, self.d_form == "kleeblatt")
            zeilen += [("Polarisation", name + (f", Achsenverhältnis {z(ar, 1)} dB" if ar < 20 else "")), ("Bauform", self.dent.name)]
            zeilen += [(a, b) for a, b in self.dplan.masse]
            zeilen += [(f"Zuschnitt {t.name}", f"{t.anzahl} × {biegeplan.mm(t.zuschnitt)}") for t in self.dplan.teile]
            zeilen += [("Draht", f"{self.dplan.material}, {z(self.dplan.d, 2)} mm, Biegeradius innen {z(self.dplan.radius, 1)} mm"), ("Drahtbedarf", biegeplan.mm(self.dplan.drahtbedarf))]
        if mo:
            zeilen += [("Material", f"{mo.material.name}, εr {z(mo.material.er, 2)}, tan δ {z(mo.material.tand, 4)}"), ("Platinendicke", f"{z(mo.dicke, 3)} mm"),
                       ("Kupferdicke", f"{z(mo.kupfer_um, 0)} µm")]
        s = float(np.interp(r.f, e.f, e.s11_db))
        if s > -14:
            for a, b in bewertung.anpassnetz(zl, r.f, e.z0)[:2]:
                zeilen.append(("Anpassnetzwerk", f"an der Antenne {a}, zur Leitung {b}"))
        zeilen += [("Rechennetz", f"{e.zellen} Drahtabschnitte, {e.schritte} Frequenzen, {z(e.dauer, 1)} s")] if self.modus == DRAHT else [("Rechengitter", f"{z(e.zellen / 1000, 0)} Tsd. Zellen, {z(e.schritte, 0)} Zeitschritte, {z(e.dauer, 1)} s"),
                   ("Feld abgeklungen um", f"{z(e.abfall_db, 0)} dB")]
        self.kennwerte = zeilen
        self.t_kenn.setRowCount(len(zeilen))
        for n, (a, b) in enumerate(zeilen):
            self.t_kenn.setItem(n, 0, QTableWidgetItem(a))
            self.t_kenn.setItem(n, 1, QTableWidgetItem(b))

    # ======================================================================== Ansichten
    def _strom_umgeschaltet(self, an):
        self.feld.zeige_strom(an)

    def _seite(self, an):
        self.feld.unterseite = an
        self.feld.update()

    def _feld_gross(self, q):
        self._gross = None if self._gross is q else q
        for f in self.felder:
            f.setVisible(self._gross is None or f is self._gross)
        for n in (0, 1):
            zeile = self._gross is None or any(f is self._gross for f in self.felder[2 * n:2 * n + 2])
            spalte = self._gross is None or any(f is self._gross for f in self.felder[n::2])
            self.gitter.setRowStretch(n, (11, 9)[n] if zeile else 0)
            self.gitter.setColumnStretch(n, 1 if spalte else 0)

    # ======================================================================== Dateien
    def _ordner(self):
        return self.einst.value("ordner", os.path.expanduser("~"))

    def datei_waehlen(self):
        p, _ = QFileDialog.getOpenFileName(self, "Platine öffnen", self._ordner(), "STEP-Dateien (*.stp *.step *.STP *.STEP)")
        if p:
            self.lade(p)

    def umriss_laden(self):
        p, _ = QFileDialog.getOpenFileName(self, "Umriss aus STEP-Datei", self._ordner(), "STEP-Dateien (*.stp *.step *.STP *.STEP)")
        if not p:
            return
        self.einst.setValue("ordner", os.path.dirname(p))
        self._starte(lambda a: platine.erkenne(step_lader.lade_im_prozess(p, a.abbruch), ""), self._umriss_uebernehmen, "liest Datei")

    def oeffne(self, p):
        """Datei beliebiger Art: vom Betriebssystem übergeben oder hineingezogen."""
        if p.lower().endswith(daten.ENDUNG):
            self.projekt_laden(p)
        else:
            self.lade(p)

    def _speichern(self, titel, vorschlag, filter_):
        p, _ = QFileDialog.getSaveFileName(self, titel, os.path.join(self._ordner(), vorschlag), filter_)
        if not p:
            return None
        endung = filter_[filter_.index("*.") + 1:].split(")")[0].split()[0]
        if not p.lower().endswith(endung):
            p += endung
        self.einst.setValue("ordner", os.path.dirname(p))
        return p

    def _name(self):
        if self.modus == DRAHT:
            return f"Antenne_{KURZ[self.d_form]}_{self.fd.value():.0f}MHz"
        if self.modus == PRUEFEN and self.pl:
            return self.pl.name
        e = self.entw
        kurz = {"ifa": "IFA", "mifa": "IFA", "patch": "Patch", "dipol": "Dipol", "dipol_v": "Dipol", "yagi": "Yagi"}
        return f"Antenne_{kurz[e.art] if e else ''}_{self.f_ziel.value():.0f}MHz"

    def _versuche(self, was, pfad):
        """Führt einen Dateischritt aus und meldet das Ergebnis."""
        try:
            was()
        except (OSError, ModellFehler) as e:
            self._meldung(f"Die Datei konnte nicht gespeichert werden.\n{e}")
            return
        self.status.setText(f"Gespeichert: {pfad}")

    def _export_moeglich(self):
        if self.entw is None:
            self._meldung("Es gibt noch keinen Vorschlag zum Exportieren.")
            return False
        fragen = (["Der gewählte Anschluss hat keinen Platz und fehlt in der Datei."] if self.entw.buchse_fehlt else []) + (
            ["Die Antenne ist noch nicht fertig abgestimmt."] if self.stand[ENTWURF]["alt"] else [])
        if fragen:
            a = QMessageBox.question(self, APP_NAME, " ".join(fragen) + " Trotzdem exportieren?")
            return a == QMessageBox.StandardButton.Yes
        return True

    def export_step(self):
        if self._export_moeglich() and (p := self._speichern("STEP speichern", self._name() + ".stp", "STEP-Datei (*.stp)")):
            from ..kern.export_step import schreibe_step
            e = self.entw
            self._starte(lambda a: (a.melde(0.4, "STEP-Datei wird geschrieben"), schreibe_step(e.modell(False), p, self._name()))[1],
                         lambda _: self.status.setText(f"Gespeichert: {p}"), "exportiert")

    def export_gerber(self):
        if self._export_moeglich() and (p := self._speichern("Gerber-Dateien speichern", self._name() + "_Gerber.zip", "ZIP mit Gerber-Dateien (*.zip)")):
            from ..kern.export_gerber import schreibe_gerber
            self._versuche(lambda: schreibe_gerber(self.entw.modell(False), self.entw.anschluss, p, self._name()), p)

    def projekt_speichern(self):
        if self.modus == DRAHT:
            self._draht_projekt_speichern()
            return
        q = self.ziel()
        if q and (p := self._speichern("Entwurf speichern", self._name() + daten.ENDUNG, f"Antennenentwurf (*{daten.ENDUNG})")):
            self._versuche(lambda: daten.speichere_projekt(p, q, self.regler), p)

    def projekt_oeffnen(self):
        p, _ = QFileDialog.getOpenFileName(self, "Entwurf öffnen", self._ordner(), f"Antennenentwurf (*{daten.ENDUNG})")
        if p:
            self.projekt_laden(p)

    def projekt_laden(self, p):
        try:
            if (d := daten.lade_draht(p)) is not None:
                self._draht_projekt_laden(*d)
                return
            q, r = daten.lade_projekt(p)
        except ModellFehler as e:
            self._meldung(str(e))
            return
        self._still = True
        self.k_modus.setze(ENTWURF)
        self.f_ziel.setValue(q.f / 1e6)
        self.w_knopf[q.wunsch].setChecked(True)
        self.richtung.setValue(-1 if q.richtung is None else q.richtung)
        self.buendelung.setCurrentIndex(q.buendelung)
        n = self.material.findText(q.material.name)
        self.material.setCurrentIndex(n if n >= 0 else self.material.count() - 1)
        self.er.setValue(q.material.er)
        self.tand.setValue(q.material.tand)
        self.iso.setValue(q.material.isolierung * 1000)
        self.dicke.setValue(q.dicke)
        n = self.kupfer.findData(float(q.kupfer_um))
        self.kupfer.setCurrentIndex(n if n >= 0 else self.kupfer.count() - 1)
        self.kupfer_um.setValue(q.kupfer_um)
        self.karte_an.setze(q.anschluss)
        self.feld.bearbeiten = True
        self.feld.setze_umriss(q.platte)
        x0, y0, x1, y1 = q.platte.bounds
        self.p_b.setValue(x1 - x0)
        self.p_h.setValue(y1 - y0)
        self._still = False
        self.stand[ENTWURF] = dict(erg=None, alt=True)
        self.entw = None
        self._modus_setzen(ENTWURF)
        self._ziel_geaendert(regler=r)

    def csv(self):
        if p := self._speichern("Werte speichern", self._name() + ".csv", "CSV-Tabelle (*.csv)"):
            self._versuche(lambda: daten.schreibe_csv(self.ergebnis(), p), p)

    def s1p(self):
        if p := self._speichern("Touchstone speichern", self._name() + ".s1p", "Touchstone (*.s1p)"):
            self._versuche(lambda: daten.schreibe_s1p(self.ergebnis(), p), p)

    def bericht(self):
        if p := self._speichern("Bericht speichern", self._name() + ".pdf", "PDF-Datei (*.pdf)"):
            from .bericht import schreibe_bericht
            self._versuche(lambda: schreibe_bericht(self, p), p)
            if os.path.isfile(p):
                QDesktopServices.openUrl(QUrl.fromLocalFile(p))

    def bild_speichern(self):
        if p := self._speichern("Bild speichern", self._name() + ".png", "PNG-Bild (*.png)"):
            q = self.tabs.currentWidget()
            self._versuche(lambda: q.grab().save(p) or (_ for _ in ()).throw(OSError(p)), p)

    # ======================================================================== Fenster
    def _meldung(self, t):
        QMessageBox.warning(self, APP_NAME, t)

    def unerwartet(self, e):
        self._meldung(fehlertext(e))

    def dragEnterEvent(self, ev):
        if any(u.toLocalFile().lower().endswith((*step_lader.ENDUNGEN, daten.ENDUNG)) for u in ev.mimeData().urls()):
            self.ablage.aktiv(True)
            ev.acceptProposedAction()

    def dragLeaveEvent(self, _):
        self.ablage.aktiv(False)

    def dropEvent(self, ev):
        self.ablage.aktiv(False)
        for u in ev.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith((*step_lader.ENDUNGEN, daten.ENDUNG)):
                self.oeffne(p)
                return

    def showEvent(self, ev):
        super().showEvent(ev)
        theme.dunkle_titelleiste(self)

    def closeEvent(self, ev):
        self.einst.setValue("fenster", self.saveGeometry())
        self._abbrechen()
        if self.arbeit is not None:
            self.arbeit.wait(5000)
        super().closeEvent(ev)


__all__ = ["Hauptfenster", "QRectF"]

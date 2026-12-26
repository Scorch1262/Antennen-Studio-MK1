"""Betriebsart „Drahtantenne“: Bauform wählen, Maße abstimmen oder von Hand vorgeben, Biegeplan ausgeben."""
from __future__ import annotations

import math
import os
import time

import numpy as np
from PySide6.QtCore import QPointF, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QComboBox, QGridLayout, QHeaderView, QLabel, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from ..kern import biegeplan, daten, drahtentwurf
from ..kern.drahtentwurf import DRAHTMATERIAL, FORMEN, ISOLIERUNG, Drahtziel
from ..kern.drahtformen import vorgaben_start
from ..kern.modell import ModellFehler
from ..kern.text import frequenz, z
from . import theme
from .bausteine import Karte, reihe, text
from .drahtbild import Drahtbild

DRAHT = "draht"
DBAENDER = [("27,2 MHz (CB-Funk)", 27.2), ("145 MHz (2-m-Band)", 145.0), ("433,9 MHz (ISM)", 433.92), ("446 MHz (PMR)", 446.1), ("868 MHz (SRD, LoRa)", 868.0),
            ("915 MHz (ISM USA)", 915.0), ("1090 MHz (ADS-B)", 1090.0), ("1575 MHz (GPS, Galileo)", 1575.42), ("2442 MHz (WLAN, Bluetooth)", 2442.0),
            ("5500 MHz (WLAN 5 GHz)", 5500.0), ("5800 MHz (FPV-Video)", 5800.0)]
SCHNITT = {"yagi": "ebene", "quad": "ebene", "dipol": "xz", "faltdipol": "yz"}
KURZ = {"dipol": "Dipol", "faltdipol": "Faltdipol", "groundplane": "Groundplane", "yagi": "Yagi", "quad": "Quad", "biquad": "BiQuad", "kleeblatt": "Cloverleaf", "helix": "Helix",
        "wendel": "Wendel", "eigen": "Draht"}


def form_symbol(art, g=30) -> QIcon:
    """Kleine Strichzeichnung der Bauform."""
    pm = QPixmap(2 * g, 2 * g)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(2, 2)
    p.translate(g / 2, g / 2)
    k = QPainterPath()

    def zug(*q):
        k.moveTo(*q[0])
        for x in q[1:]:
            k.lineTo(*x)
    punkt = (0.0, 0.0)
    if art == "dipol":
        zug((-12, 0), (12, 0))
    elif art == "faltdipol":
        k.addRoundedRect(-12, -3.5, 24, 7, 3.5, 3.5)
        punkt = (0, 3.5)
    elif art == "groundplane":
        zug((0, -12), (0, 1), (-9, 10))
        zug((0, 1), (9, 10))
        zug((0, 1), (0, 11))
        punkt = (0, 1)
    elif art == "yagi":
        for x, l in ((-11, 11), (-5, 9.5), (1, 8), (7, 7.5), (12, 7)):
            zug((x, -l), (x, l))
        zug((-11, 0), (12, 0))
        punkt = (-5, 0)
    elif art == "quad":
        k.addRect(-9, -9, 18, 18)
        punkt = (0, 9)
    elif art == "biquad":
        zug((0, 0), (-6.5, -6.5), (-13, 0), (-6.5, 6.5), (0, 0), (6.5, -6.5), (13, 0), (6.5, 6.5), (0, 0))
    elif art == "kleeblatt":
        for i in range(3):
            w = math.radians(-90 + 120 * i)
            a = [(12 * math.cos(w + d), 12 * math.sin(w + d)) for d in np.linspace(-0.72, 0.72, 9)]
            zug((0, 0), *a, (0, 0))
    elif art == "helix":
        zug((-12, -10), (-12, 10))
        zug(*[(-12 + 24 * t, 7 * math.sin(t * 8 * math.pi)) for t in np.linspace(0, 1, 60)])
        punkt = (-12, 0)
    elif art == "wendel":
        zug((0, 12), (0, 7), *[(5 * math.sin(t * 12 * math.pi), 7 - 19 * t) for t in np.linspace(0, 1, 80)])
        punkt = (0, 12)
    else:
        zug((-12, 8), (-12, -4), (-3, -4), (3, 7), (12, 7), (12, -8))
        punkt = (0, 1.5)
    p.setPen(QPen(QColor(theme.KUPFER), 1.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.drawPath(k)
    p.setPen(QPen(QColor(theme.AMBER), 1.5))
    p.setBrush(QColor(theme.KARTE))
    p.drawEllipse(QPointF(*punkt), 2.4, 2.4)
    p.end()
    pm.setDevicePixelRatio(2)
    return QIcon(pm)


class Drahtseite:
    """Teil des Hauptfensters; benutzt dessen Bausteine, Rechen- und Dateifunktionen."""

    # ======================================================================== Aufbau
    def _draht_anlegen(self):
        self.dent, self.dplan, self.d_hand = None, None, False
        self.d_vorg = {k: vorgaben_start(k) for k in FORMEN}
        self.d_form = "dipol"
        self.d_teil = 0
        self.nur_draht = []
        self._d_uhr = QTimer(self)
        self._d_uhr.setSingleShot(True)
        self._d_uhr.timeout.connect(self._draht_start)

    def _draht_links(self, lay):
        def wahl(eintraege):
            q = QComboBox()
            q.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            q.setMinimumContentsLength(8)
            for e in eintraege:
                q.addItem(*e) if isinstance(e, tuple) else q.addItem(e)
            return q
        k = Karte("1 · Frequenz")
        self.fd_wahl = wahl(["Funkband wählen …", *DBAENDER])
        self.fd_wahl.activated.connect(lambda n: n and (self.fd.setValue(self.fd_wahl.itemData(n)), self.fd_wahl.setCurrentIndex(0)))
        self.fd = self._zahl(1, 12000, 2442, 2, "MHz", schritt=1)
        self.fd.valueChanged.connect(lambda _: self._draht_geaendert())
        k.dazu(self.fd_wahl)
        k.dazu(self._raster([("Wunschfrequenz", self.fd)]))
        self._draht_karte(lay, k)

        k = Karte("2 · Bauform")
        g = QGridLayout()
        g.setSpacing(6)
        self.df_gruppe = QButtonGroup(self)
        self.df_knopf = {}
        for n, (a, f) in enumerate(FORMEN.items()):
            q = self._knopf(" " + f.knopf, f"{f.name}: {f.text}", name="Wunsch")
            q.setCheckable(True)
            q.setIcon(form_symbol(a))
            q.setIconSize(QSize(30, 30))
            q.clicked.connect(lambda _=False, a=a: self._form_gewaehlt(a))
            self.df_gruppe.addButton(q)
            self.df_knopf[a] = q
            g.addWidget(q, n // 2, n % 2)
        k.dazu(g)
        self.t_form = k.dazu(text(""))
        self.b_vorg = k.dazu(QWidget())
        self.b_vorg.setLayout(QVBoxLayout())
        self.b_vorg.layout().setContentsMargins(0, 0, 0, 0)
        self.t_bieg = QTableWidget(0, 3)
        self.t_bieg.setHorizontalHeaderLabels(["Länge [mm]", "Winkel", "gedreht"])
        self.t_bieg.horizontalHeaderItem(0).setToolTip("Länge bis zur nächsten Ecke")
        self.t_bieg.horizontalHeaderItem(1).setToolTip("Biegewinkel in Grad am Ende dieser Länge, 0 = gerade weiter")
        self.t_bieg.horizontalHeaderItem(2).setToolTip("Biegerichtung gegenüber der vorigen Biegung in Grad: 0 = gleiche Richtung, 180 = Gegenrichtung, 90 = im Uhrzeigersinn aus der Ebene heraus")
        self.t_bieg.verticalHeader().setDefaultSectionSize(28)
        self.t_bieg.verticalHeader().setFixedWidth(26)
        self.t_bieg.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.t_bieg.setMinimumHeight(210)
        self.t_bieg.cellChanged.connect(self._biegung_geaendert)
        self.z_bieg = k.dazu(QWidget())
        v = QVBoxLayout(self.z_bieg)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.t_bieg)
        v.addLayout(reihe((self._knopf("Biegung dazu", "Weiteres Drahtstück am Ende anfügen", lambda: self._biegungen(1)), 1),
                          (self._knopf("Letzte weg", "Letztes Drahtstück entfernen", lambda: self._biegungen(-1)), 1)))
        self._draht_karte(lay, k)

        k = Karte("3 · Draht")
        self.d_mat = wahl([q[0] for q in DRAHTMATERIAL])
        self.d_d = self._zahl(0.1, 30, 1.0, 2, "mm", schritt=0.1)
        self.d_d.setToolTip("Durchmesser des blanken Leiters. 1,5 mm² Installationsdraht hat 1,38 mm, 2,5 mm² hat 1,78 mm.")
        self.d_r = self._zahl(0, 100, 1.5, 1, "mm", schritt=0.5)
        self.d_r.setToolTip("Innenradius an den Biegungen, zum Beispiel der Radius der Rundzange oder des Biegedorns")
        self.d_iso = wahl([q[0] for q in ISOLIERUNG])
        self.d_isod = self._zahl(0.01, 5, 0.6, 2, "mm", schritt=0.1)
        self.d_isod.setToolTip("Wandstärke der Isolierung. Sie verkürzt die Antenne um einige Prozent.")
        self.d_z0 = self._zahl(5, 1000, 50, 0, "Ω")
        self.d_z0.setToolTip("Wellenwiderstand, an den angepasst wird: 50 Ω für Koaxkabel, 200 Ω mit einem 4:1-Balun")
        self.d_mat.currentIndexChanged.connect(lambda _: self._draht_geaendert())
        self.d_iso.currentIndexChanged.connect(self._iso_gewaehlt)
        for q in (self.d_d, self.d_r, self.d_isod, self.d_z0):
            q.valueChanged.connect(lambda _: self._draht_geaendert())
        k.dazu(self.d_mat)
        k.dazu(self._raster([("Durchmesser", self.d_d), ("Biegeradius innen", self.d_r), ("Isolierung", self.d_iso)]))
        self.z_isod = k.dazu(QWidget())
        self.z_isod.setLayout(reihe(text("Wandstärke", umbruch=False), (self.d_isod, 1)))
        self.z_isod.hide()
        k.dazu(self._raster([("Anschluss", self.d_z0)]))
        self._draht_karte(lay, k)

        self.karte_masse = k = Karte("4 · Maße")
        self.t_masse = k.dazu(text(""))
        self.b_mass = k.dazu(QWidget())
        self.b_mass.setLayout(QVBoxLayout())
        self.b_mass.layout().setContentsMargins(0, 0, 0, 0)
        self.k_neu = k.dazu(self._knopf("Neu vorschlagen", "Maße verwerfen und aus der Frequenz neu bestimmen", lambda: self._draht_geaendert(neu=True)))
        self._draht_karte(lay, k)
        self.d_felder, self.v_felder = {}, {}
        self.df_knopf[self.d_form].setChecked(True)

    def _draht_karte(self, lay, k):
        lay.addWidget(k)
        self.nur_draht.append(k)

    def _draht_feld(self):
        """Inhalt des linken oberen Arbeitsfelds: Teil wählen und Zeichnung."""
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(5)
        self.d_wahl = QComboBox()
        self.d_wahl.setObjectName("Klein")
        self.d_wahl.currentIndexChanged.connect(self._teil_gewaehlt)
        v.addWidget(self.d_wahl)
        self.dbild = Drahtbild()
        v.addWidget(self.dbild, 1)
        return w

    def _draht_planseite(self):
        """Reiter „Biegeplan“: Zuschnitt, Biegeschritte, Zusammenbau."""
        s = QScrollArea()
        s.setWidgetResizable(True)
        s.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        w = QWidget()
        self.l_plan = QVBoxLayout(w)
        self.l_plan.setContentsMargins(0, 8, 6, 0)
        self.l_plan.setSpacing(10)
        s.setWidget(w)
        return s

    def _draht_rechts(self, lay):
        self.karte_draht = k = Karte("Drähte")
        self.t_dname = k.dazu(text("–", "Wert", False))
        self.b_zuschnitt = k.dazu(QWidget())
        self.b_zuschnitt.setLayout(QGridLayout())
        self.b_zuschnitt.layout().setContentsMargins(0, 0, 0, 0)
        self.b_zuschnitt.layout().setVerticalSpacing(4)
        self.t_dhinweis = k.dazu(text("", "Hinweis"))
        self.t_dhinweis.hide()
        k.dazu(self._knopf("Biegeplan (PDF) …", "Längen, Biegestellen und Winkel mit Zeichnung, wenn möglich als Schablone 1:1", self.plan_pdf, name="Primaer"))
        k.dazu(reihe((self._knopf("Tabelle (CSV) …", "Biegeplan als Tabelle für Excel", self.plan_csv), 1), (self._knopf("STEP …", "Drähte als 3D-Körper speichern", self.draht_step), 1)))
        k.dazu(reihe((self._knopf("Entwurf speichern …", an=self.projekt_speichern), 1), (self._knopf("Entwurf öffnen …", an=self.projekt_oeffnen), 1)))
        lay.addWidget(k)

    # ======================================================================== Eingaben
    def draht_ziel(self) -> Drahtziel:
        iso = self.d_iso.currentText()
        return Drahtziel(self.fd.value() * 1e6, self.d_form, dict(self.d_vorg[self.d_form]), self.d_d.value(), self.d_r.value(), self.d_mat.currentText(), iso,
                         self.d_isod.value() if iso != "blank" else 0.0, self.d_z0.value())

    def _form_gewaehlt(self, a, starten=True):
        self.d_form = a
        self.df_knopf[a].setChecked(True)
        self.t_form.setText(FORMEN[a].text)
        self._vorgaben_bauen()
        self._still = True
        self.d_z0.setValue(drahtentwurf.z0_ueblich(a, self.d_vorg[a]))
        self._still = False
        s = SCHNITT.get(a, "xz")
        self.pol_art.setze(s)
        self._polar_art(s)
        self.d_teil = 0
        self.stand[DRAHT]["erg"] = None
        if starten:
            self._draht_geaendert(neu=True)

    def _vorgaben_bauen(self):
        """Eingabefelder für die Vorgaben der Bauform."""
        lay = self.b_vorg.layout()
        _leeren(lay)
        self.v_felder = {}
        zeilen = []
        v = self.d_vorg[self.d_form]
        for q in FORMEN[self.d_form].vorgaben:
            if q.key == "biegungen":
                continue
            if q.auswahl:
                w = QComboBox()
                w.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                w.setMinimumContentsLength(6)
                for a, t in q.auswahl:
                    w.addItem(t, a)
                w.setCurrentIndex(max(0, [a for a, _ in q.auswahl].index(v[q.key])))
                w.currentIndexChanged.connect(lambda _, w=w, k=q.key: self._vorgabe(k, w.currentData()))
            else:
                w = self._zahl(q.a, q.b, v[q.key], q.stellen, q.einheit, "automatisch" if q.key in ("spalt", "steigung", "d") else "")
                w.valueChanged.connect(lambda x, k=q.key, n=q.stellen: self._vorgabe(k, float(x) if n else int(x)))
            w.setToolTip(q.tip)
            self.v_felder[q.key] = w
            zeilen.append((q.text, w))
        if zeilen:
            lay.addLayout(self._raster(zeilen))
        self.z_bieg.setVisible(self.d_form == "eigen")
        self.karte_masse.setVisible(self.modus == DRAHT and self.d_form != "eigen")

    def _vorgabe(self, k, wert):
        if self._still:
            return
        self.d_vorg[self.d_form][k] = wert
        if k in ("strahler", "elemente"):
            z0 = drahtentwurf.z0_ueblich(self.d_form, self.d_vorg[self.d_form])
            if abs(z0 - self.d_z0.value()) > 0.5 and self.d_z0.value() in (50, 125, 200):
                self._still = True
                self.d_z0.setValue(z0)
                self._still = False
        self._draht_geaendert(neu=k in ("elemente", "strahler", "auslegung", "blaetter", "gegen", "windungen", "d", "steigung"))

    def _iso_gewaehlt(self, n):
        self.z_isod.setVisible(n > 0)
        if n > 0 and not self._still:
            self._still = True
            self.d_isod.setValue(ISOLIERUNG[n][2])
            self._still = False
        self._draht_geaendert()

    def _biegungen(self, n):
        b = list(self.d_vorg["eigen"]["biegungen"])
        m = dict(self.dent.masse) if self.dent is not None and self.d_form == "eigen" else {}
        if n > 0 and len(b) < 30:
            b.append((90.0, 0.0))
            m[f"l{len(b)}"] = m.get(f"l{len(b) - 1}", 20.0)
        elif n < 0 and b:
            m.pop(f"l{len(b)}", None)
            b.pop()
        else:
            return
        self.d_vorg["eigen"]["biegungen"] = tuple(b)
        self._masse_von_hand(m)

    def _biegung_geaendert(self, zeile, spalte):
        if self._still or self.dent is None or self.d_form != "eigen":
            return
        t = self.t_bieg.item(zeile, spalte)
        try:
            w = float(t.text().replace("−", "-").replace(",", ".").replace("°", "").replace("mm", "").strip())
            if not math.isfinite(w):
                raise ValueError
        except ValueError:
            self._biegetabelle()
            return
        m = dict(self.dent.masse)
        if spalte == 0:
            m[f"l{zeile}"] = min(max(w, 0.1), 1e6)
        else:
            b = [list(q) for q in self.d_vorg["eigen"]["biegungen"]]
            b[zeile][spalte - 1] = min(max(w, -175.0), 175.0) if spalte == 1 else (w + 180) % 360 - 180 if w != 180 else 180.0
            self.d_vorg["eigen"]["biegungen"] = tuple((a, c) for a, c in b)
        self._masse_von_hand(m)

    def _biegetabelle(self):
        if self.d_form != "eigen" or self.dent is None:
            return
        self._still = True
        b = self.d_vorg["eigen"]["biegungen"]
        t = self.t_bieg
        t.setRowCount(len(b) + 1)
        for i in range(len(b) + 1):
            werte = (z(self.dent.masse.get(f"l{i}", 0), 1).replace("\u202f", ""), z(b[i][0], 1) if i < len(b) else "", z(b[i][1], 1) if i < len(b) else "")
            for n, w in enumerate(werte):
                q = QTableWidgetItem(w[:-2] if n and w.endswith(",0") else w)
                q.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if n and i == len(b):
                    q.setFlags(Qt.ItemFlag.ItemIsEnabled)
                t.setItem(i, n, q)
        self._still = False

    def _masse_von_hand(self, m):
        """Maße des Nutzers: nur durchrechnen, nichts verstellen."""
        self.d_hand = True
        self._draht_neu(m)

    def _mass_geaendert(self, k, wert):
        if self._still or self.dent is None:
            return
        self._masse_von_hand({**self.dent.masse, k: wert})

    def _draht_geaendert(self, neu=False):
        """Frequenz, Bauform oder Draht geändert. Von Hand gesetzte Maße bleiben, solange die Bauform gleich bleibt."""
        if self._still or self.modus != DRAHT:
            return
        if neu:
            self.d_hand = False
        self._draht_neu(self.dent.masse if self.d_hand and self.dent is not None else None)

    def _draht_neu(self, masse):
        self._abbrechen()
        self._d_uhr.stop()
        st = self.stand[DRAHT]
        st["alt"] = True
        zi = self.draht_ziel()
        self._chip(self.chip_modell, frequenz(zi.f, 3 if zi.f >= 1e9 else 1), "ChipAktiv")
        try:
            self.dent = drahtentwurf.entwirf(zi, masse)
            self._draht_hinweis("")
        except ModellFehler as e:
            self._draht_hinweis(str(e))
            st["erg"] = None
            self._ergebnis_zeigen()
            self._knoepfe()
            return
        self._draht_zeigen()
        self._ergebnis_zeigen()
        if self.live.isChecked() or self.d_hand:
            self._d_uhr.start(250)
        self._knoepfe()

    def _draht_hinweis(self, t):
        self.t_dhinweis.setText(t)
        self.t_dhinweis.setVisible(bool(t))
        if t:
            self.status.setText(t)

    # ======================================================================== Rechnen
    def _draht_start(self, abstimmen=None):
        """Stimmt die Maße ab und rechnet durch; bei Maßen von Hand nur durchrechnen. abstimmen: "weiter" nimmt die jetzigen Maße als Start."""
        if self.modus != DRAHT or self.dent is None:
            return
        if not self.bereit:
            self._d_uhr.start(400)
            return
        zi, g, hand = self.draht_ziel(), self.guete.currentData(), self.d_hand and not abstimmen
        m = dict(self.dent.masse)

        def aufgabe(a):
            letzt = [0.0]

            def zwischen(e):
                if time.time() - letzt[0] > 0.06:
                    letzt[0] = time.time()
                    a.zwischen.emit("draht", e)
            try:
                if hand:
                    e = drahtentwurf.entwirf(zi, m)
                else:
                    e = drahtentwurf.stimme_ab(zi, m if abstimmen == "weiter" else None, g, a.melde, a.abbruch, zwischen)
                return e, drahtentwurf.rechne(e, g, hand, melde=a.melde, abbruch=a.abbruch)
            except ModellFehler as f:
                return None, str(f)
        self._starte(aufgabe, self._draht_fertig, "rechnet" if hand else "stimmt ab")

    def _draht_fertig(self, q):
        e, r = q
        if e is None:
            self._draht_hinweis(r)
            self.stand[DRAHT]["erg"] = None
            self._ergebnis_zeigen()
            return
        self.dent = e
        self.stand[DRAHT] = dict(erg=r, alt=False)
        self._draht_zeigen()
        self._ergebnis_zeigen()
        self.status.setText(f"Durchgerechnet: {r.zellen} Drahtabschnitte, {z(r.dauer, 1)} s" if self.d_hand else f"Abstimmung fertig nach {e.schritte} Schritten")

    def _draht_abstimmen(self):
        """Knopf „Auf Wunschfrequenz abstimmen“: geht von den jetzigen Maßen aus."""
        war, self.d_hand = self.d_hand, False
        self._draht_start("weiter" if war else "neu")

    # ======================================================================== Anzeige
    def _draht_zwischen(self, e):
        """Zwischenstand der Abstimmung: der Draht verändert sich sichtbar."""
        self.dent = e
        self._massfelder()
        self.ansicht.setze_draht(e)
        self.dplan = biegeplan.erstelle(e)
        self.dbild.setze(e, self.dplan, min(self.d_teil, len(self.dplan.teile)))

    def _draht_zeigen(self):
        """Zeichnung, Maße und Biegeplan zum aktuellen Entwurf."""
        e = self.dent
        self.dplan = p = biegeplan.erstelle(e)
        self._massfelder()
        self._biegetabelle()
        self.t_dname.setText(e.name)
        self._still = True
        self.d_wahl.clear()
        self.d_wahl.addItem("Aufbau der ganzen Antenne")
        for t in p.teile:
            self.d_wahl.addItem(f"{t.name}{f', {t.anzahl} Stück' if t.anzahl > 1 else ''}: {'biegen' if t.gebogen else 'gerade'}, {biegeplan.mm(t.zuschnitt)}")
        self.d_teil = min(self.d_teil, len(p.teile))
        self.d_wahl.setCurrentIndex(self.d_teil)
        self._still = False
        self.dbild.setze(e, p, self.d_teil)
        g = self.b_zuschnitt.layout()
        _leeren(g)
        zeilen = [(f"{t.anzahl} × {t.name}", biegeplan.mm(t.zuschnitt)) for t in p.teile] + [(b.name, f"{z(b.b, 0)} × {z(b.h, 0)} mm") for b in p.bleche] + [("Draht zusammen", biegeplan.mm(p.drahtbedarf))]
        for n, (a, b) in enumerate(zeilen):
            q = text(b, "Klein", False)
            q.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            q.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            g.addWidget(text(a, umbruch=False), n, 0)
            g.addWidget(q, n, 1)
        self._planseite_fuellen()
        self._drahtansicht()

    def _drahtansicht(self):
        r = self.stand[DRAHT]["erg"]
        if self.k_dstrom.isChecked() and r is not None and not self.stand[DRAHT]["alt"]:
            self.ansicht.setze_draht(self.dent, r.netz, r.strom_draht[self.f_regler.value() if self.f_regler.value() < len(r.f_rad) else 0])
        else:
            self.ansicht.setze_draht(self.dent)

    def _teil_gewaehlt(self, n):
        if not self._still and n >= 0:
            self.d_teil = n
            self.dbild.setze(self.dent, self.dplan, n)

    def _massfelder(self):
        """Maße als Eingabefelder; bestehende Felder bleiben stehen, damit die Eingabe nicht abreißt."""
        e = self.dent
        liste = e.form.masse(e.ziel.werte) if self.d_form != "eigen" else []
        self.t_masse.setText("Von Hand gesetzt: Das Programm rechnet genau diese Maße durch." if self.d_hand else "Vom Programm bestimmt. Eine Änderung von Hand wird sofort durchgerechnet.")
        self._still = True
        if [q.key for q in liste] != list(self.d_felder):
            lay = self.b_mass.layout()
            _leeren(lay)
            self.d_felder = {}
            zeilen = []
            for q in liste:
                w = self._zahl(0.01 if q.einheit == "" else 0.1, 90 if q.einheit == "°" and q.key != "bogen" else 175 if q.einheit == "°" else 1e6, 1, 2 if q.einheit == "" else 1, q.einheit,
                               schritt=1 if q.einheit == "°" else 0.5)
                w.valueChanged.connect(lambda x, k=q.key: self._mass_geaendert(k, x))
                self.d_felder[q.key] = w
                zeilen.append((q.text, w))
            if zeilen:
                r = self._raster(zeilen)
                r.setColumnStretch(0, 3)
                r.setColumnStretch(1, 2)
                for n in range(len(zeilen)):
                    r.itemAtPosition(n, 0).widget().setWordWrap(True)
                lay.addLayout(r)
        for k, w in self.d_felder.items():
            if abs(w.value() - e.masse[k]) > 1e-9:
                w.setValue(e.masse[k])
        self._still = False

    def _planseite_fuellen(self):
        lay = self.l_plan
        _leeren(lay)
        p = self.dplan
        k = Karte("Zuschnitt")
        kopf = ["Teil", "Anzahl", "Länge gestreckt", "Form", "Lage"]
        zeilen = [(t.name, str(t.anzahl), biegeplan.mm(t.zuschnitt), "biegen" if t.gebogen else "gerade", t.lage or "–") for t in p.teile]
        zeilen += [(b.name, "1", f"{biegeplan.mm(b.b)} × {biegeplan.mm(b.h)}", "Blech, etwa 1 mm", "–") for b in p.bleche]
        k.dazu(_tabelle(kopf, zeilen, (3, 1, 3, 2, 4), rechts=(1, 2)))
        k.dazu(text(f"{p.material}, {z(p.d, 2)} mm Durchmesser. Drahtbedarf {biegeplan.mm(p.drahtbedarf)} ohne Verschnitt. Die Längen gelten für die Drahtmitte."))
        lay.addWidget(k)
        for t in p.teile:
            if not t.gebogen:
                continue
            k = Karte(f"{t.name} biegen" + (f", {t.anzahl} Stück" if t.anzahl > 1 else ""))
            kopf = ["Nr.", "Schritt", "Drahtlänge", "Marke von", "Marke bis", "Winkel", "Radius innen"]
            k.dazu(_tabelle(kopf, [q[:7] for q in biegeplan.tabelle(t)], (1, 9, 2, 2, 2, 2, 2), rechts=(2, 3, 4, 5, 6)))
            lay.addWidget(k)
        k = Karte("Zusammenbau")
        for n, t in enumerate(p.montage, 1):
            k.dazu(text(f"{n}.  {t}"))
        lay.addWidget(k)
        lay.addStretch(1)

    # ======================================================================== Dateien
    def _draht_bereit(self):
        if self.dent is None or self.dplan is None:
            self._meldung("Es gibt noch keinen Entwurf zum Speichern.")
            return False
        if self.stand[DRAHT]["alt"]:
            self._meldung("Die Antenne wird noch berechnet. Bitte kurz warten, dann speichern.")
            return False
        return True

    def plan_pdf(self):
        if self._draht_bereit() and (p := self._speichern("Biegeplan speichern", self._name() + "_Biegeplan.pdf", "PDF-Datei (*.pdf)")):
            from .biegeblatt import schreibe_biegeplan
            e = self.ergebnis()
            r = self._resonanz(e)
            m = e.muster[e.bei(self.dent.ziel.f)]
            t = f"berechnet: S11 {z(r.s11, 1)} dB bei {frequenz(r.f, 3 if r.f >= 1e9 else 1)}, Gewinn {z(m.gewinn, 1)} dBi"
            self._versuche(lambda: schreibe_biegeplan(self.dent, self.dplan, p, t), p)
            if os.path.isfile(p):
                QDesktopServices.openUrl(QUrl.fromLocalFile(p))

    def plan_csv(self):
        if self._draht_bereit() and (p := self._speichern("Biegeplan als Tabelle speichern", self._name() + "_Biegeplan.csv", "CSV-Tabelle (*.csv)")):
            self._versuche(lambda: biegeplan.schreibe_csv(self.dplan, p), p)

    def draht_step(self):
        if self._draht_bereit() and (p := self._speichern("STEP speichern", self._name() + ".stp", "STEP-Datei (*.stp)")):
            from ..kern.export_step import schreibe_draht_step
            e, n = self.dent, self._name()
            self._starte(lambda a: (a.melde(0.4, "STEP-Datei wird geschrieben"), schreibe_draht_step(e, p, n))[1], lambda _: self.status.setText(f"Gespeichert: {p}"), "exportiert")

    def _draht_projekt_speichern(self):
        if self.dent is not None and (p := self._speichern("Entwurf speichern", self._name() + daten.ENDUNG, f"Antennenentwurf (*{daten.ENDUNG})")):
            self._versuche(lambda: daten.speichere_draht(p, self.dent.ziel, self.dent.masse, self.d_hand), p)

    def _draht_projekt_laden(self, zi: Drahtziel, masse, hand):
        self._still = True
        self.fd.setValue(zi.f / 1e6)
        self.d_mat.setCurrentText(zi.material)
        self.d_iso.setCurrentText(zi.iso)
        self.z_isod.setVisible(zi.iso != "blank")
        if zi.iso_dicke > 0:
            self.d_isod.setValue(zi.iso_dicke)
        self.d_d.setValue(zi.d)
        self.d_r.setValue(zi.biegeradius)
        self.d_vorg[zi.form] = {**vorgaben_start(zi.form), **zi.vorgaben}
        self.d_form = zi.form
        self._still = False
        self._form_gewaehlt(zi.form, False)
        self._still = True
        self.d_z0.setValue(zi.z0)
        self._still = False
        self.dent = None
        self.stand[DRAHT] = dict(erg=None, alt=True)
        self._modus_setzen(DRAHT, False)
        self.d_hand = True                                                    # die gespeicherten Maße genau so durchrechnen
        self._draht_neu(masse)
        self.d_hand = hand
        self._massfelder()
        self._d_uhr.stop()
        self.d_hand = True
        self._draht_start()
        self.d_hand = hand


def _leeren(lay):
    while lay.count():
        q = lay.takeAt(0)
        w, l = q.widget(), q.layout()
        if w is not None:
            w.setParent(None)
            w.deleteLater()
        elif l is not None:
            _leeren(l)
            l.setParent(None)
            l.deleteLater()


def _tabelle(kopf, zeilen, breiten, rechts=()):
    """Schlichte Tabelle aus Textfeldern: wächst mit dem Inhalt, Text lässt sich markieren."""
    w = QWidget()
    g = QGridLayout(w)
    g.setContentsMargins(0, 0, 0, 0)
    g.setHorizontalSpacing(12)
    g.setVerticalSpacing(5)
    for n, (t, b) in enumerate(zip(kopf, breiten)):
        q = text(t, "KachelTitel", False)
        q.setAlignment((Qt.AlignmentFlag.AlignRight if n in rechts else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter)
        g.addWidget(q, 0, n)
        g.setColumnStretch(n, b)
    for i, z1 in enumerate(zeilen, 1):
        for n, t in enumerate(z1):
            q: QLabel = text(t, "Klein", n not in rechts)
            q.setAlignment((Qt.AlignmentFlag.AlignRight if n in rechts else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignTop)
            q.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            g.addWidget(q, i, n)
    return w


__all__ = ["DRAHT", "KURZ", "Drahtseite", "QAbstractItemView"]

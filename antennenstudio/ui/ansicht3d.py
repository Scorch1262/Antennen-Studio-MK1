"""3D-Ansicht: Platine mit Kupfer und Richtdiagramm als räumliche Keule. Gezeichnet ohne OpenGL."""
from __future__ import annotations

import math

import numpy as np
import shapely
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..kern.modell import Modell
from ..kern.simulation import PHI, THETA, Muster
from ..kern.zeichnen import dreiecke_malen, licht, verkleinern
from . import theme
from .bausteine import legende_malen

DYNAMIK = 25.0                                  # dB von der Keulenspitze bis zur Mitte
START = (-58.0, 26.0)                           # Blickrichtung: Azimut, Höhe


def skala_farben(skala, w) -> np.ndarray:
    """Farben (…, 3) in 0..1 zu Werten 0..1."""
    s = np.array([a for a, _ in skala])
    c = np.array([theme.rgb(f) for _, f in skala])
    w = np.clip(w, 0, 1)
    return np.stack([np.interp(w, s, c[:, k]) for k in range(3)], -1)


def _dreiecke(form):
    if form.is_empty:
        return np.zeros((0, 3, 2))
    t = shapely.constrained_delaunay_triangles(form)
    q = [np.asarray(g.exterior.coords)[:3] for g in t.geoms if g.area > 1e-9]
    return np.array(q)[:, :, :2] if q else np.zeros((0, 3, 2))


def prisma(form, z0, z1) -> np.ndarray:
    """Fläche zwischen z0 und z1 als Dreiecke (n, 3, 3)."""
    form = form.simplify(0.01)
    d = _dreiecke(form)
    if not len(d):
        return np.zeros((0, 3, 3))
    aus = [np.dstack([d, np.full(d.shape[:2], z)]) for z in ((z1,) if abs(z1 - z0) < 1e-6 else (z0, z1))]
    if abs(z1 - z0) > 1e-6:
        for p in getattr(form, "geoms", [form]):
            for r in (p.exterior, *p.interiors):
                c = np.asarray(r.coords)[:, :2]
                a, b = c[:-1], c[1:]
                n = len(a)
                a0, b0 = np.column_stack([a, np.full(n, z0)]), np.column_stack([b, np.full(n, z0)])
                a1, b1 = np.column_stack([a, np.full(n, z1)]), np.column_stack([b, np.full(n, z1)])
                aus += [np.stack([a0, b0, b1], 1), np.stack([a0, b1, a1], 1)]
    return np.concatenate(aus)


def rohr(q, r, farben=None, zu=False, ecken=10):
    """Runder Draht entlang der Punkte q (n, 3) als Dreiecke; farben (n, 3) je Punkt. Liefert (Dreiecke, Farben, Normalen)."""
    q = np.asarray(q, float)
    t = np.gradient(q, axis=0)
    if zu:
        t[0] = t[-1] = q[1] - q[-2]
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-12)[:, None]
    n = np.empty_like(q)
    a = np.cross(t[0], (0, 0, 1.0) if abs(t[0, 2]) < 0.9 else (1.0, 0, 0))
    for i in range(len(q)):                                                   # Querrichtung mitführen, damit sich das Rohr nicht verdreht
        a = a - (a @ t[i]) * t[i]
        a = a / max(np.linalg.norm(a), 1e-12)
        n[i] = a
    b = np.cross(t, n)
    w = np.linspace(0, 2 * np.pi, ecken + 1)
    quer = np.cos(w)[None, :, None] * n[:, None] + np.sin(w)[None, :, None] * b[:, None]
    p = q[:, None] + r * quer

    def dreiecke(x):
        return np.concatenate([np.stack([x[:-1, :-1], x[1:, :-1], x[1:, 1:]], 2).reshape(-1, 3, 3), np.stack([x[:-1, :-1], x[1:, 1:], x[:-1, 1:]], 2).reshape(-1, 3, 3)])
    f = None if farben is None else dreiecke(np.repeat(np.asarray(farben)[:, None], ecken + 1, 1))
    return dreiecke(p), f, dreiecke(quer)


class Ansicht3D(QWidget):
    """Drehen mit der linken Taste, verschieben mit der rechten, Mausrad zoomt, Doppelklick stellt zurück."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(240, 200)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Ziehen dreht, rechte Taste verschiebt, Mausrad zoomt, Doppelklick stellt zurück")
        self.az, self.el = START
        self.zoom, self.schub = 1.0, [0.0, 0.0]
        self.teile = []                          # (Dreiecke, Farbe, Deckkraft[, Normalen])
        self.speise = None                       # Ort der Speisung bei Drahtantennen
        self.strom = None                        # größter Strom in A, wenn die Drähte danach eingefärbt sind
        self.keule = None                        # (Dreiecke, Farben, Normalen)
        self.muster: Muster | None = None
        self.mitte, self.radius = np.zeros(3), 30.0
        self.keule_an = True
        self.deckung = 0.58
        self.leer = "Noch keine Platine"
        self.bereit = True                       # False, solange der Zeichner beim ersten Start übersetzt wird
        self._griff = None
        self._fein = False
        self._bild = None
        self._ruhe = QTimer(self)
        self._ruhe.setSingleShot(True)
        self._ruhe.timeout.connect(self._scharf)

    # ------------------------------------------------------------------ Inhalt
    def setze_modell(self, m: Modell | None, extra=None):
        """extra: weitere Dreiecksnetze (Bauteile) als Liste (Dreiecke, Farbe, Deckkraft)."""
        self.teile, self.speise, self.strom = [], None, None
        if m is not None and m.platte is not None and not m.platte.is_empty:
            h, t = m.dicke, max(m.kupfer_um * 1e-3, 0.02)
            if m.material.metallkern:
                iso = m.material.isolierung
                self.teile.append((prisma(m.platte, 0, h - iso), theme.rgb(theme.METALL), 1.0))
                self.teile.append((prisma(m.platte, h - iso, h), theme.rgb("#DCD8C8"), 1.0))
            else:
                self.teile.append((prisma(m.platte, 0, h), theme.rgb(theme.PLATTE), 1.0))
            for q in m.lagen:
                if 0 < q.z < h - 1e-3:
                    continue                                                  # Innenlagen sind verdeckt
                z0, z1 = (q.z, q.z + t) if q.z > h / 2 else (q.z - t, q.z)
                self.teile.append((prisma(q.form, z0, z1), theme.rgb(theme.KUPFER), 1.0))
            for q in m.metall:
                self.teile.append((q.dreiecke, theme.rgb(theme.METALL), 1.0))
            netze = [(k.dreiecke(), k.farbe) for k in m.buchse.koerper] if m.buchse is not None else []
            self.teile += [(d, f, 1.0) for d, f in netze]
            (x0, y0, z0), (x1, y1, z1) = m.grenzen
            if netze:
                q = np.concatenate([d.reshape(-1, 3) for d, _ in netze])
                (x0, y0, z0), (x1, y1, z1) = np.minimum((x0, y0, z0), q.min(0)), np.maximum((x1, y1, z1), q.max(0))
            self.mitte = np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
            self.radius = max(8.0, math.dist((x0, y0, z0), (x1, y1, z1)) / 2)
        self.teile += list(extra or [])
        self._keule_bauen()
        self._neu()

    def setze_draht(self, e, netz=None, strom=None):
        """Drahtantenne; mit Netz und Strömen (Betrag am Anfang und Ende jedes Abschnitts) nach der Stromstärke gefärbt."""
        self.teile, self.speise, self.strom = [], None, None
        if e is not None:
            lo, hi = e.geometrie.grenzen
            self.mitte = (lo + hi) / 2
            self.radius = max(4.0, float(np.linalg.norm(hi - lo)) / 2)
            r = max(e.ziel.d / 2, self.radius * 0.011)
            farbe = theme.rgb(theme.KUPFER if e.ziel.material.startswith(("Kupfer", "Messing", "Bronze")) else theme.METALL)
            if strom is not None:
                nr = [i for q in netz.drahtabschnitte for i in q]
                self.strom = float(strom[nr].max())
            for i, q in enumerate(e.geometrie.draehte):
                if strom is None:
                    d, f, n = rohr(q.weg.punkte(1e9, winkel=9), r, zu=q.weg.geschlossen)
                else:
                    nr = netz.drahtabschnitte[i]
                    kn = [netz.abschnitte[k][0] for k in nr] + [netz.abschnitte[nr[-1]][1]]
                    w = np.append(strom[nr, 0], strom[nr[-1], 1]) / max(self.strom, 1e-12)
                    d, f, n = rohr(np.array([netz.punkte[k] for k in kn]), r, skala_farben(theme.SKALA_STROM, w), q.weg.geschlossen)
                self.teile.append((d, farbe if f is None else f, 1.0, n))
            for b in e.geometrie.bleche:
                self.teile.append((prisma(shapely.box(-b.b / 2, -b.h / 2, b.b / 2, b.h / 2), b.z - max(1.0, 0.01 * b.b), b.z), theme.rgb("#6E7782"), 1.0))
            self.speise = np.asarray(e.geometrie.speise, float)
        self._keule_bauen()
        self._neu()

    def setze_muster(self, m: Muster | None):
        self.muster = m
        self._keule_bauen()
        self._neu()

    def zeige_keule(self, an):
        self.keule_an = an
        self._neu()

    def _keule_bauen(self):
        self.keule = None
        m = self.muster
        if m is None:
            return
        d = 10 * np.log10(np.maximum(m.richtfaktor / m.d_max, 1e-9))
        w = np.clip(1 + d / DYNAMIK, 0, 1)
        w = np.concatenate([w, w[:, :1]], 1)
        t, p = np.meshgrid(THETA, np.append(PHI, 2 * np.pi), indexing="ij")
        r = w * self.radius * 1.25
        q = np.stack([r * np.sin(t) * np.cos(p), r * np.sin(t) * np.sin(p), r * np.cos(t)], -1) + self.mitte
        n = np.cross(np.gradient(q, axis=0), np.gradient(q, axis=1))
        n /= np.maximum(np.linalg.norm(n, axis=-1), 1e-9)[..., None]
        f = skala_farben(theme.SKALA_STARK, w)

        def ecken(a):
            return np.concatenate([np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:]], 2).reshape(-1, 3, a.shape[-1]),
                                   np.stack([a[:-1, :-1], a[1:, 1:], a[:-1, 1:]], 2).reshape(-1, 3, a.shape[-1])])
        self.keule = ecken(q), ecken(f), ecken(n)

    def blick(self, az, el):
        self.az, self.el = float(az), float(el)
        self._neu()

    def _neu(self):
        self._bild, self._fein = None, False
        self._ruhe.start(90)
        self.update()

    def _scharf(self):
        self._bild, self._fein = None, True
        self.update()

    # ------------------------------------------------------------------ Kamera
    def _kamera(self):
        a, e = math.radians(self.az), math.radians(self.el)
        vor = -np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        rechts = np.array([-math.sin(a), math.cos(a), 0.0])
        return np.stack([rechts, np.cross(rechts, vor), vor])                 # Zeilen: rechts, oben, vorwärts

    def _projektion(self, b, h):
        R = self._kamera()
        weit = self.radius * 7.0
        k = min(b, h * 1.15) * (0.30 if self.keule is not None and self.keule_an else 0.40) / self.radius * weit * self.zoom
        mx, my = b / 2 + self.schub[0] * b, h / 2 + self.schub[1] * h

        def f(p):
            q = (p - self.mitte) @ R.T
            z = q[..., 2] + weit
            return np.stack([mx + q[..., 0] * k / z, my - q[..., 1] * k / z, z], -1)
        return f, R

    # ------------------------------------------------------------------ Zeichnen
    def _rendern(self, b, h, s) -> QImage:
        f, R = self._projektion(b * s, h * s)
        bild = np.zeros((h * s, b * s, 4), np.float32)
        tiefe = np.full((h * s, b * s), 1e9, np.float32)
        for fest in (True, False):
            for d, farbe, deck, *n in self.teile:
                if len(d) and (deck >= 1) == fest:
                    dreiecke_malen(f(d).astype(np.float32), licht((d - self.mitte) @ R.T, farbe, n[0] @ R.T if n else None), bild, tiefe, np.float32(deck), fest)
        if self.keule is not None and self.keule_an:
            d, fa, n = self.keule
            p = f(d).astype(np.float32)
            o = np.argsort(-p[:, :, 2].mean(1), kind="stable")
            dreiecke_malen(p[o], licht((d - self.mitte) @ R.T, fa, n @ R.T)[o], bild, tiefe, np.float32(self.deckung), False)
        aus = np.empty((h, b, 4), np.uint8)
        verkleinern(bild, s, aus)
        return QImage(aus.data, b, h, 4 * b, QImage.Format.Format_ARGB32_Premultiplied).copy()

    def paintEvent(self, _):
        self.zeichne(QPainter(self), self.width(), self.height(), self.devicePixelRatioF())

    def zeichne(self, p, b, h, dpr=1.0, fein=None):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        g = QLinearGradient(0, 0, 0, h)
        g.setColorAt(0, QColor("#1A212A"))
        g.setColorAt(1, QColor("#0F1318"))
        p.fillRect(QRectF(0, 0, b, h), g)
        schrift = QFont(theme.SCHRIFT)
        schrift.setPointSizeF(8 * theme.PT)
        p.setFont(schrift)
        if not self.teile or not self.bereit:
            p.setPen(QColor(theme.TEXT_GEDAEMPFT))
            p.drawText(QRectF(0, 0, b, h), Qt.AlignmentFlag.AlignCenter, self.leer if self.bereit else "3D-Ansicht wird beim ersten Start vorbereitet …")
            return
        f, _ = self._projektion(b, h)
        self._boden(p, f)
        fein = self._fein if fein is None else fein
        if self._bild is None or self._bild.width() != max(1, int(b * dpr)):
            self._bild = self._rendern(max(1, int(b * dpr)), max(1, int(h * dpr)), 2 if fein else 1)
        p.drawImage(QRectF(0, 0, b, h), self._bild)
        self._achsen(p, f)
        if self.speise is not None:
            q = f(self.speise[None])[0]
            p.setPen(QPen(QColor(theme.AMBER), 1.8))
            p.setBrush(QColor(theme.FELD))
            p.drawEllipse(QPointF(q[0], q[1]), 4, 4)
        if self.strom is not None:
            legende_malen(p, QRectF(10, h - 44, min(130.0, b / 2 - 30), 40), ("Strom bei 1 W", theme.SKALA_STROM, [(0, "0"), (1, f"{self.strom:.2f} A".replace(".", ","))]))
        if self.muster is not None and self.keule_an:
            m = self.muster
            br = min(210.0, b - 24) if self.strom is None else min(190.0, b / 2 - 10)
            legende_malen(p, QRectF(b - br - 10, h - 44, br, 40), ("Gewinn", theme.SKALA_STARK, [
                (0, f"≤ {m.gewinn - DYNAMIK:.0f} dBi".replace("-", "−")), (1, f"{m.gewinn:.1f} dBi".replace(".", ",").replace("-", "−"))]))

    def _boden(self, p, f):
        """Raster unter der Platine als Maßstab."""
        weite = self.radius * 1.9
        schritt = next((s for s in (2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000) if weite / s <= 6), 100000)
        z = self.mitte[2] - self.radius * (1.32 if self.keule is not None and self.keule_an else 0.5)
        n = int(weite // schritt)
        p.setPen(QPen(QColor(255, 255, 255, 20), 1))
        for i in range(-n, n + 1):
            for a, c in (((i, -n), (i, n)), ((-n, i), (n, i))):
                q = f(np.array([[self.mitte[0] + e[0] * schritt, self.mitte[1] + e[1] * schritt, z] for e in (a, c)]))
                p.drawLine(QPointF(*q[0, :2]), QPointF(*q[1, :2]))
        p.setPen(QColor(theme.TEXT_GEDAEMPFT))
        p.drawText(QPointF(10, 18), f"Raster {schritt} mm" if schritt < 1000 else f"Raster {schritt // 1000} m")

    def _achsen(self, p, f):
        l = self.radius * 1.5
        for v, n in (((1, 0, 0), "x"), ((0, 1, 0), "y"), ((0, 0, 1), "oben")):
            v = np.array(v, float)
            a, b = f(np.stack([self.mitte + v * l * 0.92, self.mitte + v * l]))
            p.setPen(QPen(QColor(theme.TEXT_GEDAEMPFT), 1.4))
            p.drawLine(QPointF(*a[:2]), QPointF(*b[:2]))
            p.setPen(QColor(theme.TEXT))
            p.drawText(QPointF(b[0] + 4, b[1] + 4), n)

    # ------------------------------------------------------------------ Bedienung
    def resizeEvent(self, _):
        self._neu()

    def mousePressEvent(self, ev):
        self._griff = ev.position(), ev.button()
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, ev):
        if self._griff is None:
            return
        a, t = self._griff
        d = ev.position() - a
        if t == Qt.MouseButton.LeftButton:
            self.az = (self.az - d.x() * 0.5) % 360
            self.el = min(89.0, max(-89.0, self.el + d.y() * 0.5))
        else:
            self.schub[0] += d.x() / max(self.width(), 1)
            self.schub[1] += d.y() / max(self.height(), 1)
        self._griff = ev.position(), t
        self._neu()

    def mouseReleaseEvent(self, _):
        self._griff = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseDoubleClickEvent(self, _):
        self.az, self.el = START
        self.zoom, self.schub = 1.0, [0.0, 0.0]
        self._neu()

    def wheelEvent(self, ev):
        self.zoom = min(12.0, max(0.25, self.zoom * 1.0015 ** ev.angleDelta().y()))
        self._neu()
        ev.accept()

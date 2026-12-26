"""Programmstart, Unterprozesse und Vorbereitung des Rechenkerns."""
from __future__ import annotations

import os
import subprocess
import sys


def ressource(*teile) -> str:
    basis = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(basis, *teile)


def nutzerordner() -> str:
    from . import APP_NAME
    if sys.platform == "win32":
        basis = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    elif sys.platform == "darwin":
        basis = os.path.expanduser("~/Library/Application Support")
    else:
        basis = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(basis, APP_NAME)


def rechenkern_vorbereiten():
    """Übersetzte Rechenfunktionen im Nutzerordner merken und Threads für die Oberfläche freilassen."""
    import numba
    if sys.platform == "darwin":               # auf dem Mac liegt numba keine andere Thread-Verwaltung bei
        numba.config.THREADING_LAYER = "workqueue"
    if getattr(sys, "frozen", False):
        try:
            _merkordner_setzen()
        except Exception:  # noqa: BLE001  (dann wird eben bei jedem Start neu übersetzt)
            pass
    n = os.cpu_count() or 2
    numba.set_num_threads(min(numba.config.NUMBA_NUM_THREADS, max(1, n - 2 if n > 4 else n)))


def _merkordner() -> str:
    from . import __version__
    return os.path.join(nutzerordner(), "rechenkern", __version__)


def _merkordner_setzen():
    """Die gepackte exe hat keine Quelldateien; numba braucht deshalb einen eigenen, festen Ablageort."""
    from numba.core import caching

    from . import __version__
    ordner = _merkordner()
    os.makedirs(ordner, exist_ok=True)
    st = os.stat(sys.executable)
    stempel = f"{__version__}-{st.st_size}-{int(st.st_mtime)}"

    class Ablage(caching.UserWideCacheLocator):
        def __init__(self, funktion, datei):
            self._py_file = datei
            self._lineno = funktion.__code__.co_firstlineno
            self._cache_path = ordner

        def get_source_stamp(self):
            return stempel

    caching.CacheImpl._locator_classes = [Ablage]


def probelauf():
    """Rechnet eine winzige Antenne, damit alle Rechenfunktionen übersetzt und gemerkt sind."""
    from dataclasses import replace

    import numpy as np
    from shapely.geometry import box

    from .kern import anschluss, drahtentwurf, entwurf, simulation, zeichnen
    z = entwurf.Ziel(6e9, box(0, 0, 30, 20))
    simulation.rechne(entwurf.schlage_vor(z).modell(), 5e9, 7e9, "schnell", 3, max_wellen=1)
    entwurf.schlage_vor(replace(z, anschluss=anschluss.Anschluss("ufl")))
    drahtentwurf.rechne(drahtentwurf.entwirf(drahtentwurf.Drahtziel(2.45e9)), "schnell", punkte=5)
    b, t = np.zeros((8, 8, 4), np.float32), np.full((8, 8), 1e9, np.float32)
    p = np.array([[[1, 1, 1], [7, 1, 1], [1, 7, 1]]], np.float32)
    zeichnen.dreiecke_malen(p, p, b, t, np.float32(1), True)
    zeichnen.verkleinern(b, 1, np.empty((8, 8, 4), np.uint8))


def _kern_im_hintergrund(fenster, app):
    """Beim ersten Start übersetzt ein eigener Prozess den Rechenkern; das Fenster bleibt so lange bedienbar."""
    from PySide6.QtCore import QTimer
    marke = os.path.join(_merkordner(), "fertig.txt")
    st = os.stat(sys.executable)
    stempel = f"{st.st_size}-{int(st.st_mtime)}"
    try:
        if open(marke, encoding="utf-8").read() == stempel:
            return
    except OSError:
        pass
    fenster.bereit = False
    fenster.ansicht.bereit = False
    fenster.karte_an.setEnabled(False)                                       # die Leitungssuche braucht den Rechenkern
    fenster._chip(fenster.chip_status, "bereitet Rechenkern vor", "ChipArbeit")
    fenster.status.setText("Erster Start: Der Rechenkern wird für diesen Prozessor vorbereitet, das dauert einmalig etwa eine halbe Minute")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    p = subprocess.Popen([sys.executable, "--vorbereiten"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=flags, env={**os.environ, "PYINSTALLER_SUPPRESS_SPLASH_SCREEN": "1"})
    app.aboutToQuit.connect(p.kill)
    t = QTimer(fenster)

    def pruefen():
        if p.poll() is None:
            return
        t.stop()
        try:
            with open(marke, "w", encoding="utf-8") as f:
                f.write(stempel)
        except OSError:
            pass
        fenster.bereit = True
        fenster.ansicht.bereit = True
        fenster.karte_an.setEnabled(True)
        fenster.ansicht._neu()
        fenster._chip(fenster.chip_status, "bereit", "Chip")
        fenster.status.setText("Rechenkern bereit")
    t.timeout.connect(pruefen)
    t.start(200)


def _argument(name):
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1:]
    return None


def main():
    if (a := _argument("--step-lesen")) is not None:
        from .kern.step_lader import arbeiter
        sys.exit(arbeiter(a[0], a[1]))
    if sys.stdout is None:                 # Fenster-exe ohne Konsole
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    rechenkern_vorbereiten()
    if _argument("--vorbereiten") is not None:
        probelauf()
        sys.exit(0)
    if (a := _argument("--selbsttest")) is not None:
        from .selbsttest import laufen
        sys.exit(laufen(a[0] if a else None))

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("AntennenStudio.MK1")
        except Exception:  # noqa: BLE001
            pass
    from PySide6.QtCore import QEvent, QLocale, Qt, QTimer
    from PySide6.QtWidgets import QApplication

    QLocale.setDefault(QLocale(QLocale.Language.German, QLocale.Country.Germany))
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)

    class App(QApplication):
        """Nimmt unter macOS Dateien an, die im Finder doppelt geklickt oder auf das Symbol gezogen werden."""
        fenster, wartet = None, None

        def event(self, ev):
            if ev.type() == QEvent.Type.FileOpen:
                if self.fenster is None:
                    self.wartet = ev.file()
                else:
                    self.fenster.oeffne(ev.file())
                return True
            return super().event(ev)

    app = App(sys.argv)
    app.setStyle("Fusion")
    if sys.platform == "darwin":
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark)          # dunkle Titelleiste und Dateifenster
    from .ui.fenster import Hauptfenster
    from .ui.theme import STYLESHEET
    app.setStyleSheet(STYLESHEET)
    f = Hauptfenster(ressource("assets", "icon.png"), ressource("beispiele"))
    if getattr(sys, "frozen", False):
        _kern_im_hintergrund(f, app)
    f.show()

    def melden(art, e, tb):
        sys.__excepthook__(art, e, tb)
        if isinstance(e, Exception):
            f.unerwartet(e)
    sys.excepthook = melden
    app.fenster = f
    if (a := _argument("--starttest")) is not None:
        from .starttest import laufen
        code = laufen(app, f, a[0] if a else "starttest")
        f.close()
        sys.exit(code)
    dateien = [x for x in (*sys.argv[1:], app.wartet) if x and os.path.isfile(x)]
    if dateien:
        QTimer.singleShot(200, lambda: f.oeffne(dateien[0]))
    if "_PYI_SPLASH_IPC" in os.environ:
        try:
            import pyi_splash
            pyi_splash.close()
        except Exception:  # noqa: BLE001
            pass
    sys.exit(app.exec())

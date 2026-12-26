"""Probelauf mit Fenster für den Build: stimmt eine Antenne ab, lädt ein Beispiel und simuliert es.

Aufruf: Antennen-Studio-MK1 --starttest <Ordner>. Dort liegen danach entwurf.png, anschluss.png, platine.png, draht.png, biegeplan.pdf und starttest.txt.
Bleibt das Programm hängen, beendet es sich nach sechs Minuten und schreibt vorher auf, wo es steht.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import time

GRENZE = 360      # s


def laufen(app, f, ordner) -> int:
    os.makedirs(ordner, exist_ok=True)
    t0 = time.time()
    protokoll = open(os.path.join(ordner, "starttest.txt"), "w", encoding="utf-8")
    faulthandler.dump_traceback_later(GRENZE, exit=True, file=protokoll)
    meldungen = []

    def sage(t):
        for z in (protokoll, sys.stdout):
            print(f"{time.time() - t0:6.1f} s  {t}", file=z, flush=True)

    def warte(fertig, sekunden):
        ende = time.time() + sekunden
        while not fertig() and time.time() < ende:
            app.processEvents()
            time.sleep(0.005)
        if not fertig():
            raise RuntimeError(f"nach {sekunden} s nicht fertig")
        if meldungen:
            raise RuntimeError("Das Programm meldet: " + meldungen[0])

    def ruhe(s):
        ende = time.time() + s
        while time.time() < ende:
            app.processEvents()
            time.sleep(0.005)
    try:
        import numpy as np
        from PySide6.QtGui import QImage
        f._meldung = meldungen.append                                         # niemand kann hier ein Meldungsfenster schließen
        f.guete.setCurrentIndex(0)
        f.live.setChecked(True)
        warte(lambda: f.bereit, 120)
        sage("Rechenkern bereit")
        f._ziel_geaendert()
        warte(lambda: not f.stand["entwurf"]["alt"], 100)
        sage(f"Entwurf abgestimmt: {f.entw.name}, {f.t_ideal.text()}, S11 {f.kach['s11'].wert.text()}")
        f.k_strom.setChecked(True)
        ruhe(1.0)
        f.grab().save(os.path.join(ordner, "entwurf.png"))
        b = f.ansicht.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
        a = np.frombuffer(b.constBits(), np.uint8)
        sage(f"3D-Bild {b.width()} x {b.height()}, Streuung der Helligkeit {a.std():.0f}")
        assert a.std() > 12, "Die 3D-Ansicht bleibt leer"
        f.k_strom.setChecked(False)
        f.karte_an.knoepfe["ufl"].click()
        warte(lambda: not f.stand["entwurf"]["alt"], 120)
        ruhe(0.5)
        f.grab().save(os.path.join(ordner, "anschluss.png"))
        assert f.entw.voll and f.entw.buchse is not None, "Die Buchse fehlt in der Rechnung"
        sage(f"Mit U.FL-Buchse abgestimmt: {f.t_ideal.text()}, S11 {f.kach['s11'].wert.text()}, Leitung {f.entw.buchse.laenge:.1f} mm")
        f.lade(os.path.join(f.beispiele, "Dipol-2G4.stp"), merken=False)
        warte(lambda: f.arbeit is None and f.pl is not None, 60)
        f.f_bis.setValue(4000)
        f._start_gedrueckt()
        warte(lambda: f.arbeit is None and f.ergebnis() is not None, 100)
        sage(f"Platine simuliert: {f.t_ideal.text()}")
        ruhe(0.5)
        f.grab().save(os.path.join(ordner, "platine.png"))
        assert abs(f.ergebnis().ideal.f / 2.44e9 - 1) < 0.05, "Der Beispieldipol liegt nicht bei 2,44 GHz"
        f._modus_setzen("draht")
        f._form_gewaehlt("kleeblatt")
        warte(lambda: f.arbeit is None and not f.stand["draht"]["alt"], 60)
        ruhe(0.5)
        f.grab().save(os.path.join(ordner, "draht.png"))
        sage(f"Drahtantenne abgestimmt: {f.dent.name}, S11 {f.kach['s11'].wert.text()}, Zuschnitt {f.dplan.teile[0].zuschnitt:.1f} mm")
        from .ui.biegeblatt import schreibe_biegeplan
        schreibe_biegeplan(f.dent, f.dplan, os.path.join(ordner, "biegeplan.pdf"))
        assert os.path.getsize(os.path.join(ordner, "biegeplan.pdf")) > 5000, "Der Biegeplan ist leer"
        sage("STARTTEST BESTANDEN")
        code = 0
    except Exception as e:  # noqa: BLE001
        import traceback
        sage("STARTTEST FEHLGESCHLAGEN: " + "".join(traceback.format_exception(e)))
        code = 1
    faulthandler.cancel_dump_traceback_later()
    protokoll.close()
    return code

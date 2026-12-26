"""Selbsttest der fertigen exe (für GitHub Actions und das Offline-Kit): prüft Rechnung, STEP, Entwurf und Export."""
from __future__ import annotations

import math
import os
import sys
import tempfile
import time
import traceback


def laufen(protokoll: str | None = None) -> int:
    zeilen, fehler = [], 0

    def sage(t):
        zeilen.append(t)
        try:
            print(t, flush=True)
        except Exception:  # noqa: BLE001
            pass

    def pruefe(name, ok, wert=""):
        nonlocal fehler
        fehler += 0 if ok else 1
        sage(f"[{'OK' if ok else 'FEHLER'}] {name}" + (f": {wert}" if wert else ""))

    try:
        from . import APP_NAME, __version__
        from .app import ressource
        sage(f"{APP_NAME} v{__version__} – Selbsttest, Python {sys.version.split()[0]}, {os.cpu_count()} Kerne")
        from shapely.geometry import MultiPolygon, box

        from .kern import abstimmen, daten, entwurf, export_gerber, export_step, material, platine, simulation, step_lader
        from .kern.modell import Lage, Modell, Speisung, viele
        t = time.time()
        d = Modell(box(-28, -6, 28, 6), 1.6, material.nach_name("Luft / kein Träger"), 35,
                   [Lage("Kupfer oben", 1.6, viele(MultiPolygon([box(-25, -.5, -.5, .5), box(.5, -.5, 25, .5)])))],
                   speisung=Speisung((.5, 0, 1.6), (-.5, 0, 1.6), 1.0, 73))
        e = simulation.rechne(d, 1.5e9, 4e9, "schnell")
        m = e.muster[e.bei(e.ideal.f)]
        r = e.z_bei(e.ideal.f).real
        pruefe("Halbwellendipol gegen Theorie", abs(e.ideal.f / 2.80e9 - 1) < 0.03 and abs(r - 73) < 5 and abs(10 * math.log10(m.d_max) - 2.15) < 0.15,
               f"{e.ideal.f / 1e9:.3f} GHz (NEC 2,80), {r:.0f} Ohm (73), {10 * math.log10(m.d_max):.2f} dBi (2,15), {time.time() - t:.0f} s")
        t = time.time()
        teile = step_lader.lade_im_prozess(ressource("beispiele", "WLAN-Modul-IFA.stp"))
        p = platine.erkenne(teile, "WLAN-Modul")
        pruefe("STEP lesen (eigener Prozess)", abs(p.dicke - 1.0) < 0.01 and len(p.lagen) == 2 and len(p.vias) == 1,
               f"{len(teile)} Körper, {len(p.lagen)} Kupferlagen, {time.time() - t:.1f} s")
        k = platine.speisungen_suchen(p.lagen, p.vias)
        pruefe("Speisepunkt finden", bool(k) and k[0][1].senkrecht, k[0][2] if k else "keiner")
        t = time.time()
        a, b = platine.bereich_schaetzen(p.lagen, p.vias, k[0][1])
        mo, _ = platine.vereinfachen(p.modell(speisung=k[0][1]), 80)
        e = simulation.rechne(mo, a, min(b, 4.5e9), "schnell")
        pruefe("Platine simulieren", abs(e.ideal.f / 2.44e9 - 1) < 0.05 and e.ideal.s11 < -8, f"ideal {e.ideal.f / 1e9:.3f} GHz, S11 {e.ideal.s11:.1f} dB, {time.time() - t:.0f} s")
        t = time.time()
        z = entwurf.Ziel(2.45e9, box(0, 0, 60, 40))
        s = abstimmen.stimme_ab(z, guete="schnell")
        db = abstimmen.s11_bei(s.ergebnis, z.f)
        pruefe("Antenne entwerfen und abstimmen", db < -12, f"{s.entwurf.name}, S11 bei Wunschfrequenz {db:.1f} dB, {time.time() - t:.0f} s")
        for w in ("einseitig", "beidseitig", "kante"):
            q = entwurf.schlage_vor(entwurf.Ziel(2.45e9, box(0, 0, 75, 75), w))
            pruefe(f"Vorschlag „{w}“", not q.oben.is_empty, q.name)
        with tempfile.TemporaryDirectory(prefix="antenne_", ignore_cleanup_errors=True) as o:
            pf = os.path.join(o, "entwurf.stp")
            export_step.schreibe_step(s.entwurf.modell(False), pf)
            q = platine.erkenne(step_lader.lade_im_prozess(pf), "x")
            soll = s.entwurf.oben.area
            pruefe("STEP schreiben und wieder lesen", abs(q.lagen[0].form.area / soll - 1) < 0.02, f"Kupfer {q.lagen[0].form.area:.1f} mm² (Entwurf {soll:.1f})")
            pf = os.path.join(o, "gerber.zip")
            export_gerber.schreibe_gerber(s.entwurf.modell(False), s.entwurf.anschluss, pf, "Test")
            import zipfile
            n = zipfile.ZipFile(pf).namelist()
            pruefe("Gerber schreiben", any(x.endswith(".gtl") for x in n) and any(x.endswith(".gm1") for x in n) and any(x.endswith(".drl") for x in n), f"{len(n)} Dateien")
            pf = os.path.join(o, "e.antenne")
            daten.speichere_projekt(pf, z, s.entwurf.regler)
            pruefe("Entwurf speichern und öffnen", daten.lade_projekt(pf)[0].f == z.f)
        import importlib
        for n in ("ansicht3d", "bausteine", "bericht", "diagramm", "fenster", "plattenfeld"):
            importlib.import_module("antennenstudio.ui." + n)
        pruefe("Oberfläche laden", True, "Module vorhanden")
    except Exception:  # noqa: BLE001
        fehler += 1
        sage("[FEHLER] " + traceback.format_exc())
    sage("SELBSTTEST BESTANDEN" if not fehler else f"SELBSTTEST: {fehler} FEHLER")
    if protokoll:
        with open(protokoll, "w", encoding="utf-8") as f:
            f.write("\n".join(zeilen) + "\n")
    return 1 if fehler else 0

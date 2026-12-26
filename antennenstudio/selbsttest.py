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

        from .kern import abstimmen, anschluss, biegeplan, daten, drahtentwurf, entwurf, export_gerber, export_step, material, platine, simulation, step_lader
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
            t = time.time()
            for art, wunsch in (("pads", "beidseitig"), ("sma_kante", "rundum"), ("sma_steck", "einseitig"), ("ufl", "rundum")):
                zb = entwurf.Ziel(2.45e9, box(0, 0, 70, 60), wunsch, anschluss=anschluss.Anschluss(art))
                q = entwurf.schlage_vor(zb)
                pruefe(f"Anschluss „{anschluss.ARTEN[art][0]}“ platzieren", q.buchse is not None, q.buchse_fehlt or f"{q.buchse.name}, Leitung {q.buchse.laenge:.1f} mm")
                pf = os.path.join(o, art + ".zip")
                export_gerber.schreibe_gerber(q.modell(False), q.anschluss, pf, art)
                export_step.schreibe_step(q.modell(False), os.path.join(o, art + ".stp"))
            pruefe("Lotpaste und Bestückungsdruck", {"ufl-F_Paste.gtp", "ufl-F_Silkscreen.gto"} <= set(zipfile.ZipFile(pf).namelist()))
            q = platine.erkenne(step_lader.lade_im_prozess(os.path.join(o, "sma_steck.stp")), "x")
            k = platine.speisungen_suchen(q.lagen, q.vias)
            pruefe("SMA-Buchse aus STEP wiederfinden", bool(k) and "Buchse" in k[0][2] and len(q.vias) == 5, k[0][2] if k else "keine Speisung")
            zb = entwurf.Ziel(2.45e9, box(0, 0, 60, 40), anschluss=anschluss.Anschluss("ufl"))
            u = abstimmen.stimme_ab(zb, guete="schnell")
            db = abstimmen.s11_bei(u.ergebnis, zb.f)
            pruefe("Abstimmen mit U.FL-Buchse", u.entwurf.voll and db < -12, f"S11 bei Wunschfrequenz {db:.1f} dB, {time.time() - t:.0f} s")
            pf = os.path.join(o, "e.antenne")
            daten.speichere_projekt(pf, z, s.entwurf.regler)
            pruefe("Entwurf speichern und öffnen", daten.lade_projekt(pf)[0].f == z.f)
            t = time.time()
            for form, f0, soll in (("groundplane", 868e6, 1.8), ("yagi", 868e6, 10.5), ("kleeblatt", 5.8e9, 1.5)):
                w = drahtentwurf.stimme_ab(drahtentwurf.Drahtziel(f0, form, d=0.8 if f0 > 1e9 else 2.0), guete="schnell")
                e = drahtentwurf.rechne(w, "schnell")
                db, g = abstimmen.s11_bei(e, f0), e.muster[e.bei(f0)].gewinn
                pl = biegeplan.erstelle(w)
                pruefe(f"Drahtantenne {w.name}", db < -15 and abs(g - soll) < 1.2, f"S11 {db:.1f} dB, Gewinn {g:.1f} dBi, Drahtbedarf {pl.drahtbedarf:.0f} mm, {time.time() - t:.0f} s")
                t = time.time()
            pf = os.path.join(o, "draht.stp")
            export_step.schreibe_draht_step(w, pf, "Test")
            q = step_lader.lade_im_prozess(pf)
            pruefe("Drähte als STEP", len(q) == 3, f"{len(q)} Körper")
            biegeplan.schreibe_csv(pl, os.path.join(o, "plan.csv"))
            pf = os.path.join(o, "d.antenne")
            daten.speichere_draht(pf, w.ziel, w.masse, False)
            pruefe("Drahtentwurf speichern und öffnen", daten.lade_draht(pf)[1] == w.masse and daten.lade_draht(os.path.join(o, "e.antenne")) is None)
        import importlib
        for n in ("anschlusskarte", "ansicht3d", "bausteine", "bericht", "biegeblatt", "diagramm", "drahtbild", "drahtseite", "fenster", "plattenfeld"):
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

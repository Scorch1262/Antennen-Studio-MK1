"""Feinabstimmung: rechnet den Vorschlag durch und ändert Länge und Anpassung, bis er auf der Wunschfrequenz sitzt."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .entwurf import Entwurf, PasstNicht, Regler, Ziel, schlage_vor
from .feld import C0
from .simulation import Abgebrochen, Ergebnis, rechne

BEREICH = {"ifa": (0.62, 1.45), "mifa": (0.62, 1.45), "patch": (0.75, 1.3), "dipol": (0.62, 1.45), "dipol_v": (0.62, 1.45), "yagi": (0.7, 1.35)}


@dataclass
class Schritt:
    nummer: int
    entwurf: Entwurf
    ergebnis: Ergebnis
    fertig: bool
    text: str


def resonanz_nahe(e: Ergebnis, f: float):
    """Resonanz, die zur Wunschfrequenz gehört: nah und deutlich ausgeprägt."""
    return min(e.resonanzen, key=lambda r: abs(math.log(r.f / f)) * 6 - min(-r.s11, 15) / 15)


def bereich(entwurf: Entwurf) -> tuple[float, float]:
    a, b = BEREICH[entwurf.art]
    return a * entwurf.ziel.f, b * entwurf.ziel.f


def rechne_entwurf(entwurf: Entwurf, guete="normal", voll=True, **k) -> Ergebnis:
    """voll: mit Lötpads oder Buchse und ihrer Leitung, gespeist im Anschluss. Sonst die Antenne allein, gespeist am Fußpunkt."""
    entwurf.voll = voll and entwurf.buchse is not None
    return rechne(entwurf.modell_mit_buchse() if entwurf.voll else entwurf.modell(), *bereich(entwurf), guete, f_ziel=entwurf.ziel.f, **k)


def s11_bei(e: Ergebnis, f) -> float:
    return float(np.interp(f, e.f, e.s11_db))


def _widerstand(en: Entwurf, e: Ergebnis, f) -> float:
    """Widerstand der Antenne in der Resonanz, unabhängig von kurzen Zuleitungen und Streuinduktivitäten.

    In der Umgebung einer Resonanz läuft der Reflexionsfaktor auf einem Kreis. Umschließt er den Nullpunkt, ist die Antenne
    zu stark angekoppelt, sonst zu schwach. Daraus folgt der Koppelgrad k; bei k = 1 ist die Anpassung ideal.
    """
    b = np.abs(e.s11)
    i = int(np.argmin(np.abs(e.f - f)))
    g = min(float(b[i]), 0.98)
    pegel = math.sqrt((1 + g * g) / 2)
    u = v = i
    while u > 0 and b[u] < pegel:
        u -= 1
    while v < len(b) - 1 and b[v] < pegel:
        v += 1
    zu_stark = (e.s11[i] * np.conj(e.s11[u] + e.s11[v])).real < 0
    k = (1 + g) / (1 - g) if zu_stark else (1 - g) / (1 + g)
    return e.z0 / k if en.art in ("dipol", "dipol_v", "yagi") else e.z0 * k     # Dipole sind Reihen-, die übrigen Parallelresonanzen


def _neue_koppel(en: Entwurf, r: Regler, R: float, verlauf) -> float:
    z0 = en.ziel.z0
    R = max(R, 1.0)
    if en.art == "patch":
        L = dict(en.masse)["Patch (Breite × Länge)"][1]
        t = dict(en.masse)["Kerbtiefe der Speisung"]
        x = max(math.cos(math.pi * t / L) ** 2, 0.02) * z0 / R
        neu = L / math.pi * math.acos(math.sqrt(min(max(x, 0.0), 1.0)))
        k = r.koppel + 0.9 * (neu - t) / L
    elif en.art in ("ifa", "mifa", "yagi"):
        p = 0.8 if en.art == "yagi" else 0.5
        if len(verlauf) >= 2:                                                # Steigung aus den letzten beiden Rechnungen
            (k0, r0), (k1, r1) = verlauf[-2:]
            if abs(math.log(k1 / k0)) > 0.04 and abs(math.log(r1 / r0)) > 0.04:
                q = math.log(k1 / k0) / math.log(r1 / r0)
                p = min(max(q, 0.3), 1.2) if q > 0 else p
        k = r.koppel * float(np.clip((z0 / R) ** p, 0.6, 1.6))
    else:
        return r.koppel
    lo, hi = en.grenzen.get("koppel", (0.2, 3.0))
    return float(np.clip(k, min(lo, hi), max(lo, hi)))


def _ifa_vorhersage(z, f, s_alt, s_neu, hoehe):
    """Eingangswiderstand einer Inverted-F-Antenne nach dem Verschieben der Speisung von s_alt nach s_neu (Leitungsmodell).

    Links der Speisung liegt ein kurzgeschlossenes Leitungsstück, rechts der offene Arm. Die drei Festwerte
    (Wellenwiderstand, wirksame Permittivität, Zusatzlänge des Kurzschlussbeins) sind an eigene Feldrechnungen angepasst.
    """
    zc, eps, bein = 230.0, 2.0, 1.4
    b = 2 * np.pi * f * math.sqrt(eps) / C0 * 1e-3
    x = 1j * 2 * np.pi * f * 0.2e-9 * hoehe
    kurz = lambda q: 1 / (1j * zc * np.tan(b * (bein * hoehe + q)))           # noqa: E731
    za = 1 / (1 / (z - x) - kurz(s_alt))
    t = 1j * np.tan(b * (s_alt - s_neu))
    za = zc * (za + zc * t) / (zc + za * t)
    return 1 / (1 / za + kurz(s_neu)) + x


def _ifa_suche(en: Entwurf, e: Ergebnis, r: Regler, p: float, f_res: float) -> Regler:
    """Sucht mit dem Leitungsmodell die Kombination aus Armlänge und Speiseabstand mit der besten Anpassung bei der Wunschfrequenz."""
    m = dict(en.masse)
    s0, hoehe, f0 = m["Abstand Kurzschluss zur Speisung"], m["Antennenfläche"][1], en.ziel.f
    lo, hi = en.grenzen["koppel"]
    q = (e.f > 0.7 * f0) & (e.f < 1.42 * f0)
    f, z = e.f[q], e.zin[q]
    best, wert = r, 1e9
    for k in np.geomspace(max(0.55, lo / r.koppel), max(min(1.8, hi / r.koppel), 0.56), 41):
        zp = _ifa_vorhersage(z, f, s0, s0 * k, hoehe)
        g = np.abs((zp - e.z0) / (zp + e.z0)) ** 2 + 0.03 * (math.log(k) / 0.5) ** 2 + 0.04 * (np.log(f / f_res) / 0.06) ** 2
        i = int(np.argmin(g))
        if g[i] < wert:
            best, wert = replace(r, laenge=r.laenge * float(f[i] / f0) ** p, koppel=r.koppel * float(k)), float(g[i])
    return best


def stimme_ab(ziel: Ziel, bei_schritt=None, melde=None, abbruch=None, guete="normal", zwischen=None, start: Regler = Regler()) -> Schritt:
    """Regelt den Entwurf ein. bei_schritt(Schritt) bekommt jedes Zwischenergebnis, damit die Oberfläche es zeigen kann.

    Mit Buchse läuft die Grobabstimmung an der Antenne allein, die genauen Rechnungen enthalten Buchse und Leitung.
    """
    r, f = start, ziel.f
    verlauf_f, verlauf_r, tiefen = [], [], []
    steht = False                                                             # Regler am Anschlag, weiteres Rechnen bringt nichts
    erste, grob, fein = True, [], []                                          # Listen aus (Güte in dB, Schritt)
    for n in range(1, 12):
        en = schlage_vor(ziel, r)
        voll = en.buchse is not None and not erste
        nur_grob = guete == "schnell" and en.buchse is None                   # ohne Buchse reicht dann die Grobabstimmung
        text = f"Schritt {n}: " + ("Grobabstimmung" if erste else "Rechnung mit Anschluss" if voll else "genaue Rechnung")
        m = (lambda a, t, text=text: melde(a, text)) if melde else None
        e = rechne_entwurf(en, "schnell" if erste else guete, voll, melde=m, abbruch=abbruch, zwischen=zwischen)
        q = resonanz_nahe(e, f)
        abw = q.f / f - 1
        db = s11_bei(e, f)
        liste = grob if erste else fein
        liste.append((db, Schritt(n, en, e, False, text)))
        genau = abs(abw) < 0.0025 and db < q.s11 + 1.5
        gut = db < (-14 if erste else -15) and (not voll or abs(abw) < 0.012)
        gewechselt = False
        am_ende = len(liste) >= 5 or steht
        tiefen.append(q.s11)
        wird_tiefer = len(tiefen) >= 2 and tiefen[-1] < tiefen[-2] - 1.0      # die Anpassung wird besser, nur die Frequenz sitzt noch nicht
        if len(liste) >= 3 and not wird_tiefer and min(w for w, _ in liste[-2:]) > min(w for w, _ in liste[:-2]) - 0.7 and not erste:
            am_ende = True                                                    # keine Verbesserung mehr
        if erste and nur_grob and (db < -17 or am_ende or (genau and len(liste) >= 3)) or not erste and (gut or am_ende or (genau and len(liste) >= 3)):
            s = replace(min(liste, key=lambda w: w[0])[1], fertig=True)
            if bei_schritt:
                bei_schritt(s)
            return s
        if bei_schritt:
            bei_schritt(liste[-1][1])
        if erste and not nur_grob and (gut or am_ende):
            if not gut:                                                       # vom besten Stand aus weiter
                s = min(grob, key=lambda w: w[0])[1]
                en, e, r = s.entwurf, s.ergebnis, s.entwurf.regler
                q = resonanz_nahe(e, f)
                abw, db = q.f / f - 1, s11_bei(e, f)
            erste, liste = False, fein
            if en.buchse is not None:
                gewechselt = True
                verlauf_f, verlauf_r = [], []                                 # der Sprung kommt vom Anschluss, nicht von der letzten Änderung
        r = en.regler                                                         # enthält die gewählte Faltenzahl
        if not gewechselt:
            verlauf_f.append((r, q.f))
        p = 0.65 if r.falten else 1.0                                         # gefaltete Leiter reagieren stärker auf die Länge
        if len(verlauf_f) >= 2:                                               # wie stark die Länge auf die Frequenz wirkt
            (r0, f0), (r1, f1) = verlauf_f[-2:]
            if r0.falten == r1.falten and abs(r1.koppel / r0.koppel - 1) < 0.12 and abs(math.log(r1.laenge / r0.laenge)) > 0.004 and abs(math.log(f1 / f0)) > 0.002:
                p = min(max(math.log(r1.laenge / r0.laenge) / math.log(f0 / f1), 0.45), 1.5)
        R = _widerstand(en, e, q.f)
        if not gewechselt:
            verlauf_r.append((r.koppel, R))
        if en.art in ("ifa", "mifa") and (voll or abs(math.log(q.f / f)) < 0.05 and q.s11 > -22):
            pk = 0.6
            if len(verlauf_r) >= 2:                                           # wie stark der Abstand auf den Widerstand wirkt, zeigen die letzten beiden Rechnungen
                (k0, w0), (k1, w1) = verlauf_r[-2:]
                if abs(math.log(k1 / k0)) > 0.06 and abs(math.log(verlauf_f[-1][1] / verlauf_f[-2][1])) < 0.05:
                    steil = math.log(w1 / w0) / math.log(k1 / k0)
                    if steil > 0.1:
                        pk = min(1 / steil, 1.6)
                    elif steil < -0.15:                                       # mehr Abstand muss den Widerstand heben; sonst ist die Seite verwechselt
                        R = e.z0 ** 2 / R
            lo, hi = en.grenzen["koppel"]
            eng = (0.85, 1.18) if q.s11 < -14 else (0.55, 1.6)                # schon gut angepasst: nur noch kleine Schritte
            k = float(np.clip(r.koppel * np.clip((e.z0 / R) ** pk, *eng), lo, hi))
            mit = 0.12                                                        # der Speiseabstand verschiebt die Resonanz etwas mit (an eigene Rechnungen angepasst)
            if voll:
                if len(verlauf_f) >= 2:                                       # mit Buchse und Leitung zeigen es die letzten beiden Rechnungen
                    (r0, f0), (r1, f1) = verlauf_f[-2:]
                    if r0.falten == r1.falten and abs(math.log(r1.koppel / r0.koppel)) > 0.05:
                        mit = p * float(np.clip((math.log(f1 / f0) + math.log(r1.laenge / r0.laenge) / p) / math.log(r1.koppel / r0.koppel), 0.0, 0.5))
                if q.s11 < -17:                                               # Anpassung gut genug, nur noch die Frequenz nachstellen
                    k = r.koppel
            neu = replace(r, laenge=r.laenge * float(q.f / f) ** p * float(k / r.koppel) ** mit, koppel=k)
        elif en.art in ("ifa", "mifa"):
            neu = _ifa_suche(en, e, r, p, q.f) if db > -22 else r
        else:
            laenge = r.laenge * float(np.clip((q.f / f) ** p, 0.75, 1.35)) if abs(abw) > 0.001 else r.laenge
            neu = replace(r, laenge=laenge, koppel=_neue_koppel(en, r, R, verlauf_r) if q.s11 > -15 else r.koppel)
        if voll and abs(abw) > 0.004:                                         # Wunschfrequenz liegt zwischen zwei Rechnungen: dazwischen gehen
            gleich = [(math.log(b / f), a) for a, b in verlauf_f if a.falten == r.falten]
            hoch, tief = min((q for q in gleich if q[0] > 0), key=lambda q: q[0], default=None), max((q for q in gleich if q[0] < 0), key=lambda q: q[0], default=None)
            if hoch and tief and hoch[0] - tief[0] > 0.01 and r in (hoch[1], tief[1]):
                t = min(max(-tief[0] / (hoch[0] - tief[0]), 0.12), 0.88)
                mix = lambda a, b: a ** (1 - t) * b ** t                      # noqa: B023,E731
                neu = replace(r, laenge=mix(tief[1].laenge, hoch[1].laenge), koppel=mix(tief[1].koppel, hoch[1].koppel))
        versuche = [replace(neu, laenge=r.laenge * (neu.laenge / r.laenge) ** t) for t in (0.6, 0.3, 0.0)]
        if r.falten:
            versuche.insert(0, replace(neu, falten=max(r.falten + 1, 1)))
        for v in (neu, *versuche):                                            # passt die neue Länge nicht: eine Falte mehr oder nur ein Stück weit gehen
            try:
                schlage_vor(ziel, v)
                break
            except PasstNicht:
                continue
        steht = not gewechselt and v.falten == r.falten and abs(math.log(v.laenge / r.laenge)) < 1e-3 and abs(v.koppel - r.koppel) < 1e-3
        r = v
    return replace(min(fein or grob, key=lambda w: w[0])[1], fertig=True)


__all__ = ["Abgebrochen", "Schritt", "bereich", "rechne_entwurf", "resonanz_nahe", "s11_bei", "stimme_ab"]

"""Drahtantennen berechnen und auf die Wunschfrequenz abstimmen."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

from .drahtformen import C_MM, FORMEN, Drahtdaten, rundung, spalt, vorgaben_start
from .drahtnetz import Leiter, achsenverhaeltnis_db, zirkular
from .drahtweg import Geometrie
from .feld import ETA0
from .modell import ModellFehler
from .simulation import PHI, THETA, Abgebrochen, Ergebnis, Muster, Resonanz, _band, _kugelmittel, resonanzen_suchen
from .text import z as zahl

# Name, Leitfähigkeit in S/m, relative Permeabilität
DRAHTMATERIAL = [("Kupfer", 58e6, 1.0), ("Kupfer, versilbert", 61e6, 1.0), ("Messing", 15e6, 1.0), ("Aluminium", 35e6, 1.0), ("Bronze", 9e6, 1.0),
                 ("Edelstahl", 1.4e6, 1.02), ("Stahl (Federdraht)", 6e6, 80.0)]
# Name, relative Permittivität, übliche Wandstärke in mm
ISOLIERUNG = [("blank", 1.0, 0.0), ("PVC", 3.2, 0.6), ("PTFE (Teflon)", 2.1, 0.25), ("PE", 2.3, 0.5), ("Silikon", 3.1, 0.6), ("Lack", 3.5, 0.03)]
FEINHEIT = {"schnell": 24, "normal": 40, "genau": 64}                         # Abschnitte je Wellenlänge
ECKEN = {"mitte": (0.010, 0.09, 0.45), "gewinn": (0.004, 0.22, 0.12), "band": (0.025, 0.05, 0.35)}      # Bandkante, Gewicht Gewinn, Gewicht Rückwärtsdämpfung


@dataclass(frozen=True)
class Drahtziel:
    f: float                                      # Hz
    form: str = "dipol"
    vorgaben: dict = field(default_factory=dict)
    d: float = 1.0                                # Drahtdurchmesser in mm (Leiter)
    biegeradius: float = 1.5                      # innen, mm
    material: str = "Kupfer"
    iso: str = "blank"
    iso_dicke: float = 0.0                        # mm
    z0: float = 50.0

    @property
    def lam(self) -> float:
        return C_MM / self.f

    @property
    def draht(self) -> Drahtdaten:
        return Drahtdaten(self.d, self.biegeradius, self.iso_dicke if self.iso != "blank" else 0.0)

    @property
    def leiter(self) -> Leiter:
        _, s, m = next((q for q in DRAHTMATERIAL if q[0] == self.material), DRAHTMATERIAL[0])
        er = next((q[1] for q in ISOLIERUNG if q[0] == self.iso), 1.0)
        return Leiter(self.d, s, m, self.iso_dicke if er > 1 else 0.0, er)

    @property
    def werte(self) -> dict:
        return {**vorgaben_start(self.form), **self.vorgaben}


@dataclass
class Drahtentwurf:
    ziel: Drahtziel
    masse: dict                                   # Maße in mm bzw. Grad
    geometrie: Geometrie
    schritte: int = 0

    @property
    def form(self):
        return FORMEN[self.ziel.form]

    @property
    def name(self) -> str:
        v = self.ziel.werte
        if self.ziel.form in ("yagi", "quad") and v["elemente"] > 1:
            return f"{self.form.name}, {int(v['elemente'])} Elemente"
        if self.ziel.form == "kleeblatt" and v["blaetter"] == 4:
            return "Skew-Planar-Antenne, 4 Blätter"
        return self.form.name


def z0_ueblich(form, vorgaben) -> float:
    """Wellenwiderstand, auf den die Bauform ohne Umwege passt."""
    if form == "yagi" and vorgaben.get("strahler") == "falt":
        return 200.0
    if form == "quad" and vorgaben.get("elemente") == 1:
        return 125.0
    return FORMEN[form].z0


def startwerte(z: Drahtziel) -> dict:
    return {k: float(v) for k, v in FORMEN[z.form].start(z.lam, z.werte, z.draht).items()}


def entwirf(z: Drahtziel, masse=None) -> Drahtentwurf:
    """Geometrie zu den Maßen; ohne Maße mit den Startwerten der Bauform."""
    form = FORMEN[z.form]
    m = {**startwerte(z), **(masse or {})}
    v = z.werte
    m["_spalt"], m["_lam"] = v.get("spalt") or spalt(z.lam, z.d), z.lam
    if m["_spalt"] > 0.06 * z.lam:
        raise ModellFehler(f"Der Abstand an der Speisung ist für diese Frequenz zu groß. Höchstens etwa {zahl(0.06 * z.lam, 1)} mm.")
    if z.d > 0.05 * z.lam:
        raise ModellFehler(f"Der Draht ist mit {zahl(z.d, 1)} mm zu dick für diese Frequenz. Höchstens etwa {zahl(0.05 * z.lam, 1)} mm.")
    try:
        g = form.baue(v, m, z.draht)
    except (ValueError, ZeroDivisionError, FloatingPointError):
        raise ModellFehler("Mit diesen Maßen lässt sich der Draht nicht biegen.") from None
    for q in g.draehte:
        for s in q.weg.stuecke:
            if not math.isfinite(s.l) or s.l < 0:
                raise ModellFehler(f"{q.name}: Zwischen zwei Biegungen bleibt kein gerades Stück. Bitte kleineren Biegeradius oder dünneren Draht wählen.")
    return Drahtentwurf(z, {k: w for k, w in m.items() if not k.startswith("_")}, g)


def _schritt(z: Drahtziel, f, guete) -> float:
    return C_MM / f / FEINHEIT[guete]


def _netz(e: Drahtentwurf, f_max, guete):
    return e.geometrie.netz(_schritt(e.ziel, f_max, guete), e.ziel.leiter)


# ---------------------------------------------------------------------------- Abstimmen
def _haupt(form):
    """Richtung, in die die Antenne strahlen soll (theta, phi)."""
    return (0.0, 0.0) if form in ("helix", "biquad") else (math.pi / 2, 0.0)


def _abweichung(e: Drahtentwurf, h, ziele, kante, grob=False) -> np.ndarray:
    """Alles, was an der Antenne noch nicht stimmt, als Zahlenreihe; 0 = ideal."""
    z = e.ziel
    n = e.geometrie.netz(h, z.leiter, grob)
    aus = []
    stellen = (1.0,) if not kante else (1 - kante, 1.0, 1 + kante)
    t0, p0 = _haupt(z.form)
    for k, s in enumerate(stellen):
        l = n.loese(z.f * s)
        g = (l.z - z.z0) / (l.z + z.z0)
        mitte = s == 1.0
        if "anpassung" in ziele:
            w = ziele["anpassung"] * (1.0 if mitte else 0.7)
            aus += [w * g.real, w * g.imag]
        if "resonanz" in ziele and mitte:
            aus.append(ziele["resonanz"] * l.z.imag / max(abs(l.z.real), 1.0))
        if "gewinn" in ziele and mitte:
            aus.append(ziele["gewinn"] * (ziele["_soll"] - 10 * math.log10(max(float(l.gewinn(t0, p0)), 1e-6))))
        if "rueck" in ziele:
            et, ep = l.fern(np.array([t0, math.pi - t0 if t0 != math.pi / 2 else t0]), np.array([p0, p0 + math.pi]))
            u = np.hypot(np.abs(et), np.abs(ep))
            aus.append(ziele["rueck"] * (0.6 if not mitte else 1.0) * max(0.0, float(u[1] / max(u[0], 1e-30)) - 0.06))
        if "zirkular" in ziele and mitte:
            if t0 == 0:
                th, ph = np.array([0.0]), np.array([0.0])
            else:
                ph = np.radians(np.arange(0, 360, 30.0))
                th = np.full(len(ph), math.pi / 2)
            r, li = zirkular(*l.fern(th, ph))
            gut, falsch = (r, li) if z.werte["dreh"] == "R" else (li, r)
            aus.append(ziele["zirkular"] * math.sqrt(float((np.abs(falsch) ** 2).mean() / max((np.abs(gut) ** 2).mean(), 1e-30))))
    return np.array(aus)


def _gruppen(e: Drahtentwurf):
    """Veränderliche Maße mit ihren Grenzen; `gemeinsam` skaliert alle zugleich."""
    ma = [q for q in e.form.masse(e.ziel.werte) if q.frei]
    if e.form.ziele.get("gemeinsam"):
        return [[q.key for q in ma]], np.array([ma[0].a]), np.array([ma[0].b])
    return [[q.key] for q in ma], np.array([q.a for q in ma]), np.array([q.b for q in ma])


def _ziele(z: Drahtziel):
    v = z.werte
    q = {k: w for k, w in FORMEN[z.form].ziele.items() if k != "gemeinsam"}
    kante = 0.0
    if z.form == "yagi":
        kante, q["gewinn"], q["rueck"] = ECKEN[v["auslegung"]]
        q["_soll"] = 4.5 + 9.5 * math.log10(max(v["elemente"], 2)) + 1.5
    elif z.form == "quad":
        if v["elemente"] == 1:
            return {"resonanz": 1.0}, 0.0
        kante, q["gewinn"], q["rueck"] = 0.008, 0.07, 0.4
        q["_soll"] = 6.0 + 8.0 * math.log10(v["elemente"]) + 1.0
    elif z.form == "helix":
        q["gewinn"], q["_soll"], q["anpassung"], q["zirkular"] = 0.08, 11.5 + 8 * math.log10(v["windungen"] / 6) + 1.5, 0.4, 0.5
    elif z.form == "kleeblatt":
        q["zirkular"] = 0.35
    return q, kante


def stimme_ab(z: Drahtziel, masse=None, guete="normal", melde=None, abbruch=None, zwischen=None) -> Drahtentwurf:
    """Ändert die freien Maße, bis die Antenne auf der Wunschfrequenz sitzt, und rundet sie auf anzeichenbare Werte."""
    if z.form == "yagi" and masse is None and z.werte["elemente"] <= 6:       # kleine Yagis haben mehrere gute Aufteilungen: die beste nehmen
        k = []
        for n in range(3):
            q = replace(z, vorgaben={**z.vorgaben, "_start": n})
            k.append(_suche(q, None, "schnell", melde and (lambda a, t, n=n: melde(0.7 * (n + a / 0.7) / 4, t)), abbruch, zwischen))
        masse = min(k, key=lambda q: q[1])[0].masse
        e, _ = _suche(z, masse, guete, melde and (lambda a, t: melde(0.7 * (3 + a / 0.7) / 4, t)), abbruch, zwischen, True)
        schritte = e.schritte + sum(q.schritte for q, _ in k)
    else:
        e, _ = _suche(z, masse, guete, melde, abbruch, zwischen)
        schritte = e.schritte
    if "anpassung" in e.form.ziele and z.form != "helix" and masse is None or z.form == "yagi":
        g = _reflexion(e)
        m0 = startwerte(z)
        for laenge, abstand in ((1.0, 1.35), (1.03, 1.0), (0.97, 1.15), (1.0, 0.8)):      # hängt die Suche fest, von anderen Punkten aus neu beginnen
            if g < 0.2:
                break
            einheit = {q.key: q.einheit for q in e.form.masse(z.werte)}
            v = {k: w * (abstand if k.startswith(("x", "z")) else laenge if einheit.get(k) == "mm" else 1.0) for k, w in m0.items()}
            q, _ = _suche(z, v, guete, melde, abbruch, zwischen, gewinn=0.4)
            schritte += q.schritte
            if (h := _reflexion(q)) < g:
                e, g = q, h
    e = entwirf(z, gerundet(z, e.masse))
    e.schritte = schritte
    return e


def _reflexion(e: Drahtentwurf) -> float:
    z = e.geometrie.netz(e.ziel.lam / 24, e.ziel.leiter).loese(e.ziel.f).z
    return abs((z - e.ziel.z0) / (z + e.ziel.z0))


def _suche(z: Drahtziel, masse, guete, melde, abbruch, zwischen, nur_fein=False, gewinn=1.0):
    """Levenberg-Marquardt über die logarithmierten Maße; liefert Entwurf und verbliebene Abweichung."""
    start = startwerte(z)
    e = entwirf(z, masse)
    ziele, kante = _ziele(z)
    if "gewinn" in ziele:
        ziele["gewinn"] *= gewinn
    gruppen, u, o = _gruppen(e)
    basis = np.array([start[g[0]] for g in gruppen])
    if e.form.ziele.get("gemeinsam"):                                         # eigene Form: Verhältnisse bleiben, nur die Größe ändert sich
        basis = np.array([e.masse[gruppen[0][0]]])
    unten, oben = np.log(u), np.log(o)
    fest = dict(e.masse)

    def bei(x):
        m = dict(fest)
        for g, f in zip(gruppen, np.exp(x)):
            for k in g:
                m[k] = fest[k] * f if len(g) > 1 else basis[gruppen.index(g)] * f
        return entwirf(z, m)
    x = np.clip(np.log([e.masse[g[0]] / b for g, b in zip(gruppen, basis)]), unten, oben)
    x0 = x.copy()
    halt = 0.12 if z.form in ("kleeblatt", "helix") else 0.02 if len(gruppen) > 2 else 0.0      # hält unterbestimmte Maße nahe am Bewährten
    anzahl = 0
    stufen = [(24, 30 if z.form == "yagi" else 18), (FEINHEIT[guete], 5)] if guete != "schnell" else [(24, 24)]
    if nur_fein:
        stufen = stufen[-1:]
    for stufe, (feinheit, runden) in enumerate(stufen):
        h = z.lam / feinheit

        def rest(x):
            if abbruch and abbruch():
                raise Abgebrochen()
            return np.concatenate([_abweichung(bei(x), h, ziele, kante, stufe == 0 and len(stufen) > 1), halt * (x - x0)])
        r = rest(x)
        daempf, ruhe = 0.02, 0
        for runde in range(runden):
            if melde:
                melde((stufe + (runde + 1) / runden) / len(stufen) * 0.7, f"Maße werden abgestimmt, Schritt {anzahl + 1}")
            J = np.empty((len(r), len(x)))
            for i in range(len(x)):
                d = 1e-3 if x[i] + 1e-3 <= oben[i] else -1e-3
                y = x.copy()
                y[i] += d
                J[:, i] = (rest(y) - r) / d
            besser = False
            for _ in range(6):
                A = J.T @ J
                s = -np.linalg.solve(A + daempf * np.diag(np.diag(A) + 1e-6), J.T @ r)
                y = np.clip(x + np.clip(s, -0.08, 0.08), unten, oben)
                try:
                    q = rest(y)
                except ModellFehler:
                    q = None
                if q is not None and q @ q < r @ r:
                    fort = 1 - (q @ q) / (r @ r)
                    x, r, besser = y, q, True
                    daempf = max(daempf * 0.3, 1e-6)
                    break
                daempf *= 5
            anzahl += 1
            if zwischen:
                zwischen(bei(x))
            if not besser or r @ r < 1e-6:
                break
            ruhe = ruhe + 1 if fort < 0.01 else 0
            if ruhe >= 2:
                break
    e = bei(x)
    e.schritte = anzahl
    return e, float(r @ r)


def gerundet(z: Drahtziel, masse: dict) -> dict:
    """Maße so, wie man sie anzeichnen kann."""
    s = rundung(z.lam)
    einheit = {q.key: q.einheit for q in FORMEN[z.form].masse(z.werte)}
    return {k: round(float(v), 2) if einheit.get(k) == "" else round(round(v * 2) / 2, 1) if einheit.get(k) == "°" else round(round(v / s) * s, 2) for k, v in masse.items() if k in einheit}


# ---------------------------------------------------------------------------- Durchrechnen
def spline(x, y, xn) -> np.ndarray:
    """Natürlicher kubischer Spline durch komplexe Werte auf gleichmäßigen Stützstellen."""
    n, h = len(x), x[1] - x[0]
    A = np.zeros((n, n))
    A[0, 0] = A[-1, -1] = 1
    i = np.arange(1, n - 1)
    A[i, i - 1], A[i, i], A[i, i + 1] = 1, 4, 1
    b = np.zeros(n, complex)
    b[1:-1] = 6 * (y[2:] - 2 * y[1:-1] + y[:-2]) / h ** 2
    m = np.linalg.solve(A, b)
    k = np.clip(((xn - x[0]) / h).astype(int), 0, n - 2)
    a, c = (x[k + 1] - xn) / h, (xn - x[k]) / h
    return a * y[k] + c * y[k + 1] + ((a ** 3 - a) * m[k] + (c ** 3 - c) * m[k + 1]) * h ** 2 / 6


def bereich(e: Drahtentwurf, weit=False) -> tuple[float, float]:
    """Frequenzbereich der Diagramme. weit: auch suchen, ob die Antenne ganz woanders schwingt (von Hand geänderte Maße)."""
    f, b = e.ziel.f, e.form.band
    a, o = f * (1 - b), f * (1 + b)
    if weit:
        fs = np.linspace(0.45, 1.9, 59) * f
        n = _netz(e, fs[-1], "schnell")
        s = np.abs([(q.z - e.ziel.z0) / (q.z + e.ziel.z0) for q in map(n.loese, fs)])
        i = [k for k in range(1, len(s) - 1) if s[k] <= s[k - 1] and s[k] < s[k + 1]]
        if i:
            k = min(i, key=lambda k: s[k] + 0.35 * abs(math.log(fs[k] / f)))
            a, o = min(a, fs[k] * (1 - b)), max(o, fs[k] * (1 + b))
    return a, o


def rechne(e: Drahtentwurf, guete="normal", weit=False, punkte=41, melde=None, abbruch=None, f_bereich=None) -> Ergebnis:
    """Frequenzgang, Richtdiagramme und Ströme."""
    t0 = time.time()
    z = e.ziel
    fa, fb = f_bereich or bereich(e, weit)
    punkte = min(81, max(punkte, round(punkte * math.log(fb / fa) / math.log((1 + e.form.band) / (1 - e.form.band)))))
    f = np.linspace(fa, fb, punkte)
    netz = _netz(e, max(z.f, math.sqrt(fa * fb)), guete)
    T, P = np.meshgrid(THETA, PHI, indexing="ij")
    zin, muster, eta, strom = np.empty(punkte, complex), [], np.empty(punkte), np.empty((punkte, len(netz.L), 2))
    for i, fi in enumerate(f):
        if abbruch and abbruch():
            raise Abgebrochen()
        if melde and i % 3 == 0:
            melde(0.7 + 0.3 * i / punkte, "Frequenzgang und Abstrahlung werden berechnet")
        l = netz.loese(fi)
        zin[i], eta[i] = l.z, l.wirkungsgrad
        et, ep = l.fern(T, P)
        u = np.abs(et) ** 2 + np.abs(ep) ** 2
        g = abs((l.z - z.z0) / (l.z + z.z0))
        muster.append(Muster(float(fi), u / max(_kugelmittel(u), 1e-300), et, ep, float(eta[i]), float(1 - min(1, g * g))))
        strom[i] = np.abs(l.strom) / math.sqrt(max(abs(1 + z.z0 / l.z) ** 2 / (8 * z.z0), 1e-30))     # A bei 1 W angebotener Leistung
    fein = np.linspace(fa, fb, 401)
    s11 = spline(f, (zin - z.z0) / (zin + z.z0), fein)
    s11 *= np.minimum(1, 0.9999 / np.maximum(np.abs(s11), 1e-12))
    q = Ergebnis(fein, s11, z.z0, f, eta, muster, {}, np.zeros(2), np.zeros(2), 0.0, (0, 0), len(netz.L), punkte, guete=guete)
    q.resonanzen = resonanzen_suchen(q)
    q.netz, q.strom_draht = netz, strom
    q.dauer = time.time() - t0
    return q


def resonanz(e: Ergebnis, f: float, grenze=-14.0) -> Resonanz:
    """Betriebsfrequenz der Antenne: die Wunschfrequenz, wenn sie dort gut angepasst ist, sonst die nächste Resonanz."""
    s = float(np.interp(f, e.f, e.s11_db))
    if s <= grenze and e.f[0] < f < e.f[-1]:
        i = int(np.argmin(np.abs(e.f - f)))
        return Resonanz(float(f), s, float(np.interp(f, e.f, e.abgestrahlt)), _band(e.f, e.s11_db, i, -10), _band(e.f, e.s11_db, i, -6))
    return min(e.resonanzen, key=lambda r: abs(math.log(r.f / f)) * 6 - min(-r.s11, 15) / 15)


def polarisation(m: Muster, rundum=False) -> tuple[str, float]:
    """Drehsinn und Achsenverhältnis in dB in der stärksten Richtung, bei Rundstrahlern gemittelt über die Waagerechte."""
    if rundum:
        r, l = (math.sqrt(float((np.abs(q) ** 2).mean())) for q in zirkular(m.e_theta[len(THETA) // 2], m.e_phi[len(THETA) // 2]))
        ar = 20 * math.log10((r + l) / max(abs(r - l), 1e-3 * (r + l)))
        return ("rechtsdrehend (RHCP)" if r > l else "linksdrehend (LHCP)") + (", elliptisch" if ar > 3 else ""), ar
    i, j = np.unravel_index(int(np.argmax(m.richtfaktor)), m.richtfaktor.shape)
    et, ep = m.e_theta[i, j], m.e_phi[i, j]
    r, l = zirkular(et, ep)
    ar = float(achsenverhaeltnis_db(et, ep))
    if ar > 10:
        w = "waagerecht" if abs(ep) > 2 * abs(et) else "senkrecht" if abs(et) > 2 * abs(ep) else "schräg"
        if i in (0, len(THETA) - 1):
            w = "linear"
        return f"linear, {w}" if w != "linear" else "linear", ar
    return ("rechtsdrehend (RHCP)" if abs(r) > abs(l) else "linksdrehend (LHCP)") + (", elliptisch" if ar > 3 else ""), ar


__all__ = ["DRAHTMATERIAL", "ETA0", "FORMEN", "ISOLIERUNG", "Drahtentwurf", "Drahtziel", "bereich", "entwirf", "polarisation", "rechne", "replace", "startwerte", "stimme_ab", "z0_ueblich"]

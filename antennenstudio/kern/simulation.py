"""Führt die Feldrechnung durch und wertet sie aus: Anpassung, abgestrahlte Leistung, Richtdiagramm, ideale Frequenz."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import feld
from .aufbau import GUETEN, RAND, Aufbau, baue
from .feld import C0, ETA0, SCHLOSS
from .fernfeld import Huelle
from .modell import Modell, ModellFehler


class Abgebrochen(Exception):
    pass


THETA = np.radians(np.arange(0, 181, 5.0))
PHI = np.radians(np.arange(0, 360, 5.0))


@dataclass
class Resonanz:
    f: float                      # Hz
    s11: float                    # dB
    anteil: float                 # abgestrahlter Anteil der zugeführten Leistung, 0..1
    band: tuple[float, float]     # Bereich mit S11 < -10 dB (oder leer: gleiche Werte)
    band6: tuple[float, float]


@dataclass
class Muster:
    """Richtdiagramm bei einer Frequenz; theta von der Platinen-Oberseite aus (0 = senkrecht nach oben)."""
    f: float
    richtfaktor: np.ndarray       # (theta, phi) linear
    e_theta: np.ndarray
    e_phi: np.ndarray
    wirkungsgrad: float           # Strahlungswirkungsgrad 0..1 (ohne Fehlanpassung)
    anpassung: float              # 1 - |S11|²

    @property
    def d_max(self) -> float:
        return float(self.richtfaktor.max())

    @property
    def gewinn(self) -> float:    # dBi, ohne Fehlanpassung
        return 10 * math.log10(max(self.d_max * self.wirkungsgrad, 1e-6))

    @property
    def gewinn_real(self) -> float:
        return 10 * math.log10(max(self.d_max * self.wirkungsgrad * self.anpassung, 1e-6))

    @property
    def hauptrichtung(self) -> tuple[float, float]:
        i, j = np.unravel_index(int(np.argmax(self.richtfaktor)), self.richtfaktor.shape)
        return float(np.degrees(THETA[i])), float(np.degrees(PHI[j]))


@dataclass
class Ergebnis:
    f: np.ndarray                 # Hz, feines Raster
    s11: np.ndarray               # komplex
    z0: float
    f_rad: np.ndarray             # Hz, Stützstellen der Abstrahlung
    eta: np.ndarray               # Strahlungswirkungsgrad an den Stützstellen
    muster: list[Muster]
    stroeme: dict                 # Lage -> (Jx, Jy) komplex (nf, nx, ny) auf Zellmitten
    x: np.ndarray                 # Gitterlinien in mm (Lage der Ströme, gedrehtes System)
    y: np.ndarray
    drehung: float
    mitte: tuple
    zellen: int = 0
    schritte: int = 0
    dauer: float = 0.0
    abfall_db: float = 0.0        # erreichter Energieabfall
    vollstaendig: bool = True
    guete: str = "normal"
    resonanzen: list[Resonanz] = field(default_factory=list)

    @property
    def zin(self) -> np.ndarray:
        return self.z0 * (1 + self.s11) / (1 - self.s11)

    @property
    def s11_db(self) -> np.ndarray:
        return 20 * np.log10(np.maximum(np.abs(self.s11), 1e-6))

    @property
    def vswr(self) -> np.ndarray:
        g = np.minimum(np.abs(self.s11), 0.9999)
        return (1 + g) / (1 - g)

    @property
    def eta_fein(self) -> np.ndarray:
        return np.clip(np.interp(self.f, self.f_rad, self.eta), 0, 1)

    @property
    def abgestrahlt(self) -> np.ndarray:
        """Anteil der vom Sender angebotenen Leistung, der als Welle abgeht (0..1)."""
        return np.clip(1 - np.abs(self.s11) ** 2, 0, 1) * self.eta_fein

    def empfangen_dbm(self, feldstaerke=1.0) -> np.ndarray:
        """Leistung am 50-Ohm-Empfänger in dBm, wenn aus der besten Richtung eine Welle mit der Feldstärke (V/m) eintrifft."""
        d = np.interp(self.f, self.f_rad, [m.d_max for m in self.muster])
        a = (C0 / self.f) ** 2 / (4 * np.pi) * d * self.abgestrahlt
        return 10 * np.log10(np.maximum(feldstaerke ** 2 / ETA0 * a * 1e3, 1e-15))

    @property
    def ideal(self) -> Resonanz:
        return self.resonanzen[0]

    def bei(self, f) -> int:
        """Nummer der nächstgelegenen Stützstelle der Abstrahlung."""
        return int(np.argmin(np.abs(self.f_rad - f)))

    def z_bei(self, f) -> complex:
        return complex(np.interp(f, self.f, self.zin.real), np.interp(f, self.f, self.zin.imag))


def puls(dt, f_min, f_max):
    """Gaußpuls mit Träger; das Spektrum fällt an den Bereichsgrenzen auf etwa -15 dB ab."""
    f0, b = (f_min + f_max) / 2, (f_max - f_min) / 2
    tau = 1.32 / (2 * math.pi * b) * 1.4
    t0 = 4.2 * tau
    n = int(2 * t0 / dt) + 1
    t = (np.arange(n) + 0.5) * dt - t0
    q = np.exp(-0.5 * (t / tau) ** 2) * np.sin(2 * math.pi * f0 * t)
    return q.astype(np.float32)


def _pml(d, dt):
    """Beiwerte der CPML für eine Achse mit den Zellgrößen d (m)."""
    n, m = len(d), RAND
    aus = []
    for halb in (0.0, 0.5):
        lage = np.arange(n + 1) + halb
        tief = np.maximum(np.maximum(m - lage, lage - (n - m)), 0) / m
        g = np.where(np.arange(n + 1) < n / 2, d[0], d[-1])
        sig = 0.8 * 4 / (ETA0 * g) * tief ** 3
        alpha = 0.02 * (1 - tief)
        b = np.where(tief > 0, np.exp(-(sig + alpha) * dt / feld.EPS0), 0)
        c = np.where(tief > 0, sig / np.maximum(sig + alpha, 1e-12) * (b - 1), 0)
        aus += [b.astype(np.float32), c.astype(np.float32)]
    return aus


def rechne(modell: Modell, f_min: float, f_max: float, guete="normal", punkte=25, f_ziel=None, melde=None, abbruch=None, strom=True,
           zwischen=None, max_wellen=None, f_fest=()) -> Ergebnis:
    """Simuliert die Platine von f_min bis f_max (Hz).

    melde(Anteil 0..1, Text) berichtet, abbruch() -> True bricht ab, zwischen(f, s11) bekommt laufend das vorläufige Spektrum.
    f_ziel (wichtigste Frequenz) und f_fest werden als Stützstellen der Abstrahlung aufgenommen.
    """
    g = GUETEN[guete] if isinstance(guete, str) else guete
    if not 0 < f_min < f_max:
        raise ModellFehler("Der Frequenzbereich ist ungültig.")
    melde = melde or (lambda *_: None)
    beginn = time.time()
    melde(0.0, "Gitter wird aufgebaut")
    a = baue(modell, f_min, f_max, g, f_ziel)
    f_rad = np.linspace(f_min, f_max, punkte)
    for f in [f_ziel, *f_fest]:                                              # diese Frequenzen treffen genau eine Stützstelle
        if f and f_min < f < f_max:
            f_rad[int(np.argmin(np.abs(f_rad - f)))] = f
    lauf = _Lauf(a, f_min, f_max, f_rad, strom)
    f = np.linspace(f_min, f_max, 1001)
    ziel = 10 ** (-g.abfall_db / 10)
    grenze = int((max_wellen or 90) / ((f_min + f_max) / 2) / a.dt) + len(lauf.quelle)
    lauf.platz(grenze)
    emax, e, letzte = 0.0, 0.0, time.time()
    f_pruef, pruefen_ab = np.linspace(f_min, f_max, 240), 0
    while lauf.n < grenze:
        if abbruch is not None and abbruch():
            raise Abgebrochen
        e = lauf.weiter(max(8 * lauf.takt, 120))
        if not np.isfinite(e):
            raise ModellFehler("Die Rechnung ist instabil geworden. Bitte eine andere Genauigkeit wählen.")
        emax = max(emax, e)
        fertig = lauf.n > len(lauf.quelle) and e < ziel * emax
        if fertig and e > 1e-5 * emax and lauf.n >= pruefen_ab:              # schmale Resonanzen klingen langsamer ab als die Gesamtenergie
            fertig = lauf.rest(f_pruef) < g.rest
            pruefen_ab = lauf.n + max(300, lauf.n // 12)
        elif lauf.n < pruefen_ab:
            fertig = False
        db = -10 * math.log10(max(e / emax, 1e-12)) if emax else 0
        teil = lauf.n / len(lauf.quelle) * 0.25 if lauf.n < len(lauf.quelle) else 0.25 + 0.75 * min(1, max(db, 0) / g.abfall_db)
        melde(min(teil, 0.99), f"Feldrechnung, {a.zellen / 1000:.0f} Tsd. Zellen")
        if zwischen is not None and lauf.n > len(lauf.quelle) and time.time() - letzte > 0.4:
            letzte = time.time()
            zwischen(f, lauf.s11(f, False))
        if fertig:
            break
    melde(0.99, "Auswertung")
    q = _auswerten(lauf, f, f_rad, strom)
    q.dauer, q.guete = time.time() - beginn, g.name
    q.abfall_db = -10 * math.log10(max(e / emax, 1e-12)) if emax else 0
    q.vollstaendig = e < ziel * emax * 1.01 and lauf.rest(f_pruef) < 3 * g.rest
    q.resonanzen = resonanzen_suchen(q)
    return q


def rechne_platine(modell: Modell, f_min, f_max, guete="normal", punkte=31, melde=None, abbruch=None, zwischen=None) -> Ergebnis:
    """Fertige Platine mit unbekannter Frequenz: Ein grober Durchlauf findet die Resonanzen, der zweite rechnet genau und legt
    Richtdiagramm und Verluste auf diese Frequenzen."""
    melde = melde or (lambda *_: None)
    grob = rechne(modell, f_min, f_max, "schnell", 13, melde=lambda a, t: melde(0.25 * a, "Resonanzen suchen, " + t), abbruch=abbruch, strom=False, zwischen=zwischen)
    f = [r.f for r in grob.resonanzen if r.anteil > 0.1][:4] or [grob.ideal.f]
    return rechne(modell, f_min, f_max, guete, punkte, f[0], lambda a, t: melde(0.25 + 0.75 * a, "Genaue Rechnung, " + t), abbruch, True, zwischen, f_fest=f[1:])


class _Lauf:
    """Felder und laufende Fourier-Summen einer Rechnung."""

    def __init__(self, a: Aufbau, f_min, f_max, f_rad, strom):
        self.a, self.n = a, 0
        form = (len(a.x), len(a.y), len(a.z))
        self.felder = [np.zeros(form, np.float32) for _ in range(6)]
        self.d = [np.diff(q) for q in (a.x, a.y, a.z)]
        r, rh = [], []
        for d in self.d:
            r.append(np.append(1 / d, 0).astype(np.float32))
            q = np.empty(len(d) + 1)
            q[1:-1] = (d[1:] + d[:-1]) / 2
            q[0], q[-1] = d[0], d[-1]
            rh.append((1 / q).astype(np.float32))
        self.gitter = (*r, *rh, np.float32(C0 * a.dt), RAND)
        self.pml = [q for d in self.d for q in _pml(d, a.dt)]
        nx, ny, nz = form
        self.psi = (np.zeros((4, 2 * RAND, ny, nz), np.float32), np.zeros((4, nx, 2 * RAND, nz), np.float32), np.zeros((4, nx, ny, 2 * RAND), np.float32))
        self.pol = np.zeros((3, nx, ny, a.pol[1].shape[2]), np.float32)
        self.quelle = puls(a.dt, f_min, f_max)
        self.takt = max(1, int(1 / (5.0 * f_max) / a.dt))                    # Abtastschritt der Fourier-Summen
        self.huelle = Huelle(a.x, a.y, a.z, RAND + 2, f_rad)
        self.f_rad = f_rad
        self.strom = [(name, k) for name, k, *_ in a.lagen] if strom else []
        self.js = np.zeros((len(self.strom), 2, len(f_rad), nx, ny), np.complex64)

    def platz(self, n):
        n += 2000
        self.q = np.zeros(n, np.float32)
        m = min(n, len(self.quelle))
        self.q[:m] = self.quelle[:m]
        self.u = np.zeros(n, np.float32)

    def weiter(self, n) -> float:
        a = self.a
        p = a.port
        ziel = self.n + n
        with SCHLOSS:
            while self.n < ziel:
                feld.schritte(self.n, self.takt, *self.felder, *a.klassen, *a.tabellen, *self.gitter, *self.pml, *self.psi, self.pol, *a.pol,
                              p["pk"], p["pi"], p["pj"], p["pl"], p["pca"], p["pcb"], p["pcs"], p["pdl"], self.q, self.u)
                self.n += self.takt
                te, th = self.n * a.dt, (self.n - 0.5) * a.dt
                self.huelle.nimm(self.felder, te, th, self.takt * a.dt)
                if self.strom:
                    w = np.exp(-2j * np.pi * self.f_rad * th) * self.takt * a.dt
                    hx, hy = self.felder[3], self.felder[4]
                    for s, (_, k) in enumerate(self.strom):
                        self.js[s, 0] -= (w[:, None, None] * (hy[None, :, :, k] - hy[None, :, :, k - 1])).astype(np.complex64)
                        self.js[s, 1] += (w[:, None, None] * (hx[None, :, :, k] - hx[None, :, :, k - 1])).astype(np.complex64)
            return float(feld.energie(*self.felder, *(d.astype(np.float32) for d in self.d)))

    def _dft(self, f, folge):
        """Fourier-Summe einer Zeitreihe mit Abtastung bei (m + 1/2)·dt."""
        s = max(1, self.takt // 3)                                           # zusammenfassen spart Zeit, das Band ist viel schmaler
        n = len(folge) // s * s
        kurz = folge[:n].astype(np.float64).reshape(-1, s).mean(1)
        t = (np.arange(len(kurz)) * s + s / 2) * self.a.dt
        w = np.sinc(f * s * self.a.dt)                                       # Mittelung zurückrechnen
        aus = np.empty(len(f), complex)
        for m in range(0, len(f), 128):
            aus[m:m + 128] = np.exp(-2j * np.pi * np.outer(f[m:m + 128], t)) @ kurz
        return aus * s * self.a.dt / w

    def spannungen(self, f, fortsetzen=True):
        u = self.u[:self.n]
        q = self._dft(np.asarray(f, float), self.q[:len(self.quelle)])
        v = self._dft(np.asarray(f, float), u)
        if fortsetzen and (t := self._ausklang(np.asarray(f, float), u)) is not None:
            v = v + t
        return q, v

    def rest(self, f) -> float:
        """Größter Anteil, der dem Spektrum durch das Ende der Rechnung noch fehlt (Reflexionsfaktor, 0..1)."""
        q = self._dft(f, self.q[:len(self.quelle)])
        t = self._ausklang(f, self.u[:self.n])
        return 1.0 if t is None else float(np.max(2 * np.abs(t) / np.abs(q)))

    def s11(self, f, fortsetzen=True):
        q, v = self.spannungen(f, fortsetzen)
        return 2 * v / q - 1

    def _ausklang(self, f, u):
        """Setzt das Nachschwingen über das Rechenende hinaus fort (abklingende Schwingungen, Matrix-Pencil-Verfahren).

        None, wenn sich dafür noch keine verlässliche Beschreibung ergibt.
        """
        m0 = int(len(self.quelle) * 1.02)
        s = max(1, self.takt)
        tail = u[m0:]
        n = len(tail) // s
        if n < 60:
            return None
        y = tail[:n * s].astype(np.float64).reshape(n, s).mean(1)[-400:]
        n = len(y)
        if np.abs(y).max() < 1e-9:
            return 0.0
        L = n // 3
        Y = np.lib.stride_tricks.sliding_window_view(y, L + 1)
        _, sv, vh = np.linalg.svd(Y, full_matrices=False)
        m = min(int((sv > sv[0] * 2e-3).sum()), 16)
        V = vh[:m].T
        pole = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
        pole = pole[(np.abs(pole) < 0.99999) & (np.abs(pole) > 0.3)]
        if not len(pole):
            return None
        A = pole[None, :] ** np.arange(n)[:, None]
        amp, *_ = np.linalg.lstsq(A, y.astype(complex), rcond=None)
        if np.abs(A @ amp - y).std() > 0.25 * np.abs(y).std():               # passt nicht: lieber nichts hinzudichten
            return None
        T = s * self.a.dt
        t0 = self.n - (len(tail) - len(tail) // s * s)                       # Ende der angepassten Folge
        e = np.exp(-2j * np.pi * f[:, None] * T)
        folge = (amp * pole ** n)[None, :] / (1 - pole[None, :] * e)
        return (folge.sum(1) * np.exp(-2j * np.pi * f * (t0 + s / 2) * self.a.dt)) * T / np.sinc(f * T)


def _auswerten(lauf: _Lauf, f, f_rad, strom) -> Ergebnis:
    a = lauf.a
    z0 = a.port["z0"]
    s11 = lauf.s11(f)
    q, v = lauf.spannungen(f_rad)
    s_rad = 2 * v / q - 1
    # Die Fourier-Summen der Hülle enden mit der Rechnung; deshalb zählt für den Wirkungsgrad die bis dahin aufgenommene Leistung
    qk, vk = lauf.spannungen(f_rad, False)
    zu = np.abs(qk) ** 2 / (8 * z0) * (1 - np.abs(2 * vk / qk - 1) ** 2)
    ab = lauf.huelle.leistung()
    eta = np.where(zu > 1e-4 * np.abs(qk) ** 2 / (8 * z0), ab / np.maximum(zu, 1e-300), np.nan)
    gut = np.isfinite(eta)
    eta = np.interp(f_rad, f_rad[gut], eta[gut]) if gut.any() else np.zeros(len(f_rad))
    eta = np.clip(eta, 0, 1)
    muster = []
    dreh = math.radians(a.drehung)
    for n, fr in enumerate(f_rad):
        et, ep = lauf.huelle.fern(n, THETA, (PHI - dreh))                    # im gedrehten Rechensystem liegt phi um die Drehung verschoben
        u = np.abs(et) ** 2 + np.abs(ep) ** 2
        mittel = _kugelmittel(u)
        muster.append(Muster(float(fr), u / max(mittel, 1e-300), et, ep, float(eta[n]), float(1 - min(1, abs(s_rad[n]) ** 2))))
    stroeme = {}
    if strom:
        nx, ny = len(a.x) - 1, len(a.y) - 1
        for s, (name, _) in enumerate(lauf.strom):
            # Hy liegt auf x-Kanten (i+1/2, j), Hx auf y-Kanten (i, j+1/2)
            jx = lauf.js[s, 0][:, :nx, :]
            jy = lauf.js[s, 1][:, :, :ny]
            bezug = (np.abs(q) / math.sqrt(8 * z0) * ETA0)[:, None, None]
            stroeme[name] = ((jx[:, :, 1:] + jx[:, :, :-1]) / 2 / bezug, (jy[:, 1:] + jy[:, :-1]) / 2 / bezug)      # A/m bei 1 W angebotener Leistung
    return Ergebnis(f, s11, z0, f_rad, eta, muster, stroeme, a.x * 1e3, a.y * 1e3, a.drehung, a.mitte, a.zellen, lauf.n)


def _kugelmittel(u) -> float:
    w = np.sin(THETA)
    dt = THETA[1] - THETA[0]
    pol = 1 - math.cos(dt / 2)                                               # Kappen an den Polen
    g = 2 * w * math.sin(dt / 2)
    g[0] = g[-1] = pol
    return float((u.mean(1) * g).sum() / g.sum())


def resonanzen_suchen(e: Ergebnis) -> list[Resonanz]:
    """Alle nutzbaren Frequenzen, die beste zuerst (höchster abgestrahlter Anteil)."""
    p, s = e.abgestrahlt, e.s11_db
    n = len(p)
    kand = [i for i in range(1, n - 1) if s[i] <= s[i - 1] and s[i] < s[i + 1] and s[i] < -1.0]
    kand += [i for i in range(1, n - 1) if p[i] >= p[i - 1] and p[i] > p[i + 1] and p[i] > 0.05 and not any(abs(i - k) < 0.05 * n for k in kand)]
    if not kand:
        kand = [int(np.argmax(p))]
    aus = []
    for i in kand:
        aus.append(Resonanz(_scheitel(e.f, s, i), float(s[i]), float(p[i]), _band(e.f, s, i, -10), _band(e.f, s, i, -6)))
    aus.sort(key=lambda r: -r.anteil)
    # Oberwellen strahlen oft fast genauso gut: Als ideal gilt die tiefste Frequenz, die nahe an die beste herankommt
    grund = min((r for r in aus if r.anteil >= 0.88 * aus[0].anteil), key=lambda r: r.f)
    aus.remove(grund)
    return [grund, *aus][:8]


def _scheitel(f, s, i) -> float:
    if 0 < i < len(s) - 1:
        a, b, c = s[i - 1], s[i], s[i + 1]
        q = a - 2 * b + c
        if q > 1e-9:
            return float(f[i] + min(max(0.5 * (a - c) / q, -1), 1) * (f[1] - f[0]))
    return float(f[i])


def _band(f, s, i, grenze) -> tuple[float, float]:
    if s[i] > grenze:
        return float(f[i]), float(f[i])
    a = b = i
    while a > 0 and s[a - 1] <= grenze:
        a -= 1
    while b < len(s) - 1 and s[b + 1] <= grenze:
        b += 1
    u = f[a] if a == 0 else np.interp(grenze, [s[a], s[a - 1]], [f[a], f[a - 1]])
    v = f[b] if b == len(s) - 1 else np.interp(grenze, [s[b], s[b + 1]], [f[b], f[b + 1]])
    return float(u), float(v)

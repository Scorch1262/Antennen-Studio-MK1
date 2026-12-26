"""Feldrechnung für Drahtantennen: Momentenmethode mit dreieckförmigen Stromverläufen entlang dünner Drähte."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .feld import C0, ETA0, SCHLOSS

MU0 = 4e-7 * math.pi
EPS0 = 1 / (MU0 * C0 * C0)
_OPT = dict(fastmath=False, nogil=True, cache=True)
_G2 = np.polynomial.legendre.leggauss(2)
_G3 = np.polynomial.legendre.leggauss(3)
_G4 = np.polynomial.legendre.leggauss(4)
_G8 = np.polynomial.legendre.leggauss(8)
X2, G2 = (_G2[0] + 1) / 2, _G2[1] / 2
X3, G3 = (_G3[0] + 1) / 2, _G3[1] / 2
X4, G4 = (_G4[0] + 1) / 2, _G4[1] / 2
X8, G8 = (_G8[0] + 1) / 2, _G8[1] / 2
_G16 = np.polynomial.legendre.leggauss(16)
_U = (_G16[0] + 1) / 2
XR, GR = _U * _U * _U * (10 - 15 * _U + 6 * _U * _U), _G16[1] / 2 * 30 * (_U * (1 - _U)) ** 2      # zu den Enden hin verdichtet


@njit(**_OPT)
def _paar_roh(p0, t, L, a, k, p, q, x4, g4, x3, g3, x8, g8, xr, gr, aus):
    """Integrale der Greenschen Funktion über zwei Abschnitte, gewichtet mit den Dreiecksfunktionen (Anfang, Ende)."""
    aus[:] = 0
    dx = p0[p] + 0.5 * L[p] * t[p] - p0[q] - 0.5 * L[q] * t[q]
    ab = math.sqrt(dx[0] ** 2 + dx[1] ** 2 + dx[2] ** 2)
    r2 = a[p] * a[p] if p == q else 0.5 * (a[p] * a[p] + a[q] * a[q])
    weit = L[p] + L[q]
    if ab > 2.0 * weit:
        for i in range(3):
            for j in range(3):
                d2 = r2
                for c in range(3):
                    v = p0[p, c] + x3[i] * L[p] * t[p, c] - p0[q, c] - x3[j] * L[q] * t[q, c]
                    d2 += v * v
                R = math.sqrt(d2)
                w = g3[i] * g3[j] * L[p] * L[q] / R
                e = complex(math.cos(k * R) * w, -math.sin(k * R) * w)
                aus[0, 0] += e * (1 - x3[i]) * (1 - x3[j])
                aus[0, 1] += e * (1 - x3[i]) * x3[j]
                aus[1, 0] += e * x3[i] * (1 - x3[j])
                aus[1, 1] += e * x3[i] * x3[j]
        return
    # nahe Abschnitte: 1/R entlang der Quelle geschlossen, der glatte Rest (e^-jkR - 1)/R in Stützstellen
    # berühren sich die Abschnitte, hat das Potential an den Enden eine Spitze: dort liegen die Stützstellen dichter
    dicht = ab < 0.75 * weit
    xa, ga = (xr, gr) if dicht else (x8, g8)
    for i in range(len(xa)):
        s0 = 0.0
        b2 = 0.0
        for c in range(3):
            v = p0[p, c] + xa[i] * L[p] * t[p, c] - p0[q, c]
            s0 += v * t[q, c]
            b2 += v * v
        d = math.sqrt(max(b2 - s0 * s0, 0.0) + r2)
        u1, u2 = -s0, L[q] - s0
        j0 = math.asinh(u2 / d) - math.asinh(u1 / d)
        j1 = (math.sqrt(u2 * u2 + d * d) - math.sqrt(u1 * u1 + d * d) + s0 * j0) / L[q]
        w0, w1 = complex(j0 - j1, 0.0), complex(j1, 0.0)
        for j in range(4):
            u = x4[j] * L[q] - s0
            R = math.sqrt(u * u + d * d)
            e = complex((math.cos(k * R) - 1) / R, -math.sin(k * R) / R) * (g4[j] * L[q])
            w0 += e * (1 - x4[j])
            w1 += e * x4[j]
        g = ga[i] * L[p]
        aus[0, 0] += g * (1 - xa[i]) * w0
        aus[0, 1] += g * (1 - xa[i]) * w1
        aus[1, 0] += g * xa[i] * w0
        aus[1, 1] += g * xa[i] * w1


@njit(**_OPT)
def _paar(p0, t, L, a, k, p, q, x4, g4, x3, g3, x8, g8, xr, gr, aus):
    """Außen wird über den kürzeren Abschnitt summiert, der längere ist geschlossen integriert: genau auch bei sehr ungleichen Längen."""
    if L[p] <= L[q]:
        _paar_roh(p0, t, L, a, k, p, q, x4, g4, x3, g3, x8, g8, xr, gr, aus)
    else:
        _paar_roh(p0, t, L, a, k, q, p, x4, g4, x3, g3, x8, g8, xr, gr, aus)
        aus[0, 1], aus[1, 0] = aus[1, 0], aus[0, 1]


@njit(parallel=True, **_OPT)
def _fuellen(p0, t, L, a, k, zl, x4, g4, x3, g3, x8, g8, xr, gr, W):
    """Wechselwirkung aller Abschnitts-Enden: W[p, q, e, f] in Ohm."""
    n = len(L)
    fa, fp = 1j * k * ETA0 / (4 * math.pi), ETA0 / (1j * k * 4 * math.pi)
    for p in prange(n):
        m = np.empty((2, 2), np.complex128)
        for q in range(p, n):
            _paar(p0, t, L, a, k, p, q, x4, g4, x3, g3, x8, g8, xr, gr, m)
            if p == q:                                                        # der Wert hängt nicht von der Zählrichtung ab
                m[0, 1] = m[1, 0] = 0.5 * (m[0, 1] + m[1, 0])
            phi = (m[0, 0] + m[0, 1] + m[1, 0] + m[1, 1]) * fp / (L[p] * L[q])
            tt = t[p, 0] * t[q, 0] + t[p, 1] * t[q, 1] + t[p, 2] * t[q, 2]
            for e in range(2):
                for f in range(2):
                    v = fa * tt * m[e, f] + (phi if e == f else -phi)
                    if p == q:
                        v += zl[p] * L[p] * (1 / 3 if e == f else 1 / 6)
                    W[p, q, e, f] = v
                    W[q, p, f, e] = v


@njit(**_OPT)
def _sammeln(W, h_seg, h_ende, h_vz, h_basis, Z):
    """Setzt die Abschnitts-Enden zu den durchgehenden Stromfunktionen zusammen."""
    n = len(h_seg)
    for i in range(n):
        for j in range(n):
            Z[h_basis[i], h_basis[j]] += h_vz[i] * h_vz[j] * W[h_seg[i], h_seg[j], h_ende[i], h_ende[j]]


@njit(parallel=True, **_OPT)
def _fernfeld(p0, t, L, i0, i1, k, ri, x2, g2, aus):
    """Vektor-Fernfeld (ohne e^-jkr/r) in den Richtungen ri (n, 3)."""
    for n in prange(ri.shape[0]):
        vx = vy = vz = 0j
        for s in range(len(L)):
            c = 0j
            for g in range(2):
                b = x2[g] * L[s]
                ph = k * ((p0[s, 0] + b * t[s, 0]) * ri[n, 0] + (p0[s, 1] + b * t[s, 1]) * ri[n, 1] + (p0[s, 2] + b * t[s, 2]) * ri[n, 2])
                c += g2[g] * L[s] * (i0[s] * (1 - x2[g]) + i1[s] * x2[g]) * complex(math.cos(ph), math.sin(ph))
            vx += c * t[s, 0]
            vy += c * t[s, 1]
            vz += c * t[s, 2]
        aus[n, 0], aus[n, 1], aus[n, 2] = vx, vy, vz


@dataclass
class Leiter:
    """Elektrische Eigenschaften eines Drahtes."""
    d: float                      # Durchmesser in mm
    sigma: float = 58e6           # S/m
    mur: float = 1.0
    iso: float = 0.0              # Dicke der Isolierung in mm
    iso_er: float = 1.0

    @property
    def radius(self) -> float:
        """Wirksamer Radius in m; eine Isolierung vergrößert die Kapazität des Drahtes."""
        a = self.d / 2000
        return a * ((a + self.iso / 1000) / a) ** (1 - 1 / self.iso_er) if self.iso > 0 else a

    def belag(self, f) -> complex:
        """Längsimpedanz in Ohm/m: Skineffekt und der Zusatzbelag durch die Isolierung."""
        a, w = self.d / 2000, 2 * math.pi * f
        rs = math.sqrt(w * MU0 * self.mur / (2 * self.sigma))
        rdc = 1 / (self.sigma * math.pi * a * a)
        rac = rs / (2 * math.pi * a)
        z = complex(math.hypot(rdc, rac), rac)
        if self.iso > 0:
            z += 1j * w * MU0 / (2 * math.pi) * (1 - 1 / self.iso_er) * math.log((a + self.iso / 1000) / a)
        return z


class Drahtnetz:
    """Drähte als Streckenzüge mit gemeinsamen Knoten. Einspeisung an einem Knoten, am Ende eines bestimmten Abschnitts."""

    def __init__(self):
        self._orte = {}
        self.punkte = []
        self.abschnitte = []                     # (Knoten a, Knoten b, Leiter)
        self.speisung = None                     # (Knoten, Nummer des Abschnitts)

    def knoten(self, p) -> int:
        """p in mm; Punkte innerhalb von 1 µm fallen zusammen."""
        s = tuple(int(round(float(c) * 1000)) for c in p)
        for d in ((0, 0, 0), *_NACHBARN):
            n = self._orte.get((s[0] + d[0], s[1] + d[1], s[2] + d[2]))
            if n is not None:
                return n
        self._orte[s] = len(self.punkte)
        self.punkte.append([float(c) for c in p])
        return len(self.punkte) - 1

    def zug(self, punkte, leiter: Leiter) -> list[int]:
        k = [self.knoten(p) for p in punkte]
        nr = []
        for a, b in zip(k[:-1], k[1:]):
            if a != b:
                nr.append(len(self.abschnitte))
                self.abschnitte.append((a, b, leiter))
        return nr

    def speise(self, p, abschnitt=None):
        """Quelle am Knoten p; bei mehr als zwei Drähten am Knoten liegt sie in Reihe zum genannten Abschnitt."""
        n = self.knoten(p)
        if abschnitt is None:
            abschnitt = next(i for i, s in enumerate(self.abschnitte) if n in s[:2])
        self.speisung = (n, abschnitt)

    def fertig(self):
        """Bereitet die Rechnung vor: Längen, Richtungen, Stromfunktionen."""
        p = np.array(self.punkte) / 1000
        s = np.array([(a, b) for a, b, _ in self.abschnitte])
        d = p[s[:, 1]] - p[s[:, 0]]
        self.L = np.linalg.norm(d, axis=1)
        self.t = d / self.L[:, None]
        self.p0 = p[s[:, 0]]
        self.a = np.array([q.radius for *_, q in self.abschnitte])
        an = [[] for _ in self.punkte]
        for i, (a, b, _) in enumerate(self.abschnitte):
            an[a].append((i, 0))
            an[b].append((i, 1))
        kn, erster = self.speisung
        h, n, quelle = [], 0, []
        for k, q in enumerate(an):
            if len(q) < 2:
                continue
            if k == kn:                                                       # der gespeiste Abschnitt trägt den ganzen Quellstrom
                q = sorted(q, key=lambda e: e[0] != erster)
            (s0, e0) = q[0]
            for s1, e1 in q[1:]:
                h.append((s0, e0, 1 if e0 == 1 else -1, n))                   # Strom fließt auf s0 zum Knoten hin
                h.append((s1, e1, 1 if e1 == 0 else -1, n))                   # und auf s1 vom Knoten weg
                if k == kn:
                    quelle.append(n)
                n += 1
        self.h_seg, self.h_ende = np.array([x[0] for x in h]), np.array([x[1] for x in h])
        self.h_vz, self.h_basis = np.array([x[2] for x in h], float), np.array([x[3] for x in h])
        self.n, self.quelle = n, np.array(quelle)
        return self

    def loese(self, f, v=1.0) -> "Loesung":
        """Ströme bei der Frequenz f (Hz)."""
        k = 2 * math.pi * f / C0
        belag = {id(q): q.belag(f) for *_, q in self.abschnitte}
        zl = np.array([belag[id(q)] for *_, q in self.abschnitte], complex)
        m = len(self.L)
        W = np.empty((m, m, 2, 2), complex)
        Z = np.zeros((self.n, self.n), complex)
        with SCHLOSS:
            _fuellen(self.p0, self.t, self.L, self.a, k, zl, X4, G4, X3, G3, X8, G8, XR, GR, W)
        _sammeln(W, self.h_seg, self.h_ende, self.h_vz, self.h_basis, Z)
        u = np.zeros(self.n, complex)
        u[self.quelle] = v
        i = np.linalg.solve(Z, u)
        enden = np.zeros((m, 2), complex)
        np.add.at(enden, (self.h_seg, self.h_ende), self.h_vz * i[self.h_basis])
        return Loesung(self, f, k, enden, v / i[self.quelle].sum(), abs(v) ** 2, zl)


_NACHBARN = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]


@dataclass
class Loesung:
    netz: Drahtnetz
    f: float
    k: float
    strom: np.ndarray             # Strom am Anfang und Ende jedes Abschnitts in A
    z: complex                    # Eingangswiderstand
    v2: float
    zl: np.ndarray

    @property
    def p_zu(self) -> float:
        return 0.5 * self.v2 * (1 / self.z).real

    @property
    def p_verlust(self) -> float:
        a, b = self.strom[:, 0], self.strom[:, 1]
        return float((0.5 * self.zl.real * self.netz.L * (np.abs(a) ** 2 + np.abs(b) ** 2 + (a * b.conj()).real) / 3).sum())

    @property
    def wirkungsgrad(self) -> float:
        return min(1.0, max(0.0, 1 - self.p_verlust / max(self.p_zu, 1e-30)))

    def fern(self, theta, phi):
        """E_theta, E_phi (ohne e^-jkr/r) für gleich große Winkelfelder in rad."""
        st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
        ri = np.stack([st * cp, st * sp, ct], -1).reshape(-1, 3)
        q = np.empty((len(ri), 3), complex)
        n = self.netz
        with SCHLOSS:
            _fernfeld(n.p0, n.t, n.L, self.strom[:, 0].copy(), self.strom[:, 1].copy(), self.k, ri, X2, G2, q)
        q = (-1j * self.k * ETA0 / (4 * math.pi) * q).reshape(*np.shape(theta), 3)
        return q[..., 0] * ct * cp + q[..., 1] * ct * sp - q[..., 2] * st, -q[..., 0] * sp + q[..., 1] * cp

    def gewinn(self, theta, phi) -> np.ndarray:
        """Gewinn (linear, ohne Fehlanpassung) in den genannten Richtungen in rad."""
        et, ep = self.fern(np.asarray(theta, float), np.asarray(phi, float))
        return 2 * math.pi / ETA0 * (np.abs(et) ** 2 + np.abs(ep) ** 2) / max(self.p_zu, 1e-30)


def zirkular(et, ep):
    """Rechts- und linksdrehender Anteil des Fernfeldes."""
    return (et + 1j * ep) / math.sqrt(2), (et - 1j * ep) / math.sqrt(2)


def achsenverhaeltnis_db(et, ep) -> np.ndarray:
    """0 dB = reine Zirkularpolarisation, groß = linear."""
    r, l = (np.abs(q) for q in zirkular(et, ep))
    return 20 * np.log10((r + l) / np.maximum(np.abs(r - l), 1e-3 * (r + l)))

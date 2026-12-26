"""Fernfeld aus den Feldern auf einer Hülle um die Antenne (Huygens-Prinzip, Fourier-Summe während der Rechnung)."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .feld import C0, ETA0

_OPT = dict(fastmath=True, nogil=True, cache=True)


@njit(**_OPT)
def _flaeche_holen(achse, p, u0, u1, v0, v1, ex, ey, ez, hx, hy, hz, w0, w1, aus):
    """Tangentiale Felder in den Zellmitten einer Hüllfläche: aus[0..3] = E_u, E_v, H_u, H_v (H auf die Fläche gemittelt)."""
    for a in range(u0, u1):
        for b in range(v0, v1):
            q, r = a - u0, b - v0
            if achse == 0:                                    # u = y, v = z
                aus[0, q, r] = 0.5 * (ey[p, a, b] + ey[p, a, b + 1])
                aus[1, q, r] = 0.5 * (ez[p, a, b] + ez[p, a + 1, b])
                aus[2, q, r] = 0.5 * (w0 * (hy[p - 1, a, b] + hy[p - 1, a + 1, b]) + w1 * (hy[p, a, b] + hy[p, a + 1, b]))
                aus[3, q, r] = 0.5 * (w0 * (hz[p - 1, a, b] + hz[p - 1, a, b + 1]) + w1 * (hz[p, a, b] + hz[p, a, b + 1]))
            elif achse == 1:                                  # u = z, v = x
                aus[0, q, r] = 0.5 * (ez[b, p, a] + ez[b + 1, p, a])
                aus[1, q, r] = 0.5 * (ex[b, p, a] + ex[b, p, a + 1])
                aus[2, q, r] = 0.5 * (w0 * (hz[b, p - 1, a] + hz[b, p - 1, a + 1]) + w1 * (hz[b, p, a] + hz[b, p, a + 1]))
                aus[3, q, r] = 0.5 * (w0 * (hx[b, p - 1, a] + hx[b + 1, p - 1, a]) + w1 * (hx[b, p, a] + hx[b + 1, p, a]))
            else:                                             # u = x, v = y
                aus[0, q, r] = 0.5 * (ex[a, b, p] + ex[a, b + 1, p])
                aus[1, q, r] = 0.5 * (ey[a, b, p] + ey[a + 1, b, p])
                aus[2, q, r] = 0.5 * (w0 * (hx[a, b, p - 1] + hx[a + 1, b, p - 1]) + w1 * (hx[a, b, p] + hx[a + 1, b, p]))
                aus[3, q, r] = 0.5 * (w0 * (hy[a, b, p - 1] + hy[a, b + 1, p - 1]) + w1 * (hy[a, b, p] + hy[a, b + 1, p]))


@njit(parallel=True, **_OPT)
def _summieren(werte, re, im, ce, se, ch, sh):
    """Fourier-Summe über alle Frequenzen; werte flach (4, n), re/im (nf, 4, n)."""
    n = werte.shape[1]
    for f in prange(re.shape[0]):
        for c in range(4):
            a, b = (ce[f], se[f]) if c < 2 else (ch[f], sh[f])
            for q in range(n):
                re[f, c, q] += a * werte[c, q]
                im[f, c, q] -= b * werte[c, q]


class Huelle:
    """Geschlossene Box; sammelt während der Rechnung die Felder für alle gewünschten Frequenzen."""

    def __init__(self, x, y, z, rand, frequenzen):
        self.f = np.asarray(frequenzen, float)
        nx, ny, nz = len(x) - 1, len(y) - 1, len(z) - 1
        lo, hi = (rand, rand, rand), (nx - rand, ny - rand, nz - rand)
        g = (x, y, z)
        self.flaechen = []
        n = 0
        for achse in range(3):
            u, v = (achse + 1) % 3, (achse + 2) % 3
            for seite, p in ((-1, lo[achse]), (1, hi[achse])):
                d0, d1 = g[achse][p] - g[achse][p - 1], g[achse][p + 1] - g[achse][p]
                um, vm = (g[u][lo[u]:hi[u]] + g[u][lo[u] + 1:hi[u] + 1]) / 2, (g[v][lo[v]:hi[v]] + g[v][lo[v] + 1:hi[v] + 1]) / 2
                du, dv = np.diff(g[u][lo[u]:hi[u] + 1]), np.diff(g[v][lo[v]:hi[v] + 1])
                zahl = len(um) * len(vm)
                self.flaechen.append(dict(achse=achse, seite=seite, p=p, lage=g[achse][p], u=(lo[u], hi[u]), v=(lo[v], hi[v]), um=um, vm=vm,
                                          du=du, dv=dv, w0=np.float32(d1 / (d0 + d1)), w1=np.float32(d0 / (d0 + d1)), von=n, bis=n + zahl))
                n += zahl
        self.werte = np.zeros((4, n), np.float32)
        self.re = np.zeros((len(self.f), 4, n), np.float32)
        self.im = np.zeros_like(self.re)

    def nimm(self, felder, te, th, dauer):
        """Felder zur Zeit te (E) und th (H) mit der Abtastdauer in die Fourier-Summe aufnehmen."""
        for q in self.flaechen:
            nu, nv = q["u"][1] - q["u"][0], q["v"][1] - q["v"][0]
            puffer = np.empty((4, nu, nv), np.float32)
            _flaeche_holen(q["achse"], q["p"], *q["u"], *q["v"], *felder, q["w0"], q["w1"], puffer)
            self.werte[:, q["von"]:q["bis"]] = puffer.reshape(4, -1)
        w = 2 * np.pi * self.f
        _summieren(self.werte, self.re, self.im, *(np.float32(k) for k in (dauer * np.cos(w * te), dauer * np.sin(w * te),
                                                                          dauer * np.cos(w * th), dauer * np.sin(w * th))))

    def leistung(self) -> np.ndarray:
        """Durch die Hülle abgestrahlte Leistung je Frequenz (Poynting-Vektor)."""
        aus = np.zeros(len(self.f))
        for q in self.flaechen:
            s = slice(q["von"], q["bis"])
            f = self.re[:, :, s].astype(np.float64) + 1j * self.im[:, :, s]
            da = np.outer(q["du"], q["dv"]).ravel()
            aus += q["seite"] * 0.5 * ((f[:, 0] * f[:, 3].conj() - f[:, 1] * f[:, 2].conj()).real * da).sum(1) / ETA0
        return aus

    def fern(self, nummer, theta, phi) -> tuple[np.ndarray, np.ndarray]:
        """Fernfeldamplituden (E_theta, E_phi)·r für die Frequenz Nummer ``nummer``; Winkel in rad, Ergebnis (theta, phi)."""
        th, ph = np.meshgrid(theta, phi, indexing="ij")
        st, ct, sp, cp = np.sin(th).ravel(), np.cos(th).ravel(), np.sin(ph).ravel(), np.cos(ph).ravel()
        k = 2 * np.pi * self.f[nummer] / C0
        r = np.stack([st * cp, st * sp, ct])
        J, M = np.zeros((3, len(st)), complex), np.zeros((3, len(st)), complex)
        for q in self.flaechen:
            a, s = q["achse"], q["seite"]
            u, v = (a + 1) % 3, (a + 2) % 3
            f = (self.re[nummer][:, q["von"]:q["bis"]].astype(np.float64) + 1j * self.im[nummer][:, q["von"]:q["bis"]]).reshape(4, len(q["um"]), len(q["vm"]))
            f = f * (q["du"][:, None] * q["dv"][None])
            pu = np.exp(1j * k * np.outer(r[u], q["um"]))                    # (Richtungen, nu)
            pv = np.exp(1j * k * np.outer(r[v], q["vm"]))
            pa = np.exp(1j * k * r[a] * q["lage"])
            i = np.stack([np.einsum("ru,ru->r", pu, pv @ f[c].T) for c in range(4)]) * pa
            # J = n × H, M = -n × E  mit n = s·e_a und e_a × e_u = e_v, e_a × e_v = -e_u
            J[v] += s * i[2]
            J[u] -= s * i[3]
            M[v] -= s * i[0]
            M[u] += s * i[1]
        eth = np.stack([ct * cp, ct * sp, -st])
        eph = np.stack([-sp, cp, np.zeros_like(sp)])
        jt, jp, mt, mp = (J * eth).sum(0), (J * eph).sum(0), (M * eth).sum(0), (M * eph).sum(0)
        g = -1j * k / (4 * np.pi)
        # H ist mit dem Wellenwiderstand multipliziert, J also schon ETA0·J
        return (g * (jt + mp)).reshape(th.shape), (g * (jp - mt)).reshape(th.shape)

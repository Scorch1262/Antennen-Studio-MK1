"""Rechenkern: elektromagnetische Felder im Zeitbereich (FDTD, Yee-Gitter) auf ungleichmäßigem Gitter mit CPML-Rand.

Das Material ist je Kantensorte als Tabelle „Spaltenklasse × Höhe“ abgelegt: Eine Platine besteht aus wenigen
verschiedenen Schichtfolgen, deshalb reichen einige Dutzend Klassen statt dreier voller 3D-Felder.
Das Magnetfeld ist mit dem Freiraum-Wellenwiderstand multipliziert, damit E und H gleich groß sind.
"""
from __future__ import annotations

import threading

import numpy as np
from numba import njit, prange

C0 = 299_792_458.0
MU0 = 4e-7 * np.pi
EPS0 = 1 / (MU0 * C0 * C0)
ETA0 = MU0 * C0

# Mehrkernige numba-Funktionen dürfen nie aus zwei Fäden zugleich starten (Vorgabe der Thread-Verwaltung auf dem Mac)
SCHLOSS = threading.RLock()

_OPT = dict(fastmath=True, nogil=True, cache=True)


@njit(**_OPT)
def _ebene_h(i, ex, ey, ez, hx, hy, hz, rx, ry, rz, cdt, npml, bxh, cxh, byh, cyh, bzh, czh, psx, psy, psz):
    """Magnetfeld einer Gitterebene i."""
    nx, ny, nz = ex.shape[0] - 1, ex.shape[1] - 1, ex.shape[2] - 1
    xe, ye, ze = nx - npml, ny - npml, nz - npml
    inx = i < nx and (i < npml or i >= xe)
    pi_ = i if i < npml else i - xe + npml
    for j in range(ny + 1):
        iny = j < ny and (j < npml or j >= ye)
        pj_ = j if j < npml else j - ye + npml
        if j < ny:
            a = cdt * ry[j]
            for k in range(nz):
                hx[i, j, k] += cdt * rz[k] * (ey[i, j, k + 1] - ey[i, j, k]) - a * (ez[i, j + 1, k] - ez[i, j, k])
        if i < nx:
            a = cdt * rx[i]
            for k in range(nz):
                hy[i, j, k] += a * (ez[i + 1, j, k] - ez[i, j, k]) - cdt * rz[k] * (ex[i, j, k + 1] - ex[i, j, k])
            if j < ny:
                b = cdt * ry[j]
                for k in range(nz + 1):
                    hz[i, j, k] += b * (ex[i, j + 1, k] - ex[i, j, k]) - a * (ey[i + 1, j, k] - ey[i, j, k])
        if inx:
            q, r = bxh[i], cxh[i] * rx[i]
            for k in range(nz):
                p = q * psx[2, pi_, j, k] + r * (ez[i + 1, j, k] - ez[i, j, k])
                psx[2, pi_, j, k] = p
                hy[i, j, k] += cdt * p
            if j < ny:
                for k in range(nz + 1):
                    p = q * psx[3, pi_, j, k] + r * (ey[i + 1, j, k] - ey[i, j, k])
                    psx[3, pi_, j, k] = p
                    hz[i, j, k] -= cdt * p
        if iny:
            q, r = byh[j], cyh[j] * ry[j]
            for k in range(nz):
                p = q * psy[2, i, pj_, k] + r * (ez[i, j + 1, k] - ez[i, j, k])
                psy[2, i, pj_, k] = p
                hx[i, j, k] -= cdt * p
            if i < nx:
                for k in range(nz + 1):
                    p = q * psy[3, i, pj_, k] + r * (ex[i, j + 1, k] - ex[i, j, k])
                    psy[3, i, pj_, k] = p
                    hz[i, j, k] += cdt * p
        for seite in range(2):
            k0, o = (0, 0) if seite == 0 else (ze, npml)
            if j < ny:
                for t in range(npml):
                    p = bzh[k0 + t] * psz[2, i, j, o + t] + czh[k0 + t] * rz[k0 + t] * (ey[i, j, k0 + t + 1] - ey[i, j, k0 + t])
                    psz[2, i, j, o + t] = p
                    hx[i, j, k0 + t] += cdt * p
            if i < nx:
                for t in range(npml):
                    p = bzh[k0 + t] * psz[3, i, j, o + t] + czh[k0 + t] * rz[k0 + t] * (ex[i, j, k0 + t + 1] - ex[i, j, k0 + t])
                    psz[3, i, j, o + t] = p
                    hy[i, j, k0 + t] -= cdt * p


@njit(**_OPT)
def _ebene_e(i, ex, ey, ez, hx, hy, hz, kx, ky, kz, cax, cbx, cay, cby, caz, cbz, rxh, ryh, rzh, npml,
             bx, cx, by, cy, bz, cz, psx, psy, psz, pol, pa, pb, pc, k0p):
    """Elektrisches Feld einer Gitterebene i.

    pol: Polarisation des Trägers (3, nx, ny, nk) ab Höhe k0p; pa, pb, pc ihre Beiwerte (siehe aufbau.verlustmodell).
    """
    nk = pol.shape[3]
    alt = np.empty(nk, np.float32)
    nx, ny, nz = ex.shape[0] - 1, ex.shape[1] - 1, ex.shape[2] - 1
    xe, ye, ze = nx - npml, ny - npml, nz - npml
    inx = i > 0 and (i <= npml or i >= xe)
    pi_ = i - 1 if i <= npml else i - xe + npml
    for j in range(ny):
        iny = j > 0 and (j <= npml or j >= ye)
        pj_ = j - 1 if j <= npml else j - ye + npml
        if j > 0:
            c = kx[i, j]
            a = ryh[j]
            traeger = pb[0, c, 0] >= 0
            if traeger:
                for t in range(nk):
                    alt[t] = pol[0, i, j, t]
                    pol[0, i, j, t] = pa * alt[t] + pb[0, c, t] * ex[i, j, k0p + t]
            for k in range(1, nz):
                ex[i, j, k] = cax[c, k] * ex[i, j, k] + cbx[c, k] * (a * (hz[i, j, k] - hz[i, j - 1, k])
                                                                    - rzh[k] * (hy[i, j, k] - hy[i, j, k - 1]))
            if traeger:
                for t in range(nk):
                    ex[i, j, k0p + t] += pc[0, c, t] * alt[t]
                    pol[0, i, j, t] += pb[0, c, t] * ex[i, j, k0p + t]
            if iny:
                q, r = by[j], cy[j] * ryh[j]
                for k in range(1, nz):
                    p = q * psy[0, i, pj_, k] + r * (hz[i, j, k] - hz[i, j - 1, k])
                    psy[0, i, pj_, k] = p
                    ex[i, j, k] += cbx[c, k] * p
            for seite in range(2):
                k0, o = (1, 0) if seite == 0 else (ze, npml)
                for t in range(npml):
                    p = bz[k0 + t] * psz[0, i, j, o + t] + cz[k0 + t] * rzh[k0 + t] * (hy[i, j, k0 + t] - hy[i, j, k0 + t - 1])
                    psz[0, i, j, o + t] = p
                    ex[i, j, k0 + t] -= cbx[c, k0 + t] * p
        if i > 0:
            c = ky[i, j]
            a = rxh[i]
            traeger = pb[1, c, 0] >= 0
            if traeger:
                for t in range(nk):
                    alt[t] = pol[1, i, j, t]
                    pol[1, i, j, t] = pa * alt[t] + pb[1, c, t] * ey[i, j, k0p + t]
            for k in range(1, nz):
                ey[i, j, k] = cay[c, k] * ey[i, j, k] + cby[c, k] * (rzh[k] * (hx[i, j, k] - hx[i, j, k - 1])
                                                                    - a * (hz[i, j, k] - hz[i - 1, j, k]))
            if traeger:
                for t in range(nk):
                    ey[i, j, k0p + t] += pc[1, c, t] * alt[t]
                    pol[1, i, j, t] += pb[1, c, t] * ey[i, j, k0p + t]
            if inx:
                q, r = bx[i], cx[i] * rxh[i]
                for k in range(1, nz):
                    p = q * psx[0, pi_, j, k] + r * (hz[i, j, k] - hz[i - 1, j, k])
                    psx[0, pi_, j, k] = p
                    ey[i, j, k] -= cby[c, k] * p
            for seite in range(2):
                k0, o = (1, 0) if seite == 0 else (ze, npml)
                for t in range(npml):
                    p = bz[k0 + t] * psz[1, i, j, o + t] + cz[k0 + t] * rzh[k0 + t] * (hx[i, j, k0 + t] - hx[i, j, k0 + t - 1])
                    psz[1, i, j, o + t] = p
                    ey[i, j, k0 + t] += cby[c, k0 + t] * p
        if i > 0 and j > 0:
            c = kz[i, j]
            a, b = rxh[i], ryh[j]
            traeger = pb[2, c, 0] >= 0
            if traeger:
                for t in range(nk):
                    alt[t] = pol[2, i, j, t]
                    pol[2, i, j, t] = pa * alt[t] + pb[2, c, t] * ez[i, j, k0p + t]
            for k in range(nz):
                ez[i, j, k] = caz[c, k] * ez[i, j, k] + cbz[c, k] * (a * (hy[i, j, k] - hy[i - 1, j, k])
                                                                    - b * (hx[i, j, k] - hx[i, j - 1, k]))
            if traeger:
                for t in range(nk):
                    ez[i, j, k0p + t] += pc[2, c, t] * alt[t]
                    pol[2, i, j, t] += pb[2, c, t] * ez[i, j, k0p + t]
            if inx:
                q, r = bx[i], cx[i] * rxh[i]
                for k in range(nz):
                    p = q * psx[1, pi_, j, k] + r * (hy[i, j, k] - hy[i - 1, j, k])
                    psx[1, pi_, j, k] = p
                    ez[i, j, k] += cbz[c, k] * p
            if iny:
                q, r = by[j], cy[j] * ryh[j]
                for k in range(nz):
                    p = q * psy[1, i, pj_, k] + r * (hx[i, j, k] - hx[i, j - 1, k])
                    psy[1, i, pj_, k] = p
                    ez[i, j, k] -= cbz[c, k] * p


@njit(parallel=True, **_OPT)
def schritte(n0, n, ex, ey, ez, hx, hy, hz, kx, ky, kz, cax, cbx, cay, cby, caz, cbz,
             rx, ry, rz, rxh, ryh, rzh, cdt, npml, bx, cx, bxh, cxh, by, cy, byh, cyh, bz, cz, bzh, czh,
             psx, psy, psz, pol, pa, pb, pc, k0p, pk, pi, pj, pl, pca, pcb, pcs, pdl, quelle, spannung):
    """Rechnet n Zeitschritte ab Schritt n0.

    p*: Kanten der Speisung (Richtung 0/1/2, Lage i, j, l, Beiwerte, Länge mit Vorzeichen).
    spannung[m] erhält die Spannung zur Zeit (m + 1/2) dt, quelle[m] gilt für dieselbe Zeit.
    """
    nx = ex.shape[0] - 1
    alt = np.zeros(len(pk), np.float32)
    for m in range(n0, n0 + n):
        for q in prange(nx + 1):
            _ebene_h(np.int64(q), ex, ey, ez, hx, hy, hz, rx, ry, rz, cdt, npml, bxh, cxh, byh, cyh, bzh, czh, psx, psy, psz)
        for q in range(len(pk)):
            alt[q] = (ex if pk[q] == 0 else ey if pk[q] == 1 else ez)[pi[q], pj[q], pl[q]]
        for q in prange(nx):
            _ebene_e(np.int64(q), ex, ey, ez, hx, hy, hz, kx, ky, kz, cax, cbx, cay, cby, caz, cbz, rxh, ryh, rzh, npml,
                     bx, cx, by, cy, bz, cz, psx, psy, psz, pol, pa, pb, pc, k0p)
        u = 0.0                                                # Speisung: Spannungsquelle mit Innenwiderstand
        for q in range(len(pk)):
            i, j, k = pi[q], pj[q], pl[q]
            if pk[q] == 0:
                f, c, ca = ex, kx[i, j], cax[kx[i, j], k]
            elif pk[q] == 1:
                f, c, ca = ey, ky[i, j], cay[ky[i, j], k]
            else:
                f, c, ca = ez, kz[i, j], caz[kz[i, j], k]
            neu = pca[q] * alt[q] + pcb[q] * (f[i, j, k] - ca * alt[q]) + pcs[q] * quelle[m]
            t = k - k0p
            if 0 <= t < pol.shape[3] and pb[pk[q], c, 0] >= 0:
                pol[pk[q], i, j, t] += pb[pk[q], c, t] * (neu - f[i, j, k])
            f[i, j, k] = neu
            u -= 0.5 * (neu + alt[q]) * pdl[q]
        spannung[m] = u


@njit(parallel=True, **_OPT)
def energie(ex, ey, ez, hx, hy, hz, dx, dy, dz):
    """Grobes Maß der Feldenergie, dient nur als Abbruchkriterium."""
    nx, ny, nz = len(dx), len(dy), len(dz)
    s = 0.0
    for i in prange(nx):
        t = 0.0
        for j in range(ny):
            f = dx[i] * dy[j]
            for k in range(nz):
                t += f * dz[k] * (ex[i, j, k] ** 2 + ey[i, j, k] ** 2 + ez[i, j, k] ** 2 + hx[i, j, k] ** 2 + hy[i, j, k] ** 2 + hz[i, j, k] ** 2)
        s += t
    return s

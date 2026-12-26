"""Setzt eine Platine in das Rechengitter um: Gitterlinien, Materialklassen, Kupfer, Speisung, Randschicht."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely.affinity import rotate
from shapely.geometry import MultiPolygon, Point

from . import gitter
from .feld import C0, EPS0
from .material import blechwiderstand
from .modell import Modell, ModellFehler, viele

RAND = 8                                    # Zellen der absorbierenden Randschicht (CPML)


@dataclass(frozen=True)
class Guete:
    """Feinheit der Rechnung."""
    name: str
    je_breite: float           # Zellen je Leiterbreite
    je_welle: float            # Zellen je Wellenlänge im Träger bei der höchsten Frequenz
    h_std: float               # mm, größte Zelle an Leiterkanten
    h_min: float               # mm, kleinste erlaubte Zelle
    schichten: int             # Zellen über die Dicke des Trägers
    abfall_db: float           # Rechnung endet, wenn die Feldenergie so weit abgeklungen ist
    rest: float                # und dem Spektrum höchstens dieser Anteil fehlt
    zellen: float              # Obergrenze; darüber wird das Gitter fern der Speisung gröber


GUETEN = {
    "schnell": Guete("schnell", 2.0, 13, 1.2, 0.20, 2, 27, 0.05, 1.2e6),
    "normal": Guete("normal", 3.0, 17, 0.8, 0.12, 3, 33, 0.02, 3.0e6),
    "genau": Guete("genau", 4.0, 22, 0.55, 0.08, 4, 40, 0.01, 8.0e6),
}


@dataclass
class Aufbau:
    """Alles, was der Rechenkern braucht."""
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray                  # Gitterlinien in m
    dt: float
    klassen: tuple                 # kx, ky, kz
    tabellen: tuple                # cax, cbx, cay, cby, caz, cbz
    port: dict
    lagen: list                    # (Name, k, Maske x-Kanten, Maske y-Kanten)
    pol: tuple                     # Verlustmodell des Trägers: pa, pb, pc, unterste Höhe
    drehung: float                 # Drehung der Platine gegen die Vorlage in Grad (Fernfeld wird zurückgedreht)
    mitte: tuple                   # Drehpunkt in mm

    @property
    def zellen(self) -> int:
        return (len(self.x) - 1) * (len(self.y) - 1) * (len(self.z) - 1)


def hauptrichtung(modell: Modell) -> float:
    """Winkel (0..90 Grad), in dem die meisten geraden Leiterkanten verlaufen, gewichtet nach Länge und Nähe zur Speisung."""
    w, alle, gew = np.zeros(900), [], []
    s = modell.speisung
    for q in modell.lagen:
        for p in q.form.geoms:
            for r in (p.exterior, *p.interiors):
                c = np.asarray(r.coords)
                d = np.diff(c, axis=0)
                l = np.hypot(d[:, 0], d[:, 1])
                m = (c[1:] + c[:-1]) / 2
                g = l.copy()
                if s is not None:
                    g = l / (1 + np.hypot(m[:, 0] - s.p[0], m[:, 1] - s.p[1]) / 8)
                a = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90
                np.add.at(w, np.round(a * 10).astype(int) % 900, g)
                alle.append(a)
                gew.append(g)
    if not w.any():
        return 0.0
    breit = np.convolve(np.concatenate([w[-3:], w, w[:3]]), np.ones(7), "valid")
    if breit[0] > 0.6 * breit.max():
        return 0.0
    spitze = float(np.argmax(breit)) / 10
    a, g = np.concatenate(alle), np.concatenate(gew)
    d = (a - spitze + 45) % 90 - 45                                          # Abweichung von der Spitze, genau gemittelt
    m = np.abs(d) < 0.65
    winkel = (spitze + float((d[m] * g[m]).sum() / g[m].sum())) % 90
    return 0.0 if min(winkel, 90 - winkel) < 0.01 else winkel


def _gedreht(modell: Modell, winkel: float, mitte) -> Modell:
    if not winkel:
        return modell
    from dataclasses import replace

    from .modell import Metallteil
    a = math.radians(-winkel)
    c, s = math.cos(a), math.sin(a)

    def punkt(x, y):
        dx, dy = x - mitte[0], y - mitte[1]
        return mitte[0] + c * dx - s * dy, mitte[1] + s * dx + c * dy

    dreh = lambda g: rotate(g, -winkel, origin=mitte)                                       # noqa: E731
    sp = modell.speisung
    metall = []
    for m in modell.metall:
        t = m.dreiecke.copy()
        t[..., 0], t[..., 1] = punkt(m.dreiecke[..., 0], m.dreiecke[..., 1])
        metall.append(Metallteil(m.name, t))
    return replace(modell, platte=dreh(modell.platte), lagen=[replace(q, form=viele(dreh(q.form))) for q in modell.lagen],
                   vias=[replace(v, x=punkt(v.x, v.y)[0], y=punkt(v.x, v.y)[1]) for v in modell.vias], metall=metall,
                   speisung=replace(sp, p=(*punkt(*sp.p[:2]), sp.p[2]), n=(*punkt(*sp.n[:2]), sp.n[2])))


def verlustmodell(er, tand, f_min, f_max, f0):
    """Trägermaterial mit gleichbleibendem Verlustfaktor im ganzen Bereich.

    Eine reine Leitfähigkeit hätte bei tiefen Frequenzen zu hohe, bei hohen zu niedrige Verluste. Zusammen mit einer
    Debye-Relaxation oberhalb des Bereichs bleibt tan δ nahezu konstant. Liefert (er_unendlich, Leitfähigkeit, Δε, τ).
    """
    if tand <= 0:
        return er, 0.0, 0.0, 1 / f_max
    fp = 1.8 * f_max
    f = np.geomspace(f_min, f_max, 60)
    a = np.stack([f0 / f, (f / fp) / (1 + (f / fp) ** 2)], 1)
    x, *_ = np.linalg.lstsq(a, np.full(len(f), er * tand), rcond=None)
    if x[0] < 0:
        x = np.array([0.0, er * tand / a[:, 1].mean()])
    elif x[1] < 0:
        x = np.array([er * tand / a[:, 0].mean(), 0.0])
    de = float(x[1])
    return er - de / (1 + (f0 / fp) ** 2), float(2 * math.pi * f0 * EPS0 * x[0]), de, 1 / (2 * math.pi * fp)


def verbreiterung(dicke_um, h) -> float:
    """Dickes Kupfer wirkt etwas breiter (Wheeler): Zuschlag je Kante in mm."""
    t = dicke_um * 1e-3
    return t / (2 * math.pi) * (1 + math.log(2 * max(h, 2 * t) / t))


def baue(modell: Modell, f_min: float, f_max: float, guete: Guete, f_verlust: float | None = None) -> Aufbau:
    """Erzeugt Gitter und Materialtabellen für den Bereich f_min bis f_max (Hz).

    Bei Platinen mit sehr vielen kleinen Kupferkanten wird das Gitter mit dem Abstand zur Speisung stufenweise gröber,
    bis die Zellenzahl passt.
    """
    if modell.speisung is None:
        raise ModellFehler("Es ist noch kein Speisepunkt gesetzt.")
    if not any(not q.form.is_empty for q in modell.lagen) and not modell.metall:
        raise ModellFehler("Die Platine enthält kein Kupfer.")
    f0 = f_verlust or (f_min + f_max) / 2
    winkel = hauptrichtung(modell)
    mitte = modell.platte.centroid.coords[0]
    mo = _gedreht(modell, winkel, mitte)
    mat, h = mo.material, mo.dicke
    dw = verbreiterung(mo.kupfer_um, mat.isolierung if mat.metallkern else h)
    lagen = [(q.name, q.z, viele(q.form.buffer(dw, join_style="mitre"))) for q in mo.lagen if not q.form.is_empty]
    lam_luft = C0 / f_max * 1e3
    lam_platte = lam_luft / math.sqrt(max(1.0, (mat.er + 1) / 2 if not mat.metallkern else mat.er))
    h_innen = min(lam_platte / guete.je_welle, max((mo.platte.bounds[2] - mo.platte.bounds[0]), 10) / 8)
    h_aussen = lam_luft / max(12.0, guete.je_welle - 3)
    h_std = min(guete.h_std, h_innen)

    # ------------------------------------------------------------------ Gitterlinien in der Ebene
    ex, ey, schraeg = [], [], []
    for _, _, form in lagen:
        a, b, c = gitter.kanten_sammeln(form, h_std, guete.h_min, guete.je_breite)
        ex += a
        ey += b
        schraeg += c
    s = mo.speisung
    quer = max(guete.h_min, min(h_std, s.breite / guete.je_breite))
    (bx0, by0, bz0), (bx1, by1, bz1) = mo.grenzen
    luft = min(max(C0 / f0 * 1e3 / 6, 12.0), C0 / f_min * 1e3 / 5)
    kern = h - mat.isolierung if mat.metallkern else None
    hoehen = sorted({round(v, 4) for v in (0.0, h, *(q[1] for q in lagen), *((kern,) if kern else ()))})
    hoehen = [v for n, v in enumerate(hoehen) if n == 0 or v - hoehen[n - 1] > 0.02]
    dz = (mat.isolierung if mat.metallkern else h) / (1 if mat.metallkern or h < 0.3 else guete.schichten)
    dz = min(dz, h_innen)
    kz = [(v, 0, dz, 1.0) for v in hoehen]
    z = _mit_rand(gitter.achse(bz0 - luft, bz1 + luft, kz, [(0, h, dz)] if not kern else [(kern, h, dz)], h_innen, (bz0, bz1), h_aussen, 1.6))
    for grob in (0.0, 0.05, 0.12, 0.25, 0.5, 1.0, 2.0):
        fern = lambda d: 1 + grob * max(0.0, d - 8)                          # noqa: B023,E731
        kx = [(p, r, w * fern(abs(p - s.p[0])), g) for p, r, w, g in ex]
        ky = [(p, r, w * fern(abs(p - s.p[1])), g) for p, r, w, g in ey]
        if s.senkrecht:
            kx.append((s.p[0], 0, quer, 1e3))
            ky.append((s.p[1], 0, quer, 1e3))
        else:
            waagerecht = abs(s.p[0] - s.n[0]) >= abs(s.p[1] - s.n[1])
            (ky if waagerecht else kx).append((s.p[1] if waagerecht else s.p[0], 0, quer, 1e3))
        if grob < 0.3:
            for v in mo.vias:
                kx.append((v.x, 0, h_std, 0.01))
                ky.append((v.y, 0, h_std, 0.01))
        for lo, hi, liste in ((mo.platte.bounds[0], mo.platte.bounds[2], kx), (mo.platte.bounds[1], mo.platte.bounds[3], ky)):
            if mat.er > 1.05:
                liste += [(lo, 0, h_innen / 1.5, 0.001), (hi, 0, h_innen / 1.5, 0.001)]
        bx = [(q[0], q[2], q[4] * fern(max(q[0] - s.p[0], s.p[0] - q[2], 0))) for q in schraeg]
        by = [(q[1], q[3], q[4] * fern(max(q[1] - s.p[1], s.p[1] - q[3], 0))) for q in schraeg]
        x = _mit_rand(gitter.achse(bx0 - luft, bx1 + luft, kx, bx, h_innen, (bx0, bx1), h_aussen))
        y = _mit_rand(gitter.achse(by0 - luft, by1 + luft, ky, by, h_innen, (by0, by1), h_aussen))
        if len(x) * len(y) * len(z) <= guete.zellen:
            break

    # ------------------------------------------------------------------ Lage der Kanten
    xm, ym, zm = (x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2, (z[1:] + z[:-1]) / 2
    nx, ny, nz = len(xm), len(ym), len(zm)
    innen = gitter.maske(mo.platte, xm, ym).astype(np.int64)                # Zellmitten in der Platte
    p = np.pad(innen, 1)
    stufe_x = np.zeros((nx + 1, ny + 1), np.int64)                           # Anteil des Trägers in Vierteln
    stufe_y, stufe_z = stufe_x.copy(), stufe_x.copy()
    stufe_x[:nx] = 2 * (p[1:-1, :-1] + p[1:-1, 1:])
    stufe_y[:, :ny] = 2 * (p[:-1, 1:-1] + p[1:, 1:-1])
    stufe_z[:] = p[:-1, :-1] + p[1:, :-1] + p[:-1, 1:] + p[1:, 1:]
    bleche = []
    for name, lz, form in lagen:
        k = int(np.argmin(np.abs(z - lz)))
        mx, my = np.zeros((nx + 1, ny + 1), bool), np.zeros((nx + 1, ny + 1), bool)
        mx[:nx] = gitter.maske(form, xm, y)
        my[:, :ny] = gitter.maske(form, x, ym)
        bleche.append([name, k, mx, my, lz, form])
    kern_x = kern_y = kern_z = None
    if kern:
        kern_x, kern_y, kern_z = stufe_x >= 2, stufe_y >= 2, gitter.maske(mo.platte, x, y)
        bleche.append(["Metallkern", int(np.argmin(np.abs(z - kern))), kern_x, kern_y, kern, None])

    # Durchkontaktierungen: senkrechte Leiter, je Loch mindestens eine Kante
    stifte = {}
    for v in mo.vias:
        k0, k1 = int(np.argmin(np.abs(z - v.z0))), int(np.argmin(np.abs(z - v.z1)))
        i, j = _knoten(x, y, v.x, v.y, bleche, (k0, k1), max(v.d / 2, 1.5 * h_std))
        punkte = {(i, j)}
        ii, jj = np.nonzero((x[:, None] - v.x) ** 2 + (y[None] - v.y) ** 2 <= (0.4 * v.d) ** 2)
        punkte |= set(zip(ii.tolist(), jj.tolist()))
        for q in punkte:
            stifte.setdefault(q, set()).update(range(min(k0, k1), max(k0, k1)))

    raum = _metall_raum(mo.metall, x, y, z, xm, ym, zm) if mo.metall else None

    # ------------------------------------------------------------------ Materialtabellen
    dx, dy, dzz = np.diff(x) * 1e-3, np.diff(y) * 1e-3, np.diff(z) * 1e-3
    dt = 0.985 / (C0 * math.sqrt(1 / dx.min() ** 2 + 1 / dy.min() ** 2 + 1 / dzz.min() ** 2))
    dzh = np.empty(nz + 1)
    dzh[1:-1] = (dzz[1:] + dzz[:-1]) / 2
    dzh[0], dzh[-1] = dzz[0], dzz[-1]
    in_platte = (zm > 0) & (zm < h)
    er_inf, sigma, d_eps, tau = verlustmodell(mat.er, mat.tand, f_min, f_max, f0)
    pol_a = (2 * tau - dt) / (2 * tau + dt)
    pol_b = d_eps * dt / (2 * tau + dt)                                      # je Einheit E, bezogen auf EPS0
    k0p = int(np.argmax(z > -1e-9))                                          # Höhen mit Träger: Knoten 0 bis h
    nkp = int((z <= h + 1e-9).sum()) - k0p
    r_ein, r_zwei = (blechwiderstand(f0, mo.kupfer_um, b) for b in (False, True))

    def einseitig(n):
        """Kanten einer Lage, unter oder über denen eine andere Kupferlage liegt: Strom fließt nur auf einer Seite."""
        a, b = np.zeros((nx + 1, ny + 1), bool), np.zeros((nx + 1, ny + 1), bool)
        for m, q in enumerate(bleche):
            if m != n:
                a |= q[2]
                b |= q[3]
        return a, b

    def tabelle(komp):
        stufe = (stufe_x, stufe_y, stufe_z)[komp]
        schl = stufe.copy()
        basis = 5
        if komp < 2:
            for n, q in enumerate(bleche):
                m = q[2 + komp]
                schl = schl + basis * (m.astype(np.int64) + (m & einseitig(n)[komp]))
                basis *= 3
            if kern:
                schl = schl + basis * (kern_x, kern_y)[komp]
                basis *= 2
        else:
            if kern:
                schl = schl + basis * kern_z
                basis *= 2
            profile = {}
            for (i, j), ks in stifte.items():
                nr = profile.setdefault(tuple(sorted(ks)), len(profile) + 1)
                schl[i, j] += basis * nr
            basis *= len(profile) + 1
            umkehr = {nr: ks for ks, nr in profile.items()}
        spalten = None
        if raum is not None:
            bits = np.packbits(raum[komp], axis=2).reshape(-1, (raum[komp].shape[2] + 7) // 8)
            eind, nr = np.unique(bits, axis=0, return_inverse=True)
            schl = schl + basis * nr.reshape(nx + 1, ny + 1)
            spalten = np.unpackbits(eind, axis=1)[:, :raum[komp].shape[2]].astype(bool)
        arten, klasse = np.unique(schl, return_inverse=True)
        ca, cb = np.ones((len(arten), nz + 1), np.float64), np.empty((len(arten), nz + 1))
        pb, pc = np.zeros((len(arten), nz + 1)), np.zeros((len(arten), nz + 1))
        for n, a in enumerate(arten):
            a, st = divmod(int(a), 5)
            anteil = st / 4 * in_platte                                      # je Zelle in der Höhe
            if komp < 2:                                                     # Kanten in der Ebene: Mittel aus der Zelle darüber und darunter
                ant = np.zeros(nz + 1)
                ant[1:-1] = (anteil[1:] * dzz[1:] + anteil[:-1] * dzz[:-1]) / (dzz[1:] + dzz[:-1])
            else:
                ant = np.append(anteil, 0.0)
            er = 1 + ant * (er_inf - 1)
            b = ant * pol_b
            nenner = er + b + ant * sigma * dt / (2 * EPS0)
            ca[n], cb[n] = (2 * er - nenner) / nenner, C0 * dt / nenner
            pb[n], pc[n] = b, (1 - pol_a) / nenner * (b > 0)
            tot = np.zeros(nz + 1, bool)
            if komp < 2:
                for b in bleche:
                    a, t = divmod(a, 3)
                    if t:
                        k = b[1]
                        g = dt / (EPS0 * er[k] * (r_ein if t == 2 else r_zwei) * dzh[k])
                        ca[n, k], cb[n, k] = 1 / (1 + g), C0 * dt / er[k] / (1 + g)
                        pb[n, k] = pc[n, k] = 0
                if kern:
                    a, t = divmod(a, 2)
                    if t:
                        tot |= (z >= -1e-6) & (z <= kern + 1e-6)
            else:
                if kern:
                    a, t = divmod(a, 2)
                    if t:
                        tot[:-1] |= (zm > 0) & (zm < kern)
                a, t = divmod(a, len(profile) + 1)
                if t:
                    tot[list(umkehr[t])] = True
            if spalten is not None:
                tot[:spalten.shape[1]] |= spalten[a]
            ca[n, tot] = cb[n, tot] = pb[n, tot] = pc[n, tot] = 0
        pb, pc = pb[:, k0p:k0p + nkp], pc[:, k0p:k0p + nkp]
        pb[~(pb > 0).any(1), 0] = -1                                          # Kennzeichen: Säule ohne Träger
        return klasse.reshape(schl.shape).astype(np.int32), ca.astype(np.float32), cb.astype(np.float32), pb.astype(np.float32), pc.astype(np.float32)

    tx, ty, tz = tabelle(0), tabelle(1), tabelle(2)

    # ------------------------------------------------------------------ Speisung
    leiter = _Leiter(tx, ty, tz)
    kanten = _port_kanten(s, x, y, z, leiter, quer)
    teile, reihen = kanten
    n_reihe = len(reihen[0])
    r_kante = s.z0 * len(reihen) / n_reihe
    dxh, dyh = _dual(dx), _dual(dy)
    pk, pi, pj, pl, pca, pcb, pcs, pdl = ([] for _ in range(8))
    for r in reihen:
        for komp, i, j, k, vz in r:
            laenge = (dx[i], dy[j], dzz[k])[komp]
            quers = (dyh[j] * dzh[k], dxh[i] * dzh[k], dxh[i] * dyh[j])[komp]
            t = (tx, ty, tz)[komp]
            ca, cb = float(t[1][t[0][i, j], k]), float(t[2][t[0][i, j], k])
            eps = EPS0 * C0 * dt / cb                                         # wirksame Permittivität samt Verlustanteil
            q = dt * laenge / (2 * eps * r_kante * quers)
            pk.append(komp)
            pi.append(i)
            pj.append(j)
            pl.append(k)
            pca.append((ca - q) / (1 + q))
            pcb.append(1 / (1 + q))
            pcs.append(-vz * 2 * q / (1 + q) / (n_reihe * laenge))            # Teilspannung je Kante in Reihe
            pdl.append(vz * laenge / len(reihen))
    port = dict(pk=np.array(pk, np.int64), pi=np.array(pi, np.int64), pj=np.array(pj, np.int64), pl=np.array(pl, np.int64),
                pca=np.array(pca, np.float32), pcb=np.array(pcb, np.float32), pcs=np.array(pcs, np.float32), pdl=np.array(pdl, np.float32),
                z0=s.z0, text=teile)
    kup = [(b[0], b[1], b[2], b[3]) for b in bleche if b[0] != "Metallkern"]
    n = max(len(t[3]) for t in (tx, ty, tz))
    pb, pc = np.full((3, n, nkp), -1, np.float32), np.zeros((3, n, nkp), np.float32)
    for m, t in enumerate((tx, ty, tz)):
        pb[m, :len(t[3])], pc[m, :len(t[4])] = t[3], t[4]
    pol = (np.float32(pol_a), pb, pc, k0p)
    return Aufbau(x * 1e-3, y * 1e-3, z * 1e-3, dt, (tx[0], ty[0], tz[0]), (tx[1], tx[2], ty[1], ty[2], tz[1], tz[2]), port, kup, pol, winkel, mitte)


def _dual(d):
    q = np.empty(len(d) + 1)
    q[1:-1] = (d[1:] + d[:-1]) / 2
    q[0], q[-1] = d[0], d[-1]
    return q


def _mit_rand(x):
    """Hängt die Zellen der Randschicht an."""
    a, b = x[1] - x[0], x[-1] - x[-2]
    return np.concatenate([x[0] - a * np.arange(RAND, 0, -1), x, x[-1] + b * np.arange(1, RAND + 1)])


def _knoten(x, y, px, py, bleche, ks, weit):
    """Gitterknoten zu einem Loch: bevorzugt einer, der in allen beteiligten Lagen auf Kupfer liegt."""
    i, j = int(np.argmin(np.abs(x - px))), int(np.argmin(np.abs(y - py)))
    best, wert = (i, j), None
    for a in range(max(1, i - 3), min(len(x) - 1, i + 4)):
        for b in range(max(1, j - 3), min(len(y) - 1, j + 4)):
            d = math.hypot(x[a] - px, y[b] - py)
            if d > weit and (a, b) != (i, j):
                continue
            treffer = sum(1 for q in bleche if min(ks) <= q[1] <= max(ks) and (q[2][a, b] or q[2][a - 1, b] or q[3][a, b] or q[3][a, b - 1]))
            w = (-treffer, d)
            if wert is None or w < wert:
                best, wert = (a, b), w
    return best


class _Leiter:
    """Fragt ab, ob eine Gitterkante metallisch ist."""

    def __init__(self, tx, ty, tz):
        self.t = (tx, ty, tz)

    def kante(self, komp, i, j, k) -> bool:
        kl, ca, cb, *_ = self.t[komp]
        if not (0 <= i < kl.shape[0] and 0 <= j < kl.shape[1] and 0 <= k < ca.shape[1]):
            return False
        c = kl[i, j]
        return ca[c, k] < 0.5 and cb[c, k] < 0.05 * self._luft(komp)

    def _luft(self, komp):
        return float(self.t[komp][2].max())

    def knoten(self, i, j, k) -> bool:
        """Hängt am Knoten mindestens eine Metallkante?"""
        return any(self.kante(*q) for q in ((0, i, j, k), (0, i - 1, j, k), (1, i, j, k), (1, i, j - 1, k), (2, i, j, k), (2, i, j, k - 1)))


def _port_kanten(s, x, y, z, leiter: _Leiter, quer):
    """Kanten zwischen Signal und Masse. Liefert (Text, [Reihen aus (Richtung, i, j, k, Vorzeichen)])."""
    if s.senkrecht:
        k0, k1 = sorted(int(np.argmin(np.abs(z - v))) for v in (s.p[2], s.n[2]))
        vz = 1 if s.p[2] > s.n[2] else -1
        i0, j0 = int(np.argmin(np.abs(x - s.p[0]))), int(np.argmin(np.abs(y - s.p[1])))
        reihen = []
        r = max(0.0, s.breite / 2 - quer / 3)
        for i in range(max(1, i0 - 6), min(len(x) - 1, i0 + 7)):
            for j in range(max(1, j0 - 6), min(len(y) - 1, j0 + 7)):
                nah = (i, j) == (i0, j0)
                if not nah and (abs(x[i] - s.p[0]) > r or abs(y[j] - s.p[1]) > quer * 0.6):
                    continue
                if leiter.knoten(i, j, k0) and leiter.knoten(i, j, k1) and not any(leiter.kante(2, i, j, k) for k in range(k0, k1)):
                    reihen.append([(2, i, j, k, vz) for k in range(k0, k1)])
        if not reihen:
            raise ModellFehler("Der Speisepunkt liegt nicht über zwei Kupferlagen. Bitte eine Stelle wählen, an der oben und unten Kupfer ist.")
        return "senkrecht", reihen
    a = 0 if abs(s.p[0] - s.n[0]) >= abs(s.p[1] - s.n[1]) else 1
    g, q = (x, y) if a == 0 else (y, x)
    k = int(np.argmin(np.abs(z - s.p[2])))
    m = int(np.argmin(np.abs(g - (s.p[a] + s.n[a]) / 2)))
    vz = 1 if s.p[a] > s.n[a] else -1
    weit = abs(s.p[a] - s.n[a]) / 2 + 1.5
    c0 = s.p[1 - a]
    n0 = int(np.argmin(np.abs(q - c0)))
    reihen = []
    kn = (lambda u, v: leiter.knoten(u, v, k)) if a == 0 else (lambda u, v: leiter.knoten(v, u, k))
    ka = (lambda u, v: leiter.kante(0, u, v, k)) if a == 0 else (lambda u, v: leiter.kante(1, v, u, k))
    for n in range(max(1, n0 - 8), min(len(q) - 1, n0 + 9)):
        if n != n0 and abs(q[n] - c0) > s.breite / 2 - quer / 3:
            continue
        start = min(range(max(1, m - 2), min(len(g) - 1, m + 3)), key=lambda u: (kn(u, n), abs(u - m)))
        if kn(start, n):                                                    # Spalt nur eine Zelle breit
            u = next((u for u in range(max(0, m - 2), min(len(g) - 1, m + 2)) if kn(u, n) and kn(u + 1, n) and not ka(u, n)), None)
            if u is None:
                continue
            lo, hi = u, u + 1
        else:
            lo = hi = start
            while lo > 0 and not kn(lo, n):
                lo -= 1
            while hi < len(g) - 1 and not kn(hi, n):
                hi += 1
            if g[start] - g[lo] > weit + 1 or g[hi] - g[start] > weit + 1 or lo == 0 or hi == len(g) - 1:
                continue
        reihen.append([(a, u, n, k, vz) if a == 0 else (a, n, u, k, vz) for u in range(lo, hi)])
    if not reihen:
        raise ModellFehler("Der Speisepunkt liegt nicht zwischen zwei Leitern. Bitte den Spalt zwischen Antenne und Masse anklicken.")
    kurz = min(len(r) for r in reihen)                                       # ungleich lange Reihen (schräge Kante): kürzeste Sorte behalten
    return "Spalt", [r for r in reihen if len(r) == kurz]


def _metall_raum(teile, x, y, z, xm, ym, zm):
    """Räumliche Metallteile: Kanten, deren Mitte im Körper liegt (Strahl nach oben, Zahl der Durchstöße)."""
    aus = []
    for gx, gy, gz in ((xm, y, z), (x, ym, z), (x, y, zm)):
        m = np.zeros((len(x), len(y), len(z)), bool)
        for t in teile:
            m[:len(gx), :len(gy), :len(gz)] |= _im_koerper(t.dreiecke, gx, gy, gz)
        aus.append(m)
    return aus


def _im_koerper(d, gx, gy, gz):
    """Punktgitter im geschlossenen Dreiecksnetz (gerade/ungerade Zahl der Schnitte mit senkrechten Strahlen)."""
    m = np.zeros((len(gx), len(gy), len(gz) + 1), np.int32)
    ex, ey = 1.234e-5, 2.71e-5                                               # winziger Versatz gegen Treffer genau auf Kanten
    p = d[:, :, :2] - np.array([ex, ey])
    flaeche = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
    for n in np.nonzero(np.abs(flaeche) > 1e-12)[0]:
        a, b, c = p[n]
        i0, i1 = np.searchsorted(gx, [min(a[0], b[0], c[0]), max(a[0], b[0], c[0])])
        j0, j1 = np.searchsorted(gy, [min(a[1], b[1], c[1]), max(a[1], b[1], c[1])])
        if i0 == i1 or j0 == j1:
            continue
        X, Y = np.meshgrid(gx[i0:i1], gy[j0:j1], indexing="ij")
        u = ((b[0] - X) * (c[1] - Y) - (c[0] - X) * (b[1] - Y)) / flaeche[n]
        v = ((c[0] - X) * (a[1] - Y) - (a[0] - X) * (c[1] - Y)) / flaeche[n]
        w = 1 - u - v
        t = (u >= 0) & (v >= 0) & (w >= 0)
        ii, jj = np.nonzero(t)
        hz = u[t] * d[n, 0, 2] + v[t] * d[n, 1, 2] + w[t] * d[n, 2, 2]
        np.add.at(m, (ii + i0, jj + j0, np.searchsorted(gz, hz)), 1)
    return np.cumsum(m, axis=2)[:, :, :-1] % 2 == 1


__all__ = ["Aufbau", "GUETEN", "Guete", "MultiPolygon", "Point", "RAND", "baue", "hauptrichtung"]

"""Kleiner Software-Zeichner für die 3D-Ansicht: Dreiecke mit Tiefenspeicher. Braucht weder OpenGL noch Grafiktreiber."""
from __future__ import annotations

import numpy as np
from numba import njit

_OPT = dict(fastmath=True, nogil=True, cache=True)


@njit(**_OPT)
def dreiecke_malen(p, farbe, bild, tiefe, deck, schreibe_tiefe):
    """p (n, 3, 3): x, y in Bildpunkten, z Tiefe (kleiner = näher). farbe (n, 3, 3) 0..255. bild (h, b, 4) float32, vormultipliziert."""
    h, b = tiefe.shape
    for n in range(p.shape[0]):
        x0, y0, z0 = p[n, 0]
        x1, y1, z1 = p[n, 1]
        x2, y2, z2 = p[n, 2]
        fl = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(fl) < 1e-6 or z0 <= 0 or z1 <= 0 or z2 <= 0:
            continue
        lo_x, hi_x = max(0, int(min(x0, x1, x2))), min(b - 1, int(max(x0, x1, x2)) + 1)
        lo_y, hi_y = max(0, int(min(y0, y1, y2))), min(h - 1, int(max(y0, y1, y2)) + 1)
        k = 1 / fl
        for y in range(lo_y, hi_y + 1):
            py = y + 0.5
            for x in range(lo_x, hi_x + 1):
                px = x + 0.5
                u = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * k
                v = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * k
                w = 1 - u - v
                if u < 0 or v < 0 or w < 0:
                    continue
                z = u * z0 + v * z1 + w * z2
                if z >= tiefe[y, x]:
                    continue
                if schreibe_tiefe:
                    tiefe[y, x] = z
                for c in range(3):
                    f = u * farbe[n, 0, c] + v * farbe[n, 1, c] + w * farbe[n, 2, c]
                    bild[y, x, c] = bild[y, x, c] * (1 - deck) + f * deck
                bild[y, x, 3] = bild[y, x, 3] * (1 - deck) + 255 * deck


@njit(**_OPT)
def verkleinern(bild, s, aus):
    """Mittelt s × s Bildpunkte (Kantenglättung) und schreibt BGRA mit vormultipliziertem Alpha."""
    h, b = aus.shape[0], aus.shape[1]
    k = 1.0 / (s * s)
    for y in range(h):
        for x in range(b):
            r = g = bl = a = 0.0
            for j in range(s):
                for i in range(s):
                    q = bild[y * s + j, x * s + i]
                    r += q[0]
                    g += q[1]
                    bl += q[2]
                    a += q[3]
            aus[y, x, 0] = min(255, max(0, int(bl * k + 0.5)))
            aus[y, x, 1] = min(255, max(0, int(g * k + 0.5)))
            aus[y, x, 2] = min(255, max(0, int(r * k + 0.5)))
            aus[y, x, 3] = min(255, max(0, int(a * k + 0.5)))


def licht(ecken, farbe, normalen=None) -> np.ndarray:
    """Farbe je Ecke mit zweiseitiger Beleuchtung. ecken (n, 3, 3) im Kamerasystem, farbe (3,), (n, 3) oder (n, 3, 3) in 0..1."""
    if normalen is None:
        q = np.cross(ecken[:, 1] - ecken[:, 0], ecken[:, 2] - ecken[:, 0])
        q /= np.maximum(np.linalg.norm(q, axis=1), 1e-12)[:, None]
        normalen = np.repeat(q[:, None], 3, 1)
    l1, l2 = np.array([-0.35, 0.55, -0.76]), np.array([0.7, 0.1, -0.7])       # von links oben vorn, Aufhellung von rechts
    l1, l2 = l1 / np.linalg.norm(l1), l2 / np.linalg.norm(l2)
    h = 0.42 + 0.50 * np.abs(normalen @ l1) + 0.16 * np.abs(normalen @ l2)
    f = np.asarray(farbe, float)
    if f.ndim == 1:
        f = f[None, None]
    elif f.ndim == 2:
        f = f[:, None]
    return np.clip(f * h[..., None] * 255, 0, 255).astype(np.float32)

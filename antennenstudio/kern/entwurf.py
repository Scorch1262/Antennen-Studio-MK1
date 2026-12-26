"""Schlägt zu Frequenz, Plattenform und gewünschter Abstrahlung eine Antenne vor und legt sie auf die Platte.

Alle Bauformen entstehen in einem eigenen Koordinatensystem („oben“ = +y, zur Antennenkante) und werden dann gedreht
und verschoben. Zwei Stellgrößen je Bauform lassen sich nachregeln: ``laenge`` (Frequenz) und ``koppel`` (Anpassung).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

from .anschluss import Anschluss, Eingebaut, KeinPlatz, einbauen, einbauen_spalt, platzbedarf
from .feld import C0
from .material import MATERIALIEN, Material, eps_effektiv, streifen_breite
from .modell import Lage, Modell, Speisung, Via, viele

RAND = 0.5                         # mm, Abstand Kupfer zur Plattenkante
FALTE = 0.36                       # so viel tragen die senkrechten Stücke eines Mäanders zur elektrischen Länge bei
BOHRUNG = 0.4                      # mm, Durchkontaktierung
ENDE_AB = -1                       # Kennzahl für „offenes Ende abgewinkelt“ statt einer Faltenzahl
F_MIN, F_MAX = 300e6, 12e9

WUENSCHE = {
    "rundum": ("Rundum", "In alle Richtungen etwa gleich stark, für Geräte ohne feste Ausrichtung"),
    "einseitig": ("Einseitig", "Keule senkrecht von der Oberseite weg, kaum Abstrahlung nach hinten"),
    "beidseitig": ("Beidseitig", "Nach vorn und hinten gleich, Nullstellen an den beiden Enden der Antenne"),
    "kante": ("Zur Kante", "Keule in der Plattenebene in eine wählbare Richtung"),
}
BAUFORM = {"rundum": "ifa", "einseitig": "patch", "beidseitig": "dipol", "kante": "yagi"}
NAMEN = {"ifa": "Inverted-F-Antenne", "mifa": "Mäander-Inverted-F-Antenne", "patch": "Patchantenne", "dipol": "Dipol", "dipol_v": "Abgewinkelter Dipol",
         "yagi": "Yagi-Antenne"}


@dataclass(frozen=True)
class Ziel:
    f: float                       # Hz
    platte: Polygon                # mm
    wunsch: str = "rundum"
    richtung: float | None = None  # Grad gegen +x, None = selbst wählen
    buendelung: int = 1            # 0 breit, 1 mittel, 2 schmal (nur „Zur Kante“)
    material: Material = MATERIALIEN[0]
    dicke: float = 1.6
    kupfer_um: float = 35.0
    z0: float = 50.0
    anschluss: Anschluss = Anschluss()


@dataclass(frozen=True)
class Regler:
    laenge: float = 1.0
    koppel: float = 1.0
    falten: int | None = None      # Mäander: Zahl der Falten (-1: nur Ende abgewinkelt), bleibt während der Abstimmung gleich


@dataclass
class Entwurf:
    ziel: Ziel
    art: str
    regler: Regler
    oben: MultiPolygon             # vollständiges Kupfer für Anzeige und Export
    unten: MultiPolygon
    oben_rechnung: MultiPolygon    # Kupfer für die Rechnung (Zuleitung auf den Speisepunkt gekürzt)
    vias: list[Via]
    speisung: Speisung             # Anschluss in der Rechnung
    anschluss: tuple               # Anschlusspunkt auf der Platine (x, y)
    winkel: float                  # Richtung der Antennenkante in Grad
    masse: list[tuple[str, float]] # Maße für die Anzeige
    hinweise: list[str] = field(default_factory=list)
    leitung: float = 0.0           # mm Zuleitung zwischen Antenne und Anschluss in der Rechnung
    leitung_eps: float = 1.0
    grenzen: dict = field(default_factory=dict)      # erlaubter Bereich der Regler
    antenne: MultiPolygon | None = None              # nur der strahlende Teil (Hervorhebung)
    abgang: tuple | None = None                      # Beginn der Zuleitung: (Punkt, Richtung, Breite, Länge des schmalen Anfangs)
    buchse: Eingebaut | None = None                  # Lötpads oder Buchse mit Leitung
    buchse_fehlt: str = ""                           # Grund, wenn der gewünschte Anschluss keinen Platz hat
    voll: bool = False                               # Ergebnis gehört zur Platine samt Anschluss

    @property
    def name(self) -> str:
        return NAMEN[self.art]

    @property
    def masse_da(self) -> bool:
        """Hat die Bauform eine Massefläche, auf der ein Anschluss frei platziert werden kann?"""
        return self.abgang is not None

    def modell(self, rechnung=True) -> Modell:
        """rechnung=True: Antenne allein, gespeist am Fußpunkt. False: vollständige Platine für Anzeige und Export."""
        z = self.ziel
        if self.buchse is not None and not rechnung:
            b = self.buchse
            lagen = [Lage("Kupfer oben", z.dicke, b.oben)] + ([Lage("Kupfer unten", 0.0, b.unten)] if not b.unten.is_empty else [])
            return Modell(z.platte, z.dicke, z.material, z.kupfer_um, lagen, [*self.vias, *b.vias], b.speisung, name=self.name, buchse=b)
        lagen = [Lage("Kupfer oben", z.dicke, self.oben_rechnung if rechnung else self.oben)]
        if not self.unten.is_empty:
            lagen.append(Lage("Kupfer unten", 0.0, self.unten))
        return Modell(z.platte, z.dicke, z.material, z.kupfer_um, lagen, self.vias, self.speisung, name=self.name)

    def modell_mit_buchse(self) -> Modell:
        """Vollständige Platine für die Rechnung: gespeist in der Buchse, mit deren Metallkörper."""
        z, b = self.ziel, self.buchse
        oben, unten, speisung = b.rechnung
        lagen = [Lage("Kupfer oben", z.dicke, oben)] + ([Lage("Kupfer unten", 0.0, unten)] if not unten.is_empty else [])
        return Modell(z.platte, z.dicke, z.material, z.kupfer_um, lagen, [*self.vias, *b.vias], speisung, b.metall, self.name)


class PasstNicht(Exception):
    """Bauform passt nicht auf die Platte. ``braucht``: (Breite, Höhe) in mm."""

    def __init__(self, text, braucht=None):
        super().__init__(text)
        self.braucht = braucht


# ---------------------------------------------------------------------------------------------- Platzsuche
def _winkel(ziel: Ziel) -> list[tuple[float, float]]:
    """Mögliche Richtungen der Antennenkante mit einem Bonus für Kanten der Platte (Grad, Gewicht)."""
    if ziel.richtung is not None:
        return [(float(ziel.richtung) % 360, 1.0)]
    c = np.asarray(ziel.platte.exterior.simplify(0.2).coords)
    d = np.diff(c, axis=0)
    l = np.hypot(d[:, 0], d[:, 1])
    s = 1 if ziel.platte.exterior.is_ccw else -1
    w = {0.0: 0.9, 90.0: 0.9, 180.0: 0.9, 270.0: 0.9}
    for m in np.argsort(-l)[:8]:
        if l[m] > 0.08 * l.sum():
            a = round(math.degrees(math.atan2(-s * d[m, 0], s * d[m, 1])), 2) % 360        # Normale nach außen
            w[a] = 1.0
    if len(c) > 12:                                                                        # runde Platten: auch dazwischen
        for a in range(0, 360, 30):
            w.setdefault(float(a), 0.85)
    return sorted(w.items())


def _aufrecht(p, winkel):
    """Dreht die Platte so, dass die Richtung ``winkel`` nach +y zeigt."""
    return affinity.rotate(p, 90 - winkel, origin=(0, 0))


def _streifen(frei: Polygon, hoehe: float, stufen=26):
    """Waagerechte Plätze der Höhe ``hoehe``: Liste (y unten, x links, x rechts)."""
    q = frei.intersection(affinity.translate(frei, 0, -hoehe))
    if q.is_empty:
        return []
    x0, y0, x1, y1 = q.bounds
    aus = []
    for y in np.concatenate([np.linspace(y1 - 0.02, y0 + 0.02, stufen)]):
        s = q.intersection(LineString([(x0 - 1, y), (x1 + 1, y)]))
        for g in getattr(s, "geoms", [s]):
            if g.length > 1:
                a = g.bounds
                aus.append((float(y), a[0], a[2]))
    return aus


_vorbereitet: dict = {}


def _ist_frei(frei, x0, y0, x1, y1):
    """Liegt das Rechteck ganz in der Fläche? Die minimal vergrößerte Fläche wird gemerkt, weil hier hunderte Abfragen zusammenkommen."""
    q = _vorbereitet.get(id(frei))
    if q is None or q[0] is not frei:
        if len(_vorbereitet) > 60:
            _vorbereitet.clear()
        q = _vorbereitet[id(frei)] = (frei, frei.buffer(1e-6))
        shapely.prepare(q[1])
    return q[1].covers(box(x0, y0, x1, y1))


def _schlitzfrei(form, minimal=0.4):
    """Entfernt haardünne Reste aus einer Massefläche."""
    return viele(form.buffer(-minimal / 2, join_style="mitre").buffer(minimal / 2, join_style="mitre"))


def _pfad(punkte, w) -> Polygon:
    return LineString(punkte).buffer(w / 2, cap_style="flat", join_style="mitre")


# ---------------------------------------------------------------------------------------------- Inverted-F
def _ifa(z: Ziel, r: Regler) -> Entwurf:
    lam = C0 / z.f * 1e3
    er, h = z.material.er, z.dicke
    eps = 1 + (er - 1) * 0.30 * (1 - math.exp(-h / 1.1))
    px0, py0, px1, py1 = z.platte.bounds
    klein = min(px1 - px0, py1 - py0)
    H = float(np.clip(0.055 * lam, 3.0, max(3.0, 0.30 * klein)))
    w = float(np.clip(min(0.0095 * lam, H / 7.5), 0.7, 1.5))
    gesamt = 0.25 * lam / math.sqrt(eps) * r.laenge                      # elektrische Länge Kurzschluss bis offenes Ende
    arm = max(gesamt - 0.62 * H, 0.4 * gesamt)
    # Platzwahl, Bauform und Faltenzahl hängen nur vom Startwert ab, sonst springt die Abstimmung zwischen Lösungen
    arm0 = max(gesamt / r.laenge - 0.62 * H, 0.4 * gesamt / r.laenge)
    innen = z.platte.buffer(-RAND)
    if innen.is_empty:
        raise PasstNicht("Die Platte ist zu klein.", (0.12 * lam, 0.2 * lam))
    w50 = float(np.clip(streifen_breite(er, h, z.z0), 0.3, 6.0))
    s_grund = lambda br: 0.031 * lam * min(1.0, H / (0.05 * lam)) ** 0.8 * min(1.0, br / (0.15 * lam)) ** 0.5        # noqa: E731
    best = None
    for a, bonus in _winkel(z):
        frei = _aufrecht(innen, a)
        for y, xl, xr in _streifen(frei, H):
            br = xr - xl
            if br < max(6 * w, 0.055 * lam) or not _ist_frei(frei, xl + 0.02, y, xr - 0.02, y + H):
                continue
            masse = frei.intersection(box(-1e4, -1e4, 1e4, y))
            if masse.is_empty:
                continue
            if masse.geom_type != "Polygon":
                masse = max(viele(masse).geoms, key=lambda g: g.area)
            gx0, gy0, gx1, gy1 = masse.bounds
            gh, gb = gy1 - gy0, gx1 - gx0
            if gh < 0.05 * lam or masse.distance(Point((xl + xr) / 2, y)) > 0.5:
                continue
            s0, lz = s_grund(br), min(3.0, 0.4 * gh)                      # Kurzschluss und Zuleitung dürfen keine Bohrung treffen
            wl0 = min(w50, max(0.9, 2 * (s0 - 0.8)))
            weit = min(s0 + wl0 / 2 + 0.6, br)
            seiten = [sp for sp, u in ((False, xl), (True, xr - weit)) if _ist_frei(frei, u, y - lz, u + weit, y)]
            if not seiten:
                continue
            wert = bonus * (min(gh, 0.27 * lam) / (0.27 * lam)) ** 0.7 * (min(br, arm0) / arm0) ** 0.8 * (min(gb, 0.2 * lam) / (0.2 * lam)) ** 0.2
            if best is None or wert > best[0] * 1.0005:
                best = (wert, a, y, xl, xr, masse, seiten[0], frei)
    if best is None:
        raise PasstNicht("Für Antenne und Massefläche ist nicht genug Platz.", (0.13 * lam, 0.13 * lam + H))
    _, a, y0, xl, xr, masse, spiegel, frei = best
    br = xr - xl
    wb = min(w, 0.9)                                                     # Beine schmaler als der Arm, damit sie dicht beieinander stehen können
    auge = max(wb, BOHRUNG + 0.4)                                        # Kupferauge der Durchkontaktierung
    s_min, s_max = auge + 0.35, 0.55 * min(arm, br)
    S = float(np.clip(s_grund(br) * r.koppel, s_min, s_max))
    x0 = xl + w / 2
    y = y0 + H - w / 2
    art = "ifa"
    platz = br - w
    tief = max(H - w - max(1.2, 0.9 * w), w)                              # so weit darf der Leiter zur Masse hinunterreichen
    if r.falten is None and arm0 <= platz * 0.97 and arm <= platz:
        pfad = [(x0, y), (x0 + arm, y)]
        breite = arm + w
    elif r.falten in (None, ENDE_AB) and arm0 - platz <= 0.5 * tief * 0.8:                 # nur wenig zu lang: das offene Ende nach unten abwinkeln
        ab = (arm - platz) / 0.8 + w / 2
        if ab > tief + w / 2:
            raise PasstNicht("Der Leiter ist zu lang für den Platz an der Kante.", (br * 1.1, None))
        pfad = [(x0, y), (xr - w / 2, y), (xr - w / 2, y - ab)] if ab > w / 2 + 0.05 else [(x0, y), (x0 + arm, y)]
        breite = br if ab > w / 2 + 0.05 else arm + w
        r = replace(r, falten=ENDE_AB)
    else:                                                                 # Mäander: Falten zwischen Speisung und Ende
        art = "mifa"
        for wm in (w, 0.8 * w, 0.62 * w, 0.48 * w):
            wm = max(wm, 0.4)
            x0, y = xl + wm / 2, y0 + H - wm / 2
            platz = br - wm
            start = x0 + min(S + 1.2 * wm, 0.4 * platz)
            lang = xr - wm / 2 - start
            tief = max(H - wm - max(1.2, 0.9 * wm), wm)                   # größte Faltentiefe über der Masse
            n_max = max(1, int((lang + 2.3 * wm) / (4.6 * wm)))
            n = (r.falten if r.falten and r.falten > 0 else None) or max(1, math.ceil(max(arm0 - platz, 0.5) / 0.65 / FALTE / (2 * tief)))
            mehr = max(arm - platz, 0.0) / FALTE
            if n <= n_max:
                break
        else:
            raise PasstNicht("Der Leiter ist zu lang für den Platz an der Kante.", (br * n / n_max, None))
        w = wm
        t = mehr / (2 * n)
        if t > tief + 0.01:
            raise PasstNicht("Der Leiter ist zu lang für den Platz an der Kante.", (br * 1.2, None))
        r = replace(r, falten=n)
        schritt = lang / (2 * n)
        t = max(t, 0.01)
        pfad = [(x0, y)]
        x = start
        for _ in range(n):
            pfad += [(x, y), (x, y - t), (x + schritt, y - t), (x + schritt, y)]
            x += 2 * schritt
        pfad.append((xr - w / 2, y))
        if abs(pfad[-1][0] - pfad[-2][0]) < 0.3:
            pfad.pop()
        breite = br
    gy0 = masse.bounds[1]
    tiefe = min(1.8, 0.3 * (y0 - gy0))
    xk = x0 - w / 2 + wb / 2                                               # Kurzschlussbein bündig mit dem Armanfang
    xs = xk + S
    kurz = box(xk - wb / 2, y0 - tiefe, xk - wb / 2 + auge, y0 - max(0.3, tiefe - auge))
    bein1 = box(xk - wb / 2, y0 - tiefe, xk + wb / 2, y + w / 2)
    bein2 = box(xs - wb / 2, y0 - 0.2, xs + wb / 2, y + w / 2)
    frei_unten = y0 - gy0
    wl = min(w50, max(wb, 2 * (S - auge + wb / 2 - 0.35)))              # Zuleitung darf den Kurzschluss nicht berühren
    um = lambda x: xl + xr - x if spiegel else x                          # Kurzschluss rechts statt links  # noqa: E731
    lz = float(np.clip(0.35 * frei_unten, 2.0, 8.0))
    while lz > 2.2 and not _ist_frei(frei, um(xs) - wl / 2, y0 - lz, um(xs) + wl / 2, y0):
        lz = max(2.0, 0.8 * lz)
    leitung = box(xs - wl / 2, y0 - lz, xs + wl / 2, y0)
    leitung_kurz = box(xs - wl / 2, y0 - 1.4, xs + wl / 2, y0)
    strahler = unary_union([_pfad(pfad, w), bein1, bein2, kurz])
    kipp = lambda g: affinity.scale(g, -1, 1, origin=((xl + xr) / 2, 0)) if spiegel else g                                  # noqa: E731
    e = _fertig(z, art, r, a, kipp(unary_union([strahler, leitung])), masse, [(um(xk - wb / 2 + auge / 2), y0 - tiefe + auge / 2, 0.0, h)],
                (um(xs), y0 - 1.0), min(wl, 2.0), (um(xs), y0 - lz + min(wl, 1.2) / 2), oben_rechnung=kipp(unary_union([strahler, leitung_kurz])), antenne=kipp(strahler))
    e.masse = [("Antennenfläche", (breite, H)), ("Leiterbahnbreite", w), ("Leiterlänge", sum(math.dist(p, q) for p, q in zip(pfad[:-1], pfad[1:])) + H - w),
               ("Abstand Kurzschluss zur Speisung", S), ("Massefläche", (masse.bounds[2] - masse.bounds[0], masse.bounds[3] - masse.bounds[1])),
               (f"Zuleitung {z.z0:.0f} Ω, Breite", wl)]
    e.grenzen = {"koppel": (s_min / S * r.koppel, s_max / S * r.koppel)}
    e.abgang = _abgang(a, (um(xs), y0), wl, tiefe + 0.5)
    if y0 - gy0 < 0.15 * lam:
        e.hinweise.append("Die Massefläche ist kürzer als ein Achtel der Wellenlänge. Bandbreite und Wirkungsgrad leiden darunter.")
    if art == "mifa":
        e.hinweise.append("Der Leiter ist gefaltet, damit er auf die Kante passt. Ein breiterer Rand bringt mehr Bandbreite.")
    if z.material.metallkern:
        e.hinweise.append("Unter der Antenne darf kein Metallkern liegen. Mit diesem Träger funktioniert die Bauform nicht.")
    return e


# ---------------------------------------------------------------------------------------------- Patch
def _patch(z: Ziel, r: Regler) -> Entwurf:
    lam = C0 / z.f * 1e3
    er = z.material.er
    h = z.material.isolierung if z.material.metallkern else z.dicke
    W = lam / 2 * math.sqrt(2 / (er + 1))
    ee = eps_effektiv(er, W, h)
    dl = 0.412 * h * (ee + 0.3) * (W / h + 0.264) / ((ee - 0.258) * (W / h + 0.8))
    L = (lam / (2 * math.sqrt(ee)) - 2 * dl) * r.laenge
    w50 = float(np.clip(streifen_breite(er, h, z.z0), 0.15, 8.0))
    steg = max(3 * h, 1.5)                                               # Masse steht über den Patch hinaus
    zul = max(4.0, 2.5 * h, platzbedarf(z.anschluss))
    innen = z.platte.buffer(-RAND)
    best = None
    if not innen.is_empty:
        for a, bonus in _winkel(z):
            frei = _aufrecht(innen, a)
            fx0, fy0, fx1, fy1 = frei.bounds
            for wf in (1.0, 0.85, 0.72, 0.6):
                b, hoch = W * wf + 2 * steg, L + steg + zul
                if fx1 - fx0 < b or fy1 - fy0 < hoch:
                    continue
                p = _box_platz(frei, b, hoch)
                if p is not None:
                    wert = bonus * wf
                    if best is None or wert > best[0] + 1e-9:
                        best = (wert, a, p, W * wf, frei)
                    break
    if best is None and z.anschluss.art != "ohne":                           # der Anschluss braucht zu viel Platz: Patch wie ohne ihn setzen, Buchse daneben suchen
        return _patch(replace(z, anschluss=Anschluss()), r)
    if best is None:
        raise PasstNicht("Der Patch passt nicht auf die Platte.", (0.6 * W + 2 * steg + 2 * RAND, L + steg + zul + 2 * RAND))
    _, a, (cx, cy), W, frei = best
    y0, y1 = cy - (L + steg + zul) / 2 + zul, cy + (L + steg + zul) / 2 - steg
    g1 = W / (120 * lam) * (1 - (2 * math.pi * h / lam) ** 2 / 24)       # Strahlungsleitwert eines Randspalts
    r_rand = min(1 / (2 * max(g1, 1e-6)) * 0.75, 600)
    basis = L / math.pi * math.acos(min(1.0, math.sqrt(z.z0 / max(r_rand, z.z0 * 1.02))))
    d_min, d_max = 0.0, 0.48 * L
    tief = float(np.clip(basis + (r.koppel - 1) * L, d_min, d_max))
    luecke = max(0.4 * w50, 0.25)
    patch = box(cx - W / 2, y0, cx + W / 2, y1)
    kerbe = unary_union([box(cx - w50 / 2 - luecke, y0 - 1, cx - w50 / 2, y0 + tief), box(cx + w50 / 2, y0 - 1, cx + w50 / 2 + luecke, y0 + tief)])
    strahler = patch.difference(kerbe) if tief > 0.05 else patch
    unten_y = _kante_unten(frei, cx, w50, y0)
    leitung = box(cx - w50 / 2, unten_y, cx + w50 / 2, y0 + 0.01)
    ende = max(unten_y, y0 - max(4.0, 2 * h))
    leitung_kurz = box(cx - w50 / 2, ende, cx + w50 / 2, y0 + 0.01)
    ye = ende + min(1.0, 0.2 * (y0 - ende))
    e = _fertig(z, "patch", r, a, unary_union([strahler, leitung]), frei, [], (cx, ye), min(w50, 3.0), (cx, unten_y + min(w50, 1.5) / 2),
                oben_rechnung=unary_union([strahler, leitung_kurz]), antenne=strahler)
    e.leitung, e.leitung_eps = y0 + tief - ye, eps_effektiv(er, w50, h)
    e.abgang = _abgang(a, (cx, y0), w50, max(1.0, 0.8 * h))
    e.masse = [("Patch (Breite × Länge)", (W, L)), ("Kerbtiefe der Speisung", tief), ("Kerbbreite je Seite", luecke), (f"Zuleitung {z.z0:.0f} Ω, Breite", w50),
               ("Massefläche", (frei.bounds[2] - frei.bounds[0], frei.bounds[3] - frei.bounds[1]))]
    e.grenzen = {"koppel": (1 + (d_min - basis) / L, 1 + (d_max - basis) / L)}
    if z.material.metallkern:
        e.hinweise.append("Der Metallkern liegt nur 0,1 mm unter dem Patch. Fast die ganze Leistung wird zu Wärme.")
    elif h < 0.008 * lam:
        e.hinweise.append("Der Träger ist dünn gegenüber der Wellenlänge. Ein dickerer Träger bringt mehr Bandbreite.")
    if z.material.tand > 0.01 and not z.material.metallkern:
        e.hinweise.append("Bei einem Patch kostet FR4 viel Wirkungsgrad. Mit Rogers RO4350B oder RO4003C wird er deutlich besser.")
    return e


def _box_platz(frei, b, h):
    """Platz für ein Rechteck b × h, möglichst in der Mitte der Fläche. Liefert den Mittelpunkt."""
    c = frei.representative_point() if not frei.contains(frei.centroid) else frei.centroid
    x0, y0, x1, y1 = frei.bounds
    if _ist_frei(frei, c.x - b / 2, c.y - h / 2, c.x + b / 2, c.y + h / 2):
        return c.x, c.y
    xs = np.linspace(x0 + b / 2, x1 - b / 2, 11)
    ys = np.linspace(y0 + h / 2, y1 - h / 2, 11)
    for x, y in sorted(((x, y) for x in xs for y in ys), key=lambda p: math.dist(p, (c.x, c.y))):
        if _ist_frei(frei, x - b / 2, y - h / 2, x + b / 2, y + h / 2):
            return float(x), float(y)
    return None


def _kante_unten(frei, x, w, y):
    """Tiefster Punkt, bis zu dem ein Streifen der Breite w von y nach unten in der Fläche bleibt."""
    s = frei.intersection(box(x - w / 2, -1e4, x + w / 2, y))
    if s.geom_type != "Polygon":
        s = max(viele(s).geoms, key=lambda g: g.bounds[3], default=None)
        if s is None:
            return y - 1
    c = np.asarray(s.exterior.coords)
    m = c[c[:, 1] < y - 0.01]
    return float(m[:, 1].max() if len(m) and not frei.contains(box(x - w / 2 + .01, m[:, 1].min() + .01, x + w / 2 - .01, y - .01)) else m[:, 1].min()) if len(m) else y - 1


# ---------------------------------------------------------------------------------------------- Dipol
def _eps_frei(er, h, w):
    """Verkürzung eines Leiters auf einem Träger ohne Masse (an eigene Feldrechnungen angepasst, εr 2 bis 11, h/w 0,05 bis 2)."""
    return 1 + 0.151 * (er - 1) * (4.4 / er) ** 0.4 * math.log(1 + 4 * h / w) if er > 1.01 else 1.0


def _dipol(z: Ziel, r: Regler) -> Entwurf:
    lam = C0 / z.f * 1e3
    w = float(np.clip(0.014 * lam, 0.8, 3.0))
    spalt = max(0.8, 0.6 * w)
    lang = 0.468 * lam / math.sqrt(_eps_frei(z.material.er, z.dicke, w)) * r.laenge
    innen = z.platte.buffer(-RAND)
    best = None
    if not innen.is_empty:
        for a, bonus in _winkel(replace(z, richtung=z.richtung) if z.richtung is not None else z):
            frei = _aufrecht(innen, a)
            c = frei.centroid
            for tiefe in (0.0, 0.06, 0.1, 0.14, 0.18):
                hoch = w + tiefe * lam
                for y, xl, xr in _streifen(frei, hoch, 15):
                    br = xr - xl
                    noetig = lang - 2 * max(0.0, tiefe * lam) * 0.82 if tiefe else lang
                    noetig = max(noetig, 0.42 * lang)
                    if br < noetig + 0.05 or not _ist_frei(frei, xl + 0.02, y, xr - 0.02, y + hoch):
                        continue
                    mitte = abs((xl + xr) / 2 - c.x) + abs(y + hoch / 2 - c.y)
                    wert = bonus * (1 - 1.8 * tiefe) - 0.15 * mitte / lam
                    if best is None or wert > best[0] + 1e-6:
                        best = (wert, a, y, xl, xr, hoch, tiefe)
                if best is not None and best[-1] == tiefe and tiefe == 0:
                    break
    if best is None:
        raise PasstNicht("Der Dipol passt nicht auf die Platte.", (0.62 * lang + 2 * RAND, 0.18 * lam + 2 * RAND))
    _, a, y0, xl, xr, hoch, tiefe = best
    br = xr - xl
    cx, y = (xl + xr) / 2, y0 + hoch - w / 2
    halb = lang / 2
    art = "dipol"
    if tiefe == 0:
        links, rechts = [(cx - spalt / 2, y), (cx - halb, y)], [(cx + spalt / 2, y), (cx + halb, y)]
        gb, gh = lang, w
    else:                                                                 # Enden abgewinkelt
        art = "dipol_v"
        waag = min(halb, br / 2 - w / 2)
        ab = min((halb - waag) / 0.82, hoch - w)
        if ab < w:                                                        # Rest zu kurz zum Abwinkeln
            waag, ab = halb - 0.82 * w, w
        links = [(cx - spalt / 2, y), (cx - waag, y), (cx - waag, y - ab)]
        rechts = [(cx + spalt / 2, y), (cx + waag, y), (cx + waag, y - ab)]
        gb, gh = 2 * waag + w, ab + w
    kupfer = unary_union([_pfad(links, w), _pfad(rechts, w)])
    e = _fertig(z, art, r, a, kupfer, None, [], (cx + spalt / 2, y), w, (cx, y), gegen=(cx - spalt / 2, y), antenne=kupfer)
    e.masse = [("Antennenfläche", (gb, gh)), ("Gesamtlänge der Leiter", lang), ("Leiterbahnbreite", w), ("Spalt an der Speisung", spalt)]
    e.hinweise.append("Der Dipol braucht eine symmetrische Speisung (Balun oder Funkchip mit symmetrischem Ausgang). Unter und neben ihm darf keine Massefläche liegen.")
    return e


# ---------------------------------------------------------------------------------------------- Yagi
# Anteile der Freiraumwellenlänge: Reflektor, Strahler, Direktoren und ihre Abstände
YAGI = {"laengen": (0.505, 0.462, 0.388), "reflektor": 0.20, "direktoren": (0.13, 0.17, 0.20, 0.22)}


def _yagi(z: Ziel, r: Regler) -> Entwurf:
    lam = C0 / z.f * 1e3
    w = float(np.clip(0.012 * lam, 0.8, 2.5))
    spalt = max(0.8, 0.6 * w)
    k = 1 / math.sqrt(_eps_frei(z.material.er, z.dicke, w))
    l_ref, l_str, l_dir = (v * lam * k * r.laenge for v in YAGI["laengen"])
    abst_r = YAGI["reflektor"] * lam
    abst_d = tuple(v * lam for v in YAGI["direktoren"])
    wunsch = (0, 1, 3)[int(np.clip(z.buendelung, 0, 2))]
    innen = z.platte.buffer(-RAND)
    best = None
    if not innen.is_empty:
        for n in range(wunsch, -1, -1):
            hoch = abst_r + sum(abst_d[:n]) + w
            for a, bonus in _winkel(z):
                frei = _aufrecht(innen, a)
                x0, y0, x1, y1 = frei.bounds
                if x1 - x0 < l_ref or y1 - y0 < hoch:
                    continue
                p = _box_platz(frei, l_ref + 0.02, hoch + 0.02)
                if p is not None and (best is None or bonus > best[0]):
                    best = (bonus, a, p, n, hoch, y1 - y0)
            if best is not None:
                break
    if best is not None:                                                  # Anpassung: kürzere Direktoren heben den Widerstand, ohne Direktor der Abstand
        if best[3]:
            l_dir *= 1 - 0.13 * (r.koppel - 1)
        else:
            frei_y = best[5] - w
            abst_r = float(np.clip(abst_r * r.koppel, 0.10 * lam, max(min(0.32 * lam, frei_y), 0.10 * lam)))
    else:
        raise PasstNicht("Die Yagi-Antenne passt nicht auf die Platte.", (l_ref + 2 * RAND, abst_r + w + 2 * RAND))
    _, a, (cx, cy), n, hoch, _ = best
    if not n:
        hoch = abst_r + w
    y = cy - hoch / 2 + w / 2
    teile = [box(cx - l_ref / 2, y - w / 2, cx + l_ref / 2, y + w / 2)]
    y += abst_r
    ys = y
    teile += [box(cx - l_str / 2, y - w / 2, cx - spalt / 2, y + w / 2), box(cx + spalt / 2, y - w / 2, cx + l_str / 2, y + w / 2)]
    for d in abst_d[:n]:
        y += d
        teile.append(box(cx - l_dir / 2, y - w / 2, cx + l_dir / 2, y + w / 2))
    kupfer = unary_union(teile)
    e = _fertig(z, "yagi", r, a, kupfer, None, [], (cx + spalt / 2, ys), w, (cx, ys), gegen=(cx - spalt / 2, ys), antenne=kupfer)
    e.masse = [("Antennenfläche", (l_ref, hoch)), ("Reflektor", l_ref), ("Strahler", l_str), (f"Direktoren ({n})", l_dir), ("Abstand Reflektor zum Strahler", abst_r),
               ("Leiterbahnbreite", w)]
    if n == 0:
        e.masse.pop(3)
    e.grenzen = {"koppel": (0.7, 2.0)}
    e.hinweise.append("Die Yagi-Antenne braucht eine symmetrische Speisung (Balun oder Funkchip mit symmetrischem Ausgang). Unter ihr darf keine Massefläche liegen.")
    if n < wunsch:
        e.hinweise.append(f"Platz ist nur für {n} von {wunsch} Direktoren, die Keule wird breiter als gewünscht." if n else
                          "Für Direktoren ist kein Platz, die Keule bleibt breit.")
    return e


# ---------------------------------------------------------------------------------------------- Zusammenbau
def _fertig(z, art, r, winkel, oben, masse, vias, speise, breite, anschluss, oben_rechnung=None, gegen=None, antenne=None) -> Entwurf:
    """Dreht den Entwurf zurück auf die Platte und schneidet das Kupfer an Bohrungen und Kanten frei."""
    dreh = lambda g: affinity.rotate(g, winkel - 90, origin=(0, 0))        # noqa: E731
    c, s = math.cos(math.radians(winkel - 90)), math.sin(math.radians(winkel - 90))
    pkt = lambda p: (c * p[0] - s * p[1], s * p[0] + c * p[1])             # noqa: E731
    innen = z.platte.buffer(-RAND + 0.01)
    unten = MultiPolygon()
    if masse is not None:
        unten = viele(_schlitzfrei(viele(dreh(masse).intersection(innen))).intersection(innen))
        if z.material.metallkern:
            unten = MultiPolygon()                                         # der Metallkern ist die Masse
    fertig = lambda g: viele(dreh(g).intersection(innen))                  # noqa: E731
    o = fertig(oben)
    h = z.dicke
    z_masse = z.dicke - z.material.isolierung if z.material.metallkern else 0.0
    p = pkt(speise)
    if gegen is None:
        sp = Speisung((*p, h), (*p, z_masse), breite, z.z0)
    else:
        sp = Speisung((*p, h), (*pkt(gegen), h), breite, z.z0)
    vs = [Via(*pkt((x, y)), BOHRUNG, z0, z1) for x, y, z0, z1 in vias]
    return Entwurf(z, art, r, o, unten, fertig(oben_rechnung) if oben_rechnung is not None else o, vs, sp, pkt(anschluss), winkel, [],
                   antenne=fertig(antenne) if antenne is not None else o)


def _abgang(winkel, punkt, breite, schmal) -> tuple:
    """Beginn der Zuleitung in Plattenkoordinaten; im gedrehten System zeigt sie nach unten."""
    c, s = math.cos(math.radians(winkel - 90)), math.sin(math.radians(winkel - 90))
    return (c * punkt[0] - s * punkt[1], s * punkt[0] + c * punkt[1]), (s, -c), breite, schmal


_BAU = {"ifa": _ifa, "patch": _patch, "dipol": _dipol, "yagi": _yagi}


def schlage_vor(ziel: Ziel, regler: Regler = Regler(), art: str | None = None) -> Entwurf:
    """Sofort-Vorschlag ohne Feldrechnung. Wirft PasstNicht, wenn die Bauform keinen Platz hat."""
    if ziel.platte is None or ziel.platte.is_empty or not ziel.platte.is_valid:
        raise PasstNicht("Der Umriss der Platte ist nicht geschlossen oder überschneidet sich.")
    e = _BAU[art or BAUFORM[ziel.wunsch]](ziel, regler)
    e.ziel = ziel
    if ziel.anschluss.art != "ohne":
        _anschliessen(e)
    return e


def passt(ziel: Ziel, regler: Regler):
    """Nur prüfen, ob die Antenne Platz hat (ohne den Anschluss zu platzieren). Wirft PasstNicht."""
    _BAU[BAUFORM[ziel.wunsch]](ziel, regler)


def _anschliessen(e: Entwurf):
    """Ergänzt Lötpads oder Buchse. Findet sie keinen Platz, bleibt die Antenne ohne Anschluss und der Grund wird vermerkt."""
    z = e.ziel
    try:
        if z.material.metallkern:
            raise KeinPlatz("Auf Platinen mit Metallkern gibt es keine Masse unter der Leitung, an die sich eine Buchse anschließen lässt.")
        if e.abgang is None:
            e.buchse = einbauen_spalt(z.platte, z.dicke, e.oben, e.speisung, z.anschluss, z.z0)
        else:
            w50 = float(np.clip(streifen_breite(z.material.er, z.dicke, z.z0), 0.15, 6.0))
            e.buchse = einbauen(z.platte, z.dicke, e.unten, e.antenne, e.abgang, z.anschluss, w50, C0 / z.f * 1e3, z.z0)
    except KeinPlatz as f:
        e.buchse_fehlt = str(f)
        return
    b = e.buchse
    e.hinweise += b.hinweise
    if z.anschluss.art == "ufl" and z.f > 6.05e9:
        e.hinweise.append("U.FL-Buchsen sind nur bis 6 GHz angegeben.")
    e.masse = [q for q in e.masse if not q[0].startswith("Zuleitung")]
    if b.leitung is not None:
        e.masse += [(f"Leitung {z.z0:.0f} Ω (Breite × Länge)", (b.breite, b.laenge))]
    e.anschluss = b.ort


def kleinste_frequenz(ziel: Ziel, art: str | None = None) -> float | None:
    """Tiefste Frequenz, ab der die gewünschte Bauform auf diese Platte passt."""
    a, b = max(ziel.f, F_MIN), F_MAX
    ziel = replace(ziel, anschluss=Anschluss())
    try:
        schlage_vor(replace(ziel, f=b), art=art)
    except PasstNicht:
        return None
    for _ in range(9):
        m = math.sqrt(a * b)
        try:
            schlage_vor(replace(ziel, f=m), art=art)
            b = m
        except PasstNicht:
            a = m
    return b


def wunschmuster(wunsch: str, richtung: float, theta, phi) -> np.ndarray:
    """Gewünschte Leistungsverteilung auf der Kugel (theta, phi), nur für den Vergleich mit dem Ergebnis."""
    t, p = np.meshgrid(theta, phi, indexing="ij")
    if wunsch == "einseitig":
        return np.maximum(np.cos(t), 0) ** 2 + 0.01
    if wunsch == "beidseitig":
        return np.cos(t) ** 2 + 0.05
    if wunsch == "kante":
        c = np.sin(t) * np.cos(p - math.radians(richtung))
        return ((1 + c) / 2) ** 3 + 0.01
    return np.ones_like(t)


def uebereinstimmung(muster, wunsch: str, richtung: float) -> float:
    """0..1: wie gut das Richtdiagramm zum Wunsch passt (Korrelation der Feldstärken)."""
    from .simulation import PHI, THETA
    a = np.sqrt(np.maximum(muster.richtfaktor, 0))
    b = np.sqrt(wunschmuster(wunsch, richtung, THETA, PHI))
    w = np.sin(THETA)[:, None] + 1e-3
    return float((a * b * w).sum() / math.sqrt((a * a * w).sum() * (b * b * w).sum()))

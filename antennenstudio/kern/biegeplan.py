"""Biegeplan: Zuschnitt, Anzeichenstellen, Winkel, Radien und Drehungen für jeden Draht der Antenne."""
from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field

import numpy as np

from .. import APP_NAME, __version__
from .drahtentwurf import Drahtentwurf
from .drahtweg import Bogen, Gerade, Wendel
from .text import frequenz, z


@dataclass
class Arbeitsgang:
    nr: int
    art: str                      # "gerade", "biegen", "runden", "wickeln"
    text: str
    laenge: float                 # Drahtlänge, die dieser Schritt verbraucht
    ab: float                     # Marke auf dem gestreckten Draht: Anfang des Schritts
    bis: float
    winkel: float | None = None   # um diesen Winkel aus der Geraden biegen
    radius: float | None = None   # innen
    drehung: float | None = None  # vor dem Biegen um die Drahtachse drehen


@dataclass
class Teil:
    """Ein oder mehrere gleiche Drähte."""
    name: str
    anzahl: int
    draht: object                 # drahtweg.Draht
    gaenge: list[Arbeitsgang]
    zuschnitt: float              # gestreckte Länge in mm
    lage: str = ""                # wohin das Teil gehört

    @property
    def gebogen(self) -> bool:
        return any(g.art != "gerade" for g in self.gaenge)

    @property
    def geschlossen(self) -> bool:
        return self.draht.weg.geschlossen


@dataclass
class Plan:
    titel: str
    teile: list[Teil]
    bleche: list
    masse: list                   # (Text, Wert mit Einheit)
    montage: list[str] = field(default_factory=list)
    d: float = 1.0
    d_aussen: float = 1.0
    material: str = ""
    radius: float = 0.0

    @property
    def drahtbedarf(self) -> float:
        return sum(t.anzahl * t.zuschnitt for t in self.teile)


def mm(v) -> str:
    """Länge zum Anzeichnen: auf 0,1 mm, bei langen Drähten auf ganze Millimeter."""
    return z(v, 1 if v < 3000 else 0) + " mm"


def anzahl(v) -> str:
    return z(v, next(n for n in (0, 1, 2) if n == 2 or abs(v * 10 ** n - round(v * 10 ** n)) < 1e-6))


def grad(v) -> str:
    return z(v, 0 if abs(v - round(v)) < 0.05 else 1) + "°"


def mass_text(einheit, v) -> str:
    return grad(v) if einheit == "°" else mm(v) if einheit == "mm" else anzahl(v) + (f" {einheit}" if einheit else "")


def _drehung_text(w) -> str:
    w = (w + 180) % 360 - 180
    if abs(w) < 0.5:
        return "in die gleiche Richtung wie zuvor"
    if abs(w) > 179.5:
        return "in die Gegenrichtung"
    return f"Biegerichtung um {grad(abs(w))} {'im' if w > 0 else 'gegen den'} Uhrzeigersinn gedreht (Blick vom Drahtanfang zum Ende)"


def _gaenge(q, d_aussen) -> list[Arbeitsgang]:
    w = q.weg
    aus, s = [], 0.0

    def dazu(art, text, l, **k):
        nonlocal s
        aus.append(Arbeitsgang(len(aus) + 1, art, text, l, s, s + l, **k))
        s += l
    if isinstance(w, Wendel):
        innen = w.d - d_aussen
        if w.bein > 1e-6:
            dazu("gerade", "Anschlussbein, bleibt gerade und steht senkrecht", w.bein)
        dazu("wickeln", f"{anzahl(w.windungen)} Windungen auf einen Dorn mit {mm(innen)} Durchmesser wickeln, "
             f"{'gegen den' if not w.links else 'im'} Uhrzeigersinn aufsteigend (von oben gesehen), dann auf {mm(w.steigung)} Steigung je Windung auseinanderziehen",
             w.wickellaenge, radius=innen / 2)
        return aus
    erste = True
    zus = 0.0
    for t in w.stuecke:
        if isinstance(t, Gerade):
            zus += t.l
            continue
        if zus > 1e-6:
            dazu("gerade", "gerade lassen", zus)
            zus = 0.0
        ri = t.r - d_aussen / 2
        dreh = None if erste else t.drehung
        zusatz = "" if erste else ", " + _drehung_text(t.drehung)
        if t.rund:
            dazu("runden", f"Bogen über {grad(t.winkel)}, Innenradius {mm(ri)}{zusatz}", t.l, winkel=t.winkel, radius=ri, drehung=dreh)
        else:
            dazu("biegen", f"um {grad(t.winkel)} biegen, Innenwinkel {grad(180 - t.winkel)}{zusatz}", t.l, winkel=t.winkel, radius=ri, drehung=dreh)
        erste = False
    if zus > 1e-6:
        dazu("gerade", "gerade lassen", zus)
    return aus


def _gleich(a, b) -> bool:
    if type(a.weg) is not type(b.weg) or len(a.weg.stuecke) != len(b.weg.stuecke):
        return False
    for s, t in zip(a.weg.stuecke, b.weg.stuecke):
        if type(s) is not type(t) or abs(s.l - t.l) > 0.02:
            return False
        if isinstance(s, Bogen) and (abs(s.winkel - t.winkel) > 0.05 or abs(s.r - t.r) > 0.02 or abs(math.sin(math.radians(s.drehung - t.drehung) / 2)) > 0.002):
            return False
    return True


def erstelle(e: Drahtentwurf) -> Plan:
    zi = e.ziel
    aussen = zi.d + 2 * zi.draht.iso
    teile = []
    for q in e.geometrie.draehte:
        t = next((t for t in teile if t.name == q.name and _gleich(t.draht, q)), None)
        if t is not None:
            t.anzahl += 1
            continue
        teile.append(Teil(q.name, 1, q, _gaenge(q, aussen), q.weg.laenge, _lage(e, q.name)))
    if zi.form == "yagi":                                                     # in der Reihenfolge auf dem Träger
        teile.sort(key=lambda t: float(t.draht.weg.p[0]))
    masse = [(q.text, mass_text(q.einheit, e.masse[q.key])) for q in e.form.masse(zi.werte)] if zi.form != "eigen" else []
    p = Plan(f"{e.name}, {frequenz(zi.f, 3 if zi.f >= 1e9 else 1)}", teile, e.geometrie.bleche, masse, montage(e), zi.d, aussen, zi.material + ("" if zi.iso == "blank" else f", {zi.iso}-isoliert"),
             zi.biegeradius)
    return p


def _lage(e, name) -> str:
    m = e.masse
    if e.ziel.form == "yagi":
        if name == "Reflektor":
            return "Bezugspunkt, 0 mm"
        i = 1 if name.startswith(("Strahler", "Faltdipol")) else int(name.split()[-1]) + 1
        return f"{mm(m[f'x{i}'])} vor dem Reflektor"
    if e.ziel.form == "quad" and e.ziel.werte["elemente"] > 1:
        if name == "Reflektor":
            return "Bezugspunkt, 0 mm"
        i = 1 if name == "Strahler" else int(name.split()[-1]) + 1
        return f"{mm(m[f'x{i}'])} vor dem Reflektor"
    if e.ziel.form == "biquad":
        return f"{mm(m['z'])} vor dem Blech (Drahtmitte)"
    return ""


def montage(e: Drahtentwurf) -> list[str]:
    """Hinweise zum Zusammenbau und zum Anschluss des Kabels."""
    from .drahtformen import spalt
    zi, m = e.ziel, e.masse
    v = zi.werte
    g = mm(v.get("spalt") or spalt(zi.lam, zi.d))
    aus = []
    sperre = "Direkt an der Speisung eine Mantelwellensperre vorsehen, zum Beispiel einen Klappferrit oder einige Windungen des Kabels, sonst strahlt das Kabel mit."
    if zi.form == "dipol":
        aus = [f"Beide Schenkel mit {g} Abstand befestigen, Innenleiter an den einen, Schirm an den anderen Schenkel löten.", sperre]
    elif zi.form in ("faltdipol",):
        aus = [f"Die Drahtenden stehen sich mit {g} Abstand gegenüber. Dort wird das Kabel angeschlossen.",
               _balun(zi)]
    elif zi.form == "groundplane":
        aus = [f"Strahler auf den Innenleiter einer Einbaubuchse löten, er beginnt {g} über den Radialen.",
               f"Die {int(v['radiale'])} Radiale im gleichen Abstand rundum an den Schirm löten und um {grad(m['w'])} gegen die Waagerechte nach unten biegen."]
    elif zi.form == "yagi":
        aus = ["Alle Elemente mittig und parallel auf dem Träger befestigen, die Abstände gelten von Drahtmitte zu Drahtmitte."]
        aus += [f"Die Enden des Faltdipols stehen sich mit {g} Abstand gegenüber.", _balun(zi)] if v["strahler"] == "falt" else \
               [f"Die beiden Strahlerhälften mit {g} Abstand isoliert befestigen, Innenleiter an die eine, Schirm an die andere Hälfte.", sperre]
    elif zi.form == "quad":
        aus = [f"Der Strahler ist unten in der Mitte offen, die Enden haben {g} Abstand. Dort wird das Kabel angeschlossen."]
        aus += ["Die übrigen Schleifen am Drahtende zusammenlöten."] if v["elemente"] > 1 else []
        aus += [_balun(zi) if zi.z0 > 80 else sperre]
    elif zi.form == "biquad":
        aus = ["Anfang und Ende des Drahtes in der Mitte zusammenlöten, dort kommt der Innenleiter an.",
               f"Der Schirm kommt an die Biegung gegenüber, {g} unter der Lötstelle. Ein kurzes Stück Kupferrohr oder starres Koaxkabel hält beides im richtigen Abstand zum Blech."]
    elif zi.form == "kleeblatt":
        n = int(v["blaetter"])
        aus = [f"Die {n} Blätter im Abstand von {360 // n}° um ein starres Koaxkabel anordnen und jedes um {grad(m['neigung'])} aus der Waagerechten kippen.",
               "Alle oberen Speichen kommen an den Innenleiter, alle unteren an den Schirm. "
               f"Von außen gesehen steigt jedes Blatt {'nach rechts' if v['dreh'] == 'R' else 'nach links'} an, das ergibt {'RHCP' if v['dreh'] == 'R' else 'LHCP'}.",
               f"Die Speichenlänge gilt ab der Mittelachse. Die Drahtenden liegen {mm(float(np.linalg.norm(e.geometrie.draehte[0].weg.p)))} daneben, dort werden sie angelötet."]
    elif zi.form == "helix":
        aus = [f"Die Wendel steht senkrecht auf dem Blech, der Drahtanfang liegt {mm(m['d'] / 2)} neben der Mitte an der Buchse. Der Schirm liegt am Blech.",
               "Die Windungen mit einem Rohr oder Stegen aus Kunststoff führen."]
        if zi.z0 > 80:
            aus.append(f"Für ein 50-Ω-Kabel passt eine Viertelwellenleitung mit etwa {z(math.sqrt(50 * zi.z0), 0)} Ω dazwischen, {mm(zi.lam / 4)} lang bei Luft als Isolierung.")
    elif zi.form == "wendel":
        aus = ["Das Anschlussbein auf den Antennenanschluss löten, die Drähte des Gegengewichts an Masse.",
               "Zum Feinabgleich die Wendel etwas auseinanderziehen (Frequenz steigt) oder zusammendrücken (Frequenz sinkt)."]
    elif zi.form == "eigen":
        if v["gegen"] == "radiale":
            aus = ["Der Draht steht mit seinem Anfang senkrecht auf vier waagerechten Radialen. Innenleiter an den Draht, Schirm an die Radiale."]
        else:
            aus = [f"An der Speisestelle bleiben {g} Abstand zwischen den Drahtenden. Dort wird das Kabel angeschlossen.", sperre]
    if zi.iso != "blank":
        aus.append("Die Maße gelten nur mit der gewählten Isolierung. Ohne sie wird der Draht um einige Prozent länger.")
    return aus


def _balun(zi) -> str:
    n = zi.z0 / 50
    halb = zi.lam / 2
    if 3 <= n <= 7:
        return (f"Die Antenne hat etwa {z(zi.z0, 0)} Ω. Ein 4:1-Balun passt 200 Ω an 50 Ω an, zum Beispiel eine Umwegleitung aus Koaxkabel mit einer halben Wellenlänge: "
                f"{mm(halb * 0.66)} bei einem Verkürzungsfaktor von 0,66." + (" Bei 300 Ω bleibt ein SWR von 1,5." if n > 5 else ""))
    return f"Die Antenne hat etwa {z(zi.z0, 0)} Ω. Für ein 50-Ω-Kabel ist ein Übertrager oder eine Viertelwellenleitung mit {z(math.sqrt(50 * zi.z0), 0)} Ω nötig."


# ---------------------------------------------------------------------------- Ausgabe
def tabelle(t: Teil):
    """Zeilen für Bildschirm, PDF und CSV: Nr., Schritt, Länge, Marke von/bis, Winkel, Radius, Drehung."""
    for g in t.gaenge:
        yield (str(g.nr), g.text, mm(g.laenge), mm(g.ab), mm(g.bis), "–" if g.winkel is None else grad(g.winkel), "–" if g.radius is None else mm(g.radius),
               "–" if g.drehung is None else grad(abs(round((g.drehung + 180.05) % 360 - 180.05, 1))))


def schreibe_csv(p: Plan, pfad):
    k = lambda v, s=2: "" if v is None else f"{v:.{s}f}".replace(".", ",")      # noqa: E731
    f = io.StringIO()
    w = csv.writer(f, delimiter=";", lineterminator="\r\n")
    w.writerow([p.titel])
    w.writerow([f"{APP_NAME} {__version__}", "alle Längen in mm, Winkel in Grad"])
    w.writerow(["Draht", p.material, "Durchmesser", k(p.d), "Durchmesser außen", k(p.d_aussen), "Biegeradius innen", k(p.radius)])
    w.writerow([])
    w.writerow(["Teil", "Anzahl", "Zuschnitt", "Lage"])
    for t in p.teile:
        w.writerow([t.name, t.anzahl, k(t.zuschnitt), t.lage])
    for b in p.bleche:
        w.writerow([b.name, 1, f"{k(b.b, 1)} x {k(b.h, 1)}", ""])
    w.writerow([])
    w.writerow(["Teil", "Schritt", "Art", "Drahtlänge", "Marke von", "Marke bis", "Biegemitte", "Biegewinkel", "Radius innen", "Biegerichtung gedreht", "Beschreibung"])
    for t in p.teile:
        for g in t.gaenge:
            w.writerow([t.name, g.nr, g.art, k(g.laenge), k(g.ab), k(g.bis), k((g.ab + g.bis) / 2) if g.winkel else "", k(g.winkel, 1), k(g.radius), k(g.drehung, 1), g.text])
    with open(pfad, "w", encoding="utf-8-sig", newline="") as q:
        q.write(f.getvalue())


__all__ = ["Arbeitsgang", "Plan", "Teil", "erstelle", "grad", "mass_text", "mm", "schreibe_csv", "tabelle"]

"""PDF-Bericht: Kennwerte, Bewertung, Ansichten und Diagramme."""
from __future__ import annotations

import datetime
import html

from PySide6.QtCore import QMarginsF, QRectF, QSizeF, Qt, QUrl
from PySide6.QtGui import QColor, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter, QTextDocument

from .. import APP_NAME, __version__
from ..kern.bewertung import ACHTUNG, GUT, INFO, KRITISCH
from . import theme
from .drahtbild import DUNKEL

FARBE = {GUT: "#1B7F3B", ACHTUNG: "#9A6200", KRITISCH: "#B3261E", INFO: "#1F5FA8"}
WORT = {GUT: "in Ordnung", ACHTUNG: "beachten", KRITISCH: "Problem", INFO: "Hinweis"}


def _bild(zeichner, b, h, s=2.0) -> QImage:
    """Zeichnet ein Diagramm auf dunklem Grund wie im Programm."""
    q = QImage(int(b * s), int(h * s), QImage.Format.Format_RGB32)
    q.fill(QColor(theme.KARTE))
    p = QPainter(q)
    p.scale(s, s)
    zeichner(p, QRectF(12, 8, b - 24, h - 16))
    p.end()
    return q


def _feldbild(w, b, h, s=2.0) -> QImage:
    """Bild eines Fensterteils in fester Größe, ohne die Oberfläche zu verändern."""
    q = QImage(int(b * s), int(h * s), QImage.Format.Format_RGB32)
    q.fill(QColor(theme.FELD))
    p = QPainter(q)
    p.scale(s, s)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    g = w.grab()
    f = min(b / (g.width() / g.devicePixelRatio()), h / (g.height() / g.devicePixelRatio()))
    gb, gh = g.width() / g.devicePixelRatio() * f, g.height() / g.devicePixelRatio() * f
    p.drawPixmap(QRectF((b - gb) / 2, (h - gh) / 2, gb, gh), g, QRectF(g.rect()))
    p.end()
    return q


def schreibe_bericht(f, pfad):
    """f: Hauptfenster mit Ergebnis."""
    from ..kern.modell import ModellFehler
    w = QPdfWriter(pfad)
    w.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    w.setPageMargins(QMarginsF(16, 14, 16, 14), QPageLayout.Unit.Millimeter)
    w.setResolution(150)
    w.setTitle("Antennenbericht")
    w.setCreator(f"{APP_NAME} {__version__}")
    e = f.ergebnis()
    if e is None:
        raise ModellFehler("Es gibt noch kein Ergebnis.")
    d = QTextDocument()
    draht = f.modus == "draht"
    bilder = {"platte": _bild(lambda p, r: f.dbild.zeichne(p, r, DUNKEL), 420, 330) if draht else _feldbild(f.feld, 420, 330), "keule": _bild(lambda p, r: f.ansicht.zeichne(p, 420, 330, 2.0, True), 420, 330)}
    f.ansicht._neu()
    for k in ("senden", "s11", "empfang", "z"):
        q = f.diag[k]
        bilder[k] = _bild(lambda p, r, q=q: q.zeichne(p, r, False), 420, 250)
    for k, q in f.pol3.items():
        bilder[k] = _bild(lambda p, r, q=q: q.zeichne(p, r, False), 280, 270)
    for k, q in bilder.items():
        d.addResource(QTextDocument.ResourceType.ImageResource, QUrl(f"bild:{k}"), q)
    titel = f._name().replace("_", " ")
    entwurf = f.modus == "entwurf"
    t = [f"<h1>{html.escape('Drahtantenne' if draht else 'Antennenentwurf' if entwurf else 'Antennenprüfung')}: {html.escape(titel)}</h1>",
         f"<p class='g'>{datetime.date.today():%d.%m.%Y} · {APP_NAME} {__version__} · {'Feldrechnung nach der Momentenmethode' if draht else 'Feldsimulation im Zeitbereich (FDTD)'}</p>",
         f"<p class='i'>Ideale Frequenz: <b>{f.t_ideal.text()}</b></p>"]
    breit = 96 / 25.4 * (210 - 32)                                           # Bildbreiten rechnet das Textdokument mit 96 Punkten je Zoll
    b2, b3 = breit / 2 - 6, breit / 3 - 6
    img = lambda k, b: f"<img src='bild:{k}' width='{b:.0f}'>"                 # noqa: E731
    t.append(f"<table width='100%'><tr><td>{img('platte', b2)}</td><td align='right'>{img('keule', b2)}</td></tr></table>")
    t.append("<h2>Bewertung</h2><table width='100%' cellspacing='0' cellpadding='4'>")
    for q in f.bew:
        t.append(f"<tr><td width='17%' style='color:{FARBE[q.stand]}'><b>{WORT[q.stand]}</b></td><td width='28%'><b>{html.escape(q.titel)}</b><br>{html.escape(q.wert)}</td>"
                 f"<td>{html.escape(q.text)}</td></tr>")
    t.append("</table><h2 style='page-break-before:always'>Diagramme</h2><table width='100%'>")
    t.append(f"<tr><td>{img('senden', b2)}</td><td align='right'>{img('s11', b2)}</td></tr><tr><td>{img('empfang', b2)}</td><td align='right'>{img('z', b2)}</td></tr></table>")
    t.append(f"<h2>Richtdiagramme bei {f.t_regler.text()}</h2><table width='100%'><tr>" + "".join(f"<td align='center'>{img(k, b3)}</td>" for k in f.pol3) + "</tr></table>")
    t.append("<h2 style='page-break-before:always'>Kennwerte</h2><table width='100%' cellspacing='0' cellpadding='5'>")
    for n, (a, b) in enumerate(f.kennwerte):
        t.append(f"<tr style='background:{'#F3F5F7' if n % 2 else '#FFFFFF'}'><td width='45%'>{html.escape(a)}</td><td>{html.escape(b)}</td></tr>")
    t.append("</table><p class='g'>Die Werte stammen aus einer Simulation. " + ("Kabel, Halterung, Boden und Gegenstände in der Nähe verschieben die Frequenz in der Praxis um einige Prozent. "
             "Nach dem Aufbau messen und nachgleichen." if draht else "Lötstopplack, Gehäuse und Bauteile in der Nähe verschieben die Frequenz in der Praxis um einige Prozent. "
             "Vor der Serie eine Musterplatine messen.") + "</p>")
    d.setDefaultStyleSheet("h1 {font-size: 17pt; margin-bottom: 0;} h2 {font-size: 12pt; margin-top: 14px;} p, td {font-size: 9pt;} .g {color: #5A6370; font-size: 8pt;} .i {font-size: 12pt;}")
    d.setDefaultFont(theme_schrift())
    d.documentLayout().setPaintDevice(w)
    d.setPageSize(QSizeF(w.width(), w.height()))
    d.setHtml("".join(t))
    p = QPainter()
    if not p.begin(w):
        raise OSError("Datei ist gesperrt oder der Ordner ist schreibgeschützt")
    for n in range(d.pageCount()):
        if n:
            w.newPage()
        p.save()
        p.translate(0, -n * w.height())
        d.drawContents(p, QRectF(0, n * w.height(), w.width(), w.height()))
        p.restore()
        p.setPen(QColor("#5A6370"))
        p.drawText(QRectF(0, w.height() - 4, w.width(), 24), Qt.AlignmentFlag.AlignRight, f"Seite {n + 1} von {d.pageCount()}")
    p.end()


def theme_schrift():
    from PySide6.QtGui import QFont
    q = QFont(theme.SCHRIFT)
    q.setPointSizeF(9)
    return q

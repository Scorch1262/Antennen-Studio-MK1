"""Erzeugt assets/icon.png, icon.ico, icon.icns (macOS) und start.png (Startbild). Aufruf: python tools/make_icon.py"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QLinearGradient, QPainter, QPainterPath, QPen  # noqa: E402

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WURZEL)
ZIEL = os.path.join(WURZEL, "assets")


def zeichne(p, g):
    """Leiterbahn-Antenne (Inverted-F) mit abgehenden Wellen in ein Quadrat der Kantenlänge g."""
    v = QLinearGradient(0, 0, 0, g)
    v.setColorAt(0, QColor("#1E252E"))
    v.setColorAt(1, QColor("#0F1216"))
    p.setPen(QPen(QColor("#2B333D"), g * 0.012))
    p.setBrush(v)
    p.drawRoundedRect(QRectF(g * 0.02, g * 0.02, g * 0.96, g * 0.96), g * 0.2, g * 0.2)
    rahmen = QPainterPath()
    rahmen.addRoundedRect(QRectF(g * 0.05, g * 0.05, g * 0.9, g * 0.9), g * 0.17, g * 0.17)
    p.setClipPath(rahmen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    m = QPointF(g * 0.60, g * 0.45)                                           # Wellen gehen vom Antennenarm aus
    for n, r in enumerate((0.15, 0.255, 0.36)):
        c = QColor("#35D0BA")
        c.setAlpha(255 - 62 * n)
        p.setPen(QPen(c, g * 0.036, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        q = QRectF(m.x() - r * g, m.y() - r * g, 2 * r * g, 2 * r * g)
        p.drawArc(q, 32 * 16, 116 * 16)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#14493A"))                                              # Platine
    p.drawRoundedRect(QRectF(g * 0.15, g * 0.47, g * 0.70, g * 0.37), g * 0.045, g * 0.045)
    p.setBrush(QColor("#2A5F6E"))                                              # Massefläche
    p.drawRoundedRect(QRectF(g * 0.19, g * 0.68, g * 0.62, g * 0.12), g * 0.02, g * 0.02)
    p.setBrush(QColor("#FFB84D"))                                              # Antenne: Arm, Kurzschluss, Speisung
    s = g * 0.055
    p.drawRect(QRectF(g * 0.21, g * 0.52, g * 0.56, s))
    p.drawRect(QRectF(g * 0.21, g * 0.52, s, g * 0.19))
    p.drawRect(QRectF(g * 0.36, g * 0.52, s, g * 0.19))
    p.setClipping(False)


def mac_symbol():
    """assets/icon.icns: auf dem Mac haben Symbole rundum etwas Rand, sonst wirkt es im Dock zu groß."""
    from PIL import Image
    bilder = []
    for g in (1024, 512, 256, 128, 64, 32, 16):
        b = QImage(g, g, QImage.Format.Format_ARGB32)
        b.fill(0)
        p = QPainter(b)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(g * 0.08, g * 0.08)
        zeichne(p, g * 0.84)
        p.end()
        pf = os.path.join(ZIEL, f"_{g}.png")
        b.save(pf)
        bilder.append(Image.open(pf).convert("RGBA").copy())
        os.remove(pf)
    bilder[0].save(os.path.join(ZIEL, "icon.icns"), append_images=bilder[1:])


def main():
    app = QGuiApplication(sys.argv)
    os.makedirs(ZIEL, exist_ok=True)
    from PIL import Image
    bilder = []
    for g in (512, 256, 128, 64, 48, 32, 24, 16):
        b = QImage(g, g, QImage.Format.Format_ARGB32)
        b.fill(0)
        p = QPainter(b)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        zeichne(p, g)
        p.end()
        pf = os.path.join(ZIEL, f"_{g}.png")
        b.save(pf)
        bilder.append(Image.open(pf).convert("RGBA").copy())
        os.remove(pf)
    bilder[0].save(os.path.join(ZIEL, "icon.png"))
    bilder[1].save(os.path.join(ZIEL, "icon.ico"), sizes=[(i.width, i.height) for i in bilder[1:]], append_images=bilder[2:])
    b = QImage(460, 170, QImage.Format.Format_RGB32)
    b.fill(QColor("#14171C"))
    p = QPainter(b)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor("#35D0BA"), 2))
    p.drawRect(1, 1, 458, 168)
    p.save()
    p.translate(26, 35)
    zeichne(p, 100)
    p.restore()
    f = QFont("DejaVu Sans")
    f.setPointSizeF(16)
    f.setBold(True)
    p.setFont(f)
    p.setPen(QColor("#E6E9EE"))
    p.drawText(QPointF(152, 80), "Antennen-Studio-MK1")
    f.setPointSizeF(10.5)
    f.setBold(False)
    p.setFont(f)
    p.setPen(QColor("#8A92A0"))
    p.drawText(QPointF(153, 108), "wird gestartet …")
    p.end()
    b.save(os.path.join(ZIEL, "start.png"))
    mac_symbol()
    del app


if __name__ == "__main__":
    main()

# Verwendete Bausteine

| Baustein | Zweck | Lizenz |
|---|---|---|
| Open CASCADE über cadquery-ocp | STEP-Dateien lesen und schreiben | LGPL 2.1 mit Ausnahme |
| Qt / PySide6 | Programmfenster | LGPL 3 |
| Shapely mit GEOS | Flächen von Platte und Kupfer | BSD, GEOS: LGPL 2.1 |
| NumPy, numba, llvmlite | Rechnen | BSD |
| PyInstaller | exe und App packen | GPL 2 mit Ausnahme für die gebauten Programme |

Feldrechnung, 3D-Zeichner, Antennenentwurf und Gerber-Ausgabe sind eigener Code. Die Beispielplatinen in `beispiele/` sind mit
`tools/beispiele_erzeugen.py` selbst erzeugt.

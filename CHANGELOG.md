# Änderungen

## 1.1.0

- Neue Betriebsart „Drahtantenne“: Dipol, Faltdipol, Groundplane, Yagi (2 bis 15 Elemente), Quad, Bi-Quad mit Reflektor, Cloverleaf und Skew-Planar,
  Helix, verkürzte Wendelantenne und eigene Drahtformen
- Maße werden auf die Wunschfrequenz abgestimmt oder von Hand vorgegeben und durchgerechnet
- Biegeplan mit Zuschnitt, Anzeichenstellen, Biegewinkeln, Radien und Biegerichtung, als PDF mit Schablone 1:1 und als CSV
- Drahtdurchmesser, Material, Biegeradius und Isolierung gehen in die Rechnung ein
- Zirkularpolarisation mit Drehsinn und Achsenverhältnis, Stromverteilung im Draht
- Drähte als STEP-Datei, Drahtentwürfe speichern und öffnen
- Frequenzachsen zeigen unter 1,2 GHz MHz statt GHz

## 1.0.0

- Erste Version
- Platine prüfen: STEP-Datei laden, Platine, Kupferlagen, Durchkontaktierungen und Speisepunkt werden erkannt
- Entwerfen: Antenne aus Frequenz, frei gezeichneter Plattenform und gewünschter Abstrahlung, live berechnet und abgestimmt
- Vier Bauformen: Inverted-F (auch gefaltet), Patch, Dipol (auch abgewinkelt) und Yagi
- 12 Trägermaterialien, Luft und eigene Werte, Kupferdicke von 9 bis 140 µm oder frei
- Diagramme für Senden, Empfangen, Anpassung, Wirkungsgrad, Eingangswiderstand und Gewinn, Richtdiagramm in 3D und in drei Schnitten
- Stromverteilung im Kupfer als Animation
- Export als STEP und Gerber mit Bohrdaten, Bericht als PDF, Werte als CSV und Touchstone
- Windows-exe, Mac-App für Apple-Chip und Offline-Build-Kit

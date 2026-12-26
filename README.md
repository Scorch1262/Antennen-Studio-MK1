# Antennen-Studio-MK1

Lokales Programm für Windows und Mac (Apple-Chip), das Antennen auf Platinen simuliert und entwirft.
Es arbeitet ohne Browser und ohne Internet.

**Version 1.0.0**

- **Platine prüfen:** STEP-Datei einer Platine laden, Material und Kupferdicke wählen, Simulation starten. Das Ergebnis zeigt die ideale
  Frequenz, das gesendete und empfangene Signal über dem Frequenzspektrum und die Abstrahlcharakteristik.
- **Entwerfen:** Frequenz, Abstrahlung und Plattenform vorgeben, die Form lässt sich frei zeichnen. Der Vorschlag erscheint sofort und wird
  live durchgerechnet und abgestimmt. Die fertige Antenne gibt es als STEP-Datei oder als Gerber-Paket für den Leiterplattenhersteller.

![Entwurf auf einer frei gezeichneten Platte](docs/entwurf.png)

![Prüfung einer fertigen 868-MHz-Platine aus einer STEP-Datei](docs/platine.png)

![Richtantenne mit Keule zur Plattenkante](docs/richtantenne.png)

![Diagramme](docs/diagramme.png)

![Stromverteilung im Kupfer](docs/strom.png)

## Installation

Beide Fassungen liegen rechts unter *Releases*.

**Windows 10 und 11 (64 Bit):** `Antennen-Studio-MK1.exe` starten, eine Installation ist nicht nötig. Beim allerersten Start bereitet das
Programm den Rechenkern für den Prozessor vor, das dauert einmalig etwa eine halbe Minute.

**Mac mit Apple-Chip (M1 oder neuer, ab macOS 14):** Die Datei mit `macOS-AppleSilicon` im Namen entpacken und `Antennen-Studio-MK1.app` in den
Ordner *Programme* ziehen. Die App hat keine kostenpflichtige Apple-Signatur, deshalb blockiert macOS den ersten Start. So gibst du sie einmalig frei:

1. App doppelklicken und die Meldung mit *Fertig* schließen.
2. *Systemeinstellungen → Datenschutz & Sicherheit* öffnen, nach unten scrollen und bei Antennen-Studio-MK1 auf *Dennoch öffnen* klicken.
3. Mit Passwort oder Touch ID bestätigen.

Auf Macs mit Intel-Prozessor läuft die App nicht.

## Antenne entwerfen

1. **Frequenz** eintragen oder ein Funkband wählen (300 MHz bis 12 GHz).
2. **Abstrahlung** wählen. Daraus ergibt sich die Bauform:

   | Wunsch | Bauform | Platzbedarf bei 2,45 GHz auf FR4 |
   |---|---|---|
   | Rundum | Inverted-F-Antenne, auf kleinen Platten gefaltet | ab etwa 18 × 40 mm |
   | Einseitig, Keule nach oben | Patchantenne mit Massefläche | ab etwa 34 × 40 mm |
   | Beidseitig | Dipol, bei Platzmangel abgewinkelt | etwa 47 × 5 mm oder 32 × 20 mm |
   | Zur Kante, Richtung wählbar | Yagi-Antenne mit bis zu drei Direktoren | ab etwa 50 × 30 mm |

3. **Platte** zeichnen: Freihand, Vieleck, Rechteck, Kreis, dazu Bohrungen. Punkte lassen sich ziehen, ein Doppelklick auf eine Kante fügt
   einen Punkt ein, *Entf* löscht ihn. Alternativ den Umriss einer STEP-Datei übernehmen.
4. **Material** und **Kupferschicht** wählen: FR4, Rogers, PTFE, Keramik, Polyimid, Aluminium- und Kupferkern oder eigene Werte aus dem Datenblatt.

Nach jeder Änderung liegt der neue Vorschlag sofort auf der Platte. Kurz danach rechnet das Programm die Antenne durch und ändert Länge und
Anpassung, bis sie auf der Wunschfrequenz sitzt. Passt eine Bauform nicht auf die Platte, nennt es die nötige Größe und die tiefste
mögliche Frequenz.

**Export:**

- **STEP:** Platine, Kupferlagen und Durchkontaktierungen als eigene Körper mit Namen und Farben
- **Gerber:** ZIP mit Kupfer, Lötstopplack, Kontur, Bohrdaten und Auftragsdatei (RS-274X mit X2-Angaben, Excellon)
- **Entwurf:** eigene Datei `.antenne` zum späteren Weiterarbeiten

Dipol und Yagi-Antenne brauchen eine symmetrische Speisung, zum Beispiel über einen Balun.

## Platine prüfen

1. **STEP-Datei** (`.stp`, `.step`) ins Fenster ziehen. Platine, Kupferlagen und Durchkontaktierungen erkennt das Programm an Form, Namen und
   Farbe, die Lage im Raum ist egal. Stimmt eine Zuordnung nicht, lässt sie sich unter „Körper der Datei“ ändern.
2. **Material** und **Kupferschicht** festlegen. Die Dicke der Platine kommt aus der Datei.
3. **Speisepunkt** prüfen. Das Programm schlägt ihn vor. Sonst „Im Bild anklicken“ und auf den Spalt zwischen Antenne und Masse klicken oder
   auf eine Stelle, an der oben und unten Kupfer liegt.
4. **Simulation starten.** Den Frequenzbereich schätzt das Programm aus der Größe der Antenne, er ist änderbar.

**Wichtig:** Die STEP-Datei muss die Leiterbahnen enthalten. Viele Layoutprogramme geben nur Platine und Bauteile aus. In KiCad beim
STEP-Export die Leiterbahnen, Pads und Kupferflächen mit anhaken. Fehlt das Kupfer, kann das Programm den Umriss in den Entwurf übernehmen.

## Ergebnisse

- **Ideale Frequenz** mit Bandbreite und weiteren nutzbaren Frequenzen
- **Senden:** Anteil der Sendeleistung, der als Funkwelle abgeht. **Empfangen:** Leistung am Empfänger bei 1 V/m. **Anpassung:** S11
- **Abstrahlung** als 3D-Keule und in drei Schnitten, für jede Frequenz im Bereich über den Schieberegler
- **Strom** im Kupfer als Animation
- **Bewertung** in Worten: Band abgedeckt, Wirkungsgrad, Kupferdicke, bei Bedarf ein Vorschlag für ein Anpassnetzwerk mit Bauteilwerten
- **Ausgabe:** Bericht als PDF, Werte als CSV, Touchstone-Datei (`.s1p`) für VNA-Programme, Ansicht als PNG

## Genauigkeit

Das Programm löst die Maxwell-Gleichungen im Zeitbereich (FDTD) auf einem ungleichmäßigen Gitter, mit Verlusten in Träger und Kupfer.
Zur Kontrolle wurden dieselben Antennen mit zwei unabhängigen Programmen gerechnet:

| Antenne | Größe | Antennen-Studio | Vergleich |
|---|---|---|---|
| Halbwellendipol, freistehend | Frequenz | 2,78 GHz | 2,80 GHz (NEC-2), 2,81 GHz (openEMS) |
| Inverted-F auf FR4 | Frequenz, Wirkungsgrad | 2,47 GHz, 93 % | 2,48 GHz, 93 % (openEMS) |
| Patch auf FR4 | Frequenz, Wirkungsgrad | 2,43 GHz, 47 % | 2,43 GHz, 48 % (openEMS) |
| Dipol auf FR4 | Frequenz, Wirkungsgrad | 2,42 GHz, 95 % | 2,44 GHz, 94 % (openEMS) |
| Yagi auf FR4 | Frequenz, Richtfaktor | 2,42 GHz, 6,9 dBi | 2,43 GHz, 6,8 dBi (openEMS) |

Jeder Build prüft automatisch, dass das Programm diese Vergleichswerte noch trifft. Es sind Vergleiche mit anderen Rechenprogrammen, keine
Messungen an gebauten Platinen.

**Was in der Praxis dazukommt:** Lötstopplack, Gehäuse, Bauteile, Kabel und eine Hand in der Nähe verschieben die Frequenz um einige Prozent.
Die Permittivität von FR4 schwankt je nach Hersteller zwischen etwa 4,2 und 4,7. Vor einer Serie deshalb immer ein Muster messen.

**Grenzen:** Spulenantennen für NFC und RFID (13,56 MHz, 125 kHz) lassen sich damit nicht berechnen. Bauteile aus der STEP-Datei werden gezeigt,
aber nicht mitgerechnet. Metallteile wie Schirmhauben zählen erst mit, wenn sie unter „Körper der Datei“ die Rolle „Metallteil“ bekommen.

## Selbst bauen

**GitHub Actions:** Jeder Push auf `main` testet das Programm, baut `Antennen-Studio-MK1.exe` und die Mac-App und legt ein Release an. Die
Versionsnummer steht in `antennenstudio/__init__.py`, der Text zum Release in `CHANGELOG.md`.

**Ohne Internet:** Der Ordner `Offline-Build-Kit` baut die exe auf einem Windows-10-Rechner, die Pakete lädt vorher ein Mac. Siehe
[Anleitung](Offline-Build-Kit/ANLEITUNG.md).

**Aus dem Quellcode starten** (Python 3.11 oder 3.12):

```
pip install -r requirements.txt
python run.py
```

Verwendete Bausteine und ihre Lizenzen stehen in [LIZENZEN.md](LIZENZEN.md).

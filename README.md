# Antennen-Studio-MK1

Lokales Programm für Windows und Mac (Apple-Chip), das Antennen auf Platinen und aus Draht simuliert und entwirft.
Es arbeitet ohne Browser und ohne Internet.

**Version 1.2.0**

- **Platine prüfen:** STEP-Datei einer Platine laden, Material und Kupferdicke wählen, Simulation starten. Das Ergebnis zeigt die ideale
  Frequenz, das gesendete und empfangene Signal über dem Frequenzspektrum und die Abstrahlcharakteristik.
- **Platine entwerfen:** Frequenz, Abstrahlung und Plattenform vorgeben, die Form lässt sich frei zeichnen. Der Vorschlag erscheint sofort und wird
  live durchgerechnet und abgestimmt. Lötpads, U.FL- oder SMA-Buchse setzt das Programm samt 50-Ω-Leitung dazu. Die fertige Platine gibt es als
  STEP-Datei oder als Gerber-Paket für den Leiterplattenhersteller.
- **Drahtantenne:** Dipol, Groundplane, Yagi, Quad, Bi-Quad, Cloverleaf, Helix und eigene Formen auf eine Frequenz abstimmen oder mit eigenen
  Maßen durchrechnen. Der Biegeplan nennt für jeden Draht Länge, Biegestellen, Winkel und Radien.

![Entwurf auf einer frei gezeichneten Platte](docs/entwurf.png)

![Patchantenne mit SMA-Buchse an der Platinenkante](docs/anschluss.png)

![Cloverleaf-Antenne mit Biegeform und Abstrahlung](docs/draht.png)

![Biegeplan als PDF mit Zuschnitt, Biegetabelle und Schablone 1:1](docs/biegeplan.png)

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

## Antenne auf der Platine entwerfen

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

5. **Anschluss** wählen, siehe nächster Abschnitt.

Nach jeder Änderung liegt der neue Vorschlag sofort auf der Platte. Kurz danach rechnet das Programm die Antenne durch und ändert Länge und
Anpassung, bis sie auf der Wunschfrequenz sitzt. Passt eine Bauform nicht auf die Platte, nennt es die nötige Größe und die tiefste
mögliche Frequenz.

**Export:**

- **STEP:** Platine, Kupferlagen, Durchkontaktierungen und Buchse als eigene Körper mit Namen und Farben
- **Gerber:** ZIP mit Kupfer, Lötstopplack, Lotpaste, Bestückungsdruck, Kontur, Bohrdaten und Auftragsdatei (RS-274X mit X2-Angaben, Excellon)
- **Entwurf:** eigene Datei `.antenne` zum späteren Weiterarbeiten

Dipol und Yagi-Antenne brauchen eine symmetrische Speisung, zum Beispiel über einen Balun.

## Lötpads, U.FL- und SMA-Buchse

Unter „Anschluss“ stehen fünf Möglichkeiten:

| Anschluss | Footprint | Inverted-F und Patch | Dipol und Yagi |
|---|---|---|---|
| Ohne | nur der Speisepunkt | ja | ja |
| Lötpads | Signalpad und Massepads, Größe, Raster und Bohrung einstellbar | ja | ja, ein Pad je Antennenhälfte |
| U.FL | Hirose U.FL-R-SMT-1, kompatible Buchsen heißen auch IPEX oder MHF1 | ja | ja, direkt am Speisespalt |
| SMA Kante | Amphenol 132289 oder Samtec SMA-J-P-X-ST-EM1, für 1,6 mm dicke Platinen | ja | nein, dort fehlt die Massefläche |
| SMA senkrecht | vier Stifte im Raster 5,08 mm, zum Beispiel Amphenol 901-144 | ja | ja, die Anpassung leidet aber |

- Das Programm sucht einen freien Platz und führt eine Leitung mit 50 Ω von der Antenne zur Buchse. Bohrungen, Kanten und Antenne bleiben frei, die
  Massepads bekommen Durchkontaktierungen zur Massefläche.
- **Verschieben:** Den Anschluss im Feld „Platte“ mit der Maus ziehen. Er rastet an der nächsten freien Stelle ein, die SMA-Buchse an der nächsten
  geraden Kante. Die Richtung der Leitung lässt sich vorgeben. „Automatisch platzieren“ verwirft die eigene Lage.
- **Simulation:** Zuerst wird die Antenne allein grob abgestimmt. Die weiteren Rechnungen laufen mit Leitung, Footprint und dem Metallkörper der
  SMA-Buchse, eingespeist wird in der Buchse. Die Ergebnisse gelten damit für die Platine, wie sie am Kabel hängt. Das Kabel selbst ist nicht enthalten.
  An kleinen Platinen wirkt sein Mantel mit und kann die Frequenz verschieben.
- **Gerber:** Öffnungen im Lötstopplack, Lotpaste (U.FL und SMA Kante), Bestückungsdruck und Bohrungen für die Stifte sind dabei. Bei der SMA-Buchse
  an der Kante reicht das Kupfer bis zum Rand. Das bei der Bestellung angeben, sonst zieht der Hersteller es zurück.
- Vor der Bestellung die Maße mit dem Datenblatt der gekauften Buchse vergleichen. Nachbauten weichen manchmal ab.

Passt der Anschluss nicht auf die Platte, bleibt die Antenne ohne ihn stehen und das Programm nennt den Grund.

## Platine prüfen

1. **STEP-Datei** (`.stp`, `.step`) ins Fenster ziehen. Platine, Kupferlagen und Durchkontaktierungen erkennt das Programm an Form, Namen und
   Farbe, die Lage im Raum ist egal. Stimmt eine Zuordnung nicht, lässt sie sich unter „Körper der Datei“ ändern.
2. **Material** und **Kupferschicht** festlegen. Die Dicke der Platine kommt aus der Datei.
3. **Speisepunkt** prüfen. Das Programm schlägt ihn vor. Sonst „Im Bild anklicken“ und auf den Spalt zwischen Antenne und Masse klicken oder
   auf eine Stelle, an der oben und unten Kupfer liegt.
4. **Simulation starten.** Den Frequenzbereich schätzt das Programm aus der Größe der Antenne, er ist änderbar.

**Wichtig:** Die STEP-Datei muss die Leiterbahnen enthalten. Viele Layoutprogramme geben nur Platine und Bauteile aus. In KiCad beim
STEP-Export die Leiterbahnen, Pads und Kupferflächen mit anhaken. Fehlt das Kupfer, kann das Programm den Umriss in den Entwurf übernehmen.

## Drahtantenne berechnen und biegen

1. **Frequenz** eintragen (1 MHz bis 12 GHz) und **Bauform** wählen:

   | Bauform | Strahlt | Anschluss |
   |---|---|---|
   | Dipol, gestreckt oder als hängendes V | rundum quer zum Draht | 50 Ω |
   | Faltdipol | rundum quer zum Draht, breitbandig | etwa 300 Ω |
   | Groundplane mit 2 bis 8 Radialen | waagerecht rundum | 50 Ω |
   | Yagi mit 2 bis 15 Elementen, Dipol oder Faltdipol als Strahler | in eine Richtung | 50 oder 200 Ω |
   | Quad mit 1 bis 5 Schleifen | in eine Richtung | 50 Ω, einzelne Schleife 125 Ω |
   | Bi-Quad vor einem Blech | in eine Richtung | 50 Ω |
   | Cloverleaf mit 3 Blättern, Skew-Planar mit 4 Blättern | rundum, zirkular (RHCP oder LHCP) | 50 Ω |
   | Helix vor einem Blech | in eine Richtung, zirkular | etwa 140 Ω |
   | Verkürzte Wendelantenne | rundum, sehr kurz, schmalbandig | Anpassnetzwerk nötig |
   | Eigene Form aus Längen und Biegungen | je nach Form | je nach Form |

2. **Draht** festlegen: Material, Durchmesser, Biegeradius und auf Wunsch eine Isolierung. Alles davon geht in die Rechnung ein.
3. Das Programm stimmt die **Maße** ab und zeigt sie an. Wer eine vorhandene Antenne prüfen will, trägt deren Maße ein. Das Programm rechnet dann
   genau diese durch und sagt, bei welcher Frequenz sie arbeitet. „Auf Wunschfrequenz abstimmen“ geht von diesen Maßen aus weiter.

**Biegeplan:** Er steht im gleichnamigen Reiter und lässt sich als PDF und als Tabelle (CSV) speichern. Er enthält

- die Zuschnittliste mit der gestreckten Länge jedes Drahtes und der Lage auf dem Träger,
- für jeden gebogenen Draht die Schritte der Reihe nach: gerade Länge, Anzeichenstelle auf dem noch geraden Draht, Biegewinkel, Radius und ob in die
  gleiche Richtung, in die Gegenrichtung oder gedreht weitergebogen wird,
- eine Schablone im Maßstab 1:1 mit Kontrollmaß, wenn der Draht auf ein A4-Blatt passt,
- Hinweise zum Zusammenbau und zum Anschluss des Kabels.

Die Längen gelten für die Drahtmitte. Die Rundung an den Ecken ist schon abgezogen, so wie sie sich aus dem eingestellten Biegeradius ergibt. Die Drähte
gibt es außerdem als STEP-Datei, zum Beispiel für eine gedruckte Biegelehre.

## Ergebnisse

- **Ideale Frequenz** mit Bandbreite und weiteren nutzbaren Frequenzen
- **Senden:** Anteil der Sendeleistung, der als Funkwelle abgeht. **Empfangen:** Leistung am Empfänger bei 1 V/m. **Anpassung:** S11
- **Abstrahlung** als 3D-Keule und in drei Schnitten, für jede Frequenz im Bereich über den Schieberegler
- **Strom** im Kupfer als Animation, bei Drähten als Farbverlauf
- **Bewertung** in Worten: Band abgedeckt, Wirkungsgrad, Kupferdicke, bei Bedarf ein Vorschlag für ein Anpassnetzwerk mit Bauteilwerten
- **Ausgabe:** Bericht als PDF, Werte als CSV, Touchstone-Datei (`.s1p`) für VNA-Programme, Ansicht als PNG

## Genauigkeit

**Platinen** rechnet das Programm im Zeitbereich (FDTD) auf einem ungleichmäßigen Gitter, mit Verlusten in Träger und Kupfer.
Zur Kontrolle wurden dieselben Antennen mit zwei unabhängigen Programmen gerechnet:

| Antenne | Größe | Antennen-Studio | Vergleich |
|---|---|---|---|
| Halbwellendipol, freistehend | Frequenz | 2,78 GHz | 2,80 GHz (NEC-2), 2,81 GHz (openEMS) |
| Inverted-F auf FR4 | Frequenz, Wirkungsgrad | 2,47 GHz, 93 % | 2,48 GHz, 93 % (openEMS) |
| Patch auf FR4 | Frequenz, Wirkungsgrad | 2,43 GHz, 47 % | 2,43 GHz, 48 % (openEMS) |
| Dipol auf FR4 | Frequenz, Wirkungsgrad | 2,42 GHz, 95 % | 2,44 GHz, 94 % (openEMS) |
| Yagi auf FR4 | Frequenz, Richtfaktor | 2,42 GHz, 6,9 dBi | 2,43 GHz, 6,8 dBi (openEMS) |
| Inverted-F mit U.FL-Buchse | Frequenz, Wirkungsgrad | 2,45 GHz, 93 % | 2,46 GHz, 91 % (openEMS) |
| Inverted-F mit SMA-Buchse an der Kante und 24 mm Leitung | Frequenz, Wirkungsgrad | 2,58 GHz, 86 % | 2,59 GHz, 86 % (openEMS) |
| Inverted-F mit senkrechter SMA-Buchse | Frequenz, Wirkungsgrad | 2,53 GHz, 92 % | 2,55 GHz, 91 % (openEMS) |

**Drahtantennen** rechnet es mit der Momentenmethode, dem Verfahren von NEC. Der Vergleich mit NEC-2 bei gleichen Maßen:

| Antenne | Größe | Antennen-Studio | NEC-2 |
|---|---|---|---|
| Yagi, 5 Elemente, 2,45 GHz | Gewinn, Widerstand | 11,0 dBi, 51 Ω | 11,2 dBi, 50 Ω |
| Yagi mit Faltdipol, 145 MHz | Gewinn, Widerstand | 10,9 dBi, 191 Ω | 11,0 dBi, 193 Ω |
| Quad, 2 Elemente | Gewinn, Widerstand | 7,7 dBi, 52 Ω | 7,7 dBi, 51 Ω |
| Bi-Quad mit Blech | Gewinn, Widerstand | 10,2 dBi, 50 Ω | 10,2 dBi, 48 Ω |
| Cloverleaf, 5,8 GHz | Gewinn, Achsenverhältnis | 1,6 dBi, 4,5 dB | 1,6 dBi, 4,5 dB |
| Helix, 6 Windungen | Gewinn, Achsenverhältnis | 12,0 dBi, 1,3 dB | 12,1 dBi, 1,4 dB |

Jeder Build prüft automatisch, dass das Programm diese Vergleichswerte noch trifft. Es sind Vergleiche mit anderen Rechenprogrammen, keine
Messungen an gebauten Platinen.

**Was in der Praxis dazukommt:** Lötstopplack, Gehäuse, Bauteile, Kabel und eine Hand in der Nähe verschieben die Frequenz um einige Prozent.
Die Permittivität von FR4 schwankt je nach Hersteller zwischen etwa 4,2 und 4,7. Vor einer Serie deshalb immer ein Muster messen.

Bei Drahtantennen wirken zusätzlich Kabel, Halterung, Mast und Erdboden. Gerechnet ist die Antenne frei im Raum, ohne Boden. Eine Cloverleaf mit
drei Blättern ist auch bei bester Abstimmung nur annähernd zirkular, vier Blätter sind etwas besser.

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

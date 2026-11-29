# Sprechtext: Beijing PM2,5 – EDA und Dashboard (Gruppe 3)

Präsentation am Montag, 30.11., Tech Lab 3. Wir präsentieren direkt im Notebook `eda.ipynb` und im Dashboard `dashboard_gesundheit/app.py`, ohne Folien.
Insgesamt höchstens 12 Minuten, danach 5 Minuten Diskussion. Alle Gruppenmitglieder müssen sprechen.

| Teil | Inhalt | Bewertungspunkt | Zeit | Sprecher:in |
|---|---|---|---|---|
| 1 | Der Datensatz | 1 – EDA Daten | ca. 1,5 Min. | ___ |
| 2 | Erkenntnisse aus der EDA | 2 – EDA Erkenntnisse | ca. 2 Min. | ___ |
| 3 | Dashboard: Zweck und Live-Demo | 3 – Dashboard Zweck | ca. 3 Min. (inkl. Klicks) | ___ |
| 4 | Dashboard: Gestaltung | 4 – Dashboard Gestaltung | ca. 2 Min. | ___ |
| 5 | Kritische Reflexion | 5 – Reflexion | ca. 2 Min. | ___ |
| 6 | Drei Wilke-Fakten | 6 – Wilke | ca. 1,5 Min. | ___ |
| | **Summe** | | **ca. 11,5 Min.** (11 Min. gesprochen + Klicks) – wenig Puffer, flüssig klicken | |

Die Zeiten beruhen auf etwa 130 gesprochenen Wörtern pro Minute.
*Kursiv* = Regieanweisung (was gezeigt oder geklickt wird), nicht vorlesen.

**Vorbereitung:**
- Das Notebook ist ausgeführt geöffnet.
- Das Dashboard läuft *einmal* auf http://localhost:8501, gestartet im Ordner `dashboard_gesundheit` mit `uv run streamlit run app.py`.
- Beide Filter stehen auf dem Standard: „Ganzes Jahr“ und China-Grenzwert. Das Prüf-Häkchen im Kasten ist aus.
- Nach der Präsentation das Dashboard mit Strg+C beenden.

---

## Teil 1 – Der Datensatz (ca. 1,5 Min.) · Bewertungspunkt 1

*Notebook: Titel und Abschnitt 1 (Überblick) zeigen.*

Unser Datensatz heißt „Beijing PM2.5“ und stammt aus dem UCI Machine Learning Repository, veröffentlicht 2015 unter der Lizenz CC BY 4.0. PM2,5 ist Feinstaub mit Partikeln unter 2,5 Mikrometern, die tief in die Lunge gelangen.

**Eine Zeile beschreibt eine Stunde.** Für jede Stunde gibt es den Feinstaubwert, gemessen an der US-Botschaft in Peking, und dazu die Wetterdaten vom Flughafen Peking: Taupunkt, Temperatur, Luftdruck, Windrichtung, Wind sowie Schnee- und Regenstunden.

Der Zeitraum reicht vom 1. Jänner 2010 bis zum 31. Dezember 2014. Das sind genau 43 824 Stunden in zwölf Spalten. Duplikate gibt es keine. Fehlende Werte gibt es nur beim Feinstaub, nämlich 4,7 Prozent der Stunden, und zwar vor allem in den Jahren 2010 bis 2012.

*Abschnitt 2 (Skalenniveaus) zeigen.*

Zu den Skalenniveaus:
- **Nominal** ist die Windrichtung: Südost, Nordwest, Nordost und „cv“ für „calm and variable“, also schwacher Wind ohne feste Richtung.
- **Ordinal** sind Jahr, Monat und Stunde. Monat und Stunde sind eigentlich zyklisch; dazu später mehr.
- **Metrisch** sind der Feinstaub und alle Wetterwerte.

---

## Teil 2 – Erkenntnisse aus der EDA (ca. 2 Min.) · Bewertungspunkt 2

### Verteilung

*Abschnitt 5, Abbildung „Verteilung von PM2,5 (linear)“.*

Der Feinstaub ist stark **rechtsschief** verteilt. Der Median liegt bei 72, der Mittelwert bei fast 99 Mikrogramm pro Kubikmeter, der Höchstwert bei 994. Zur Einordnung: Die WHO empfiehlt als Tagesmittel höchstens 15 Mikrogramm. Dieser Wert wird an 96 Prozent der Tage überschritten.

*Abbildung „Verteilung von PM2,5 (logarithmisch)“.*

Weil die Werte über drei Größenordnungen reichen, zeigen wir sie auch logarithmisch. Dort sieht man zwei Gipfel, einen bei etwa 20 und einen bei etwa 100 Mikrogramm.

### Gruppenvergleich

*Violinplot „PM2,5 je Windrichtung“ und die Tabelle darunter.*

Das zeigt der Gruppenvergleich nach Windrichtung. Bei **Nordwestwind** liegt der Median bei nur 31 Mikrogramm, bei **Südostwind** bei 91 und bei **schwachem, wechselndem Wind** – „cv“ – bei 98, also gut dreimal so hoch. Eine plausible Erklärung: Aus Nordwesten kommt saubere Luft, bei schwachem Wind sammelt sich der Feinstaub in der Stadt. Die Daten zeigen aber nur den Zusammenhang, nicht die Ursache.

### Zusammenhang

*Abschnitt 6: Heatmap, Streudiagramme, Zeitverlauf.*

Für die Korrelationen haben wir **Spearman** verwendet, weil ordinale Variablen dabei sind und der Feinstaub sehr schief verteilt ist.

Beim Feinstaub ist der stärkste Zusammenhang der mit dem Wind, mit minus 0,36: Mehr Wind, weniger Feinstaub. Mit dem Taupunkt, also feuchterer Luft, sind es plus 0,30. Beide Zusammenhänge sind nur mäßig stark.

Am stärksten hängen die Wettervariablen untereinander zusammen, etwa Temperatur und Luftdruck mit minus 0,83. Das spiegelt vor allem die Jahreszeiten wider.

Im Zeitverlauf liegen die Spitzen jeweils im Winter. Das höchste Tagesmittel war der 12. Jänner 2013 mit 552 Mikrogramm. Einen klaren Trend über die fünf Jahre sieht man hier nicht. Genau diese Frage greift unser Dashboard auf.

---

## Teil 3 – Dashboard: Zweck und Live-Demo (ca. 3 Min. inkl. Klicks) · Bewertungspunkt 3

*Browser mit dem Dashboard zeigen, Standardansicht.*

Unser Dashboard ist ein **strategisches Dashboard**, also eines zur Entscheidungsunterstützung. Die **Zielgruppe** ist eine Gesundheitsbehörde. Die Leitfrage steht gleich im Titel: **Wird die Luft über die Jahre besser?** Dazu kommen drei konkrete Fragen:
1. Gibt es einen Trend, insgesamt und je Jahreszeit?
2. Wann ist die Belastung am höchsten, wann sollte man also handeln?
3. Wie oft werden die Grenzwerte überschritten, und zwar nach chinesischem Gesetz und nach WHO-Empfehlung?

*Auf die KPI-Zeile zeigen.*

Ganz oben stehen die vier Kennzahlen:
- Das Jahresmittel 2014 liegt bei 98 Mikrogramm, also 63 über dem chinesischen Jahresgrenzwert von 35.
- Der Trend beträgt minus 0,9 Mikrogramm pro Jahr. Er ist aber **nicht signifikant**, deshalb ist er grau und nicht grün.
- An 52 Prozent der Tage liegt das Tagesmittel über dem chinesischen Grenzwert von 75.
- Im Winter 2014 war gut ein Drittel der Tage „stark verschmutzt“, also über 150 Mikrogramm.

*Diagramm oben links.*

Das Hauptdiagramm beantwortet Frage 1: Insgesamt gibt es **keine signifikante Verbesserung**. Die Jahreszeiten entwickeln sich aber gegensätzlich. Der Sommer wird signifikant sauberer, mit minus 11 Mikrogramm pro Jahr. Der Winter wird tendenziell schlechter, vor allem wegen des Smog-Winters 2013. Rechts daneben steht das Jahresmittel mit Trend und 95-Prozent-Band.

*Nach unten scrollen zur Heatmap.*

Die Heatmap beantwortet Frage 2: Im Mittel ist der **Februar** am stärksten belastet. Der Spitzenmonat war der Jänner 2013 mit 194 Mikrogramm im Monatsmittel.

*Live-Demo: in der Seitenleiste „WHO-Richtwert“ wählen.*

Zu Frage 3 schalten wir jetzt auf den WHO-Richtwert um. Die Kennzahl springt von 52 auf **96 Prozent** der Tage über dem Grenzwert. Nach WHO-Maßstab ist die Luft also fast nie unbedenklich.

*Live-Demo: bei „Zeitraum im Jahr“ „Winter“ wählen.*

Wählen wir nur den Winter, steigt das Mittel 2014 auf 131 Mikrogramm. Der Trend liegt bei plus 14,5 pro Jahr, ist aber nicht signifikant.

*Filter zurücksetzen. Den Tab „Tage über Grenzwert“ und den Kasten „Datengrundlage und Einschränkungen“ nur bei Rückfragen zeigen: Je Jahr liegen 50 bis 58 % der Tage über dem China-Grenzwert, ohne signifikanten Trend; 9 Monate in den Jahren 2010–2012 haben zu wenige gültige Messtage.*

---

## Teil 4 – Dashboard: Gestaltung (ca. 2 Min.) · Bewertungspunkt 4

**Visualisierungsarten:** Wir verwenden
- Kennzahlenkarten,
- Liniendiagramme mit Trendband,
- Heatmaps,
- ein Balkendiagramm,
- und eine Detailtabelle.

Für jede Frage haben wir die passende Form gewählt: Linien für Entwicklungen über die Zeit, die Heatmap für das Muster aus Monat und Jahr, Balken für den Anteil der Tage über dem Grenzwert je Jahr.

**Layout:** Wir folgen der visuellen Hierarchie aus dem DataCamp-Tutorial, also der Leserichtung von oben links nach unten rechts:
- oben die Kennzahlen,
- oben links das wichtigste Diagramm,
- darunter die Details in Tabs.

Links in der Seitenleiste, also im Left-Rail-Layout, gibt es bewusst nur zwei Filter: die Jahreszeit und den Grenzwert. Einen Zeitraum-Regler haben wir gestrichen, weil man bei fünf Jahren damit beliebige Trends herauspicken konnte. Die Datengrundlage steckt in einem aufklappbaren Kasten.

**Design:**
- **Konsistente Farben:** Jede Jahreszeit hat in allen Diagrammen dieselbe Farbe und dasselbe Symbol. Die Farben sind farbenblind-tauglich (Okabe-Ito). Grenzwertlinien sind immer im selben Rot.
- **Farbskalen nach Datentyp:** Die Heatmaps haben sequenzielle Farbskalen, weil sie Mengen zeigen: je dunkler, desto mehr Feinstaub bzw. desto mehr gültige Messtage.
- **Ehrliche Achsen:** Balken und Jahresmittel beginnen bei null, sodass der Abstand zu den Grenzwerten nicht übertrieben wirkt. Die beiden oberen Diagramme haben denselben Achsenbereich, damit man sie direkt vergleichen kann.
- **Unsicherheit sichtbar:** Es gibt ein 95-Prozent-Band. Unvollständige Jahre haben leere Symbole. Trend-Kennzahlen sind nur dann farbig, wenn die Änderung signifikant ist; so gibt es keine falschen Signale.
- **Titel als Antwort:** Jeder Diagrammtitel formuliert die Aussage, aber nur so stark, wie es die Statistik hergibt.

---

## Teil 5 – Kritische Reflexion (ca. 2 Min.) · Bewertungspunkt 5

*Notebook: Markdown-Zelle ganz oben zeigen, dann durch Abschnitt 5 scrollen.*

Grundlage für beides waren die Skills für EDA und Dashboard. Die erste EDA-Version hatte allerdings rund 50 Einzeldiagramme. Die wichtigsten Korrekturen nach den Richtlinien von Wilke:

1. **Weniger ist mehr.** Wir haben Diagramme ohne Aussage entfernt. Ein Beispiel: Die Häufigkeiten von Monat und Stunde sind in einer stündlichen Messreihe automatisch gleich. Jetzt sind es 18 Teildiagramme. Auch im Dashboard haben wir zwei Tabs gestrichen: gestapelte Balken, die nur den Grenzwert-Tab wiederholten, und eine Verteilung, die keine unserer Fragen beantwortete.
2. **Eine Einheit pro Abbildung.** Anfangs standen Temperatur, Luftdruck und Feinstaub in einem Raster mit verschiedenen Achsen. Jetzt hat jede Einheit eine eigene Abbildung. Temperatur und Taupunkt teilen dieselbe Grad-Celsius-Achse.
3. **Logarithmische Achsen** für Feinstaub und Wind, weil die Werte über mehrere Größenordnungen reichen. Der Preis: Zwei Stunden mit genau 0 Mikrogramm lassen sich nicht darstellen.
4. **Klassenbreite und Lesbarkeit.** Beim Feinstaub waren selbst Klassen von 33 Mikrogramm noch zu grob: Der erste Balken war der höchste, als lägen die häufigsten Werte nahe null. Erst mit 10 Mikrogramm sieht man, dass das Maximum bei 10 bis 20 liegt. Beim Wind entstanden mit 30 Klassen künstliche Lücken, deshalb sind es dort 12. Außerdem hat jedes Teildiagramm eine eigene x-Achsenbeschriftung, und der Violinplot ist jetzt vertikal.

Was wir weiterhin kritisch sehen:
- **Monat und Stunde sind zyklisch.** Eine Rangkorrelation behandelt Dezember und Jänner als weit entfernt. Polarkoordinaten wären hier passender.
- **„Kumulierte Windgeschwindigkeit“** wird Stunde für Stunde aufaddiert, solange die Windrichtung gleich bleibt. Daher kommen Werte bis 586 „Meter pro Sekunde“, und die Einheit ist irreführend.
- **Im Dashboard** sind mit nur fünf Jahren alle Trends unsicher. Nach chinesischer Norm sind nur 2013 und 2014 vollständige Jahre. Die Trends schließen deshalb unvollständige Jahre ein; das legen wir im Kasten „Datengrundlage“ offen. Außerdem ist es eine einzige Messstation, und die Werte sind nicht wetterbereinigt. Ursachen wie politische Maßnahmen lassen sich daraus also nicht ablesen.

---

## Teil 6 – Drei Wilke-Fakten (ca. 1,5 Min.) · Bewertungspunkt 6

*Kein Bildschirmwechsel nötig. Bei Fakt 1 im Notebook kurz die Streudiagramme zeigen, bei Fakt 3 den Zeitverlauf.*

Zum Schluss drei Fakten aus Wilkes Buch, die nicht in der Vorlesung vorkamen. Jeder davon betrifft unser eigenes Projekt.

**Erstens: Überlagerung von Punkten** (Kapitel 18). Wilke nennt das „Overplotting“: Bei vielen Datenpunkten oder stark gerundeten Werten liegen Punkte übereinander, und man sieht nicht mehr, wo die Daten dicht liegen. Das trifft genau auf unsere Streudiagramme zu: 43 000 Punkte, und Temperatur und Luftdruck sind auf ganze Zahlen gerundet. Transparenz hilft laut Wilke nur begrenzt; besser wären Histogramme aus Sechsecken, die Punkte pro Feld zählen.

**Zweitens: Farbsehschwäche** (Kapitel 19). Etwa 8 Prozent der Männer und 0,5 Prozent der Frauen haben eine Farbsehschwäche, am häufigsten eine Rot-Grün-Schwäche. Wilke empfiehlt deshalb für Kategorien die Okabe-Ito-Palette. Genau diese Palette verwenden wir im Dashboard für die Jahreszeiten. Zusätzlich hat jede Jahreszeit ein eigenes Symbol, damit sie auch ohne Farbe unterscheidbar ist. Wilke nennt das „redundante Kodierung“ (Kapitel 20).

**Drittens: Gleitende Mittelwerte** (Kapitel 14). Wird ein gleitender Mittelwert am Ende seines Zeitfensters eingetragen, hinkt die Kurve den Daten hinterher. Wilke empfiehlt, den Mittelwert in der Mitte des Fensters einzutragen. Genau das ist uns mit der Standardeinstellung von pandas passiert: Unser 30-Tage-Mittel lief etwa 15 Tage hinter den Daten her. Seit wir es zentriert haben, liegt die Kurve auf den Smog-Spitzen, zum Beispiel im Jänner 2013.

---

## Mögliche Rückfragen in der Diskussion

| Frage | Kurze Antwort |
|---|---|
| Warum Spearman und nicht Pearson? | Ordinale Variablen sind beteiligt, und PM2,5 ist stark rechtsschief. Spearman misst monotone Zusammenhänge und ist robust gegen Ausreißer. |
| Wozu eine log-Achse, wenn die Werte nur von 1 bis 1000 reichen? | Entscheidend ist das Verhältnis, nicht die Größe der Zahlen: 1 bis 1000 sind drei Größenordnungen (Folie 5). Linear landen alle Werte von 0 bis 33 µg/m³ (28 % der Stunden) praktisch im ersten Abschnitt. Logarithmisch ist die Verteilung fast symmetrisch (Schiefe −0,36 statt 1,8), und man sieht die zwei Gipfel. Die lineare Darstellung behalten wir trotzdem: Sie zeigt absolute Werte und den langen Schwanz. |
| Warum Klassenbreite 10 µg/m³? | Sie liegt nahe den Faustregeln von Scott (9) und Freedman-Diaconis (6 µg/m³) und ist ganzzahlig, passend zu den ganzzahligen Messwerten. Mit 33 µg/m³ war der erste Balken der höchste. Erst mit 10 µg/m³ sieht man, dass das Maximum bei 10–20 µg/m³ liegt. |
| Ist es korrekt, dass die log-Achse bei 1 beginnt? | Ja. Eine log-Achse hat keine Null; der kleinste positive PM2,5-Wert ist genau 1, es wird also nichts abgeschnitten. Die Zählachse der Histogramme ist linear und beginnt bei 0. |
| Der Boxplot zeigt sehr viele Ausreißer – sind das Messfehler? | Nein, echte Fälle. Die Boxplot-Regel (1,5 × Quartilsabstand) setzt eine etwa symmetrische Verteilung voraus; PM2,5 ist stark rechtsschief. Auf der log-Skala liegt nach oben kein einziger Wert außerhalb. Außerdem treten 79 % als Episoden von mindestens 6 Stunden auf, bei schwachem Wind und zu 85 % von Oktober bis Februar. Der Höchstwert (994 µg/m³) fällt auf die Nacht zum chinesischen Neujahr 2012, also vermutlich Feuerwerk. Fraglich sind eher die sehr niedrigen Werte, etwa die 2 Nullwerte. |
| Was macht ihr mit den fehlenden Werten? | In der EDA nichts: nicht ersetzt und nicht gelöscht. Im Dashboard gelten die Regeln der chinesischen Norm GB 3095-2012: Ein Tag zählt ab 20 Messstunden (115 Tage fallen heraus), ein Monat ab 27 gültigen Tagen (Februar 25), ein Jahr ab 324 gültigen Tagen und vollständigen Monaten. Alle Werte beruhen nur auf gültigen Tagen. Unvollständige Monate und Jahre sind markiert (leere Symbole, Schraffur, \*). |
| Verzerren die unvollständigen Jahre die Trends? | Vollständig sind nur 2013 und 2014, beim Sommer ebenfalls nur zwei Jahre. Ohne die unvollständigen Jahre wäre also gar kein Trend berechenbar; deshalb sind sie enthalten, und das steht offen im Dashboard. Geprüft haben wir, ob die Lücken die Jahresmittel verzerren: Das Mittel aus gültigen Tagen weicht vom Mittel der Monatsmittel höchstens um 0,8 µg/m³ ab, also kaum. |
| Warum ist nur der Sommer-Trend signifikant? | Wir vergleichen vier Jahreszeiten gleichzeitig und korrigieren deshalb nach Bonferroni. Bei nur vier bis fünf Jahren pro Jahreszeit sind die Intervalle sehr breit. |
| Warum strategisch und nicht explorativ? | Die Zielgruppe ist eine Behörde mit einer Entscheidungsfrage (Wird es besser, wann handeln?), nicht Personen, die die Daten frei erkunden wollen. |
| Ist „cv“ Windstille? Warum gibt es kein SW? | „cv“ heißt „calm and variable“. Aus der kumulierten Spalte zurückgerechnet weht in cv-Stunden meist schwacher Wind (Median 0,89 m/s), echte Windstille ist es fast nie. Die vier Kategorien stammen aus dem Originaldatensatz („combined wind direction“). Warum es kein SW gibt, ist dort nicht dokumentiert; vermutlich wurde es mit einer anderen Kategorie zusammengelegt. |
| Woher wisst ihr, dass der Wind kumuliert ist? | Laut UCI heißt die Spalte „cumulated wind speed“. Wir haben außerdem geprüft, dass der Wert innerhalb jeder Phase gleicher Windrichtung in 100 % der Fälle ansteigt. |
| Wie viele Schnee- bzw. Regenstunden gab es? | Schnee: 368 Stunden (0,8 %) in 66 Episoden, nur November bis März. Regen: 1 808 Stunden (4,1 %) in 529 Episoden, vor allem im Sommer (Höhepunkt Juli). Die Spalten zählen innerhalb eines Ereignisses Stunde für Stunde hoch und fallen danach auf 0 zurück. Beim Feinstaub zeigt sich im Median kein Auswascheffekt durch Regen (72 µg/m³ mit und ohne). Bei Schnee ist der Median mit 100 µg/m³ höher, aber Schnee fällt im ohnehin belasteten Winter. |
| Habt ihr die Skills verwendet bzw. angepasst? | Ja, als Grundlage. Abgewichen sind wir bei der Regel „häufigste 7 + Sonstige“ (bei gleich häufigen Monaten willkürlich) und bei der Diagrammgestaltung, die wir nach den Vorlesungsrichtlinien überarbeitet haben. |

## Quellen

- Chen, S. (2015). *Beijing PM2.5* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5JS49 (CC BY 4.0)
- Liang, X. et al. (2015). Assessing Beijing's PM2.5 pollution: severity, weather impact, APEC and winter heating. *Proceedings of the Royal Society A*.
- Wilke, C. O. *Fundamentals of Data Visualization*. https://clauswilke.com/dataviz/ – für Teil 6: Kap. 14 „Visualizing trends“, Kap. 18 „Handling overlapping points“, Kap. 19 „Common pitfalls of color use“, Kap. 20 „Redundant coding“
- DataCamp: Dashboard Design Tutorial (visuelle Hierarchie, Layout, Arten von Dashboards).
- Grenzwerte: China GB 3095-2012 (Tagesmittel 75 µg/m³, Jahresmittel 35 µg/m³); WHO Air Quality Guidelines 2021 (Tagesmittel 15 µg/m³, Jahresmittel 5 µg/m³).

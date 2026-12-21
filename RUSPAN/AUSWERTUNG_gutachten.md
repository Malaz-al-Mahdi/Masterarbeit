# Auswertung des Nachtrainings (16. bis 18.12.2026)

105 Läufe, alle vollständig. Skript: `RUSPAN/analyze_gutachten.py`, volle Ausgabe in
`results/logs/gutachten/auswertung_gutachten.txt`. Alle Werte QWK. Regel wie in Kap. 5.1
(Effekt: |Δ| > größere Spannweite, Indiz: Spannweiten disjunkt). Für die Kontextvergleiche
zusätzlich 5 Saaten mit Regel und Welch-Test.

## 1 Reproduzierbarkeit und Maschine

| Prüfung | Ergebnis |
|---|---|
| Maschinentest (gleicher 3B-Lauf auf alter und neuer RTX 4090, Treiber 615.71 vs 590.48) | alle 6 Dateien bitgleich |
| Wiederholung auf derselben Instanz (3B) | bitgleich |
| 3B-Kontextläufe vom 01.12. (andere RTX 4090, gleiche Software) gegen Nachtraining, gleiche Saat | 0 von 18 Paaren bitgleich, \|Δ\| Median 0.011, Max 0.052 |
| 3B-Hauptläufe ohne Kontext (CONDIFF, t-concat, bidir) gegen Nachtraining, gleiche Saat | \|Δ\| Median 0.016, Max 0.045 |

Folgerung: 1B rechnet auf allen bisher genutzten Maschinen bitgleich. 3B ist innerhalb einer
Maschine deterministisch und auf manchen Maschinen gleich, auf anderen nicht, auch bei gleichem
GPU-Typ und gleicher Software. Die Abweichung beginnt im ersten Schritt (Loss 1.1491 vs 1.1493).
Ihre Größe liegt unter dem Saatenrauschen (Median-Spannweite der neuen Gruppen 0.031).
Deshalb wurden alle unten genannten 3B-Vergleiche mit beiden Bedingungen von derselben Instanz
gerechnet (CONDIFF 3B neu als `_v2`).

## 2 Versionsvergleich transformers 5.16.1 gegen 4.57.6 (gleiche Saat)

| | Paare | Werte | \|Δ\| Median | Mittel | Max |
|---|---|---|---|---|---|
| alle | 18 | 50 | 0.026 | 0.059 | 0.645 (gescheiterter Lauf) |
| ohne gescheiterten Lauf | | 47 | 0.023 | 0.028 | 0.139 |
| nur 1B (reiner Versionseffekt, da 1B maschinenunabhängig) | 4 | 12 | 0.020 | | 0.048 |

Bei 3B sind Version und Maschine vermischt.

## 3 Geänderte Urteile gegenüber der Arbeit

### Maske, Llama-3.2-3B ohne Kontext (tab:bidirfull)
| Zelle | Arbeit | neu |
|---|---|---|
| Beetle UA | −0.073 Effekt | −0.067 nicht nachweisbar (bidir-Spannweite 0.154) |
| Beetle UQ | −0.186 Effekt | −0.193 Effekt (bleibt) |
| SciEntsBank UA | +0.032 Indiz | −0.153 nicht nachweisbar |
| SciEntsBank UQ | +0.060 Effekt | −0.209 nicht nachweisbar |
| SciEntsBank UD | +0.008 | −0.155 nicht nachweisbar |

SciEntsBank: Saat 1 scheitert (UQ −0.010). Ohne sie: UQ 0.575 gegen kausal 0.588, UA 0.754 gegen
0.733, UD 0.612 gegen 0.620. Der Gewinn auf SciEntsBank und damit der Vorzeichenwechsel zwischen
den Benchmarks fällt weg. Der Satz "nur der Verlust von 3B auf Beetle UQ hält, kein Gewinn hält
irgendwo" bleibt richtig.

### t-concat, Llama-3.2-3B (tab:anker)
Beetle UA gegen CONCAT: +0.026 Indiz → +0.009 nicht nachweisbar. Gegen CONDIFF (beide neu):
alle fünf Zellen nicht nachweisbar.

### Fester Kopf gegen Spanausrichtung ohne Kontext, SciEntsBank (tab:rq1)
| Zelle | Arbeit | neu |
|---|---|---|
| 1B UA | +0.021 Effekt | +0.005 nicht nachweisbar |
| 1B UD | +0.026 Effekt (knapp) | +0.014 nicht nachweisbar |
| 3B UD | −0.024 nicht nachweisbar | −0.026 Effekt für den festen Kopf |

Der Vorteil der Spanausrichtung bleibt nur auf Beetle UA mit 1B. Rubrik-Ablation: alle neun
Zellen bleiben große Effekte (+0.23 bis +0.51).

### Mit Aufgabenkontext (tab:rq1-kontext, 3B neu)
- SciEntsBank 3B UA, Span gegen festen Kopf: +0.025 Effekt → +0.013 nicht nachweisbar.
  Mit Kontext ist damit kein Unterschied mehr nachweisbar.
- Kontextgewinn der Spanausrichtung 3B: SciEntsBank UD +0.030 → +0.039 Effekt.
  Jetzt acht von zehn Zellen statt sieben.
- 3B gegen 1B mit Kontext: Beetle UQ Indiz → Effekt (+0.082), übrige bleiben Effekte.

### 2×2-Design Llama-3.2-3B (tab:kontext2x2, tab:beetle2x2)
SciEntsBank (alle vier Zeilen neu):
- Rubrik bei vorhandenem Kontext: UA −0.025 und UQ −0.030 Effekt → −0.020 und −0.033 nicht nachweisbar.
- Kontext zur Rubrik: UQ Indiz → Effekt (+0.104).
- Kontext allein gegen Rubrik allein: unverändert (UA, UQ Effekt, UD gleichauf).

Beetle (Zeilen mit Kontext neu, ohne Kontext aus dem Hauptlauf, also zwei Maschinen):
- Kontext allein gegen Rubrik allein: UA Effekt → Indiz (+0.080).
- Kontext zur Rubrik: UA Indiz → nicht nachweisbar.

Aussage "Kontext ohne Rubrik ist die stärkste oder gleichauf" bleibt.

## 4 Neu: Architektur mit Aufgabenkontext (gegen CONDIFF mit Kontext)

| | GATE | volle Bidirektionalität | fester Kopf |
|---|---|---|---|
| Beetle 1B | nichts | UQ −0.084 Effekt (5 Saaten Effekt, p=0.001) | nichts |
| SciEntsBank 1B | UQ +0.021 Effekt (5 Saaten Indiz, p=0.026) | UA −0.032 Effekt, UQ −0.055 Effekt, UD Indiz (5 Saaten: Indiz, Indiz, nichts) | nichts |
| Beetle 3B | nichts | UA −0.123 Indiz, UQ −0.145 Indiz (5 Saaten UQ Indiz, p=0.012) | nichts (Welch UQ p=0.021) |
| SciEntsBank 3B | UD −0.025 Effekt (5 Saaten Effekt, p=0.003) | UA −0.046 Indiz, Saat 3 scheitert | nichts |

Kern: Mit Kontext ist die Fusionswahl fast egal. Volle Bidirektionalität schadet in jeder
Konfiguration nominal und nie hilft sie. 30 Welch-Tests, 9 unter 0.05, davon 6 bei der
Bidirektionalität (bei reinem Zufall etwa 1.5 erwartet).

## 5 Instabilität

Volle Bidirektionalität 3B auf SciEntsBank scheitert in 2 von 8 Läufen (ohne Kontext Saat 1,
mit Kontext Saat 3). Loss bleibt alle 5 Epochen bei 0.85 bis 1.0, kein NaN, kein Fehler.
Keine andere Gruppe scheitert.

## 6 Rauschgrenze der neuen Gruppen

24 Gruppen, 62 Zellen: Median 0.031, Q3 0.055, Max 0.650. Ohne volle Bidirektionalität:
Median 0.024, Max 0.082. Passt zur Rauschgrenze der Arbeit (0.037), keine Anpassung nötig.

## 7 Stellen in der Arbeit (DE und EN)

1. 4.7 Trainingskonfiguration: Umgebungsliste (alle Gruppen jetzt 4.57.6), Maschinenabhängigkeit 3B.
2. 5.1: Reproduzierbarkeit (Maschinentest, 3B maschinenabhängig), kurzer Versionsvergleich.
3. tab:rq1 und Text (SciEntsBank 1B ohne Effekte, 3B UD Effekt für festen Kopf).
4. tab:rq1-kontext und Text (3B neu, kein Effekt mehr, acht von zehn).
5. tab:kontext2x2 (auch die 1B-Zeilen ohne Kontext, neu trainiert), tab:rubriktext, tab:beetle2x2, Abschnitt "Design with Llama-3.2-3B".
6. Neuer kurzer Abschnitt Architektur mit Kontext.
7. tab:anker und Text zu t-concat 3B.
8. tab:bidirfull und Text (Vorzeichenwechsel und Erklärungsversuch entfallen), Fazit des Abschnitts.
9. Modellgröße mit Kontext (Beetle UQ jetzt Effekt).
10. tab:ausreisser (zwei gescheiterte Läufe), Macro-F1-Tabellen, Cluster-Bootstrap der geänderten Zellen.
11. tab:urteilsmatrix, Diskussion 6.x, Fazit 7.1, Abstract, Zusammenfassung.

## 8 Macro-F1 und Cluster-Bootstrap

Skript `RUSPAN/analyze_gutachten_f1_boot.py`, Ergebnis in
`RUSPAN/results_cluster_bootstrap/gutachten_boot.txt` (145 Zeilen, alle gespeicherten Metriken
nachgerechnet, keine Abweichung, alte Intervalle reproduziert). "gesichert" heißt: das
95%-Intervall über die Testfragen schließt 0 aus.

| Vergleich | QWK | Macro-F1 | Bootstrap |
|---|---|---|---|
| Maske 3B ohne Kontext, Beetle UQ | −0.193 Effekt | −0.066 Effekt | beide gesichert |
| Maske 3B ohne Kontext, Beetle UA | −0.067 --- | −0.016 --- | nur QWK gesichert |
| Maske 3B ohne Kontext, SciEntsBank | alle --- | alle --- | nicht deutbar (gescheiterter Lauf) |
| bidir ctx 1B, SciEntsBank UQ | −0.055 Effekt | −0.053 Effekt | beide gesichert |
| bidir ctx 1B, SciEntsBank UD | −0.031 Indiz | −0.032 Effekt | beide gesichert |
| bidir ctx 1B, Beetle UQ | −0.084 Effekt | −0.041 --- | beide gesichert |
| bidir ctx 3B, Beetle UA / UQ | Indiz / Indiz | --- / Indiz | alle gesichert |
| GATE ctx 3B, SciEntsBank UD | −0.025 Effekt | −0.019 --- | 3 Saaten nicht, 5 Saaten gesichert |
| GATE ctx 3B, SciEntsBank UQ | −0.022 --- | −0.040 Effekt | F1 gesichert |
| Span vs fester Kopf ctx 3B, SciEntsBank UQ | +0.018 --- | +0.030 Effekt | F1 gesichert (wie in der Arbeit) |
| Span vs fester Kopf 3B ohne ctx, SciEntsBank UD | −0.026 Effekt | +0.014 Effekt | QWK gesichert, F1 nicht |
| Span vs fester Kopf 1B ohne ctx, SciEntsBank UD | +0.014 --- | +0.019 Effekt | nicht gesichert |
| Kontextgewinn Span 3B, Beetle UA / UQ | Effekt / Effekt | Effekt / Effekt | QWK gesichert, F1 nicht |
| Kontextgewinn Span 3B, SciEntsBank UD | +0.039 Effekt | --- | nicht gesichert |
| 2×2 3B SciEntsBank, Rubrik bei Kontext UD | +0.014 --- | +0.032 Effekt | F1 gesichert |
| 2×2 3B SciEntsBank, Kontext allein vs Rubrik allein UA / UQ | Effekt / Effekt | --- / --- | QWK gesichert |
| 3B vs 1B ctx, Beetle UQ | +0.082 Effekt | --- | QWK gesichert |

Auffällig: Span gegen festen Kopf, 3B, SciEntsBank UD ohne Kontext widerspricht sich zwischen
den Metriken (QWK für festen Kopf, Macro-F1 für Span, beide als Effekt). Das ist als
metrikabhängig zu berichten, nicht als Vorteil einer Seite.

Das 2×2-Design mit 1B auf SciEntsBank ändert sich durch die neuen Zeilen ohne Kontext nur in den
Zahlen (Kontext allein vs Rubrik allein +0.085 / +0.063 / +0.066, Kontext zur Rubrik
+0.073 / +0.078 / +0.071, alle Effekte und gesichert). Die Urteile bleiben.

# Trainingsergebnisse

Hier liegen die Ergebnisse **aller 480 Trainingsläufe** dieser Masterarbeit, einschließlich der 105 Nachtrainings und der 18 Läufe zu Rubrik-Permutation und festem Kopf auf ASAP-SAS (Dezember 2026). Jeder Lauf ist ein eigenständiges Finetuning eines Sprachmodells, mit anschließender Auswertung auf den zugehörigen Testsplits.

Die Ordner enthalten Konfiguration, Vorhersagen und Metriken je Lauf. Die Modellgewichte sind wegen ihrer Größe nicht enthalten.

## Aufbau

Die Gliederung folgt zwei Ebenen: **zuerst der Trainings-Benchmark, dann das Backbone.**

```
results/
├── asap/           77 Läufe   ASAP-SAS
│   ├── llama1b/      35   (davon 12 Transferläufe, 6 in umgekehrter Richtung, 3 mit Kontext)
│   ├── llama3b/      23   (davon 3 Transferläufe)
│   ├── mistral7b/    17   (davon 3 Transferläufe)
│   ├── <encoder-läufe>/    BERT und RoBERTa als Vergleichsbasis
├── beetle/        190 Läufe   Beetle
│   ├── llama1b/      68
│   ├── llama3b/      74
│   ├── mistral7b/    22
│   ├── <encoder-läufe>/    BERT und RoBERTa als Vergleichsbasis
├── scientsbank/   195 Läufe   SciEntsBank
│   ├── llama1b/      64
│   ├── llama3b/      80
│   ├── mistral7b/    25
│   ├── <encoder-läufe>/    BERT und RoBERTa als Vergleichsbasis
├── stance/         18 Läufe   Stance Detection, SemEval-2016 Task 6 (RQ3)
│   ├── llama1b/       9
│   └── llama3b/       9
└── logs/                   Trainingslogs und Softwareversionen der Nachtrainings
    ├── gutachten/            Nachtraining Dezember 2026 (105 Läufe): Logs, Softwareversionen, Maschinen- und Wiederholungstest, Auswertung
    ├── fehlende_trainings/   Logs der Vervollständigungsläufe
    ├── kontext_encoder/      Kontextläufe, Encoder mit drei Saaten, Stufen 8 und 9 (Logs, Softwareversionen, Reproduktionsprüfung)
    ├── m3m5/                 Rubrik-Permutation und fester Kopf auf ASAP-SAS (18 Läufe)
    ├── mistral_bidir_bs2/    Softwareversionen der Mistral-Wiederholungen auf ASAP-SAS (vollständig bidirektional)
    ├── mistral_vollstaendig/ Softwareversionen der Mistral-Vervollständigung (Stufen A und B)
    ├── serverB/              Mistral-Nachtrainings (Fusion, Wiederholungen, Transfer)
    ├── server_final/         Beetle-Zusatzsaaten (2×2-Schema mit Kontext, Lernrate 2·10⁻⁴)
    ├── server_stance/        Stance-Detection-Läufe (RQ3)
    └── transfer_server/      Transferläufe Llama-3.2-1B/3B
```

Die **Transferläufe** (`transfer_asap_condiff_*`) liegen unter `asap/`, weil sie ausschließlich auf ASAP-SAS trainiert werden. Ausgewertet werden sie auf Beetle und SciEntsBank. Die Dateien in `predictions/` tragen deshalb das Präfix des Zielbenchmarks (`beetle_test_ua_metrics.json` usw.).

## Übersicht der Läufe

| Benchmark | Llama-3.2-1B | Llama-3.2-3B | Mistral-7B | Encoder | Summe |
| --- | --- | --- | --- | --- | --- |
| ASAP-SAS | 35 | 23 | 17 | 2 | **77** |
| Beetle | 68 | 74 | 22 | 26 | **190** |
| SciEntsBank | 64 | 80 | 25 | 26 | **195** |
| Stance Detection | 9 | 9 | 0 | 0 | **18** |
| | | | | | **480** |

### Warum die Benchmarks unterschiedlich viele Läufe haben

**Die Baseline mit festem Klassifikationskopf liegt auf ASAP-SAS nur in einer Variante vor.** ASAP-SAS wechselt die Stufenzahl je Aufgabe zwischen drei und vier. Der feste Kopf hat dort deshalb vier Ausgaben, und bei den dreistufigen Aufgaben wird der Logit der ungenutzten Stufe maskiert (`--span_fuse_type p-only --mask_head_levels True`, Patches [8] bis [10] in `RUSPAN/apply_patches.py`). Trainiert wurde nur der feste Kopf mit Rubriktext und ohne Kontext (`asap_seqclass_*`), die Varianten ohne Rubrik und mit Kontext nicht.

**ASAP-SAS stellt nur den UA-Split bereit.** Die Wiederholungen mit mehreren Zufallssaaten dienten vor allem der Absicherung von Aussagen über *Generalisierung*. Auf ASAP-SAS wurden deshalb nur die kausale und die vollständig bidirektionale Bedingung der beiden Llama-Größen mit drei Saaten wiederholt.

| Variante | ASAP | Beetle | SciEntsBank |
| --- | --- | --- | --- |
| `condiff` (inkl. Kontext, Encoder, Lernratenvarianten und Zusatzsaaten) | 20 | 66 | 60 |
| `concat` | 3 | 9 | 9 |
| `diff` | 0 | 6 | 6 |
| `gate` (inkl. Kontext) | 3 | 19 | 19 |
| `tconcat` | 3 | 11 | 10 |
| `bidir*` (alle Maskenstufen inkl. Kontext und Wiederholungen `_v2`, `_v3`) | 24 | 39 | 38 |
| `seqclass` (alle Varianten inkl. Kontext) | **6** | **40** | **53** |
| `transfer` (beide Richtungen, inkl. Kontext) | 18 | 0 | 0 |
| **Summe** | **77** | **190** | **195** |

Für Mistral-7B liegt auf ASAP-SAS die vollständige Maskenreihe vor (Einzelläufe). Auf Beetle und SciEntsBank liegen die Fusionsvarianten mit drei Saaten vor, dazu alle fünf Maskenstufen als Einzelläufe, die vollständig bidirektionale Bedingung und der feste Klassifikationskopf mit drei Saaten sowie t-concat als Einzellauf. Auf SciEntsBank kommt der feste Kopf ohne Rubriktext mit drei Saaten hinzu (Vervollständigung, Stufen A und B). Von Stufe C (ASAP-SAS) wurden t-concat sowie CONDIFF und der Transfer mit den Saaten 1 und 2 ausgeführt, sodass CONDIFF und der Transfer für alle drei Backbones mit drei Saaten vorliegen. Die vollständig bidirektionale Bedingung von Mistral-7B auf ASAP-SAS wurde ebenfalls mit den Saaten 1 und 2 wiederholt (`asap_sas_bidirfull_mistral7b_bs2_seed1`, `_seed2`). Hinzu kommen die Kontextläufe (Frage und Musterlösung als Eingabe) mit drei Saaten, die Encoder mit drei Saaten je Lernrate (neue Referenzläufe `_seed114514_v2`) sowie aus Stufe 9 DIFF und t-concat mit Llama-3.2-1B auf Beetle und SciEntsBank mit drei Saaten. Die Reproduktionsprüfungen liegen in `logs/kontext_encoder/`.

**Nachtraining (Dezember 2026, 105 Läufe, `logs/gutachten/`).** Alle Läufe mit transformers 4.57.6 auf RTX 4090. Es umfasst drei Teile:

- **Architektur mit Kontext:** GATE (`*_gate_ctx_*`) und vollständige Bidirektionalität (`*_bidirfull_ctx_*`) mit Frage und Musterlösung, Llama-3.2-1B und -3B, Beetle und SciEntsBank, je fünf Saaten (114514, 1 bis 4). Dazu die Saaten 3 und 4 für CONDIFF und den festen Kopf mit Kontext (`*_condiff_ctx_*_seed3/4`, `*_seqclass_ctx_*_seed3/4`).
- **Vergleich zweier Softwareversionen:** Die Saaten 1 und 2 von acht Gruppen liegen mit transformers 5.16.1 und 4.57.6 vor (4.57.6: `*_seed1_tf4576`, `*_seed2_tf4576`, Basisläufe `*_seed114514_v2`). Die Ergebnisvergleiche verwenden die Läufe mit 4.57.6. Die Läufe mit 5.16.1 gehen nur in den Versionsvergleich und in die Rauschgrenze ein.
- **Llama-3.2-3B auf einer Maschine:** CONDIFF ohne Kontext (`*_condiff_llama3b_seed114514_v2/_seed1_v2/_seed2_v2`) sowie CONDIFF, fester Kopf und fester Kopf ohne Rubrik mit Kontext (`*_ctx_*llama3b*_v2`) wurden auf derselben Maschine neu trainiert, damit alle 3B-Vergleiche mit neu trainierten Gruppen von einer Maschine stammen.

**Rubrik-Permutation und fester Kopf auf ASAP-SAS (21.12.2026, 18 Läufe, `logs/m3m5/`).** Eine RTX 4090, dieselbe Software wie oben, Skript `RUSPAN/run_m3m5.sh`, Auswertung `RUSPAN/analyze_m3m5.py` (Ergebnisse in `RUSPAN/results_cluster_bootstrap/m3m5.txt`).

- **Rubrik-Permutation (M3):** CONDIFF mit Llama-3.2-1B auf Beetle und SciEntsBank neu trainiert (`*_condiff_llama1b_seed{114514,1,2}_v2`), Adapter gesichert. `RUSPAN/eval_rubrik_perm.py` wertet jedes Modell viermal aus: `normal_*` (Kontrolle, identisch mit `test_*`), `permpos_*` und `permtext_*` (Rubriktexte fixpunktfrei vertauscht, Lesart nach Position bzw. nach Text, `perm_src` in den CSV-Dateien), `fremd_*` (Rubriktexte einer anderen Frage mit denselben Stufen). Abschnitt 5.5.2 der Arbeit.
- **Fester Kopf auf ASAP-SAS (M5):** `asap_seqclass_llama{1b,3b}{,_seed1,_seed2}` mit Maske, Vergleichsgruppen `asap_condiff_llama{1b,3b}_seed{114514,1,2}_v2` auf derselben Maschine (die erste CONDIFF-Welle ist nicht bitgleich reproduzierbar, `logs/m3m5/REPRO_CHECK_gpu0.txt`). Tabelle `tab:rq1-asap` der Arbeit.

`beetle_bidirfull_llama3b_seed114514_v3` ist der Wiederholungstest auf derselben Maschine (bitgleich zu `_v2`). Zwei Läufe sind auf Zufallsniveau gescheitert und bleiben in den Mittelwerten: `scientsbank_bidirfull_llama3b_seed1_tf4576` und `scientsbank_bidirfull_ctx_llama3b_seed3` (Abschnitt 5.5.3).

**Zusatzanalysen ohne neues Training (Runde 13).** `RUSPAN/analyze_runde13.py` vergleicht die am 21.12. wiederholten CONDIFF-Läufe mit Llama-3.2-1B mit der ersten Runde (Bitgleichheit, geänderte Urteile), berechnet 95-%-Intervalle für die Nullbefunde mit der gepoolten Varianz und eine Varianzanalyse über die Fusionsvarianten. Ergebnisse in `RUSPAN/results_cluster_bootstrap/runde13.txt`.

**Sprache und Herkunft der Rubriktexte (Runde 14).** Vier der neun Beetle-UQ-Fragen (FF.Q3, FF.Q18, PC.Q11, SC.Q1) und die Trainingsfrage PC.Q3 haben deutsche Rubriktexte. `RUSPAN/analyze_runde14.py` berechnet die Beetle-UQ-Vergleiche mit und ohne diese Fragen und gleicht die Rubrikstufen der UQ- und UD-Fragen mit ihren Testantworten ab. Ergebnisse in `RUSPAN/results_cluster_bootstrap/runde14.txt`.

**Daten zur Standpunkterkennung.** Die Tweets aus SemEval-2016 Task 6 sind nicht im Repository enthalten. `RUSPAN/scripts_asag/data_processing/prepare_stance.py` erzeugt die Dateien aus dem Originaldatensatz.

## Auf welcher Ebene trainiert wurde

Jeder Lauf trainiert **ein Modell auf genau einem Benchmark**. Bis auf die Transferläufe wird er auf den Testsplits desselben Benchmarks ausgewertet. Die Transferläufe werden auf ASAP-SAS trainiert und ohne weiteres Training auf Beetle und SciEntsBank getestet.

| Achse | Ausprägungen | Wo ausgewertet |
| --- | --- | --- |
| **Verfügbarkeit der Information** | Rubriktexte ja/nein × Frage und Musterlösung ja/nein | Abschnitt 5.3.4 |
| **Fester Kopf vs. Span-Alignment** | `seqclass` vs. `condiff` | Abschnitt 5.3.1 |
| **Transfer zwischen Benchmarks** | ASAP-SAS → Beetle, SciEntsBank | Abschnitt 5.3.3 |
| **Fusionsmechanismus** | CONDIFF, CONCAT, DIFF, GATE | Abschnitt 5.4.1 |
| **Bezugsgröße der Fusion** | Sequenzrepräsentation vs. Antwort-Span | Abschnitt 5.4.2 |
| **Attention-Maske** | kausal, 1 bis alle Schichten bidirektional | Abschnitt 5.4.3 |
| **Fusion und Maske mit Kontext** | GATE, vollständig bidirektional gegen CONDIFF mit Kontext | Abschnitt 5.4.4 |
| **Backbone und Lernrate** | Llama-3.2-1B/3B, Mistral-7B, BERT, RoBERTa, Lernrate 5e-5 gegen 2e-4 | Abschnitte 5.3.2, 5.4.5 |

## Was ausgewertet wird

| Split | Was daran neu ist | Was er misst |
| --- | --- | --- |
| **UA** (Unseen Answers) | nur die Schülerantwort | Kann das Modell die Bewertungskonvention einer *bekannten* Aufgabe reproduzieren? |
| **UQ** (Unseen Questions) | Frage und Antwort, gleiche Domäne | Hat es das Bewertungsprinzip von der Einzelaufgabe abstrahiert? |
| **UD** (Unseen Domains) | Frage, Antwort und Fachgebiet | Überträgt sich das Gelernte auf gänzlich neue Inhalte? |

Je Split werden drei Kennzahlen berichtet: **QWK** (berücksichtigt, wie weit eine Fehlklassifikation danebenliegt), **Macro-F1** (gewichtet alle Stufen gleich, auch seltene) und **Accuracy** (Anteil exakt richtiger Vorhersagen).

## Zufallssaaten und Reproduzierbarkeit

1. **Referenzsaat 114514** für jede Konfiguration, sie deckt den gesamten Untersuchungsraum ab.
2. **Saaten 1 und 2** zusätzlich für alle Konfigurationen, auf denen inhaltliche Aussagen beruhen.
3. **Saaten 3 bis 7** zusätzlich für CONDIFF mit Llama-3.2-1B auf Beetle, um die Verlässlichkeit der Rauschgrenze zu prüfen.
4. **Saaten 3 und 4** zusätzlich für die vier Kontextbedingungen (CONDIFF, fester Kopf, GATE, vollständig bidirektional), ausgewertet mit fünf Saaten und Welch-Test.

Für die Rauschgrenze liegen **122 Zellen aus 52 Gruppen mit je drei Läufen** vor (ohne Transferläufe). Daraus ergibt sich die Rauschgrenze, gegen die in Kapitel 5 jeder berichtete Unterschied geprüft wird:

| Kennwert | Spannweite über drei Saaten |
| --- | --- |
| Median | 0,037 QWK |
| Mittelwert | 0,043 QWK |
| Minimum | 0,004 QWK |
| Maximum | 0,206 QWK |

Drei Störgrößen sind dabei sauber zu trennen:

| Situation | Abweichung |
| --- | --- |
| gleiche Umgebung, gleiche Saat | **keine**, byteweise identisch |
| gleiche Umgebung, andere Saat | Median 0,037, maximal 0,206 QWK |
| Llama-3.2-1B, andere Maschine, gleiche Saat | vier Läufe auf Beetle bitgleich (t-concat, fester Kopf), neun CONDIFF-Läufe vom 21.12. nicht: Median 0,012, maximal 0,059 QWK |
| Llama-3.2-3B, andere Maschine, gleiche Saat und Software | Median 0,011, maximal 0,052 QWK (28 Läufe) |
| transformers 5.16.1 gegen 4.57.6, gleiche Saat (nur 1B, Maschineneffekt nicht ausgeschlossen) | Median 0,020, maximal 0,048 QWK |

Die Nachtrainings laufen mit torch 2.11.0, transformers 4.57.6 und peft 0.20.0 (`logs/*/ENVIRONMENT_VERSIONS*.txt`). Der Maschinentest (zwei RTX 4090 mit verschiedenen Treibern, bitgleich) steht in `logs/gutachten/MASCHINENTEST.txt`, die Wiederholungstests in `logs/gutachten/REPRO_CHECK*.txt`. Bei Llama-3.2-3B werden neu trainierte Gruppen nur mit Gruppen derselben Maschine verglichen.

## Wo die Auswertung steht

Die vollständige Analyse dieser Läufe ist Kapitel 5 der Masterarbeit:

- Deutsch: `Schreiben/Masterarbeit_Schreiben/05_experimente.tex`
- Englisch: `Schreiben/Masterarbeit_English/05_experimente.tex`

Eine Übersicht aller 480 Läufe mit Einzelwerten je Seed, Gruppenmitteln, Spannweiten und Trainingsrunde steht in `ERGEBNISSE_alle_Laeufe.txt` (Teil 1 Gruppen, Teil 2 Einzelläufe, Teil 3 die 18 Läufe vom 21.12.2026).

Die Tabellen in Anhang A der Arbeit (QWK je Seed der Gruppen aus den Ergebnistabellen) erzeugt `gen_anhang_einzelwerte.py` aus den Metrikdateien. Aufruf aus dem Wurzelverzeichnis des Repositorys: `python results/gen_anhang_einzelwerte.py`. Das Skript gleicht dabei Mittelwert und Spannweite jeder Zelle mit den Tabellen in Kapitel 4 und 5 ab.

Die Abbildung mit den Einzelwerten je Seed und die Tabelle mit den Werten aus dem RUSPAN-Paper (Abschnitt 5.3.1) erzeugt `gen_vergleich_saaten.py` für beide Fassungen, ebenfalls aus dem Wurzelverzeichnis: `python results/gen_vergleich_saaten.py`

Die Auswertung des Nachtrainings steht in `RUSPAN/AUSWERTUNG_gutachten.md` (Skripte `RUSPAN/analyze_gutachten*.py`, Ergebnisse in `RUSPAN/results_cluster_bootstrap/gutachten_*`).

`RUSPAN/analyze_runde9.py` enthält drei Zusatzanalysen ohne neues Training (Ausgabe in `RUSPAN/results_cluster_bootstrap/runde9*`): einen gepaarten Bootstrap über die Tweets für die Standpunkterkennung, eine Längenkontrolle beim Transfer von ASAP-SAS und einen t-Test mit gepoolter Seed-Varianz und Holm-Korrektur für 183 Hauptvergleiche, in zwei Varianten (alle Gruppen, ohne die Gruppen mit vollständiger Bidirektionalität). `RUSPAN/gen_anhang_gepoolt.py` erzeugt daraus Anhang B der Arbeit. `gen_anhang_einzelwerte.py` erzeugt außerdem Macro-F1 je Saat und die Zusatzsaaten 3 bis 7 (Tab. A.3 bis A.5).

`RUSPAN/analyze_runde12.py` ergänzt den Cluster-Bootstrap für zwei Vergleiche, die nicht in den 100 Effekten enthalten sind: Llama-3.2-3B gegen Llama-3.2-1B ohne Aufgabenkontext (CONDIFF-Gruppe der ersten Runde) und Span-Alignment mit Rubrik gegen festen Kopf ohne Rubrik, beide mit Aufgabenkontext (Ausgabe `RUSPAN/results_cluster_bootstrap/runde12_boot*`).

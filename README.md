# Span-based Classifier for Short Answer Scoring and Beyond

Masterarbeit von Malaz al Mahdi, Goethe-Universität Frankfurt, Dezember 2026. Dieses Repository enthält die Arbeit auf Deutsch und Englisch, den Code, die Auswertungsskripte und die Ergebnisse **aller 480 Trainingsläufe**.

## Inhalt

| Pfad | Inhalt |
| --- | --- |
| [main.pdf](main.pdf) | Masterarbeit, deutsche Fassung |
| [main_en.pdf](main_en.pdf) | Masterarbeit, englische Fassung |
| [Schreiben/](Schreiben) | LaTeX-Quellen beider Fassungen |
| [results/README.md](results/README.md) | Erklärung der Läufe, ihrer Benennung und der Zusatzanalysen |
| [results/ERGEBNISSE_alle_Laeufe.txt](results/ERGEBNISSE_alle_Laeufe.txt) | Übersicht aller Läufe je Saat mit Mittelwerten, Spannweiten und Trainingsrunde |
| [results/alle_metriken.csv](results/alle_metriken.csv) | QWK, Macro-F1 und Accuracy aller Läufe und Splits in einer Tabelle |
| `results/<benchmark>/<backbone>/<lauf>/` | Konfiguration, Vorhersagen und Metriken je Lauf |
| [results/logs/](results/logs) | Trainingslogs und Softwareversionen |
| [RUSPAN/](RUSPAN) | Trainingscode, Startskripte und Auswertungsskripte |
| [RUSPAN/results_cluster_bootstrap/](RUSPAN/results_cluster_bootstrap) | Ausgaben von Cluster-Bootstrap, gepooltem Test und Zusatzanalysen |

## Worum es geht

Die Arbeit untersucht die automatische Bewertung kurzer Schülerantworten mit Decoder-Sprachmodellen. Grundlage ist RUSPAN: Das Modell liest Antwort und Rubriktexte in einer Sequenz, extrahiert jede Rubrikstufe als Span und bewertet die Antwort durch den Abgleich mit jeder Stufe.

1. **RQ1:** Übertrifft der span-basierte Klassifikator die Vergleichsbedingungen (Architektur), und was trägt die aufgabenbezogene Information bei?
2. **RQ2:** Wie lassen sich Decoder-only-Sprachmodelle an das Verfahren anpassen?
3. **RQ3:** Lässt es sich auf eine andere Sequenzklassifikationsaufgabe übertragen?

## Zentrale Befunde

- Den größten Einfluss hat die Eingabe. Ohne jede aufgabenbezogene Information sinkt die Leistung um bis zu 0,604 QWK.
- Ohne Frage und Musterlösung liegt das Span-Alignment unter QWK nur mit dem kleinsten Backbone vor einem festen Klassifikationskopf, auf Beetle um 0,088 QWK. Mit Frage und Musterlösung entfällt dieser Vorsprung unter QWK.
- Ein nur auf ASAP-SAS trainiertes Modell erreicht auf den anderen Benchmarks Zufallsniveau und selbst mit Frage und Musterlösung im Mittel höchstens 0,160 QWK.
- Die Wahl des Fusionsmechanismus und der Bezugsgröße hat unter QWK keine gesicherte Wirkung. Die vollständige Aufhebung der kausalen Attention-Maske kostet Llama-3.2-3B auf Beetle bis zu 0,193 QWK.
- Bei der Standpunkterkennung liegt das Span-Alignment auf bekannten Targets unter Macro-F1 knapp vor dem festen Kopf. Auf einem ungesehenen Target wirken die Klassenbeschreibungen stärker als die Architektur.

Die Einordnung dieser Befunde und ihre Grenzen stehen in den Kapiteln 5 und 6 der Arbeit.

## Auswertung nachrechnen

Die folgenden Skripte laufen ohne GPU und ohne die Benchmark-Daten. Aufruf aus dem Wurzelverzeichnis:

```bash
python results/gen_anhang_einzelwerte.py   # Anhang A, gleicht die Werte mit den Tabellen in Kapitel 5 ab
python results/gen_vergleich_saaten.py     # Einzelwerte je Saat und Vergleich mit dem RUSPAN-Paper
cd RUSPAN && python gen_anhang_gepoolt.py  # Anhang B
```

## Daten und Modellgewichte

Die Benchmark-Daten sind nicht enthalten. ASAP-SAS, Beetle und SciEntsBank mit den verwendeten Rubriktexten stehen im [offiziellen RUSPAN-Repository](https://github.com/Szhifan/emnlp2026Ruspan) und gehören für das Training nach `RUSPAN/asag_benchmarks/`. Die Daten zur Standpunkterkennung erzeugt `RUSPAN/scripts_asag/data_processing/prepare_stance.py` aus SemEval-2016 Task 6. Modellgewichte sind wegen ihrer Größe nicht enthalten.

## Lizenz des Codes

`RUSPAN/` baut auf dem Code von Sun et al. auf, der unter der [MIT-Lizenz](RUSPAN/LICENSE) steht. `RUSPAN/apply_patches.py` spielt die Anpassungen an die verwendeten Bibliotheksversionen und den festen Klassifikationskopf auf ASAP-SAS in den Code ein. Die Startskripte `RUSPAN/run_*.sh` setzen sie voraus.

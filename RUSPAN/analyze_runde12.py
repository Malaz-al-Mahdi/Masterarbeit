"""Runde 12: Cluster-Bootstrap fuer zwei Vergleiche, die bisher fehlten.
(1) Llama-3.2-3B (CONDIFF-Gruppe der ersten Runde, wie in Abschnitt 5.4.5) vs. Llama-3.2-1B, ohne Kontext.
(2) Span-Alignment mit Kontext und Rubrik vs. fester Kopf mit Kontext ohne Rubrik (RQ1, Direktvergleich).
Verwendet Gruppen und Verfahren aus analyze_gutachten_f1_boot.py (5000 Ziehungen ueber Testfragen)."""
import io, os
src = io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze_gutachten_f1_boot.py"), encoding="utf-8").read()
head, rest = src.split("COMPS = []", 1)
loop = rest[rest.index("rows = []"):]
loop = loop.replace("gutachten_boot_log.txt", "runde12_boot_log.txt").replace("gutachten_boot.csv", "runde12_boot.csv").replace("gutachten_boot.txt", "runde12_boot.txt")
defs = rest[rest.index("def conf("):rest.index("rows = []")]
exec(head)
COMPS = []
for bm in SPL:
    g = groups(bm)
    COMPS.append(("R12", "3B (erste Runde) vs 1B CONDIFF ohne Kontext", bm, s3(bm, "llama3b", f"{bm}_condiff_llama3b"), g["condiff_1b"]))
    for k in ("1b", "3b"):
        COMPS.append(("R12", f"Span ctx+Rubrik vs fester Kopf ctx ohne Rubrik {k}", bm, g[f"condiff_ctx_{k}"], g[f"seqclass_ctx_norub_{k}"]))
cache = {}
exec(defs)
exec(loop)

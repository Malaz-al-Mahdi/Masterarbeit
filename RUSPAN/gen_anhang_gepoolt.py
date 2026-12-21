"""Erzeugt Anhang B (Vergleiche des gepoolten Tests) fuer EN und DE aus
results_cluster_bootstrap/runde9_gepoolt_qwk.csv (erzeugt von analyze_runde9.py).
Aufruf aus dem Ordner RUSPAN:  python gen_anhang_gepoolt.py"""
import io, os
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
T = pd.read_csv(os.path.join(BASE, "results_cluster_bootstrap", "runde9_gepoolt_qwk.csv"))
SCH = os.path.join(BASE, "..", "Schreiben")

NAME = {
    "condiff": ("CONDIFF", "CONDIFF"), "condiff_v2": ("CONDIFF (later)", "CONDIFF (später)"),
    "concat": ("CONCAT", "CONCAT"), "diff": ("DIFF", "DIFF"), "gate": ("GATE", "GATE"), "tconcat": ("t-concat", "t-concat"),
    "bidir": ("full bidir.", "volle Bidir."), "head": ("fixed head", "fester Kopf"),
    "norub": ("fixed head, no rubric", "fester Kopf, ohne Rubrik"),
    "ctx_norub": ("fixed head, ctx only", "fester Kopf, nur Kontext"),
    "head_ctx": ("fixed head, ctx", "fester Kopf, Kontext"), "condiff_ctx": ("CONDIFF, ctx", "CONDIFF, Kontext"),
    "gate_ctx": ("GATE, ctx", "GATE, Kontext"), "bidir_ctx": ("full bidir., ctx", "volle Bidir., Kontext"),
}
BB = {"1b": "1B", "3b": "3B", "7b": "7B"}
RULE = {"Effekt": ("effect", "Effekt"), "Indiz": ("indication", "Hinweis"), "---": ("---", "---")}

def lab(k, de):
    return BB[k[:2]] + " " + NAME[k[3:]][de]

def num(x, de, sign=False):
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    s = s.replace("-", "$-$").replace("+", "$+$")
    return s.replace(".", "{,}") if de else s

def pv(p, de):
    if p < 0.001:
        return "$<0{,}001$" if de else "$<0.001$"
    if p >= 0.9995:
        return "$1$"
    return num(p, de)

def build(de):
    L = ["% Erzeugt von RUSPAN/gen_anhang_gepoolt.py aus results_cluster_bootstrap/runde9_gepoolt_qwk.csv.",
         "\\chapter{" + ("Vergleiche des gepoolten Tests" if de else "Comparisons of the Pooled Test") + "}",
         "\\label{app:gepoolt}", ""]
    if de:
        L.append("Tabelle~\\ref{tab:gepoolt} führt die $183$ Vergleiche des $t$-Tests mit gepoolter Varianz aus Abschnitt~\\ref{sec:cluster-bootstrap} unter QWK auf. Die Varianz zwischen den Saaten ist je Benchmark, Split und Backbone über die Gruppen aus Anhang~\\ref{app:einzelwerte} ohne die Läufe mit der Lernrate $2 \\cdot 10^{-4}$ gepoolt. Transfer, ASAP-SAS und die Encoder sind nicht enthalten, sodass die Vergleiche $58$ Effekte der Bewertungsregel umfassen, weniger als die $100$ des Cluster-Bootstraps. Bei Vergleichen zwischen Backbones werden die Varianzen beider Backbones addiert und die kleinere Zahl der Freiheitsgrade verwendet. $p_{\\text{alle}}$ ist der Holm-korrigierte $p$-Wert mit über alle Gruppen gepoolter Varianz. $p_{\\text{stabil}}$ poolt ohne die Gruppen mit vollständiger Bidirektionalität und testet sie mit ihrer eigenen Varianz. Diese Gruppen enthalten gescheiterte Läufe und heben die gepoolte Standardabweichung von Llama-3.2-3B auf SciEntsBank auf $0{,}07$ bis $0{,}10$ QWK. Ohne sie liegen die gepoolten Standardabweichungen zwischen $0{,}013$ und $0{,}032$ QWK. Der Verlust von Llama-3.2-3B durch vollständige Bidirektionalität auf Beetle-UQ ist nur in der ersten Variante signifikant, da in der zweiten seine eigene Varianz aus drei Läufen wenige Freiheitsgrade lässt. Vor der Korrektur hat die Ausnahme bei RQ2 in der ersten Variante $p = 0{,}65$ und in der zweiten $p = 0{,}02$, und der Vorsprung von Mistral-7B vor Llama-3.2-1B ist in beiden Varianten in allen fünf Zellen signifikant. Unter Macro-$F_1$ bestehen nach der Korrektur $21$ und $22$ von $54$ Effekten. Diese Ergebnisse enthält das Repository.")
    else:
        L.append("Table~\\ref{tab:gepoolt} lists the $183$ comparisons of the $t$-test with pooled variance from Section~\\ref{sec:cluster-bootstrap} under QWK. The seed variance is pooled per benchmark, split and backbone over the groups of Appendix~\\ref{app:einzelwerte} without the runs at the learning rate $2 \\cdot 10^{-4}$. Transfer, ASAP-SAS and the encoders are not included, so the comparisons cover $58$ effects of the evaluation rule, fewer than the $100$ of the cluster bootstrap. For comparisons between backbones, the variances of both backbones are added and the smaller number of degrees of freedom is used. $p_{\\text{all}}$ is the Holm-corrected $p$-value with the variance pooled over all groups. $p_{\\text{stable}}$ pools without the groups with full bidirectionality and tests them with their own variance. These groups contain failed runs and raise the pooled standard deviation of Llama-3.2-3B on SciEntsBank to $0.07$ to $0.10$ QWK. Without them, the pooled standard deviations lie between $0.013$ and $0.032$ QWK. The loss of Llama-3.2-3B from full bidirectionality on Beetle UQ is significant only in the first variant, since in the second its own variance from three runs leaves few degrees of freedom. Before the correction, the exception to RQ2 has $p = 0.65$ in the first variant and $p = 0.02$ in the second, and the lead of Mistral-7B over Llama-3.2-1B is significant in all five cells in both variants. Under Macro-$F_1$, $21$ and $22$ of $54$ effects hold after the correction. These results are contained in the repository.")
    cap = ("Gepoolter Test unter QWK, Holm-korrigiert. $\\Delta$: erste minus zweite Bedingung." if de
           else "Pooled test under QWK, Holm-corrected. $\\Delta$: first minus second condition.")
    head = (("Vergleich", "Zelle", "$\\Delta$", "Regel", "$p_{\\text{alle}}$", "$p_{\\text{stabil}}$") if de
            else ("Comparison", "Cell", "$\\Delta$", "Rule", "$p_{\\text{all}}$", "$p_{\\text{stable}}$"))
    hl = "    " + " & ".join("\\textbf{%s}" % h for h in head) + " \\\\"
    L += ["", "{\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\renewcommand{\\arraystretch}{0.95}", "\\begin{longtable}{@{}llrlrr@{}}",
          f"  \\caption{{{cap}}}\\label{{tab:gepoolt}} \\\\", "    \\toprule", hl, "    \\midrule", "  \\endfirsthead",
          "    \\toprule", hl, "    \\midrule", "  \\endhead", "    \\bottomrule", "  \\endfoot"]
    bmn = {"beetle": "Beetle", "scientsbank": "SciEntsBank"}
    prev = None
    for _, r in T.iterrows():
        comp = f"{lab(r.a, de)} vs.\\ {lab(r.b, de)}" if not de else f"{lab(r.a, de)} gegen {lab(r.b, de)}"
        cell = f"{bmn[r.bm]}{'-' if de else ' '}{r.sp.upper()}"
        c = comp if comp != prev else ""
        prev = comp
        L.append(f"    {c} & {cell} & {num(r.d, de, True)} & {RULE[r.regel][de]} & {pv(r.holm_alle, de)} & {pv(r.holm_stabil, de)} \\\\")
    L += ["\\end{longtable}", "}", ""]
    return "\n".join(L)

for de, d in ((False, "Masterarbeit_English"), (True, "Masterarbeit_Schreiben")):
    io.open(os.path.join(SCH, d, "a03_gepoolt.tex"), "w", encoding="utf-8", newline="\n").write(build(de))
print("ok", len(T))

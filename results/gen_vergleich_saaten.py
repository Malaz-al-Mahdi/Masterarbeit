"""Erzeugt fuer EN und DE
  figures/t_vergleich_paper.tex  Macro-F1 aus Sun et al. (2026), Tabelle 2, neben den eigenen Werten
  figures/f_saaten.tex           QWK je Saat, Span-Alignment gegen festen Kopf ohne und mit Kontext
Aufruf aus dem Repo-Wurzelverzeichnis: python results/gen_vergleich_saaten.py"""
import os, io, json
M = {}
for root, dirs, files in os.walk("results"):
    if os.path.basename(root) == "predictions":
        n = os.path.basename(os.path.dirname(root))
        for f in files:
            if f.endswith("_metrics.json") and "per_question" not in f:
                M.setdefault(n, {})[f[:-13]] = json.load(io.open(os.path.join(root, f)))
s3 = lambda st: [st, st + "_seed1", st + "_seed2"]
v2 = lambda st: [st + "_seed114514_v2", st + "_seed1_v2", st + "_seed2_v2"]
b2 = lambda st: [st + "_seed114514_v2", st + "_seed1", st + "_seed2"]
tf = lambda st: [st + "_seed114514_v2", st + "_seed1_tf4576", st + "_seed2_tf4576"]
ver = lambda st: [st + "_seed114514_verified", st + "_seed1", st + "_seed2"]
B, S, A = "beetle", "scientsbank", "asap"
# (Benchmark, Backbone): (Span, Kopf, Span mit Kontext, Kopf mit Kontext), dieselben Gruppen wie in Kapitel 5
RUN = {
 (B, "1b"): (ver("beetle_condiff_llama1b"), b2("beetle_seqclass_llama1b"), s3("beetle_condiff_ctx_llama1b"), b2("beetle_seqclass_ctx_llama1b")),
 (B, "3b"): (s3("beetle_condiff_llama3b"), s3("beetle_seqclass_llama3b"), v2("beetle_condiff_ctx_llama3b"), v2("beetle_seqclass_ctx_llama3b")),
 (B, "7b"): (s3("beetle_condiff_mistral7b"), s3("beetle_seqclass_mistral7b"), None, None),
 (S, "1b"): (s3("scientsbank_condiff_llama1b"), tf("scientsbank_seqclass_llama1b"), s3("scientsbank_condiff_ctx_llama1b"), s3("scientsbank_seqclass_ctx_llama1b")),
 (S, "3b"): (v2("scientsbank_condiff_llama3b"), tf("scientsbank_seqclass_llama3b"), v2("scientsbank_condiff_ctx_llama3b"), v2("scientsbank_seqclass_ctx_llama3b")),
 (S, "7b"): (s3("scientsbank_condiff_mistral7b"), s3("scientsbank_seqclass_mistral7b"), None, None),
 (A, "1b"): (v2("asap_condiff_llama1b"), s3("asap_seqclass_llama1b"), s3("asap_condiff_ctx_llama1b"), None),
 (A, "3b"): (v2("asap_condiff_llama3b"), s3("asap_seqclass_llama3b"), None, None),
 (A, "7b"): (s3("asap_condiff_mistral7b"), None, None, None),
}
def vals(bm, bb, i, sp, m):
    r = RUN[bm, bb][i]
    return None if r is None else [M[x]["test_" + sp][m] for x in r]
NAME = {"1b": "Llama-3.2-1B", "3b": "Llama-3.2-3B", "7b": "Mistral-7B"}
BN = {A: "ASAP-SAS", B: "Beetle", S: "SciEntsBank"}

# ------------------------------------------------------------------ Tabelle
# Sun et al. (2026), Tabelle 2: (CONDIFF, Seq. Class.) in Prozent
PAPER = {(A, "ua"): {"1b": (77.8, None), "3b": (80.7, None), "7b": (80.3, None)},
         (B, "uq"): {"1b": (61.9, 66.2), "3b": (68.0, 66.0), "7b": (68.0, 67.0)},
         (S, "uq"): {"1b": (64.2, 66.0), "3b": (72.5, 70.8), "7b": (75.9, 66.0)},
         (S, "ud"): {"1b": (68.0, 61.8), "3b": (71.8, 67.8), "7b": (71.4, 67.6)}}
def r3(x): return f"{int(abs(x) * 1000 + 0.5 + 1e-9) / 1000:.3f}"
def table(de):
    dec = (lambda s: s.replace(".", "{,}")) if de else (lambda s: s)
    c = lambda x: "---" if x is None else "$" + dec(r3(x)) + "$"
    d = lambda x: "---" if x is None else "$" + ("-" if x < 0 else "+") + dec(r3(x)) + "$"
    sp_ = (lambda b, s: f"{BN[b]}-{s.upper()}") if de else (lambda b, s: f"{BN[b]} {s.upper()}")
    L = [r"% Erzeugt von results/gen_vergleich_saaten.py. Paper-Werte: Sun et al. (2026), Tabelle 2.",
         r"\begin{table}[htbp]", r"  \centering", r"  \small", r"  \setlength{\tabcolsep}{3.5pt}",
         (r"  \caption[Vergleich mit den veröffentlichten RUSPAN-Werten]{Macro-$F_1$ von Span-Alignment (CONDIFF) und festem Kopf im Vergleich mit \textcite{sun2026rubric}. Dort Einzelläufe mit Aufgabenkontext, hier Mittelwerte über drei Saaten. \enquote{---}: nicht berichtet oder nicht trainiert.}" if de else
          r"  \caption[Comparison with the published RUSPAN values]{Macro-$F_1$ of span alignment (CONDIFF) and the fixed head compared with \textcite{sun2026rubric}. There, single runs with task context, here means over three seeds. \enquote{---}: not reported or not trained.}"),
         r"  \label{tab:vergleich-paper}", r"  \begin{tabular}{@{}llccrccrccr@{}}", r"    \toprule",
         (r"    & & \multicolumn{3}{c}{\textbf{Sun et al.}} & \multicolumn{3}{c}{\textbf{Hier, mit Kontext}} & \multicolumn{3}{c}{\textbf{Hier, ohne Kontext}} \\" if de else
          r"    & & \multicolumn{3}{c}{\textbf{Sun et al.}} & \multicolumn{3}{c}{\textbf{Here, with context}} & \multicolumn{3}{c}{\textbf{Here, without context}} \\"),
         r"    \cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}",
         r"    \textbf{Backbone} & \textbf{Split} & " + " & ".join([r"Span & " + ("Kopf" if de else "Head") + r" & $\Delta$"] * 3) + r" \\", r"    \midrule"]
    out = []
    for i, bb in enumerate(("1b", "3b", "7b")):
        if i: L.append(r"    \addlinespace")
        for j, (bm, sp) in enumerate(((A, "ua"), (B, "uq"), (S, "uq"), (S, "ud"))):
            row = []; p = PAPER[bm, sp][bb]; p = tuple(None if x is None else x / 100 for x in p)
            for a, b in (p, tuple((lambda v: None if v is None else sum(v) / 3)(vals(bm, bb, k, sp, "f1")) for k in (2, 3)), tuple((lambda v: None if v is None else sum(v) / 3)(vals(bm, bb, k, sp, "f1")) for k in (0, 1))):
                row += [c(a), c(b), d(None if a is None or b is None else a - b)]
            out.append((bb, bm, sp, row))
            L.append(f"    {NAME[bb] if j == 0 else ' ' * 12} & {sp_(bm, sp)} & " + " & ".join(row) + r" \\")
    L += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"

# ------------------------------------------------------------------ Grafik
Y0, YS, H = 0.40, 9.0, 4.05   # QWK 0.40 bis 0.85
y = lambda q: (q - Y0) * YS
def panel(de, i0, cells, title, ox, oy, w):
    """cells: Liste von (Backbone, [(bm, sp), ...]); i0: 0 ohne, 2 mit Kontext"""
    o = [f"    \\begin{{scope}}[yshift={oy}cm]"]
    end = ox
    n = sum(len(c) for _, c in cells); gap = 0.35
    step = (w - gap * (len(cells) - 1)) / n
    for t in (0.4, 0.5, 0.6, 0.7, 0.8):
        o.append(f"    \\draw[black!15, line width=0.3pt] (0,{y(t):.3f}) -- ({w:.3f},{y(t):.3f});")
        o.append(f"    \\node[font=\\tiny, text=black!60, anchor=east] at (-0.06,{y(t):.3f}) {{{('0{,}%d' if de else '0.%d') % round(t * 10)}}};")
    o.append(f"    \\draw[black!55, semithick] (0,0) -- (0,{H:.3f});")
    o.append(f"    \\node[lbl, rotate=90, anchor=south] at (-0.55,{H / 2:.3f}) {{QWK}};")
    o.append(f"    \\node[grouplbl, anchor=south west] at (0,{H + 0.05:.3f}) {{{title}}};")
    x = 0.0
    for bb, cs in cells:
        x0 = x
        for bm, sp in cs:
            cx = x + step / 2
            for k, col, sh, dx in ((0, "figblue", "c", -0.17), (1, "figorange", "d", 0.17)):
                v = vals(bm, bb, i0 + k, sp, "qwk"); m = sum(v) / 3; px = cx + dx
                assert Y0 <= min(v) and max(v) <= Y0 + H / YS, (bm, bb, sp, v)
                o.append(f"    \\draw[{col}, line width=0.9pt] ({px - 0.13:.3f},{y(m):.3f}) -- ({px + 0.13:.3f},{y(m):.3f});")
                for q in v:
                    if sh == "c": o.append(f"    \\filldraw[fill={col}!80, draw={col}, line width=0.2pt] ({px:.3f},{y(q):.3f}) circle[radius=0.055];")
                    else: o.append(f"    \\node[diamond, draw={col}, fill=white, line width=0.6pt, inner sep=0pt, minimum size=0.17cm] at ({px:.3f},{y(q):.3f}) {{}};")
            o.append(f"    \\node[lblsmall, anchor=north] at ({cx:.3f},-0.06) {{{ {A: 'ASAP', B: 'Beetle', S: 'SEB'}[bm]}\\\\{sp.upper()}}};")
            x += step
        o.append(f"    \\draw[black!55, semithick] ({x0:.3f},0) -- ({x:.3f},0);")
        o.append(f"    \\node[lbl, anchor=north] at ({(x0 + x) / 2:.3f},-0.62) {{{NAME[bb]}}};")
        x += gap
    o.append("    \\end{scope}")
    return o
def figure(de):
    five = [(B, "ua"), (B, "uq"), (S, "ua"), (S, "uq"), (S, "ud")]
    L = ["% Erzeugt von results/gen_vergleich_saaten.py aus den Metrikdateien in results/.", r"\begin{figure}[htbp]", r"  \centering", r"  \begin{tikzpicture}[x=1cm, y=1cm]"]
    L += panel(de, 0, [("1b", five + [(A, "ua")]), ("3b", five + [(A, "ua")]), ("7b", five)], "(a) Ohne Aufgabenkontext" if de else "(a) Without task context", 0, 0, 13.6)
    L += panel(de, 2, [("1b", five), ("3b", five)], "(b) Mit Aufgabenkontext" if de else "(b) With task context", 0, -6.0, 8.6)
    L += [r"    \begin{scope}[xshift=9.4cm, yshift=-4.2cm]",
          r"      \filldraw[fill=figblue!80, draw=figblue, line width=0.2pt] (0,0) circle[radius=0.055];",
          r"      \node[lbl, anchor=west] at (0.25,0) {Span-Alignment (CONDIFF)};" if de else r"      \node[lbl, anchor=west] at (0.25,0) {Span alignment (CONDIFF)};",
          r"      \node[diamond, draw=figorange, fill=white, line width=0.6pt, inner sep=0pt, minimum size=0.17cm] at (0,-0.45) {};",
          r"      \node[lbl, anchor=west] at (0.25,-0.45) {" + ("Fester Kopf" if de else "Fixed head") + "};",
          r"      \draw[black!70, line width=0.9pt] (-0.13,-0.90) -- (0.13,-0.90);",
          r"      \node[lbl, anchor=west] at (0.25,-0.90) {" + ("Mittelwert über drei Saaten" if de else "Mean over three seeds") + "};",
          r"    \end{scope}", r"  \end{tikzpicture}",
          (r"  \caption[Einzelwerte je Saat: Span-Alignment und fester Kopf]{QWK je Saat für Span-Alignment und festen Kopf, beide mit Rubriktexten. Jeder Punkt ist ein Trainingslauf. SEB: SciEntsBank. Läufe wie in den Tabellen~\ref{tab:rq1}, \ref{tab:rq1-asap} und~\ref{tab:rq1-kontext}.}" if de else
           r"  \caption[Single values per seed: span alignment and fixed head]{QWK per seed for span alignment and the fixed head, both with rubric texts. Each point is one training run. SEB: SciEntsBank. Runs as in Tables~\ref{tab:rq1}, \ref{tab:rq1-asap} and~\ref{tab:rq1-kontext}.}"),
          r"  \label{fig:saaten}", r"\end{figure}"]
    return "\n".join(L) + "\n"
for v, de in (("Masterarbeit_English", False), ("Masterarbeit_Schreiben", True)):
    for f, t in (("t_vergleich_paper", table(de)), ("f_saaten", figure(de))):
        io.open(f"Schreiben/{v}/figures/{f}.tex", "w", encoding="utf-8", newline="\n").write(t)
if __name__ == "__main__":
    print(table(False))
    for (bm, bb), r in RUN.items():
        for i, x in enumerate(r):
            if x: print(bm, bb, ("span", "kopf", "span+ctx", "kopf+ctx")[i], [f"{sum(M[q]['test_' + sp]['qwk'] for q in x) / 3:.3f}" for sp in ("ua", "uq", "ud") if "test_" + sp in M[x[0]]])

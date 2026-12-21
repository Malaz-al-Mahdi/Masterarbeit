"""Erzeugt den Anhang mit den Einzelwerten je Saat (QWK) fuer EN und DE.
Aufruf aus dem Repo-Wurzelverzeichnis: python results/gen_anhang_einzelwerte.py"""
import os, io, json, re
R = "results"
BASE = "Schreiben/"
M = {}
for root, dirs, files in os.walk(R):
    if os.path.basename(root) == "predictions":
        n = os.path.basename(os.path.dirname(root))
        for f in os.listdir(root):
            if f.endswith("_metrics.json") and "per_question" not in f:
                d = json.load(io.open(os.path.join(root, f)))
                M.setdefault(n, {})[f[:-13]] = d

def s3(st): return [st, st + "_seed1", st + "_seed2"]
def v2(st): return [st + "_seed114514_v2", st + "_seed1_v2", st + "_seed2_v2"]
def b2(st): return [st + "_seed114514_v2", st + "_seed1", st + "_seed2"]
def tf(st, base="_seed114514_v2"): return [st + base, st + "_seed1_tf4576", st + "_seed2_tf4576"]

def G(var, m, kind="s3", bms=("beetle", "scientsbank")):
    out = {}
    for b in bms:
        st = f"{b}_{var}_{m}"
        k = kind[b] if isinstance(kind, dict) else kind
        if k == "s3": out[b] = s3(st)
        elif k == "v2": out[b] = v2(st)
        elif k == "b2": out[b] = b2(st)
        elif k == "tf": out[b] = tf(st)
        elif k == "tfn": out[b] = [st + "_tf4576", st + "_seed1_tf4576", st + "_seed2_tf4576"]
        elif k == "ver": out[b] = [st + "_seed114514_verified", st + "_seed1", st + "_seed2"]
        elif k is None: pass
    return out

# (EN, DE, Gruppen)
L1 = [
 ("CONDIFF", "CONDIFF", G("condiff", "llama1b", {"beetle": "ver", "scientsbank": "s3"})),
 ("CONCAT", "CONCAT", G("concat", "llama1b")),
 ("DIFF", "DIFF", G("diff", "llama1b")),
 ("GATE", "GATE", G("gate", "llama1b")),
 ("t-concat", "t-concat", G("tconcat", "llama1b", {"beetle": "b2", "scientsbank": "s3"})),
 ("Full bidirectionality", "Volle Bidirektionalität", G("bidirfull", "llama1b")),
 ("CONDIFF, $2 \\cdot 10^{-4}$", "CONDIFF, $2 \\cdot 10^{-4}$", G("condiff", "llama1b_lr2e4")),
 ("Fixed head", "Fester Kopf", G("seqclass", "llama1b", {"beetle": "b2", "scientsbank": "tf"})),
 ("Fixed head, no rubric", "Fester Kopf, ohne Rubrik", G("seqclass_norub", "llama1b", {"beetle": "b2", "scientsbank": "tf"})),
 ("CONDIFF, ctx", "CONDIFF, Kontext", G("condiff_ctx", "llama1b")),
 ("GATE, ctx", "GATE, Kontext", G("gate_ctx", "llama1b")),
 ("Full bidir., ctx", "Volle Bidir., Kontext", G("bidirfull_ctx", "llama1b")),
 ("Fixed head, ctx", "Fester Kopf, Kontext", G("seqclass_ctx", "llama1b", {"beetle": "b2", "scientsbank": "s3"})),
 ("Fixed head, ctx, no rubric", "Fester Kopf, Kontext, ohne Rubrik", G("seqclass_ctx_norub", "llama1b")),
]
L3 = [
 ("CONDIFF (first round)", "CONDIFF (erste Runde)", G("condiff", "llama3b")),
 ("CONDIFF (later)", "CONDIFF (später)", G("condiff", "llama3b", "v2")),
 ("CONCAT", "CONCAT", G("concat", "llama3b")),
 ("DIFF", "DIFF", G("diff", "llama3b")),
 ("GATE", "GATE", G("gate", "llama3b")),
 ("t-concat", "t-concat", G("tconcat", "llama3b", "tf")),
 ("Full bidirectionality", "Volle Bidirektionalität", G("bidirfull", "llama3b", "tf")),
 ("CONDIFF, $2 \\cdot 10^{-4}$", "CONDIFF, $2 \\cdot 10^{-4}$", G("condiff", "llama3b_lr2e4")),
 ("Fixed head", "Fester Kopf", G("seqclass", "llama3b", {"beetle": "s3", "scientsbank": "tf"})),
 ("Fixed head, no rubric", "Fester Kopf, ohne Rubrik", G("seqclass_norub", "llama3b", {"beetle": "s3", "scientsbank": "tfn"})),
 ("CONDIFF, ctx", "CONDIFF, Kontext", G("condiff_ctx", "llama3b", "v2")),
 ("GATE, ctx", "GATE, Kontext", G("gate_ctx", "llama3b")),
 ("Full bidir., ctx", "Volle Bidir., Kontext", G("bidirfull_ctx", "llama3b")),
 ("Fixed head, ctx", "Fester Kopf, Kontext", G("seqclass_ctx", "llama3b", "v2")),
 ("Fixed head, ctx, no rubric", "Fester Kopf, Kontext, ohne Rubrik", G("seqclass_ctx_norub", "llama3b", "v2")),
]
L7 = [
 ("CONDIFF", "CONDIFF", G("condiff", "mistral7b")),
 ("CONCAT", "CONCAT", G("concat", "mistral7b")),
 ("GATE", "GATE", G("gate", "mistral7b")),
 ("Full bidirectionality", "Volle Bidirektionalität", G("bidirfull", "mistral7b")),
 ("Fixed head", "Fester Kopf", G("seqclass", "mistral7b")),
 ("Fixed head, no rubric", "Fester Kopf, ohne Rubrik", G("seqclass_norub", "mistral7b", {"beetle": None, "scientsbank": "s3"})),
]
ENC = [
 ("RoBERTa-base", "RoBERTa-base", {"beetle": b2("beetle_condiff_roberta_batch16_lr1e5"), "scientsbank": b2("scientsbank_condiff_roberta_batch16_lr1e5")}),
 ("BERT-base", "BERT-base", {"beetle": b2("beetle_condiff_bert_batch16_lr1e5"), "scientsbank": s3("scientsbank_condiff_bert_batch16_lr5e5")}),
]
XS = [
 ("Llama-3.2-1B, CONDIFF", "Llama-3.2-1B, CONDIFF", {"beetle": [f"beetle_condiff_llama1b_seed{i}" for i in range(3, 8)]}),
]
for m, mk in (("llama1b", "Llama-3.2-1B"), ("llama3b", "Llama-3.2-3B")):
    for var, en, dl in (("condiff_ctx", "CONDIFF, ctx", "CONDIFF, Kontext"), ("gate_ctx", "GATE, ctx", "GATE, Kontext"),
                        ("bidirfull_ctx", "Full bidir., ctx", "Volle Bidir., Kontext"), ("seqclass_ctx", "Fixed head, ctx", "Fester Kopf, Kontext")):
        XS.append((f"{mk}, {en}", f"{mk}, {dl}", {b: [f"{b}_{var}_{m}_seed{i}" for i in (3, 4)] for b in ("beetle", "scientsbank")}))
# ASAP-SAS: fester Kopf mit Maske und CONDIFF-Referenz derselben Maschine (Tabelle tab:rq1-asap)
ASAP = []
for m, mk in (("llama1b", "Llama-3.2-1B"), ("llama3b", "Llama-3.2-3B")):
    ASAP.append((f"{mk}, ASAP-SAS UA, CONDIFF", f"{mk}, ASAP-SAS-UA, CONDIFF", v2(f"asap_condiff_{m}")))
    ASAP.append((f"{mk}, ASAP-SAS UA, fixed head with mask", f"{mk}, ASAP-SAS-UA, fester Kopf mit Maske", s3(f"asap_seqclass_{m}")))
COLS = [("beetle", "test_ua"), ("beetle", "test_uq"), ("scientsbank", "test_ua"), ("scientsbank", "test_uq"), ("scientsbank", "test_ud")]

def fmt(x, de):
    s = f"{x:.3f}"
    if s == "-0.000": s = "0.000"
    if s.startswith("-"): s = "$-$" + s[1:]
    return s.replace(".", "{,}") if de else s

check = []
def rows(block, de, met="qwk"):
    out = []
    for en, dl, g in block:
        cells = []
        for b, sp in COLS:
            if b not in g: cells.append("---"); continue
            v = [M[n][sp][met] for n in g[b]]
            cells.append("\\enspace ".join(fmt(x, de) for x in v))
            if not de and met == "qwk" and block is not XS:
                mean, rng = sum(v) / 3, max(v) - min(v)
                check.append((en, b, sp, f"{mean:.3f} ({rng:.3f})"))
        out.append(f"    {dl if de else en} & " + " & ".join(cells) + " \\\\")
    return out

def head(de):
    if de:
        return ["    \\toprule",
                "    & \\multicolumn{2}{c}{\\textbf{Beetle}} & \\multicolumn{3}{c}{\\textbf{SciEntsBank}} \\\\",
                "    \\cmidrule(lr){2-3}\\cmidrule(lr){4-6}",
                "    \\textbf{Bedingung} & \\textbf{UA} & \\textbf{UQ} & \\textbf{UA} & \\textbf{UQ} & \\textbf{UD} \\\\",
                "    \\midrule"]
    return ["    \\toprule",
            "    & \\multicolumn{2}{c}{\\textbf{Beetle}} & \\multicolumn{3}{c}{\\textbf{SciEntsBank}} \\\\",
            "    \\cmidrule(lr){2-3}\\cmidrule(lr){4-6}",
            "    \\textbf{Condition} & \\textbf{UA} & \\textbf{UQ} & \\textbf{UA} & \\textbf{UQ} & \\textbf{UD} \\\\",
            "    \\midrule"]

def sub(t): return [f"    \\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{t}}}}} \\\\"]

def build(de):
    T = []
    T.append("% Erzeugt von results/gen_anhang_einzelwerte.py aus den Metrikdateien in results/ (Stand 21.12.2026).")
    if de:
        T += ["\\chapter{Einzelwerte je Saat}", "\\label{app:einzelwerte}", "",
              "Die Tabellen~\\ref{tab:einzel-1} und~\\ref{tab:einzel-2} listen den QWK jedes Laufs der Gruppen mit drei Saaten auf Beetle und SciEntsBank, auf denen die Vergleiche von Kapitel~\\ref{chap:experimente} beruhen, in der Reihenfolge der Saaten $114\\,514$, $1$ und $2$. Nicht aufgeführt sind die Transferläufe, die Lernratenvariation der Encoder, die Standpunkterkennung und die übrigen Gruppen auf ASAP-SAS. Die Tabellen~\\ref{tab:einzel-3} und~\\ref{tab:einzel-4} geben für dieselben Läufe Macro-$F_1$ an, Tabelle~\\ref{tab:einzel-5} die zusätzlichen Saaten $3$ bis $7$, Tabelle~\\ref{tab:einzel-6} die Läufe auf ASAP-SAS mit festem Kopf, ihre CONDIFF-Referenz und die Läufe des Permutationstests (Abschnitt~\\ref{sec:rubrik-permutation}). Kontext bezeichnet Frage und Musterlösung in der Eingabe. Bei Llama-3.2-3B sind für CONDIFF beide Fassungen aufgeführt (Abschnitt~\\ref{sec:trainingskonfiguration}). Accuracy und alle übrigen Läufe enthält die Übersicht im Repository (Kapitel~\\ref{chap:experimente}).", ""]
    else:
        T += ["\\chapter{Single Values per Seed}", "\\label{app:einzelwerte}", "",
              "Tables~\\ref{tab:einzel-1} and~\\ref{tab:einzel-2} list the QWK of every run of the groups with three seeds on Beetle and SciEntsBank on which the comparisons of Chapter~\\ref{chap:experimente} rest, in the order of the seeds $114\\,514$, $1$ and $2$. Not listed are the transfer runs, the learning-rate variation of the encoders, stance detection and the remaining groups on ASAP-SAS. Tables~\\ref{tab:einzel-3} and~\\ref{tab:einzel-4} give Macro-$F_1$ for the same runs, Table~\\ref{tab:einzel-5} the additional seeds $3$ to $7$, Table~\\ref{tab:einzel-6} the runs on ASAP-SAS with the fixed head, their CONDIFF reference and the runs of the permutation test (Section~\\ref{sec:rubrik-permutation}). Ctx denotes question and reference answer in the input. For CONDIFF with Llama-3.2-3B, both versions are listed (Section~\\ref{sec:trainingskonfiguration}). Accuracy and all other runs are contained in the overview in the repository (Chapter~\\ref{chap:experimente}).", ""]
    # Tabelle 1: Llama-3.2-1B, Mistral-7B, Encoder
    cap1 = ("QWK je Saat ($114\\,514$, $1$, $2$): Llama-3.2-1B, Mistral-7B und Encoder. \\enquote{---}: nicht trainiert."
            if de else "QWK per seed ($114\\,514$, $1$, $2$): Llama-3.2-1B, Mistral-7B and encoders. \\enquote{---}: not trained.")
    cap2 = ("QWK je Saat ($114\\,514$, $1$, $2$): Llama-3.2-3B."
            if de else "QWK per seed ($114\\,514$, $1$, $2$): Llama-3.2-3B.")
    encl = ("Encoder (Beetle $1\\cdot10^{-5}$, SciEntsBank RoBERTa $1\\cdot10^{-5}$, BERT $5\\cdot10^{-5}$)" if de else "Encoders (Beetle $1\\cdot10^{-5}$, SciEntsBank RoBERTa $1\\cdot10^{-5}$, BERT $5\\cdot10^{-5}$)")
    cap3, cap4 = (c.replace("QWK je Saat", "Macro-$F_1$ je Saat").replace("QWK per seed", "Macro-$F_1$ per seed") for c in (cap1, cap2))
    cap5 = ("Zusätzliche Saaten: QWK und Macro-$F_1$ je Lauf, Saaten $3$ bis $7$ beziehungsweise $3$ und $4$. Llama-3.2-3B mit Kontext auf der Maschine der späteren Gruppen."
            if de else "Additional seeds: QWK and Macro-$F_1$ per run, seeds $3$ to $7$ or $3$ and $4$. Llama-3.2-3B with context on the machine of the later groups.")
    tabs = ((cap1, [("Llama-3.2-1B", L1, "qwk"), ("Mistral-7B", L7, "qwk"), (encl, ENC, "qwk")]),
            (cap2, [("Llama-3.2-3B", L3, "qwk")]),
            (cap3, [("Llama-3.2-1B", L1, "f1"), ("Mistral-7B", L7, "f1"), (encl, ENC, "f1")]),
            (cap4, [("Llama-3.2-3B", L3, "f1")]),
            (cap5, [("QWK", XS, "qwk"), ("Macro-$F_1$", XS, "f1")]))
    for i, (cap, blocks) in enumerate(tabs, 1):
        T += ["\\begin{sidewaystable}", "  \\centering", f"  \\caption{{{cap}}}", f"  \\label{{tab:einzel-{i}}}",
              "  \\footnotesize", "  \\setlength{\\tabcolsep}{6pt}", "  \\begin{tabular}{@{}lccccc@{}}"]
        T += head(de)
        for j, (t, bl, met) in enumerate(blocks):
            if j: T.append("    \\addlinespace")
            T += sub(t) + rows(bl, de, met)
        T += ["    \\bottomrule", "  \\end{tabular}", "\\end{sidewaystable}", ""]
    capA = ("QWK und Macro-$F_1$ je Saat ($114\\,514$, $1$, $2$): fester Kopf mit Maske und CONDIFF-Referenz derselben Maschine auf ASAP-SAS (Tabelle~\\ref{tab:rq1-asap}) sowie die Modelle des Permutationstests mit ursprünglicher Eingabe (Tabelle~\\ref{tab:permutation})."
            if de else "QWK and Macro-$F_1$ per seed ($114\\,514$, $1$, $2$): fixed head with mask and CONDIFF reference from the same machine on ASAP-SAS (Table~\\ref{tab:rq1-asap}) and the models of the permutation test with the original input (Table~\\ref{tab:permutation}).")
    T += ["\\begin{table}[htbp]", "  \\centering", f"  \\caption{{{capA}}}", "  \\label{tab:einzel-6}",
          "  \\small", "  \\begin{tabular}{@{}lcc@{}}", "    \\toprule",
          ("    \\textbf{Bedingung} & \\textbf{QWK} & \\textbf{Macro-$F_1$} \\\\" if de else "    \\textbf{Condition} & \\textbf{QWK} & \\textbf{Macro-$F_1$} \\\\"),
          "    \\midrule"]
    rowsA = [(en, dl, g, "test_ua") for en, dl, g in ASAP]
    for b, bn in (("beetle", "Beetle"), ("scientsbank", "SciEntsBank")):
        for sp in (("ua", "uq") if b == "beetle" else ("ua", "uq", "ud")):
            rowsA.append((f"{bn} {sp.upper()}", f"{bn}-{sp.upper()}",
                          v2(f"{b}_condiff_llama1b"), f"test_{sp}"))
    for i, (en, dl, g, spl) in enumerate(rowsA):
        if i in (2, 4): T.append("    \\addlinespace")
        if i == 4: T.append(sub("Llama-3.2-1B, CONDIFF, Permutationstest (ursprüngliche Eingabe)" if de else "Llama-3.2-1B, CONDIFF, permutation test (original input)")[0].replace("{6}", "{3}"))
        cells = []
        for met in ("qwk", "f1"):
            v = [M[n][spl][met] for n in g]
            cells.append("\\enspace ".join(fmt(x, de) for x in v))
            if not de and spl == "test_ua" and "asap" in g[0]:
                check.append((en, "asap", met, f"{sum(v) / 3:.3f} ({max(v) - min(v):.3f})"))
        T.append(f"    {dl if de else en} & " + " & ".join(cells) + " \\\\")
    T += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    return "\n".join(T) + "\n"

en = build(False); de = build(True)
io.open(BASE + "Masterarbeit_English/a02_einzelwerte.tex", "w", encoding="utf-8", newline="\n").write(en)
io.open(BASE + "Masterarbeit_Schreiben/a02_einzelwerte.tex", "w", encoding="utf-8", newline="\n").write(de)
# Abgleich mit Kapitel 5 (EN)
k5 = io.open(BASE + "Masterarbeit_English/05_experimente.tex", encoding="utf-8").read() + io.open(BASE + "Masterarbeit_English/04_methodik.tex", encoding="utf-8").read()
k5 = re.sub(r"\\textbf\{([^}]*)\}", r"\1", k5).replace("$-$", "-").replace("$-", "-").replace("$", "")
miss = [c for c in check if c[3] not in k5]
print("Zellen", len(check), "nicht in Kap. 5 gefunden:", len(miss))
for c in miss: print("  ", c)

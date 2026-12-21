"""Zusatzanalysen ohne neues Training: Herkunft und Sprache der Rubriktexte.

1. Beetle UQ: Vier der neun Fragen (FF.Q3, FF.Q18, PC.Q11, SC.Q1) tragen deutsche
   Rubriktexte. Urteile mit allen neun und nur mit den fuenf englischen Fragen.
2. Rubrikstufen der UQ-/UD-Fragen gegen die Stufen, die in ihren Testantworten vorkommen.

Aufruf aus dem Ordner RUSPAN:  python analyze_runde14.py
"""
import io, os, csv, glob, json
SRC = io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze_runde9.py"), encoding="utf-8").read()
part3 = SRC[SRC.index("# ---------------------------------------------------------------- 3. Gepoolte Varianz"):SRC.index("def holm(p)")]
head = SRC[SRC.index("import io, json, os"):SRC.index("def preds(")].replace("runde9.txt", "runde14.txt")
exec(head + part3)
from sklearn.metrics import cohen_kappa_score, f1_score
P = {os.path.basename(os.path.dirname(p)): p for p in glob.glob(os.path.join(R, "**", "predictions"), recursive=True) if os.sep + "zip" + os.sep not in p}
DE = {"FF.Q3", "FF.Q18", "PC.Q11", "SC.Q1"}
C = {}
def met(run, part):
    if (run, part) not in C:
        rows = list(csv.DictReader(io.open(os.path.join(P[run], "test_uq_predictions.csv"), encoding="utf-8")))
        s = [r for r in rows if part == "alle" or (r["question_id"] in DE) == (part == "de")]
        y = [int(float(r["labels"])) for r in s]; q = [int(float(r["pred_id"])) for r in s]
        C[run, part] = (cohen_kappa_score(y, q, weights="quadratic"), f1_score(y, q, average="macro"), len(s))
    return C[run, part]
def verdict(a, b):
    d = a.mean() - b.mean(); w = max(np.ptp(a), np.ptp(b))
    return d, w, "Effekt" if abs(d) > w else ("Indiz" if a.max() < b.min() or b.max() < a.min() else "---")
say("Gruppen: " + " ".join(k for k in g if "beetle" in g[k]))
r0 = g["1b_condiff"]["beetle"][0]
say(f"Kontrolle {r0}: gerechnet {met(r0,'alle')[0]:.4f}, Metrikdatei {M[r0]['test_uq']['qwk']:.4f}; n alle/en/de {met(r0,'alle')[2]}/{met(r0,'en')[2]}/{met(r0,'de')[2]}")
PAIRS = [("Rubrik ohne Kontext (fester Kopf)", "head", "norub"), ("Kontext bei vorhandener Rubrik (fester Kopf)", "head_ctx", "head"), ("Kontext ohne Rubrik (fester Kopf)", "ctx_norub", "norub"), ("Rubrik zusaetzlich zum Kontext (fester Kopf)", "head_ctx", "ctx_norub"),
         ("Kontext allein gegen Rubrik allein", "ctx_norub", "head"), ("Kontext bei CONDIFF", "condiff_ctx", "condiff"),
         ("Span gegen festen Kopf", "condiff", "head"), ("Span gegen festen Kopf, Kontext", "condiff_ctx", "head_ctx"),
         ("Span+Kontext gegen Kontext allein", "condiff_ctx", "ctx_norub"),
         ("CONCAT gegen CONDIFF", "concat", "condiff"), ("DIFF gegen CONDIFF", "diff", "condiff"), ("GATE gegen CONDIFF", "gate", "condiff"),
         ("t-concat gegen CONDIFF", "tconcat", "condiff"), ("Bidirektional gegen kausal", "bidir", "condiff")]
say("\n=== 1. Beetle UQ, alle neun Fragen | fuenf mit englischen | vier mit deutschen Rubriktexten")
for i, m in enumerate(("QWK", "Macro-F1")):
    n = ch = 0
    for t, a, b in PAIRS:
        for bb in ("1b", "3b", "7b"):
            ka, kb = f"{bb}_{a}", f"{bb}_{b}"
            if ka not in g or kb not in g or "beetle" not in g[ka] or "beetle" not in g[kb]: continue
            v = [verdict(np.array([met(r, p)[i] for r in g[ka]["beetle"]]), np.array([met(r, p)[i] for r in g[kb]["beetle"]])) for p in ("alle", "en", "de")]
            n += 1; ch += v[0][2] != v[1][2]
            say(f"{m:8s} {bb} {t:45s} " + " | ".join(f"{d:+.3f} (w {w:.3f}) {u:6s}" for d, w, u in v) + ("  ANDERS" if v[0][2] != v[1][2] else ""))
    say(f"{m}: {ch} von {n} Urteilen anders ohne die deutschen Fragen")
say("\n=== 2. Rubrikstufen gegen Stufen der Testantworten")
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "asag_benchmarks")
N = {"incorrect": "0", "partially_correct": "1", "correct": "2"}
for bm, sps in (("beetle", ["uq"]), ("scientsbank", ["uq", "ud"])):
    meta = json.load(io.open(os.path.join(B, bm, "question_meta.json"), encoding="utf-8"))
    for sp in sps:
        L = {}
        for x in csv.DictReader(io.open(os.path.join(B, bm, f"test_{sp}.csv"), encoding="utf-8")): L.setdefault(x["question_id"], set()).add(N.get(x["level"], x["level"]))
        ok = sum(set(meta[q]["rubrics"]) == L[q] for q in L); two = [q for q in L if len(meta[q]["rubrics"]) == 2]
        say(f"{bm} {sp}: {ok} von {len(L)} Fragen mit genau denselben Stufen, zweistufig {two}")

"""Zusatzanalysen ohne neues Training (Runde 13).

1. Wiederholte CONDIFF-Laeufe mit Llama-3.2-1B (21.12.) gegen die erste Runde:
   Bitgleichheit, Abweichungen und Urteile mit der neuen statt der alten Referenz.
2. 95-%-Intervalle der Mittelwertdifferenzen mit der gepoolten Seed-Varianz
   (Variante ohne instabile Gruppen) fuer die zentralen Nullbefunde.
3. Einfaktorielle Varianzanalyse je Zelle ueber die Fusionsvarianten.

Aufruf aus dem Ordner RUSPAN:  python analyze_runde13.py
"""
import io, os
SRC = io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze_runde9.py"), encoding="utf-8").read()
part3 = SRC[SRC.index("# ---------------------------------------------------------------- 3. Gepoolte Varianz"):SRC.index("def holm(p)")]
head = SRC[SRC.index("import io, json, os"):SRC.index("def preds(")].replace("runde9.txt", "runde13.txt")
exec(head + part3)

CELLS = [("beetle", "ua"), ("beetle", "uq"), ("scientsbank", "ua"), ("scientsbank", "uq"), ("scientsbank", "ud")]
def vals(runs, sp, m): return np.array([M[r]["test_" + sp][m] for r in runs])
def verdict(a, b):
    d = a.mean() - b.mean(); w = max(np.ptp(a), np.ptp(b))
    return d, w, "Effekt" if abs(d) > w else ("Indiz" if a.max() < b.min() or b.max() < a.min() else "---")

say("\n=== 1. CONDIFF 1B: erste Runde gegen Wiederholung vom 21.12.")
import filecmp, glob
P = {os.path.basename(os.path.dirname(p)): p for p in glob.glob(os.path.join(R, "**", "predictions"), recursive=True) if os.sep + "zip" + os.sep not in p}
dev = []
new = {bm: v2(f"{bm}_condiff_llama1b") for bm in ("asap", "beetle", "scientsbank")}
old = {"asap": s3("asap_condiff_llama1b"), **g["1b_condiff"]}
for bm in new:
    for a, b in zip(old[bm], new[bm]):
        for sp in {"asap": ["ua"], "beetle": ["ua", "uq"], "scientsbank": ["ua", "uq", "ud"]}[bm]:
            same = filecmp.cmp(os.path.join(P[a], f"test_{sp}_predictions.csv"), os.path.join(P[b], f"test_{sp}_predictions.csv"), shallow=False)
            d = M[b]["test_" + sp]["qwk"] - M[a]["test_" + sp]["qwk"]; dev.append(abs(d))
            say(f"{a} -> {b} {sp}: {d:+.4f} gleich={same}")
say(f"n={len(dev)} Median {np.median(dev):.4f} Max {max(dev):.4f}")
for m in ("qwk", "f1"):
    say(f"\nUrteile {m}: Vergleichsgruppe gegen CONDIFF erste Runde | gegen Wiederholung")
    for k in ("1b_head", "1b_concat", "1b_diff", "1b_gate", "1b_tconcat", "1b_bidir", "1b_condiff_ctx", "7b_condiff", "3b_condiff"):
        for bm, sp in CELLS:
            x = vals(g[k][bm], sp, m); o = verdict(vals(old[bm], sp, m), x); n = verdict(vals(new[bm], sp, m), x)
            say(f"{k:15s} {bm[:6]} {sp}: {o[0]:+.4f} (w {o[1]:.4f}) {o[2]:6s} | {n[0]:+.4f} (w {n[1]:.4f}) {n[2]:6s} {'ANDERS' if o[2] != n[2] else ''}")

say("\n=== 2. 95-%-Intervalle mit gepoolter Varianz (ohne instabile Gruppen)")
sd, df_ = pooled("qwk", True)
NULL = [("Rubrik zusaetzlich zum Kontext", "head_ctx", "ctx_norub", ("1b", "3b")),
        ("Span gegen fester Kopf, mit Kontext", "condiff_ctx", "head_ctx", ("1b", "3b")),
        ("Span gegen fester Kopf, ohne Kontext", "condiff", "head", ("1b", "3b", "7b")),
        ("CONCAT gegen CONDIFF", "concat", "condiff", ("1b", "3b", "7b")),
        ("DIFF gegen CONDIFF", "diff", "condiff", ("1b", "3b")),
        ("GATE gegen CONDIFF", "gate", "condiff", ("1b", "3b", "7b")),
        ("GATE gegen CONDIFF, mit Kontext", "gate_ctx", "condiff_ctx", ("1b", "3b")),
        ("t-concat gegen CONDIFF", "tconcat", "condiff", ("1b", "3b"))]
half = []
for name, a, b, bbs in NULL:
    for bb in bbs:
        for bm, sp in CELLS:
            kb = f"{bb}_{b}"
            if (name.startswith("Span gegen fester Kopf, ohne") and bb == "3b" and bm == "scientsbank"): ka = "3b_condiff_v2"
            else: ka = f"{bb}_{a}"
            if bm not in g[ka] or bm not in g[kb]: continue
            x, y = vals(g[ka][bm], sp, "qwk"), vals(g[kb][bm], sp, "qwk")
            s = (bm, "test_" + sp, bb); h = stats.t.ppf(.975, df_[s]) * sd[s] * np.sqrt(1 / len(x) + 1 / len(y))
            d, w, u = verdict(x, y); half.append(h)
            say(f"{name:38s} {bb} {bm[:6]} {sp}: {d:+.3f} [{d-h:+.3f}, {d+h:+.3f}] +-{h:.3f} {u}")
say(f"halbe Breiten: {min(half):.3f} bis {max(half):.3f}")

say("\n=== 3. Varianzanalyse ueber die Fusionsvarianten")
for bb, vs in (("1b", ("condiff", "concat", "diff", "gate")), ("3b", ("condiff", "concat", "diff", "gate")), ("7b", ("condiff", "concat", "gate"))):
    for bm, sp in CELLS:
        gr = [vals(g[f"{bb}_{v}"][bm], sp, "qwk") for v in vs]; F, p = stats.f_oneway(*gr)
        k = len(gr); s = (bm, "test_" + sp, bb); ms = 3 * np.var([x.mean() for x in gr], ddof=1); Fp = ms / sd[s] ** 2
        say(f"{bb} {bm[:6]} {sp}: Mittel " + " ".join(f"{x.mean():.3f}" for x in gr) + f"  F={F:.2f} p={p:.3f}  gepoolt F={Fp:.2f} p={stats.f.sf(Fp, k-1, df_[s]):.3f}")
out.close()

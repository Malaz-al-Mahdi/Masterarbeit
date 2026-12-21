"""Auswertung des Nachtrainings (16. bis 18.12.2026).

Liest results/<benchmark>/<backbone>/<lauf>/predictions/test_<split>_metrics.json
und rechnet alle Vergleiche, die das Nachtraining betreffen:

  K  Architektur mit Aufgabenkontext (GATE, volle Bidirektionalitaet, fester Kopf
     gegen CONDIFF), 3 Saaten mit der Bewertungsregel, 5 Saaten mit Regel und
     Welch-Test.
  U  Gruppen in einheitlicher Umgebung (transformers 4.57.6) statt der Laeufe
     aus transformers 5.16.1: Maske 3B, t-concat 3B, fester Kopf und Rubriken
     auf SciEntsBank, 2x2-Design und Spanausrichtung mit Kontext fuer 3B.
  R  Reproduzierbarkeit: Maschinentest, Wiederholungstest, alte und neue
     3B-Kontextlaeufe mit gleicher Saat.
  V  Gleiche Saat in transformers 5.16.1 und 4.57.6.
  N  Spannweiten der neuen Dreiergruppen.

Aufruf aus dem Ordner RUSPAN:  python analyze_gutachten.py
"""
import filecmp
import json
import os
import statistics as st

from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "..", "results")
SPL = {"beetle": ("ua", "uq"), "scientsbank": ("ua", "uq", "ud")}
BMN = {"beetle": "Beetle", "scientsbank": "SciEntsBank"}
MN = {"llama1b": "1B", "llama3b": "3B"}


def p(bm, m, name):
    return os.path.join(RES, bm, m, name)


def qwk(path, s):
    f = os.path.join(path, "predictions", f"test_{s}_metrics.json")
    if not os.path.exists(f):
        raise FileNotFoundError(f)
    with open(f) as fh:
        return json.load(fh)["qwk"]


def vals(paths, s):
    return [qwk(x, s) for x in paths]


def rule(a, b):
    d = st.mean(a) - st.mean(b)
    r = max(max(a) - min(a), max(b) - min(b))
    disj = max(a) < min(b) or max(b) < min(a)
    v = "Effekt" if abs(d) > r else ("Indiz" if disj else "---")
    return d, r, v


def welch(a, b):
    return stats.ttest_ind(a, b, equal_var=False).pvalue


def rng(v):
    return max(v) - min(v)


def fmt(v):
    return " ".join(f"{x:.3f}" for x in v)


# --- Gruppen --------------------------------------------------------------------
def s3(stem):
    return [stem, stem + "_seed1", stem + "_seed2"]


def s5(stem):
    return s3(stem) + [stem + "_seed3", stem + "_seed4"]


def v2(stem):
    return [stem + "_seed114514_v2", stem + "_seed1_v2", stem + "_seed2_v2"]


def ctx_groups(bm, m):
    """Kontextgruppen mit 3 und 5 Saaten. 1B: CONDIFF und fester Kopf aus dem
    Kontextdurchgang (30.11./01.12.), Saaten 3 und 4 neu (1B rechnet auf allen
    Maschinen bitgleich). 3B: alle Gruppen vom Nachtraining (_v2 bzw. neu)."""
    g = {}
    for var in ("condiff_ctx", "seqclass_ctx"):
        stem = f"{bm}_{var}_{m}"
        base = s3(stem) if m == "llama1b" else v2(stem)
        g[var] = [p(bm, m, x) for x in base + [stem + "_seed3", stem + "_seed4"]]
    for var in ("gate_ctx", "bidirfull_ctx"):
        g[var] = [p(bm, m, x) for x in s5(f"{bm}_{var}_{m}")]
    return g


def condiff_noctx(bm, m):
    if m == "llama3b":
        return [p(bm, m, x) for x in v2(f"{bm}_condiff_llama3b")]
    return [p(bm, m, x) for x in s3(f"{bm}_condiff_llama1b")]


def line(title):
    print("\n" + "=" * 110 + "\n" + title + "\n" + "=" * 110)


# =====================================================================
line("K  Architektur MIT Aufgabenkontext gegen CONDIFF mit Kontext")
print("3 Saaten: Bewertungsregel. 5 Saaten: Regel und Welch-Test (zweiseitig).")
for m in ("llama1b", "llama3b"):
    for bm in SPL:
        g = ctx_groups(bm, m)
        print(f"\n--- {BMN[bm]}, Llama-3.2-{MN[m]}")
        for s in SPL[bm]:
            ref5 = vals(g["condiff_ctx"], s)
            print(f"  {s.upper()}  CONDIFF+ctx: {fmt(ref5)}  (M3 {st.mean(ref5[:3]):.3f}, M5 {st.mean(ref5):.3f})")
            for var, lab in (("gate_ctx", "GATE"), ("bidirfull_ctx", "bidir"), ("seqclass_ctx", "fester Kopf")):
                a5 = vals(g[var], s)
                d3, r3, v3 = rule(a5[:3], ref5[:3])
                d5, r5, v5 = rule(a5, ref5)
                pw = welch(a5, ref5)
                print(f"      {lab:11s} {fmt(a5)} | 3S: d {d3:+.3f} R {r3:.3f} {v3:6s} | "
                      f"5S: d {d5:+.3f} R {r5:.3f} {v5:6s} p {pw:.3f} | Median-Diff5 {st.median(a5) - st.median(ref5):+.3f}")

# =====================================================================
line("U1  Maske Llama-3.2-3B ohne Kontext: volle Bidirektionalitaet vs. kausal (beide neu)")
for bm in SPL:
    bi = [p(bm, "llama3b", x) for x in
          (f"{bm}_bidirfull_llama3b_seed114514_v2", f"{bm}_bidirfull_llama3b_seed1_tf4576", f"{bm}_bidirfull_llama3b_seed2_tf4576")]
    ca = condiff_noctx(bm, "llama3b")
    for s in SPL[bm]:
        a, b = vals(bi, s), vals(ca, s)
        d, r, v = rule(a, b)
        print(f"  {BMN[bm]:11s} {s.upper()}: bidir {fmt(a)} (M {st.mean(a):.3f}, R {rng(a):.3f}) | "
              f"kausal {fmt(b)} (M {st.mean(b):.3f}, R {rng(b):.3f}) | d {d:+.3f} {v} | Median-Diff {st.median(a) - st.median(b):+.3f}")

# =====================================================================
line("U2  t-concat vs. CONDIFF, Llama-3.2-3B ohne Kontext (beide neu)")
for bm in SPL:
    tc = [p(bm, "llama3b", x) for x in
          (f"{bm}_tconcat_llama3b_seed114514_v2", f"{bm}_tconcat_llama3b_seed1_tf4576", f"{bm}_tconcat_llama3b_seed2_tf4576")]
    ca = condiff_noctx(bm, "llama3b")
    for s in SPL[bm]:
        a, b = vals(tc, s), vals(ca, s)
        d, r, v = rule(a, b)
        print(f"  {BMN[bm]:11s} {s.upper()}: tconcat M {st.mean(a):.3f} (R {rng(a):.3f}) | "
              f"CONDIFF M {st.mean(b):.3f} (R {rng(b):.3f}) | d {d:+.3f} {v}")

# =====================================================================
line("U3  SciEntsBank ohne Kontext: Span (CONDIFF) vs. fester Kopf, und Rubrik-Ablation (fester Kopf)")
bm = "scientsbank"
for m in ("llama1b", "llama3b"):
    sq = [p(bm, m, x) for x in (f"{bm}_seqclass_{m}_seed114514_v2", f"{bm}_seqclass_{m}_seed1_tf4576", f"{bm}_seqclass_{m}_seed2_tf4576")]
    nb = f"{bm}_seqclass_norub_{m}"
    nr = [p(bm, m, x) for x in ((f"{nb}_seed114514_v2" if m == "llama1b" else f"{nb}_tf4576"),
                                 f"{nb}_seed1_tf4576", f"{nb}_seed2_tf4576")]
    ca = condiff_noctx(bm, m)
    print(f"\n--- Llama-3.2-{MN[m]}")
    for s in SPL[bm]:
        a, b, c = vals(ca, s), vals(sq, s), vals(nr, s)
        d, r, v = rule(a, b)
        d2, r2, v2_ = rule(b, c)
        gap = min(b) - max(c)
        print(f"  {s.upper()}: Span {st.mean(a):.3f} ({rng(a):.3f}) | fester Kopf {st.mean(b):.3f} ({rng(b):.3f}) | "
              f"d {d:+.3f} {v:6s} || ohne Rubrik {st.mean(c):.3f} ({rng(c):.3f}) | Rubrik-Beitrag {d2:+.3f} {v2_} Luecke {gap:.3f}")

# =====================================================================
line("U4  Spanausrichtung vs. fester Kopf MIT Kontext und Kontextgewinn (Tabelle rq1-kontext), 3 Saaten")
for bm in SPL:
    for m in ("llama1b", "llama3b"):
        g = ctx_groups(bm, m)
        ca = condiff_noctx(bm, m)
        for s in SPL[bm]:
            a, b, c = vals(g["condiff_ctx"][:3], s), vals(g["seqclass_ctx"][:3], s), vals(ca, s)
            d, r, v = rule(a, b)
            dc, rc, vc = rule(a, c)
            print(f"  {BMN[bm]:11s} {MN[m]} {s.upper()}: Span {st.mean(a):.3f} ({rng(a):.3f}) | fester Kopf {st.mean(b):.3f} ({rng(b):.3f}) | "
                  f"d {d:+.3f} {v:6s} | Kontextgewinn Span {dc:+.3f} {vc}")

# =====================================================================
line("U5  2x2-Design, fester Kopf, Llama-3.2-3B (Kontext x Rubriktext), 3 Saaten")
for bm in SPL:
    m = "llama3b"
    cr = [p(bm, m, x) for x in v2(f"{bm}_seqclass_ctx_{m}")]
    cn = [p(bm, m, x) for x in v2(f"{bm}_seqclass_ctx_norub_{m}")]
    if bm == "scientsbank":
        nr_ = [p(bm, m, x) for x in (f"{bm}_seqclass_{m}_seed114514_v2", f"{bm}_seqclass_{m}_seed1_tf4576", f"{bm}_seqclass_{m}_seed2_tf4576")]
        nn = [p(bm, m, x) for x in (f"{bm}_seqclass_norub_{m}_tf4576", f"{bm}_seqclass_norub_{m}_seed1_tf4576", f"{bm}_seqclass_norub_{m}_seed2_tf4576")]
        note = "alle vier Zeilen vom Nachtraining"
    else:
        nr_ = [p(bm, m, x) for x in s3(f"{bm}_seqclass_{m}")]
        nn = [p(bm, m, x) for x in s3(f"{bm}_seqclass_norub_{m}")]
        note = "Zeilen ohne Kontext aus dem Hauptdurchgang (4.57.6), Zeilen mit Kontext vom Nachtraining"
    print(f"\n--- {BMN[bm]} ({note})")
    for s in SPL[bm]:
        A, B, C, D = (vals(x, s) for x in (cr, cn, nr_, nn))
        print(f"  {s.upper()}: ctx+rub {st.mean(A):.3f} ({rng(A):.3f}) | ctx {st.mean(B):.3f} ({rng(B):.3f}) | "
              f"rub {st.mean(C):.3f} ({rng(C):.3f}) | nichts {st.mean(D):.3f} ({rng(D):.3f})")
        for lab, x, y in (("Kontext allein vs. Rubrik allein", B, C), ("Kontext zur Rubrik", A, C),
                          ("Rubrik bei Kontext", A, B), ("Kontext ohne Rubrik vs. nichts", B, D)):
            d, r, v = rule(x, y)
            print(f"      {lab:34s} d {d:+.3f} R {r:.3f} {v}")

# =====================================================================
line("R  Reproduzierbarkeit")
mt = os.path.join(RES, "logs", "gutachten", "MASCHINENTEST.txt")
rc = os.path.join(RES, "logs", "gutachten", "REPRO_CHECK_2.txt")
for f in (mt, rc):
    if os.path.exists(f):
        print(open(f).read().rstrip())
print("\nAlte 3B-Kontextlaeufe (Kontextdurchgang, RTX 4090, gleiche Software) gegen Nachtraining, gleiche Saat:")
n_same = n_all = 0
for var in ("condiff_ctx", "seqclass_ctx", "seqclass_ctx_norub"):
    for bm in SPL:
        for old, new in zip(s3(f"{bm}_{var}_llama3b"), v2(f"{bm}_{var}_llama3b")):
            a, b = p(bm, "llama3b", old), p(bm, "llama3b", new)
            same = all(filecmp.cmp(os.path.join(a, "predictions", f"test_{s}_predictions.csv"),
                                   os.path.join(b, "predictions", f"test_{s}_predictions.csv"), shallow=False)
                       for s in SPL[bm])
            n_all += 1
            n_same += same
            d = [qwk(b, s) - qwk(a, s) for s in SPL[bm]]
            print(f"  {old:42s} {'gleich' if same else 'verschieden'}  QWK neu-alt: " + " ".join(f"{x:+.3f}" for x in d))
print(f"  -> {n_same} von {n_all} Paaren bitgleich")

# =====================================================================
line("V  Gleiche Saat: transformers 5.16.1 (Hauptdurchgang) vs. 4.57.6 (Nachtraining), QWK neu - alt")
P = []
for bm in SPL:
    for sd in (1, 2):
        P.append((bm, "llama3b", f"{bm}_bidirfull_llama3b_seed{sd}", f"{bm}_bidirfull_llama3b_seed{sd}_tf4576"))
        P.append((bm, "llama3b", f"{bm}_tconcat_llama3b_seed{sd}", f"{bm}_tconcat_llama3b_seed{sd}_tf4576"))
bm = "scientsbank"
for sd in (1, 2):
    for m in ("llama1b", "llama3b"):
        P.append((bm, m, f"{bm}_seqclass_{m}_seed{sd}", f"{bm}_seqclass_{m}_seed{sd}_tf4576"))
        P.append((bm, m, f"{bm}_seqclass_norub_{m}_seed{sd}", f"{bm}_seqclass_norub_{m}_seed{sd}_tf4576"))
P.append((bm, "llama3b", f"{bm}_seqclass_norub_llama3b", f"{bm}_seqclass_norub_llama3b_tf4576"))
P.append((bm, "llama3b", f"{bm}_seqclass_llama3b_tf5161", f"{bm}_seqclass_llama3b_tf4576"))
D, Dn = [], []
for bm, m, a, b in P:
    d = [qwk(p(bm, m, b), s) - qwk(p(bm, m, a), s) for s in SPL[bm]]
    D += [abs(x) for x in d]
    if "bidirfull_llama3b_seed1" not in a or bm != "scientsbank":
        Dn += [abs(x) for x in d]
    print(f"  {a:42s} " + " ".join(f"{s} {x:+.3f}" for s, x in zip(SPL[bm], d)))
print(f"  Paare {len(P)}, Werte {len(D)}: |Diff| Median {st.median(D):.3f}, Mittel {st.mean(D):.3f}, Max {max(D):.3f}")
print(f"  ohne den gescheiterten Lauf: Median {st.median(Dn):.3f}, Mittel {st.mean(Dn):.3f}, Max {max(Dn):.3f}")

# =====================================================================
line("N  Spannweiten der neuen Dreiergruppen (Saaten 114514, 1, 2)")
groups = []
for bm in SPL:
    for m in ("llama1b", "llama3b"):
        g = ctx_groups(bm, m)
        for var in ("gate_ctx", "bidirfull_ctx"):
            groups.append((f"{bm} {var} {m}", g[var][:3], bm))
        if m == "llama3b":
            for var in ("condiff_ctx", "seqclass_ctx", "seqclass_ctx_norub"):
                groups.append((f"{bm} {var} {m}", [p(bm, m, x) for x in v2(f"{bm}_{var}_{m}")], bm))
            groups.append((f"{bm} condiff {m}", condiff_noctx(bm, m), bm))
            groups.append((f"{bm} bidirfull {m}", [p(bm, m, x) for x in (f"{bm}_bidirfull_llama3b_seed114514_v2", f"{bm}_bidirfull_llama3b_seed1_tf4576", f"{bm}_bidirfull_llama3b_seed2_tf4576")], bm))
            groups.append((f"{bm} tconcat {m}", [p(bm, m, x) for x in (f"{bm}_tconcat_llama3b_seed114514_v2", f"{bm}_tconcat_llama3b_seed1_tf4576", f"{bm}_tconcat_llama3b_seed2_tf4576")], bm))
for m in ("llama1b", "llama3b"):
    bm = "scientsbank"
    groups.append((f"sci seqclass {m}", [p(bm, m, x) for x in (f"{bm}_seqclass_{m}_seed114514_v2", f"{bm}_seqclass_{m}_seed1_tf4576", f"{bm}_seqclass_{m}_seed2_tf4576")], bm))
    nb = f"{bm}_seqclass_norub_{m}"
    groups.append((f"sci norub {m}", [p(bm, m, x) for x in ((f"{nb}_seed114514_v2" if m == "llama1b" else f"{nb}_tf4576"), f"{nb}_seed1_tf4576", f"{nb}_seed2_tf4576")], bm))
R = []
for lab, g, bm in groups:
    for s in SPL[bm]:
        R.append((rng(vals(g, s)), lab, s))
r = [x for x, _, _ in R]
q = st.quantiles(r, n=4)
print(f"  {len(groups)} Gruppen, {len(R)} Zellen: Median {st.median(r):.3f}, Mittel {st.mean(r):.3f}, "
      f"Q1 {q[0]:.3f}, Q3 {q[2]:.3f}, Min {min(r):.3f}, Max {max(r):.3f}, Anteil <= 0.05: {sum(x <= 0.05 for x in r) / len(r):.0%}")
for x, lab, s in sorted(R, reverse=True)[:6]:
    print(f"    groesste: {x:.3f}  {lab} {s}")
r2 = [x for x, lab, s in R if "bidirfull" not in lab]
print(f"  ohne Gruppen mit voller Bidirektionalitaet: Median {st.median(r2):.3f}, Max {max(r2):.3f}")

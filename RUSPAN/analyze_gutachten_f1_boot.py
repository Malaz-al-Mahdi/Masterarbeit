"""Macro-F1 und Cluster-Bootstrap fuer die Vergleiche des Nachtrainings.

Fuer jeden Vergleich A gegen B: Differenz der Mittel unter QWK und Macro-F1 mit
Bewertungsregel (Effekt, Indiz, ---) und gepaarter Cluster-Bootstrap ueber die
Testfragen (5000 Ziehungen, 95%-Perzentilintervall), wie in
analyze_cluster_bootstrap.py. "gesichert": Intervall schliesst 0 aus.
Kontextvergleiche der Architektur zusaetzlich mit 5 Saaten.

Aufruf aus dem Ordner RUSPAN:  python analyze_gutachten_f1_boot.py
"""
import io
import json
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(BASE, "..", "results")
OUT = os.path.join(BASE, "results_cluster_bootstrap")
B = 5000
rng = np.random.default_rng(20261219)
SPL = {"beetle": ("ua", "uq"), "scientsbank": ("ua", "uq", "ud")}


def P(bm, m, n):
    return f"{bm}/{m}/{n}"


def s3(bm, m, stem):
    return [P(bm, m, stem + x) for x in ("", "_seed1", "_seed2")]


def v2(bm, m, stem):
    return [P(bm, m, stem + x) for x in ("_seed114514_v2", "_seed1_v2", "_seed2_v2")]


def tf(bm, m, stem, base):
    return [P(bm, m, base)] + [P(bm, m, stem + x) for x in ("_seed1_tf4576", "_seed2_tf4576")]


def ext(g, bm, m, stem):
    return g + [P(bm, m, stem + x) for x in ("_seed3", "_seed4")]


def groups(bm):
    g = {}
    for m in ("llama1b", "llama3b"):
        k = m[-2:]
        for var in ("condiff_ctx", "seqclass_ctx"):
            stem = f"{bm}_{var}_{m}"
            base = s3(bm, m, stem) if m == "llama1b" else v2(bm, m, stem)
            g[f"{var}_{k}"] = base
            g[f"{var}_{k}_5"] = ext(base, bm, m, stem)
        for var in ("gate_ctx", "bidirfull_ctx"):
            stem = f"{bm}_{var}_{m}"
            g[f"{var}_{k}"] = s3(bm, m, stem)
            g[f"{var}_{k}_5"] = ext(s3(bm, m, stem), bm, m, stem)
    g["condiff_1b"] = s3(bm, "llama1b", f"{bm}_condiff_llama1b")
    if bm == "beetle":
        g["condiff_1b"][0] = P(bm, "llama1b", "beetle_condiff_llama1b_seed114514_verified")
    g["condiff_3b"] = v2(bm, "llama3b", f"{bm}_condiff_llama3b")
    g["bidirfull_3b"] = tf(bm, "llama3b", f"{bm}_bidirfull_llama3b", f"{bm}_bidirfull_llama3b_seed114514_v2")
    g["tconcat_3b"] = tf(bm, "llama3b", f"{bm}_tconcat_llama3b", f"{bm}_tconcat_llama3b_seed114514_v2")
    g["concat_3b"] = s3(bm, "llama3b", f"{bm}_concat_llama3b")
    g["seqclass_ctx_norub_3b"] = v2(bm, "llama3b", f"{bm}_seqclass_ctx_norub_llama3b")
    g["seqclass_ctx_norub_1b"] = s3(bm, "llama1b", f"{bm}_seqclass_ctx_norub_llama1b")
    if bm == "scientsbank":
        for m in ("llama1b", "llama3b"):
            k = m[-2:]
            g[f"seqclass_{k}"] = tf(bm, m, f"{bm}_seqclass_{m}", f"{bm}_seqclass_{m}_seed114514_v2")
            nb = f"{bm}_seqclass_norub_{m}"
            g[f"norub_{k}"] = tf(bm, m, nb, (nb + "_seed114514_v2") if m == "llama1b" else (nb + "_tf4576"))
    else:
        for m in ("llama1b", "llama3b"):
            k = m[-2:]
            g[f"seqclass_{k}"] = s3(bm, m, f"{bm}_seqclass_{m}")
            g[f"norub_{k}"] = s3(bm, m, f"{bm}_seqclass_norub_{m}")
    return g


COMPS = []
for bm in SPL:
    g = groups(bm)
    def C(block, label, a, b):
        COMPS.append((block, label, bm, g[a], g[b]))
    for k in ("1b", "3b"):
        for var, lab in (("gate_ctx", "GATE"), ("bidirfull_ctx", "bidir"), ("seqclass_ctx", "fester Kopf")):
            C("K3", f"{lab} vs CONDIFF ctx {k}", f"{var}_{k}", f"condiff_ctx_{k}")
            C("K5", f"{lab} vs CONDIFF ctx {k} (5S)", f"{var}_{k}_5", f"condiff_ctx_{k}_5")
        C("U4", f"Span vs fester Kopf ctx {k}", f"condiff_ctx_{k}", f"seqclass_ctx_{k}")
        C("U4", f"Kontextgewinn Span {k}", f"condiff_ctx_{k}", f"condiff_{k}")
        C("U5", f"2x2 {k}: Kontext allein vs Rubrik allein", f"seqclass_ctx_norub_{k}", f"seqclass_{k}")
        C("U5", f"2x2 {k}: Kontext zur Rubrik", f"seqclass_ctx_{k}", f"seqclass_{k}")
        C("U5", f"2x2 {k}: Rubrik bei Kontext", f"seqclass_ctx_{k}", f"seqclass_ctx_norub_{k}")
        C("U5", f"2x2 {k}: Rubrik allein vs nichts", f"seqclass_{k}", f"norub_{k}")
    C("U1", "bidir vs kausal 3B", "bidirfull_3b", "condiff_3b")
    C("U2", "t-concat vs CONDIFF 3B", "tconcat_3b", "condiff_3b")
    C("U2", "t-concat vs CONCAT 3B (Hauptlauf)", "tconcat_3b", "concat_3b")
    C("U4", "3B vs 1B CONDIFF ctx", "condiff_ctx_3b", "condiff_ctx_1b")
    if bm == "scientsbank":
        for k in ("1b", "3b"):
            C("U3", f"Span vs fester Kopf {k}", f"condiff_{k}", f"seqclass_{k}")


def conf(y, p, K):
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K).astype(float)


def qwk_v(O):  # O: (..., K, K)
    K = O.shape[-1]
    n = O.sum((-1, -2))
    W = (np.subtract.outer(np.arange(K), np.arange(K)) ** 2).astype(float)
    E = O.sum(-1)[..., :, None] * O.sum(-2)[..., None, :] / n[..., None, None]
    den = (W * E).sum((-1, -2))
    return np.where(den > 0, 1.0 - (W * O).sum((-1, -2)) / np.where(den > 0, den, 1), 0.0)


def f1_v(O):
    tp = np.diagonal(O, axis1=-2, axis2=-1)
    s = O.sum(-2) + O.sum(-1)
    pres = s > 0
    f1 = np.where(pres, 2 * tp / np.maximum(s, 1e-12), 0.0)
    return (f1 * pres).sum(-1) / pres.sum(-1)


cache = {}
def load(run, split):
    if (run, split) not in cache:
        df = pd.read_csv(os.path.join(R, run, "predictions", f"test_{split}_predictions.csv"))
        df = df.sort_values("id").reset_index(drop=True)
        m = json.load(open(os.path.join(R, run, "predictions", f"test_{split}_metrics.json")))
        cache[(run, split)] = (df, m)
    return cache[(run, split)]


def rule(a, b):
    d = np.mean(a) - np.mean(b)
    r = max(np.ptp(a), np.ptp(b))
    disj = max(a) < min(b) or max(b) < min(a)
    return d, ("Effekt" if abs(d) > r else ("Indiz" if disj else "---"))


rows = []
log = io.open(os.path.join(OUT, "gutachten_boot_log.txt"), "w", encoding="utf-8")
for block, label, bm, A, Bg in COMPS:
    for split in SPL[bm]:
        runs = A + Bg
        nA = len(A)
        dfs = [load(r, split) for r in runs]
        ids = dfs[0][0]["id"].values
        y = dfs[0][0]["labels"].values.astype(int)
        q = dfs[0][0]["question_id"].values
        for (df, m), r in zip(dfs, runs):
            assert (df["id"].values == ids).all() and (df["labels"].values == y).all(), r
        Pp = [df["pred_id"].values.astype(int) for df, _ in dfs]
        K = int(max(y.max(), max(p.max() for p in Pp))) + 1
        Ofull = np.stack([conf(y, p, K) for p in Pp])
        fq, ff = qwk_v(Ofull), f1_v(Ofull)
        for (df, m), r, a, b in zip(dfs, runs, fq, ff):
            if abs(a - m["qwk"]) > 1e-6 or abs(b - m["f1"]) > 1e-6:
                log.write(f"MISMATCH {r} {split} qwk {a:.6f}/{m['qwk']:.6f} f1 {b:.6f}/{m['f1']:.6f}\n")
        dq, vq = rule(fq[:nA], fq[nA:])
        dfm, vf = rule(ff[:nA], ff[nA:])
        uq = np.unique(q)
        qidx = np.searchsorted(uq, q)
        nQ = len(uq)
        Cq = np.zeros((len(runs), nQ, K, K))
        for j, p in enumerate(Pp):
            np.add.at(Cq[j], (qidx, y, p), 1.0)
        W = np.stack([np.bincount(rng.integers(0, nQ, nQ), minlength=nQ) for _ in range(B)]).astype(float)
        Os = np.einsum("bq,rqkl->brkl", W, Cq)
        bq_ = qwk_v(Os)
        bf_ = f1_v(Os)
        dq_b = bq_[:, :nA].mean(1) - bq_[:, nA:].mean(1)
        df_b = bf_[:, :nA].mean(1) - bf_[:, nA:].mean(1)
        lo_q, hi_q = np.percentile(dq_b, [2.5, 97.5])
        lo_f, hi_f = np.percentile(df_b, [2.5, 97.5])
        rows.append(dict(block=block, vergleich=label, bm=bm, split=split, nA=nA, nB=len(Bg), nQ=nQ,
                         d_qwk=dq, urteil_qwk=vq, lo_qwk=lo_q, hi_qwk=hi_q,
                         boot_qwk="ja" if lo_q > 0 or hi_q < 0 else "nein",
                         d_f1=dfm, urteil_f1=vf, lo_f1=lo_f, hi_f1=hi_f,
                         boot_f1="ja" if lo_f > 0 or hi_f < 0 else "nein"))
log.close()
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "gutachten_boot.csv"), index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
txt = res.to_string(index=False, float_format=lambda v: f"{v:+.3f}")
with io.open(os.path.join(OUT, "gutachten_boot.txt"), "w", encoding="utf-8") as f:
    f.write(txt)
print(txt)

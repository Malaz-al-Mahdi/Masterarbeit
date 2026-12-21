"""Auswertung M3 (Rubrik-Permutation) und M5 (fester Kopf auf ASAP-SAS).

M3: je Modell (CONDIFF 1B, Beetle und SciEntsBank, 3 Saaten, *_v2) gepaart
normal gegen permpos / permtext / fremd. Differenz der Saatmittel unter QWK und
Macro-F1, Bewertungsregel (Effekt, Indiz, ---) und gepaarter Cluster-Bootstrap
ueber die Testfragen (5000 Ziehungen, 95%-Perzentilintervall). Dazu Treue:
Anteil der Instanzen, deren Vorhersage unter Permutation dieselbe Position
(Positionstreue) bzw. denselben Rubriktext (Texttreue) trifft wie ohne.

M5: fester Kopf (p-only, 4 Logits, Maske) gegen CONDIFF _v2 auf ASAP-SAS UA,
1B und (falls vorhanden) 3B, gleiche Regel und gleicher Bootstrap.

Aufruf aus dem Ordner RUSPAN:  python analyze_m3m5.py [WURZEL ...]
WURZEL: Ordner, unter denen die Laufordner gesucht werden (Standard ../results).
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "results_cluster_bootstrap")
B = 5000
rng = np.random.default_rng(20261221)
WURZELN = sys.argv[1:] or [os.path.join(BASE, "..", "results")]
SEEDS = ("_seed114514_v2", "_seed1_v2", "_seed2_v2")
SPL = {"beetle": ("ua", "uq"), "scientsbank": ("ua", "uq", "ud"), "asap": ("ua",)}

ORT = {}
for w in WURZELN:
    for d, sub, _ in os.walk(w):
        if "predictions" in sub:
            ORT.setdefault(os.path.basename(d), d)


def conf(y, p, K):
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K).astype(float)


def qwk_v(O):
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


def rule(a, b):
    d = np.mean(a) - np.mean(b)
    r = max(np.ptp(a), np.ptp(b))
    disj = max(a) < min(b) or max(b) < min(a)
    return d, ("Effekt" if abs(d) > r else ("Indiz" if disj else "---"))


def lade(run, datei):
    d = os.path.join(ORT[run], "predictions")
    df = pd.read_csv(os.path.join(d, f"{datei}_predictions.csv")).sort_values("id").reset_index(drop=True)
    m = json.load(open(os.path.join(d, f"{datei}_metrics.json")))
    return df, m


log = io.open(os.path.join(OUT, "m3m5_log.txt"), "w", encoding="utf-8")


def vergleich(dfsA, dfsB, mA, mB, namen):
    """dfsA/dfsB: Listen von DataFrames gleicher Instanzen. Liefert Regel und Bootstrap."""
    dfs = dfsA + dfsB
    nA = len(dfsA)
    ids = dfs[0]["id"].values
    y = dfs[0]["labels"].values.astype(int)
    q = dfs[0]["question_id"].astype(str).values
    for df, n in zip(dfs, namen):
        assert (df["id"].values == ids).all() and (df["labels"].values == y).all(), n
    Pp = [df["pred_id"].values.astype(int) for df in dfs]
    K = int(max(y.max(), max(p.max() for p in Pp))) + 1
    O = np.stack([conf(y, p, K) for p in Pp])
    fq, ff = qwk_v(O), f1_v(O)
    for a, b, m, n in zip(fq, ff, mA + mB, namen):
        if abs(a - m["qwk"]) > 1e-6 or abs(b - m["f1"]) > 1e-6:
            log.write(f"MISMATCH {n} qwk {a:.6f}/{m['qwk']:.6f} f1 {b:.6f}/{m['f1']:.6f}\n")
    dq, vq = rule(fq[:nA], fq[nA:])
    dfm, vf = rule(ff[:nA], ff[nA:])
    uq = np.unique(q)
    qi = np.searchsorted(uq, q)
    nQ = len(uq)
    Cq = np.zeros((len(dfs), nQ, K, K))
    for j, p in enumerate(Pp):
        np.add.at(Cq[j], (qi, y, p), 1.0)
    W = np.stack([np.bincount(rng.integers(0, nQ, nQ), minlength=nQ) for _ in range(B)]).astype(float)
    Os = np.einsum("bq,rqkl->brkl", W, Cq)
    bq, bf = qwk_v(Os), f1_v(Os)
    dqb = bq[:, :nA].mean(1) - bq[:, nA:].mean(1)
    dfb = bf[:, :nA].mean(1) - bf[:, nA:].mean(1)
    lq, hq = np.percentile(dqb, [2.5, 97.5])
    lf, hf = np.percentile(dfb, [2.5, 97.5])
    return dict(nQ=nQ, mA_qwk=fq[:nA].mean(), mB_qwk=fq[nA:].mean(), sA_qwk=" ".join(f"{v:.3f}" for v in fq[:nA]),
                d_qwk=dq, urteil_qwk=vq, lo_qwk=lq, hi_qwk=hq, boot_qwk="ja" if lq > 0 or hq < 0 else "nein",
                mA_f1=ff[:nA].mean(), mB_f1=ff[nA:].mean(),
                d_f1=dfm, urteil_f1=vf, lo_f1=lf, hi_f1=hf, boot_f1="ja" if lf > 0 or hf < 0 else "nein")


# ---------------- M3 ----------------
m3 = []
for bm in ("beetle", "scientsbank"):
    runs = [f"{bm}_condiff_llama1b{s}" for s in SEEDS]
    if not all(r in ORT for r in runs):
        print("M3 fehlt:", bm)
        continue
    for split in SPL[bm]:
        norm = [lade(r, f"normal_test_{split}") for r in runs]
        test = [lade(r, f"test_{split}") for r in runs]
        for (dn, _), (dt, _), r in zip(norm, test, runs):
            if not (dn["pred_id"].values == dt["pred_id"].values).all():
                log.write(f"NORMAL != TEST {r} {split}\n")
        for mod in ("permpos", "permtext", "fremd"):
            pert = [lade(r, f"{mod}_test_{split}") for r in runs]
            row = dict(block="M3", vergleich=f"{mod} vs normal", bm=bm, split=split)
            row.update(vergleich([d for d, _ in pert], [d for d, _ in norm],
                                 [m for _, m in pert], [m for _, m in norm],
                                 [f"{r}:{mod}" for r in runs] + [f"{r}:normal" for r in runs]))
            if mod != "fremd":
                # Treue: dieselbe Position bzw. derselbe Rubriktext wie ohne Permutation
                pp = [lade(r, f"permpos_test_{split}")[0]["pred_id"].values for r in runs]
                pt = [lade(r, f"permtext_test_{split}")[0]["pred_id"].values for r in runs]
                nn = [d["pred_id"].values for d, _ in norm]
                row["positionstreue"] = np.mean([np.mean(a == b) for a, b in zip(pp, nn)])
                row["texttreue"] = np.mean([np.mean(a == b) for a, b in zip(pt, nn)])
            m3.append(row)

# ---------------- M5 ----------------
m5 = []
for m in ("llama1b", "llama3b"):
    A = [f"asap_seqclass_{m}{s}" for s in ("", "_seed1", "_seed2")]
    Bg = [f"asap_condiff_{m}{s}" for s in SEEDS]
    if not all(r in ORT for r in A + Bg):
        print("M5 fehlt:", m)
        continue
    a = [lade(r, "test_ua") for r in A]
    b = [lade(r, "test_ua") for r in Bg]
    row = dict(block="M5", vergleich=f"fester Kopf vs CONDIFF {m[-2:].upper()}", bm="asap", split="ua")
    row.update(vergleich([d for d, _ in a], [d for d, _ in b], [x for _, x in a], [x for _, x in b], A + Bg))
    # Maske: Stufe 3 bei dreistufigen Items
    drei = {"3", "4", "7", "8", "9", "10"}
    row["stufe3_bei_dreistufig"] = int(sum(((d["question_id"].astype(str).isin(drei)) & (d["pred_id"] == 3)).sum() for d, _ in a))
    m5.append(row)

log.close()
pd.set_option("display.width", 300)
pd.set_option("display.max_rows", 500)
pd.set_option("display.max_columns", 50)
res = pd.DataFrame(m3 + m5)
res.to_csv(os.path.join(OUT, "m3m5.csv"), index=False)
txt = res.to_string(index=False, float_format=lambda v: f"{v:+.3f}")
with io.open(os.path.join(OUT, "m3m5.txt"), "w", encoding="utf-8") as f:
    f.write(txt)
print(txt)
print(io.open(os.path.join(OUT, "m3m5_log.txt"), encoding="utf-8").read() or "Log leer (keine Abweichungen).")

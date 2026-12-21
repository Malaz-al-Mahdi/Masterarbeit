"""Alt gegen neu: Urteile (QWK, Macro-F1) und Cluster-Bootstrap fuer alle Vergleiche
der Arbeit, deren Gruppen durch das Nachtraining ersetzt wurden.

"alt": Gruppen wie in der Arbeit vor dem Nachtraining.
"neu": Gruppen aus einheitlicher Umgebung, bei 3B beide Bedingungen von derselben Instanz.
Dazu die 30 neuen Architekturvergleiche mit Kontext (nur neu).

Aufruf aus dem Ordner RUSPAN:  python analyze_gutachten_alt_neu.py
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


def s3(bm, m, stem, base=None):
    return [P(bm, m, base or stem)] + [P(bm, m, stem + x) for x in ("_seed1", "_seed2")]


def v2(bm, m, stem):
    return [P(bm, m, stem + x) for x in ("_seed114514_v2", "_seed1_v2", "_seed2_v2")]


def tf(bm, m, stem, base):
    return [P(bm, m, base)] + [P(bm, m, stem + x) for x in ("_seed1_tf4576", "_seed2_tf4576")]


def ext(g, bm, m, stem):
    return g + [P(bm, m, stem + x) for x in ("_seed3", "_seed4")]


def groups(bm):
    o, n = {}, {}
    for m in ("llama1b", "llama3b"):
        k = m[-2:]
        for var in ("condiff_ctx", "seqclass_ctx", "seqclass_ctx_norub"):
            stem = f"{bm}_{var}_{m}"
            o[f"{var}_{k}"] = s3(bm, m, stem)
            n[f"{var}_{k}"] = s3(bm, m, stem) if k == "1b" else v2(bm, m, stem)
        for var in ("condiff_ctx", "seqclass_ctx"):
            stem = f"{bm}_{var}_{m}"
            n[f"{var}_{k}_5"] = ext(n[f"{var}_{k}"], bm, m, stem)
        for var in ("gate_ctx", "bidirfull_ctx"):
            stem = f"{bm}_{var}_{m}"
            n[f"{var}_{k}"] = s3(bm, m, stem)
            n[f"{var}_{k}_5"] = ext(s3(bm, m, stem), bm, m, stem)
    c1 = s3(bm, "llama1b", f"{bm}_condiff_llama1b",
            "beetle_condiff_llama1b_seed114514_verified" if bm == "beetle" else None)
    o["condiff_1b"] = n["condiff_1b"] = c1
    o["condiff_3b"] = s3(bm, "llama3b", f"{bm}_condiff_llama3b")
    n["condiff_3b"] = v2(bm, "llama3b", f"{bm}_condiff_llama3b")
    o["concat_3b"] = n["concat_3b"] = s3(bm, "llama3b", f"{bm}_concat_llama3b")
    for var in ("bidirfull", "tconcat"):
        stem = f"{bm}_{var}_llama3b"
        o[f"{var}_3b"] = s3(bm, "llama3b", stem)
        n[f"{var}_3b"] = tf(bm, "llama3b", stem, stem + "_seed114514_v2")
    for m in ("llama1b", "llama3b"):
        k = m[-2:]
        sq, nb = f"{bm}_seqclass_{m}", f"{bm}_seqclass_norub_{m}"
        if bm == "scientsbank":
            o[f"seqclass_{k}"] = s3(bm, m, sq, (sq + "_tf5161") if k == "3b" else None)
            o[f"norub_{k}"] = s3(bm, m, nb)
            n[f"seqclass_{k}"] = tf(bm, m, sq, sq + "_seed114514_v2")
            n[f"norub_{k}"] = tf(bm, m, nb, (nb + "_seed114514_v2") if k == "1b" else (nb + "_tf4576"))
        else:
            o[f"seqclass_{k}"] = n[f"seqclass_{k}"] = s3(bm, m, sq)
            o[f"norub_{k}"] = n[f"norub_{k}"] = s3(bm, m, nb)
    return o, n


COMPS = []  # (sect, label, bm, oldA, oldB, newA, newB)
for bm in SPL:
    o, n = groups(bm)

    def C(sect, label, a, b, only_new=False):
        if only_new:
            COMPS.append((sect, label, bm, None, None, n[a], n[b]))
        else:
            COMPS.append((sect, label, bm, o[a], o[b], n[a], n[b]))
    for k in ("1b", "3b"):
        C("rq1", f"{k} ctx: Span vs fester Kopf", f"condiff_ctx_{k}", f"seqclass_ctx_{k}")
        C("rq1", f"{k}: Kontextgewinn Span", f"condiff_ctx_{k}", f"condiff_{k}")
        C("rub", f"{k}: Kontext allein vs Rubrik allein", f"seqclass_ctx_norub_{k}", f"seqclass_{k}")
        C("rub", f"{k}: Kontext zur Rubrik", f"seqclass_ctx_{k}", f"seqclass_{k}")
        C("rub", f"{k}: Rubrik bei Kontext", f"seqclass_ctx_{k}", f"seqclass_ctx_norub_{k}")
        C("rub", f"{k}: Rubrik allein vs nichts", f"seqclass_{k}", f"norub_{k}")
        C("rub", f"{k}: Kontext allein vs nichts", f"seqclass_ctx_norub_{k}", f"norub_{k}")
        for var, lab in (("gate_ctx", "GATE"), ("bidirfull_ctx", "bidir"), ("seqclass_ctx", "fester Kopf")):
            C("K", f"{k} ctx: {lab} vs CONDIFF", f"{var}_{k}", f"condiff_ctx_{k}", True)
            C("K5", f"{k} ctx: {lab} vs CONDIFF (5S)", f"{var}_{k}_5", f"condiff_ctx_{k}_5", True)
    C("rq1", "3b: Span vs fester Kopf", "condiff_3b", "seqclass_3b")
    if bm == "scientsbank":
        C("rq1", "1b: Span vs fester Kopf", "condiff_1b", "seqclass_1b")
    C("anker", "3b: t-concat vs CONCAT", "tconcat_3b", "concat_3b")
    C("bidir", "3b: bidir vs kausal", "bidirfull_3b", "condiff_3b")
    C("groesse", "ctx: 3B vs 1B", "condiff_ctx_3b", "condiff_ctx_1b")


def conf(y, p, K):
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K).astype(float)


def qwk_v(O):
    K = O.shape[-1]
    nn = O.sum((-1, -2))
    W = (np.subtract.outer(np.arange(K), np.arange(K)) ** 2).astype(float)
    E = O.sum(-1)[..., :, None] * O.sum(-2)[..., None, :] / nn[..., None, None]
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
        cache[(run, split)] = df.sort_values("id").reset_index(drop=True)
    return cache[(run, split)]


def rule(a, b):
    d = float(np.mean(a) - np.mean(b))
    r = max(np.ptp(a), np.ptp(b))
    disj = max(a) < min(b) or max(b) < min(a)
    return d, ("Effekt" if abs(d) > r else ("Indiz" if disj else "---"))


def evaluate(A, Bg, split):
    runs = A + Bg
    nA = len(A)
    dfs = [load(r, split) for r in runs]
    y = dfs[0]["labels"].values.astype(int)
    q = dfs[0]["question_id"].values
    for df, r in zip(dfs, runs):
        assert (df["id"].values == dfs[0]["id"].values).all() and (df["labels"].values == y).all(), r
    Pp = [df["pred_id"].values.astype(int) for df in dfs]
    K = int(max(y.max(), max(p.max() for p in Pp))) + 1
    Of = np.stack([conf(y, p, K) for p in Pp])
    fq, ff = qwk_v(Of), f1_v(Of)
    dq, vq = rule(fq[:nA], fq[nA:])
    df_, vf = rule(ff[:nA], ff[nA:])
    uq = np.unique(q)
    qidx = np.searchsorted(uq, q)
    Cq = np.zeros((len(runs), len(uq), K, K))
    for j, p in enumerate(Pp):
        np.add.at(Cq[j], (qidx, y, p), 1.0)
    W = np.stack([np.bincount(rng.integers(0, len(uq), len(uq)), minlength=len(uq)) for _ in range(B)]).astype(float)
    bq = qwk_v(np.einsum("bq,rqkl->brkl", W, Cq))
    db = bq[:, :nA].mean(1) - bq[:, nA:].mean(1)
    lo, hi = np.percentile(db, [2.5, 97.5])
    return dict(mA=float(np.mean(fq[:nA])), rA=float(np.ptp(fq[:nA])), mB=float(np.mean(fq[nA:])),
                rB=float(np.ptp(fq[nA:])), d=dq, v=vq, df1=df_, vf1=vf, lo=lo, hi=hi,
                sec="ja" if lo > 0 or hi < 0 else "nein",
                fA=float(np.mean(ff[:nA])), fB=float(np.mean(ff[nA:])))


rows = []
for sect, label, bm, oA, oB, nA_, nB_ in COMPS:
    for split in SPL[bm]:
        row = dict(sect=sect, vergleich=label, bm=bm[:4], split=split)
        if oA is not None:
            e = evaluate(oA, oB, split)
            row.update({f"alt_{k}": v for k, v in e.items() if k in ("d", "v", "df1", "vf1", "sec")})
        e = evaluate(nA_, nB_, split)
        row.update({f"neu_{k}": v for k, v in e.items()})
        rows.append(row)
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "gutachten_alt_neu.csv"), index=False)
pd.set_option("display.width", 300)
pd.set_option("display.max_rows", 500)
pd.set_option("display.max_columns", 50)
cols = ["sect", "vergleich", "bm", "split", "alt_d", "alt_v", "alt_df1", "alt_vf1", "alt_sec",
        "neu_mA", "neu_rA", "neu_mB", "neu_rB", "neu_d", "neu_v", "neu_df1", "neu_vf1", "neu_lo", "neu_hi", "neu_sec"]
txt = res[cols].to_string(index=False, float_format=lambda v: f"{v:+.3f}", na_rep="")
with io.open(os.path.join(OUT, "gutachten_alt_neu.txt"), "w", encoding="utf-8") as f:
    f.write(txt)

# Bilanz fuer die Arbeit (nur Vergleiche, die es vorher gab)
old = res[res["alt_v"].notna()]
def agree(prefix, df):
    return int((df[f"{prefix}_v"] == df[f"{prefix}_vf1"]).sum())
print(f"betroffene Vergleiche (Zellen): {len(old)}")
print(f"  gleiches Urteil QWK/F1  alt {agree('alt', old)}  neu {agree('neu', old)}")
print(f"  Effekte QWK  alt {int((old['alt_v'] == 'Effekt').sum())} (gesichert {int(((old['alt_v'] == 'Effekt') & (old['alt_sec'] == 'ja')).sum())})"
      f"  neu {int((old['neu_v'] == 'Effekt').sum())} (gesichert {int(((old['neu_v'] == 'Effekt') & (old['neu_sec'] == 'ja')).sum())})")
new = res[res["alt_v"].isna() & (res["sect"] == "K")]
print(f"neue Kontextvergleiche (3 Saaten): {len(new)}, gleiches Urteil {agree('neu', new)}, "
      f"Effekte {int((new['neu_v'] == 'Effekt').sum())} (gesichert {int(((new['neu_v'] == 'Effekt') & (new['neu_sec'] == 'ja')).sum())})")

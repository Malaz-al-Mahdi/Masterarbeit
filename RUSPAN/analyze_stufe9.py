"""Comparisons for stage 9 (Dec 2026): DIFF and t-concat with Llama-3.2-1B, three seeds, Beetle and SciEntsBank.

For every comparison A vs B (three seeds each) and every test split:
means, ranges and the verdict of the evaluation rule under QWK and Macro-F1
(effect: |diff| > larger range, indication: ranges disjoint, otherwise ---),
plus a paired cluster bootstrap over the test questions (5000 resamples),
identical to analyze_cluster_bootstrap.py.
"""
import io, json, os
import numpy as np
import pandas as pd

R = "C:/Users/Malaz/Desktop/Studium/Frankfurt/Module/Master/1. Semester/Masterarbeit/results/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_cluster_bootstrap")
B = 5000
rng = np.random.default_rng(20261205)


def grp(path, name, base=None):
    d = path + "/"
    return [d + (base or name), d + name + "_seed1", d + name + "_seed2"]


def load(run, split):
    pre, sp = split.split(":") if ":" in split else ("", split)
    f = R + run + "/predictions/%stest_%s_predictions.csv" % (pre, sp)
    if not os.path.exists(f):
        pre = ""
        f = R + run + "/predictions/test_%s_predictions.csv" % sp
    df = pd.read_csv(f)
    df = df.sort_values("id").reset_index(drop=True)
    m = json.load(open(R + run + "/predictions/%stest_%s_metrics.json" % (pre, sp)))
    return df, m


def conf(y, p, K):
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K).astype(float)


def qwk_from_conf(O):
    K = O.shape[0]
    n = O.sum()
    W = (np.subtract.outer(np.arange(K), np.arange(K)) ** 2).astype(float)
    E = np.outer(O.sum(1), O.sum(0)) / n
    den = (W * E).sum()
    return 1.0 - (W * O).sum() / den if den > 0 else 0.0


def f1_from_conf(O):
    tp = np.diag(O)
    pred = O.sum(0)
    true = O.sum(1)
    present = (pred + true) > 0
    f1 = np.where(pred + true > 0, 2 * tp / np.maximum(pred + true, 1e-12), 0.0)
    return f1[present].mean()


def verdict(a, b):
    d = np.mean(a) - np.mean(b)
    ra, rb = max(a) - min(a), max(b) - min(b)
    if abs(d) > max(ra, rb):
        return "effect"
    if min(a) > max(b) or min(b) > max(a):
        return "indication"
    return "---"



def g(bench, bb, name, base=None):
    d = "%s/%s/" % (bench, bb)
    return [d + (base or name), d + name + "_seed1", d + name + "_seed2"]

SPL = {"beetle": ["ua", "uq"], "scientsbank": ["ua", "uq", "ud"]}
COMPS = []
def C(rq, label, bm, split, A, Bg):
    COMPS.append(dict(rq=rq, label=label, bench=bm, split=split, A=A, B=Bg))
for bm in ["beetle", "scientsbank"]:
    G = {f: g(bm, "llama1b", "%s_%s_llama1b" % (bm, f)) for f in ["condiff", "concat", "gate", "diff", "tconcat"]}
    if bm == "beetle":  # thesis group for Beetle CONDIFF 1B uses the verified rerun as seed 114514
        G["condiff"] = g(bm, "llama1b", "beetle_condiff_llama1b", "beetle_condiff_llama1b_seed114514_verified")
    for sp in SPL[bm]:
        C("RQ2", "diff_vs_condiff_1B", bm, sp, G["diff"], G["condiff"])
        C("RQ2", "diff_vs_concat_1B", bm, sp, G["diff"], G["concat"])
        C("RQ2", "diff_vs_gate_1B", bm, sp, G["diff"], G["gate"])
        C("RQ2", "tconcat_vs_concat_1B", bm, sp, G["tconcat"], G["concat"])
        C("RQ2", "tconcat_vs_condiff_1B", bm, sp, G["tconcat"], G["condiff"])

cache = {}
def get(run, split):
    k = (run, split)
    if k not in cache:
        cache[k] = load(run, split)
    return cache[k]

rows = []
log = io.open(os.path.join(OUT, "stufe9_log.txt"), "w", encoding="utf-8")
for c in COMPS:
    runs = c["A"] + c["B"]
    dfs = [get(r, c["split"]) for r in runs]
    ids = dfs[0][0]["id"].values
    for (df, m), r in zip(dfs, runs):
        assert (df["id"].values == ids).all(), ("id mismatch", r)
    q = dfs[0][0]["question_id"].values
    y = dfs[0][0]["labels"].values.astype(int)
    for df, _ in dfs:
        assert (df["labels"].values == y).all()
    P = [df["pred_id"].values.astype(int) for df, _ in dfs]
    K = int(max(y.max(), max(p.max() for p in P))) + 1
    fq, ff = [], []
    for (df, m), p, r in zip(dfs, P, runs):
        O = conf(y, p, K)
        a, b = qwk_from_conf(O), f1_from_conf(O)
        if abs(a - m["qwk"]) > 1e-6 or abs(b - m["f1"]) > 1e-6:
            log.write("MISMATCH %s %s qwk %.6f/%.6f f1 %.6f/%.6f\n" % (r, c["split"], a, m["qwk"], b, m["f1"]))
        fq.append(m["qwk"]); ff.append(m["f1"])
    uq = np.unique(q)
    qi = {u: i for i, u in enumerate(uq)}
    qidx = np.array([qi[v] for v in q])
    nQ = len(uq)
    Cq = np.zeros((len(runs), nQ, K, K))
    for j, p in enumerate(P):
        for i in range(nQ):
            sel = qidx == i
            Cq[j, i] = conf(y[sel], p[sel], K)
    bq = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, nQ, nQ), minlength=nQ).astype(float)
        Os = np.tensordot(w, Cq, axes=([0], [1]))
        vq = np.array([qwk_from_conf(O) for O in Os])
        bq[b] = vq[:3].mean() - vq[3:].mean()
    share0 = [float((p == 0).mean()) for p in P]
    rows.append(dict(rq=c["rq"], label=c["label"], bench=c["bench"], split=c["split"].split(":")[-1], nq=nQ, low_A=np.mean(share0[:3]), low_B=np.mean(share0[3:]), low_ref=float((y == 0).mean()),
                     mA_qwk=np.mean(fq[:3]), rA_qwk=max(fq[:3]) - min(fq[:3]),
                     mB_qwk=np.mean(fq[3:]), rB_qwk=max(fq[3:]) - min(fq[3:]),
                     d_qwk=np.mean(fq[:3]) - np.mean(fq[3:]), v_qwk=verdict(fq[:3], fq[3:]),
                     lo_qwk=np.percentile(bq, 2.5), hi_qwk=np.percentile(bq, 97.5),
                     d_f1=np.mean(ff[:3]) - np.mean(ff[3:]), v_f1=verdict(ff[:3], ff[3:]),
                     mA_f1=np.mean(ff[:3]), rA_f1=max(ff[:3]) - min(ff[:3]),
                     mB_f1=np.mean(ff[3:]), rB_f1=max(ff[3:]) - min(ff[3:])))
    log.write("done %s %s %s\n" % (c["label"], c["bench"], c["split"]))
    log.flush()
log.close()
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "stufe9.csv"), index=False)
cols = ["label", "bench", "split", "mA_qwk", "rA_qwk", "mB_qwk", "rB_qwk", "d_qwk", "v_qwk", "lo_qwk", "hi_qwk", "d_f1", "v_f1"]
with io.open(os.path.join(OUT, "stufe9.txt"), "w", encoding="utf-8") as f:
    f.write(res[cols].to_string(float_format=lambda v: "%.3f" % v))
print(res[cols].to_string(float_format=lambda v: "%.3f" % v))

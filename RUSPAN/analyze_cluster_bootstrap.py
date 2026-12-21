"""Paired cluster bootstrap over test questions for the main comparisons.

For each comparison A vs B (three seeds each) on one test split, questions are
resampled with replacement. On every resample, QWK and Macro-F1 are computed
for each of the six runs, averaged per condition, and the difference of the
means is stored. The 95% percentile interval of that difference is reported.
"""
import io, json, os, sys
import numpy as np
import pandas as pd

R = "C:/Users/Malaz/Desktop/Studium/Frankfurt/Module/Master/1. Semester/Masterarbeit/results/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_cluster_bootstrap")
B = 5000
rng = np.random.default_rng(20261130)


def grp(bench, bb, name, base=None):
    d = "%s/%s/" % (bench, bb)
    return [d + (base or name), d + name + "_seed1", d + name + "_seed2"]


def load(run, split):
    bench = run.split("/")[0]
    f = R + run + "/predictions/test_%s_predictions.csv" % split
    df = pd.read_csv(f)
    df = df.sort_values("id").reset_index(drop=True)
    m = json.load(open(R + run + "/predictions/test_%s_metrics.json" % split))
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


COMPS = []
def C(rq, label, bench, split, A, Bg, exp):
    COMPS.append(dict(rq=rq, label=label, bench=bench, split=split, A=A, B=Bg, exp=exp))

b1c = grp("beetle", "llama1b", "beetle_condiff_llama1b", "beetle_condiff_llama1b_seed114514_verified")
b1s = grp("beetle", "llama1b", "beetle_seqclass_llama1b")
b1sn = grp("beetle", "llama1b", "beetle_seqclass_norub_llama1b")
b1sc = grp("beetle", "llama1b", "beetle_seqclass_ctx_llama1b")
b1scn = grp("beetle", "llama1b", "beetle_seqclass_ctx_norub_llama1b")
b1bi = grp("beetle", "llama1b", "beetle_bidirfull_llama1b")
b3c = grp("beetle", "llama3b", "beetle_condiff_llama3b")
b3bi = grp("beetle", "llama3b", "beetle_bidirfull_llama3b")
b7c = grp("beetle", "mistral7b", "beetle_condiff_mistral7b")
b7bi = grp("beetle", "mistral7b", "beetle_bidirfull_mistral7b")
s1c = grp("scientsbank", "llama1b", "scientsbank_condiff_llama1b")
s1s = grp("scientsbank", "llama1b", "scientsbank_seqclass_llama1b")
s1sn = grp("scientsbank", "llama1b", "scientsbank_seqclass_norub_llama1b")
s1sc = grp("scientsbank", "llama1b", "scientsbank_seqclass_ctx_llama1b")
s1scn = grp("scientsbank", "llama1b", "scientsbank_seqclass_ctx_norub_llama1b")
s3c = grp("scientsbank", "llama3b", "scientsbank_condiff_llama3b")
s3s = grp("scientsbank", "llama3b", "scientsbank_seqclass_llama3b", "scientsbank_seqclass_llama3b_tf5161")
s3sn = grp("scientsbank", "llama3b", "scientsbank_seqclass_norub_llama3b")
s3bi = grp("scientsbank", "llama3b", "scientsbank_bidirfull_llama3b")
s7c = grp("scientsbank", "mistral7b", "scientsbank_condiff_mistral7b")
s7s = grp("scientsbank", "mistral7b", "scientsbank_seqclass_mistral7b")
s7sn = grp("scientsbank", "mistral7b", "scientsbank_seqclass_norub_mistral7b")
a1c = grp("asap", "llama1b", "asap_condiff_llama1b")
a3c = grp("asap", "llama3b", "asap_condiff_llama3b")
a7c = grp("asap", "mistral7b", "asap_condiff_mistral7b")

# RQ1: span alignment vs fixed head (all cells)
for bb, (c, s), splits, exps in [
    ("1B", (b1c, b1s), ["ua", "uq"], [0.088, 0.054]),
    ("3B", (b3c, grp("beetle", "llama3b", "beetle_seqclass_llama3b")), ["ua", "uq"], [0.008, 0.027]),
    ("7B", (b7c, grp("beetle", "mistral7b", "beetle_seqclass_mistral7b")), ["ua", "uq"], [-0.032, 0.003]),
]:
    for sp, e in zip(splits, exps):
        C("RQ1", "span_vs_fixed_" + bb, "beetle", sp, c, s, e)
for bb, (c, s), exps in [("1B", (s1c, s1s), [0.021, -0.011, 0.026]),
                         ("3B", (s3c, s3s), [-0.011, -0.004, -0.024]),
                         ("7B", (s7c, s7s), [-0.010, 0.013, -0.014])]:
    for sp, e in zip(["ua", "uq", "ud"], exps):
        C("RQ1", "span_vs_fixed_" + bb, "scientsbank", sp, c, s, e)
# no task information at all (rubric only vs nothing)
for bb, (s, sn), exps in [("1B", (s1s, s1sn), [0.235, 0.520, 0.361]),
                          ("3B", (s3s, s3sn), [0.255, 0.528, 0.440]),
                          ("7B", (s7s, s7sn), [0.257, 0.604, 0.477])]:
    for sp, e in zip(["ua", "uq", "ud"], exps):
        C("RQ1", "rubric_vs_none_" + bb, "scientsbank", sp, s, sn, e)
# 2x2 design, 1B
for sp, e in zip(["ua", "uq", "ud"], [0.100, 0.060, 0.077]):
    C("RQ1", "context_vs_rubric", "scientsbank", sp, s1scn, s1s, e)
for sp, e in zip(["ua", "uq"], [0.157, 0.150]):
    C("RQ1", "context_vs_rubric", "beetle", sp, b1scn, b1s, e)
for sp, e in zip(["ua", "uq", "ud"], [0.088, 0.075, 0.083]):
    C("RQ1", "context_added", "scientsbank", sp, s1sc, s1s, e)
for sp, e in zip(["ua", "uq"], [0.120, 0.102]):
    C("RQ1", "context_added", "beetle", sp, b1sc, b1s, e)
for sp, e in zip(["ua", "uq", "ud"], [-0.012, 0.015, 0.006]):
    C("RQ1", "rubric_added", "scientsbank", sp, s1sc, s1scn, e)
for sp, e in zip(["ua", "uq"], [-0.036, -0.048]):
    C("RQ1", "rubric_added", "beetle", sp, b1sc, b1scn, e)
# RQ2: bidirectional vs causal
for sp, e in zip(["ua", "uq"], [0.036, -0.016]):
    C("RQ2", "bidir_vs_causal_1B", "beetle", sp, b1bi, b1c, e)
for sp, e in zip(["ua", "uq"], [-0.073, -0.186]):
    C("RQ2", "bidir_vs_causal_3B", "beetle", sp, b3bi, b3c, e)
for sp, e in zip(["ua", "uq", "ud"], [0.032, 0.060, 0.008]):
    C("RQ2", "bidir_vs_causal_3B", "scientsbank", sp, s3bi, s3c, e)
for sp, e in zip(["ua", "uq"], [0.023, -0.089]):
    C("RQ2", "bidir_vs_causal_7B", "beetle", sp, b7bi, b7c, e)
# RQ2: backbone size
for lab, small, cells in [("7B_vs_1B", (a1c, b1c, s1c), None), ("7B_vs_3B", (a3c, b3c, s3c), None)]:
    a, b, s = small
    C("RQ2", lab, "asap", "ua", a7c, a, None)
    for sp in ["ua", "uq"]:
        C("RQ2", lab, "beetle", sp, b7c, b, None)
    for sp in ["ua", "uq", "ud"]:
        C("RQ2", lab, "scientsbank", sp, s7c, s, None)

cache = {}
def get(run, split):
    k = (run, split)
    if k not in cache:
        cache[k] = load(run, split)
    return cache[k]

rows = []
log = io.open(os.path.join(OUT, "cluster_boot_log.txt"), "w", encoding="utf-8")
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
    # check against stored metrics
    full_q, full_f = [], []
    for (df, m), p, r in zip(dfs, P, runs):
        O = conf(y, p, K)
        fq, ff = qwk_from_conf(O), f1_from_conf(O)
        full_q.append(fq); full_f.append(ff)
        if abs(fq - m["qwk"]) > 1e-6 or abs(ff - m["f1"]) > 1e-6:
            log.write("MISMATCH %s %s qwk %.6f/%.6f f1 %.6f/%.6f\n" % (r, c["split"], fq, m["qwk"], ff, m["f1"]))
    dq = np.mean(full_q[:3]) - np.mean(full_q[3:])
    dfm = np.mean(full_f[:3]) - np.mean(full_f[3:])
    if c["exp"] is not None and abs(round(dq, 3) - c["exp"]) > 0.0015:
        log.write("EXPECT %s %s %s got %.4f exp %.3f\n" % (c["label"], c["bench"], c["split"], dq, c["exp"]))
    # per-question confusion matrices
    uq = np.unique(q)
    qi = {u: i for i, u in enumerate(uq)}
    qidx = np.array([qi[v] for v in q])
    nQ = len(uq)
    Cq = np.zeros((len(runs), nQ, K, K))
    for j, p in enumerate(P):
        for i in range(nQ):
            sel = qidx == i
            Cq[j, i] = conf(y[sel], p[sel], K)
    bq = np.empty(B); bf = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, nQ, nQ), minlength=nQ).astype(float)
        Os = np.tensordot(w, Cq, axes=([0], [1]))  # runs x K x K
        vq = np.array([qwk_from_conf(O) for O in Os])
        vf = np.array([f1_from_conf(O) for O in Os])
        bq[b] = vq[:3].mean() - vq[3:].mean()
        bf[b] = vf[:3].mean() - vf[3:].mean()
    rows.append(dict(rq=c["rq"], label=c["label"], bench=c["bench"], split=c["split"], nq=nQ, n=len(y),
                     d_qwk=dq, lo_qwk=np.percentile(bq, 2.5), hi_qwk=np.percentile(bq, 97.5),
                     d_f1=dfm, lo_f1=np.percentile(bf, 2.5), hi_f1=np.percentile(bf, 97.5)))
    log.write("done %s %s %s\n" % (c["label"], c["bench"], c["split"]))
    log.flush()
log.close()
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "cluster_boot.csv"), index=False)
with io.open(os.path.join(OUT, "cluster_boot.txt"), "w", encoding="utf-8") as f:
    f.write(res.to_string(float_format=lambda v: "%.3f" % v))
print("ok")

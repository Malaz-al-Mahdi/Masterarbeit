"""Zusatzanalysen ohne neues Training (Runde 9).

1. Stance: gepaarter Bootstrap ueber die Tweets (UA, UQ), Macro-F1 und F_avg.
2. Transfer: Laengenkontrolle. Rangkorrelation zwischen Antwortlaenge und
   vorhergesagter Stufe, auch innerhalb der Referenzstufen, verglichen mit den
   Modellen, die auf dem Zielbenchmark trainiert wurden.
3. Gepoolte Varianz: Seed-Varianz je Benchmark, Split und Backbone ueber alle
   Gruppen aus Anhang A gepoolt, t-Test mit gepoolter Varianz und Holm-Korrektur
   fuer die Hauptvergleiche aus Kapitel 5.

Aufruf aus dem Ordner RUSPAN:  python analyze_runde9.py
"""
import io, json, os
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(BASE, "..", "results")
D = os.path.join(BASE, "asag_benchmarks")
OUT = os.path.join(BASE, "results_cluster_bootstrap")
B = 5000
rng = np.random.default_rng(20261220)
out = io.open(os.path.join(OUT, "runde9.txt"), "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); out.write(s + "\n")

def preds(path, split, pre=""):
    df = pd.read_csv(os.path.join(R, path, "predictions", f"{pre}test_{split}_predictions.csv"))
    return df.sort_values("id").reset_index(drop=True)

def conf(y, p, K):
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K).astype(float)

def f1s(O):  # per class F1, O: (..., K, K)
    tp = np.diagonal(O, axis1=-2, axis2=-1)
    s = O.sum(-2) + O.sum(-1)
    return np.where(s > 0, 2 * tp / np.maximum(s, 1e-12), 0.0)

# ---------------------------------------------------------------- 1. Stance
say("=== 1. Stance: gepaarter Bootstrap ueber Tweets, B=%d" % B)
AG, NO, FA = 0, 1, 2
def stance_runs(bb, var):
    st = f"stance/{bb}/stance_{var}_{bb}"
    return [st, st + "_seed1", st + "_seed2"]
for bb in ("llama1b", "llama3b"):
    for la, lb, a, b in (("span", "fester Kopf", "condiff", "seqclass"),
                         ("mit Beschr.", "ohne Beschr.", "seqclass", "seqclass_norub")):
        for sp in ("ua", "uq"):
            runs = stance_runs(bb, a) + stance_runs(bb, b)
            dfs = [preds(r, sp) for r in runs]
            y = dfs[0]["labels"].values.astype(int)
            for d in dfs:
                assert (d["labels"].values == y).all()
            P = [d["pred_id"].values.astype(int) for d in dfs]
            n = len(y)
            # Zaehlmatrix je Tweet als One-hot ueber (y, p)
            idx = np.stack([y * 3 + p for p in P])            # runs x n
            W = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float)  # B x n
            Os = np.stack([np.stack([np.bincount(idx[r], weights=w, minlength=9) for r in range(len(runs))]) for w in W[:0]]) if False else None
            # effizient: Gewichte je (run, zelle)
            onehot = np.zeros((len(runs), n, 9))
            for r in range(len(runs)):
                onehot[r, np.arange(n), idx[r]] = 1.0
            Os = np.einsum("bn,rnc->brc", W, onehot).reshape(B, len(runs), 3, 3)
            F = f1s(Os)
            mf1 = F.mean(-1)
            favg = (F[..., AG] + F[..., FA]) / 2
            Ofull = np.stack([conf(y, p, 3) for p in P]); Ff = f1s(Ofull)
            full_m, full_a = Ff.mean(-1), (Ff[:, AG] + Ff[:, FA]) / 2
            for name, full, bs in (("Macro-F1", full_m, mf1), ("F_avg", full_a, favg)):
                d = full[:3].mean() - full[3:].mean()
                db = bs[:, :3].mean(1) - bs[:, 3:].mean(1)
                lo, hi = np.percentile(db, [2.5, 97.5])
                say(f"{bb} {la} vs {lb} {sp.upper()} n={n} {name}: d={d:+.3f} 95%-KI [{lo:+.3f}, {hi:+.3f}] "
                    f"{'gesichert' if lo > 0 or hi < 0 else 'nicht gesichert'}  (Mittel A {full[:3].mean():.3f}, B {full[3:].mean():.3f})")

# ---------------------------------------------------------------- 2. Laenge
say("\n=== 2. Transfer: Laengenkontrolle (Woerter je Antwort)")
def wl(s):
    return len(str(s).split())
asap = pd.read_csv(os.path.join(D, "asap_sas", "train.csv"))
asap["len"] = asap["answer"].map(wl)
rs = []
for q, g in asap.groupby("question_id"):
    rs.append(stats.spearmanr(g["len"], g["level"]).correlation)
say(f"ASAP-SAS Training: Median Laenge {asap['len'].median():.0f} Woerter, Spearman(Laenge, Stufe) je Aufgabe "
    f"Median {np.median(rs):.2f} (Bereich {min(rs):.2f} bis {max(rs):.2f})")

def partial_rho(x, p, y):
    """Spearman zwischen x und p innerhalb der Referenzstufen y (gewichtet nach Groesse)."""
    vals, ws = [], []
    for k in np.unique(y):
        m = y == k
        if m.sum() > 10 and np.unique(p[m]).size > 1:
            vals.append(stats.spearmanr(x[m], p[m]).correlation); ws.append(m.sum())
    return np.average(vals, weights=ws) if vals else np.nan

rows = []
for bm, sps in (("beetle", ("ua", "uq")), ("scientsbank", ("ua", "uq", "ud"))):
    for sp in sps:
        t = pd.read_csv(os.path.join(D, bm, f"test_{sp}.csv"))
        t["len"] = t["answer"].map(wl)
        t = t.sort_values("id").reset_index(drop=True)
        rho_gold = stats.spearmanr(t["len"], t["level"]).correlation
        for bb in ("llama1b", "llama3b", "mistral7b"):
            for kind, runs, pre in (
                ("Transfer", [f"asap/{bb}/transfer_asap_condiff_{bb}" + s for s in ("", "_seed1", "_seed2")], bm + "_"),
                ("in-domain", [f"{bm}/{bb}/{bm}_condiff_{bb}" + s for s in ("", "_seed1", "_seed2")], "")):
                if kind == "in-domain" and bm == "beetle" and bb == "llama1b":
                    runs[0] = f"{bm}/{bb}/beetle_condiff_llama1b_seed114514_verified"
                if not all(os.path.isdir(os.path.join(R, r)) for r in runs):
                    continue
                rp, rw, low = [], [], []
                for r in runs:
                    d = preds(r, sp, pre)
                    assert (d["id"].astype(str).values == t["id"].astype(str).values).all(), r
                    p = d["pred_id"].values.astype(int)
                    rp.append(stats.spearmanr(t["len"], p).correlation)
                    rw.append(partial_rho(t["len"].values, p, t["level"].values))
                    low.append((p == 0).mean())
                rows.append(dict(bm=bm, split=sp, bb=bb, kind=kind, n=len(t), len_med=t["len"].median(),
                                 rho_gold=rho_gold, rho_pred=np.mean(rp), rho_within=np.nanmean(rw),
                                 share_lowest=np.mean(low), gold_lowest=(t["level"] == 0).mean()))
L = pd.DataFrame(rows)
pd.set_option("display.width", 250)
say(L.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
L.to_csv(os.path.join(OUT, "runde9_laenge.csv"), index=False)

# ---------------------------------------------------------------- 3. Gepoolte Varianz
say("\n=== 3. Gepoolte Seed-Varianz (Gruppen aus Anhang A), t-Test mit gepoolter Varianz, Holm")
M = {}
for root, dirs, files in os.walk(R):
    if os.path.basename(root) == "predictions":
        n = os.path.basename(os.path.dirname(root))
        for f in files:
            if f.endswith("_metrics.json") and "per_question" not in f:
                M.setdefault(n, {})[f[:-13]] = json.load(io.open(os.path.join(root, f)))

def s3(st): return [st, st + "_seed1", st + "_seed2"]
def v2(st): return [st + "_seed114514_v2", st + "_seed1_v2", st + "_seed2_v2"]
def b2(st): return [st + "_seed114514_v2", st + "_seed1", st + "_seed2"]
def tf(st, base="_seed114514_v2"): return [st + base, st + "_seed1_tf4576", st + "_seed2_tf4576"]
KIND = {"s3": s3, "v2": v2, "b2": b2, "tf": tf,
        "tfn": lambda st: [st + "_tf4576", st + "_seed1_tf4576", st + "_seed2_tf4576"],
        "ver": lambda st: [st + "_seed114514_verified", st + "_seed1", st + "_seed2"]}
def G(var, m, kind="s3"):
    o = {}
    for b in ("beetle", "scientsbank"):
        k = kind[b] if isinstance(kind, dict) else kind
        if k: o[b] = KIND[k](f"{b}_{var}_{m}")
    return o
g = {
 "1b_condiff": G("condiff", "llama1b", {"beetle": "ver", "scientsbank": "s3"}),
 "1b_concat": G("concat", "llama1b"), "1b_diff": G("diff", "llama1b"), "1b_gate": G("gate", "llama1b"),
 "1b_tconcat": G("tconcat", "llama1b", {"beetle": "b2", "scientsbank": "s3"}),
 "1b_bidir": G("bidirfull", "llama1b"),
 "1b_head": G("seqclass", "llama1b", {"beetle": "b2", "scientsbank": "tf"}),
 "1b_norub": G("seqclass_norub", "llama1b", {"beetle": "b2", "scientsbank": "tf"}),
 "1b_condiff_ctx": G("condiff_ctx", "llama1b"), "1b_gate_ctx": G("gate_ctx", "llama1b"),
 "1b_bidir_ctx": G("bidirfull_ctx", "llama1b"),
 "1b_head_ctx": G("seqclass_ctx", "llama1b", {"beetle": "b2", "scientsbank": "s3"}),
 "1b_ctx_norub": G("seqclass_ctx_norub", "llama1b"),
 "3b_condiff": G("condiff", "llama3b"), "3b_condiff_v2": G("condiff", "llama3b", "v2"),
 "3b_concat": G("concat", "llama3b"), "3b_diff": G("diff", "llama3b"), "3b_gate": G("gate", "llama3b"),
 "3b_tconcat": G("tconcat", "llama3b", "tf"), "3b_bidir": G("bidirfull", "llama3b", "tf"),
 "3b_head": G("seqclass", "llama3b", {"beetle": "s3", "scientsbank": "tf"}),
 "3b_norub": G("seqclass_norub", "llama3b", {"beetle": "s3", "scientsbank": "tfn"}),
 "3b_condiff_ctx": G("condiff_ctx", "llama3b", "v2"), "3b_gate_ctx": G("gate_ctx", "llama3b"),
 "3b_bidir_ctx": G("bidirfull_ctx", "llama3b"), "3b_head_ctx": G("seqclass_ctx", "llama3b", "v2"),
 "3b_ctx_norub": G("seqclass_ctx_norub", "llama3b", "v2"),
 "7b_condiff": G("condiff", "mistral7b"), "7b_concat": G("concat", "mistral7b"), "7b_gate": G("gate", "mistral7b"),
 "7b_bidir": G("bidirfull", "mistral7b"), "7b_head": G("seqclass", "mistral7b"),
 "7b_norub": G("seqclass_norub", "mistral7b", {"beetle": None, "scientsbank": "s3"}),
}
SPL = {"beetle": ("test_ua", "test_uq"), "scientsbank": ("test_ua", "test_uq", "test_ud")}
# Hauptvergleiche (A, B, nur auf diesen Benchmarks)
CMP = []
for k in ("1b", "7b"):
    CMP += [(f"{k}_condiff", f"{k}_head"), (f"{k}_head", f"{k}_norub")]
CMP += [("3b_condiff", "3b_head", ("beetle",)), ("3b_condiff_v2", "3b_head", ("scientsbank",)), ("3b_head", "3b_norub")]
for k in ("1b", "3b"):
    CMP += [(f"{k}_ctx_norub", f"{k}_head"), (f"{k}_head_ctx", f"{k}_head"), (f"{k}_head_ctx", f"{k}_ctx_norub"),
            (f"{k}_condiff_ctx", f"{k}_head_ctx"), (f"{k}_gate_ctx", f"{k}_condiff_ctx"), (f"{k}_bidir_ctx", f"{k}_condiff_ctx")]
CMP += [("1b_condiff_ctx", "1b_condiff"), ("3b_condiff_ctx", "3b_condiff_v2"), ("3b_condiff_ctx", "1b_condiff_ctx")]
for v in ("concat", "diff", "gate", "tconcat"):
    CMP += [(f"1b_{v}", "1b_condiff"), (f"3b_{v}", "3b_condiff")]
CMP += [("7b_concat", "7b_condiff"), ("7b_gate", "7b_condiff"),
        ("1b_bidir", "1b_condiff"), ("3b_bidir", "3b_condiff_v2"), ("7b_bidir", "7b_condiff"),
        ("7b_condiff", "1b_condiff"), ("7b_condiff", "3b_condiff"), ("3b_condiff", "1b_condiff")]
def bbof(key): return key[:2]

def pooled(metric, stable):
    """Gepoolte Varianz je (Benchmark, Split, Backbone). stable: Gruppen mit
    vollstaendiger Bidirektionalitaet (dokumentierte Ausfaelle) gehen nicht in die
    Schaetzung ein und werden mit ihrer eigenen Varianz getestet."""
    ss, df_ = {}, {}
    for key, gg in g.items():
        if stable and "bidir" in key:
            continue
        for bm, runs in gg.items():
            for sp in SPL[bm]:
                v = np.array([M[r][sp][metric] for r in runs])
                s = (bm, sp, bbof(key))
                ss[s] = ss.get(s, 0.0) + ((v - v.mean()) ** 2).sum(); df_[s] = df_.get(s, 0) + len(v) - 1
    return {s: np.sqrt(ss[s] / df_[s]) for s in ss}, df_

def holm(p):
    m = len(p); order = np.argsort(p); h = np.zeros(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j])); h[j] = run
    return h

for metric in ("qwk", "f1"):
    res = []
    for c in CMP:
        a, b = c[0], c[1]
        bms = c[2] if len(c) > 2 else ("beetle", "scientsbank")
        for bm in bms:
            if bm not in g[a] or bm not in g[b]:
                continue
            for sp in SPL[bm]:
                va = np.array([M[r][sp][metric] for r in g[a][bm]]); vb = np.array([M[r][sp][metric] for r in g[b][bm]])
                d = va.mean() - vb.mean(); w = max(np.ptp(va), np.ptp(vb))
                verd = "Effekt" if abs(d) > w else ("Indiz" if va.max() < vb.min() or vb.max() < va.min() else "---")
                res.append(dict(a=a, b=b, bm=bm, sp=sp[5:], d=d, regel=verd, va=va, vb=vb, spl=sp))
    T = pd.DataFrame(res)
    for tag, stable in (("alle", False), ("stabil", True)):
        sd, df_ = pooled(metric, stable)
        if not stable:
            allsd = np.sqrt(sum(sd[s] ** 2 * df_[s] for s in sd) / sum(df_.values()))
        say(f"\n[{metric}/{tag}] gepoolte Seed-SD je Zelle " + ", ".join(f"{s[0][:3]} {s[1][5:]} {s[2]}: {sd[s]:.3f}" for s in sorted(sd)))
        ps = []
        for r in res:
            parts = []
            for key, v in ((r["a"], r["va"]), (r["b"], r["vb"])):
                st = (r["bm"], r["spl"], bbof(key))
                if stable and "bidir" in key:
                    parts.append((v.var(ddof=1) / 3, 2))
                else:
                    parts.append((sd[st] ** 2 / 3, df_[st]))
            var = parts[0][0] + parts[1][0]
            same = (not (stable and ("bidir" in r["a"] or "bidir" in r["b"]))) and bbof(r["a"]) == bbof(r["b"])
            dof = parts[0][1] if same else min(parts[0][1], parts[1][1])
            ps.append(2 * stats.t.sf(abs(r["d"]) / np.sqrt(var), dof))
        T["p_" + tag] = ps
        T["holm_" + tag] = holm(np.array(ps))
        T["sig_" + tag] = np.where(T["holm_" + tag] < 0.05, "ja", "nein")
        say(f"[{metric}/{tag}] {len(T)} Vergleiche, nach Holm:")
        say(pd.crosstab(T["regel"], T["sig_" + tag], margins=True).to_string())
        say("ohne Korrektur:"); say(pd.crosstab(T["regel"], np.where(T["p_" + tag] < 0.05, "ja", "nein"), margins=True).to_string())
    T = T.drop(columns=["va", "vb", "spl"])
    say(T.sort_values("p_alle").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    T.to_csv(os.path.join(OUT, f"runde9_gepoolt_{metric}.csv"), index=False)
out.close()

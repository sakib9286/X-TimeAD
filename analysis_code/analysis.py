"""Analysis for the X-TimeAD paper. Reads saved outputs only; trains nothing.

Every method is run with seeds 42, 43 and 44. A machine's score is the mean over the three seeds,
and all tests treat the 28 machines as paired units. SDs are over the three seed-level means.
Writes numbers.txt, CSVs and every LaTeX table body used in the manuscript.

usage: python analysis.py <results_dir> <smd_dir> <out_dir> <tables_dir>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr, friedmanchisquare

RES, SMD, OUT, TAB = map(Path, sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 43, 44]
M = ["X-TimeAD", "PCA", "LSTM-AE", "IF", "USAD", "AnomalyTransformer"]
B = ["IF", "PCA", "LSTM-AE", "USAD", "AnomalyTransformer"]
NAME = {"IF": r"Isolation Forest", "PCA": "PCA", "LSTM-AE": r"LSTM-AE", "USAD": r"USAD",
        "AnomalyTransformer": "Anomaly Transformer", "X-TimeAD": "X-TimeAD"}
CITE = {"IF": r"~\cite{liu2012iforest}", "PCA": "", "LSTM-AE": r"~\cite{hochreiter1997lstm}", "USAD": r"~\cite{audibert2020usad}",
        "AnomalyTransformer": r"~\cite{xu2022anomalytransformer}", "X-TimeAD": ""}
key = lambda p: [int(x) for x in p.stem.split("-")[1:]]
MACH = [f.stem for f in sorted((RES / "main_seed42" / "machines").glob("*.json"), key=key)]
J = {(s, m): json.load(open(RES / f"main_seed{s}" / "machines" / f"{m}.json")) for s in SEEDS for m in MACH}
for s in SEEDS:
    for m in MACH:
        a = json.load(open(RES / f"at_seed{s}" / "machines" / f"{m}.json")); d = J[s, m]
        assert a["n_windows"] == d["n_windows"]
        d["detection"].update(a["detection"]); d["train_time_s"].update(a["train_time_s"])
        for x, y in zip(d["segments"], a["segments"]):
            assert (x["start"], x["end"]) == (y["start"], y["end"]); x["AnomalyTransformer"] = y["AnomalyTransformer"]
assert len(MACH) == 28
J1 = {m: J[42, m] for m in MACH}
log = open(OUT / "numbers.txt", "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
def rows(name, L): (TAB / name).write_text("\n".join(L) + "\n")
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj
def ptex(p): return r"$<10^{-4}$" if p < 1e-4 else (f"{p:.4f}" if p < 1e-3 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}")

# ---------------------------------------------------------------- dataset
nt = [J1[m]["n_test"] for m in MACH]; ntr = [J1[m]["n_train"] for m in MACH]
ar = [J1[m]["n_anom_points"] / J1[m]["n_test"] * 100 for m in MACH]
say(f"== dataset: machines {len(MACH)}; train {min(ntr)}-{max(ntr)}; test {min(nt)}-{max(nt)}; anomaly {min(ar):.2f}-{max(ar):.2f}%; "
    f"test windows {sum(J1[m]['n_windows'] for m in MACH)}; anomalous {sum(J1[m]['n_anom_windows'] for m in MACH)}")
G = []
for g in ["1", "2", "3", "All"]:
    ms = MACH if g == "All" else [m for m in MACH if m.split("-")[1] == g]
    a = [J1[m]["n_train"] for m in ms]; r = [J1[m]["n_anom_points"] / J1[m]["n_test"] * 100 for m in ms]
    if g == "All": G.append(r"\midrule")
    G.append(f"{'All' if g=='All' else 'Group '+g} & {len(ms)} & {min(a):,}--{max(a):,} & {min(r):.2f}--{max(r):.2f} & "
             f"{sum(len(J1[m]['segments']) for m in ms)} & {sum(J1[m]['n_windows'] for m in ms):,} \\\\")
rows("tab_dataset_rows.tex", G)

# ---------------------------------------------------------------- detection
R = []
for (s, m), d in J.items():
    for k in M:
        r = d["detection"][k]
        R.append(dict(seed=s, machine=m, method=k, lf_p=r["pct999_precision"], lf_r=r["pct999_recall"], lf_f1=r["pct999_f1"],
                      **{c: r[c] for c in ["precision", "recall", "f1", "auc", "ap", "pt_f1", "pt_auc"]}))
D3 = pd.DataFrame(R); D = D3.groupby(["machine", "method"]).mean(numeric_only=True).drop(columns="seed").reset_index()
D3.to_csv(OUT / "detection_all_seeds.csv", index=False); D.to_csv(OUT / "detection_machine_mean.csv", index=False)
cols = ["precision", "recall", "f1", "auc", "ap", "lf_p", "lf_r", "lf_f1"]
sm = D3.groupby(["method", "seed"])[cols + ["pt_f1", "pt_auc"]].mean() * 100
mean, sd = sm.groupby("method").mean().loc[M], sm.groupby("method").std(ddof=1).loc[M]
say("\n== mean % (28 machines, 3 seeds)"); say(mean.round(2).to_string()); say("== SD over seeds"); say(sd.round(2).to_string())
med = (D.groupby("method")[cols].median().loc[M] * 100); say("== median over machines"); say(med.round(2).to_string())
pd.concat({"mean": mean, "sd": sd}, axis=1).round(3).to_csv(OUT / "detection_summary.csv")
L = []
for k in B + ["X-TimeAD"]:
    c = []
    for q in cols:
        t = f"{mean.loc[k, q]:.2f}"
        t = r"\textbf{%s}" % t if round(mean.loc[k, q], 2) == round(mean[q].max(), 2) else t
        c.append(r"\makecell{%s\\[-1pt]{\scriptsize$\pm$%.2f}}" % (t, sd.loc[k, q]))
    L.append(f"{NAME[k]}{CITE[k]} & " + " & ".join(c) + r" \\[5pt]")
rows("tab_detection_rows.tex", L)

st, W = {}, []
say("\n== Friedman, ranks, wins, Wilcoxon (Holm over 5 baselines)")
for q in ["f1", "auc", "ap", "lf_f1", "lf_r", "lf_p"]:
    pv = D.pivot(index="machine", columns="method", values=q)[M].loc[MACH]
    fr = friedmanchisquare(*[pv[k] for k in M]); rk = pv.rank(axis=1, ascending=False).mean()
    ties = (pv.eq(pv.max(axis=1), axis=0)).sum(); ps = [wilcoxon(pv["X-TimeAD"], pv[b]).pvalue for b in B]; ph = holm(ps)
    say(f"{q}: Friedman chi2={fr.statistic:.2f} p={fr.pvalue:.2g}; ranks {rk.round(2).to_dict()}; wins {ties.to_dict()}")
    rk.to_csv(OUT / f"ranks_{q}.csv")
    for b, p, h in zip(B, ps, ph):
        d = pv["X-TimeAD"] - pv[b]; st[q, b] = (int((d > 0).sum()), d.mean() * 100, h)
        say(f"   vs {b:18s} better {int((d>0).sum())}/28 diff {d.mean()*100:+.2f} p={p:.2g} holm={h:.2g}")
        W.append(dict(metric=q, baseline=b, better=int((d > 0).sum()), diff=d.mean() * 100, p=p, p_holm=h))
pd.DataFrame(W).to_csv(OUT / "wilcoxon.csv", index=False)
CD = 2.850 * np.sqrt(6 * 7 / (6 * 28)); say(f"Nemenyi CD (k=6, N=28, a=0.05, q=2.850) = {CD:.3f}")
for nm, qs in [("tab_wilcoxon_bestf1_rows.tex", ["f1", "auc"]), ("tab_wilcoxon_labelfree_rows.tex", ["lf_f1", "lf_r"])]:
    rows(nm, [f"{NAME[b]} & " + " & ".join(f"{st[q,b][0]} & ${st[q,b][1]:+.2f}$ & {ptex(st[q,b][2])}" for q in qs) + r" \\" for b in B])
for s in SEEDS:
    pv = D3[D3.seed == s].pivot(index="machine", columns="method", values="lf_f1")[M]
    say(f"   seed {s}: label-free F1 wins {pv.eq(pv.max(axis=1), axis=0).sum().to_dict()} ranks {pv.rank(axis=1, ascending=False).mean().round(2).to_dict()}")
SDm = D3.groupby(["machine", "method"])[["f1", "auc", "lf_f1"]].std(ddof=1).groupby("method").median() * 100
say("median per-machine SD over seeds"); say(SDm.round(2).to_string())
# per-machine appendix
L = []
for m in MACH:
    c = [m.replace("machine-", "")]
    for q in ["f1", "auc", "lf_f1"]:
        v = D[D.machine == m].set_index("method")[q] * 100
        c += [(r"\textbf{%.1f}" if v[k] == v.max() else "%.1f") % v[k] for k in M]
    L.append(" & ".join(c) + r" \\")
rows("tab_per_machine_rows.tex", L)

# ---------------------------------------------------------------- segments
sg = pd.concat([pd.DataFrame([dict(machine=m, i=i, **x) for i, x in enumerate(J[s, m]["segments"])]) for s in SEEDS for m in MACH])
sg = sg.groupby(["machine", "i"]).mean().reset_index()
sg["bin"] = pd.cut(sg.length, [0, 10, 50, 200, 10**6], labels=["1-10", "11-50", "51-200", ">200"])
t = sg.groupby("bin", observed=True)[M].mean().mul(100); t["n"] = sg.groupby("bin", observed=True).size(); t.to_csv(OUT / "segment_length.csv")
say("\n== windows flagged inside labelled segments (%), best-F1 threshold"); say(t.round(1).to_string()); say(f"segments {len(sg)}, median length {sg.length.median()}")

# ---------------------------------------------------------------- anomaly magnitude
mag = {}
for m in MACH:
    tr = pd.read_csv(SMD / "train" / f"{m}.txt", header=None).values; te = pd.read_csv(SMD / "test" / f"{m}.txt", header=None).values
    y = pd.read_csv(SMD / "test_label" / f"{m}.txt", header=None).values.ravel()
    mu, sdv = tr.mean(0), tr.std(0); sdv[sdv == 0] = 1
    z = np.abs((te - mu) / sdv); mag[m] = dict(mag=float(np.median(z[y == 1].max(1))), nseg=int((np.diff(np.r_[0, y, 0]) == 1).sum()))
MG = pd.DataFrame(mag).T.loc[MACH]; f1 = D.pivot(index="machine", columns="method", values="f1").loc[MACH]
say("\n== gain vs magnitude / segment count")
for b in ["PCA", "LSTM-AE", "AnomalyTransformer"]:
    MG[f"gain_{b}"] = (f1["X-TimeAD"] - f1[b]) * 100
    for v in ["mag", "nseg"]:
        r = spearmanr(MG[v], MG[f"gain_{b}"]); say(f"spearman gain over {b} vs {v}: rho={r.statistic:.2f} p={r.pvalue:.3f}")
bad = MG[MG.gain_PCA < -10]; say(f"machines trailing PCA by >10 points: {len(bad)}, of which magnitude<5: {int((bad.mag < 5).sum())}; all machines with mag<5: {int((MG.mag < 5).sum())}")
MG.to_csv(OUT / "magnitude.csv")

# ---------------------------------------------------------------- explanations
E3 = pd.DataFrame([dict(seed=s, machine=m, **d["explain"]) for (s, m), d in J.items()])
E = E3.groupby("machine").mean(numeric_only=True).loc[MACH].reset_index()
A = ["Random", "RecError", "IG", "GradxInput", "SHAP"]
n = E3.groupby("seed")[["n_windows", "n_segments", "n_segments_total"]].sum(); say("\n== explanations"); say(n.to_string()); say(f"total windows {n.n_windows.sum()}")
ex = {}
for a in A:
    for h in ["hit100", "hit150"]:
        q = E3.groupby("seed")[f"{a}_{h}"].mean() * 100; ex[a, h] = (q.mean(), q.std(ddof=1))
    say(f"   {a:10s} HR100 {ex[a,'hit100'][0]:.2f}+-{ex[a,'hit100'][1]:.2f} HR150 {ex[a,'hit150'][0]:.2f}+-{ex[a,'hit150'][1]:.2f} del3_med {E[a+'_del3'].median()*100:.1f}")
AN = {"Random": "Random ranking & {} & {} & 0", "RecError": "Reconstruction error & {} & {} & 1", "IG": r"Integrated gradients~\cite{{sundararajan2017ig}} & {} & {} & 32",
      "GradxInput": r"Gradient$\times$input~\cite{{shrikumar2017deeplift}} & {} & {} & 1", "SHAP": r"SHAP (expected gradients)~\cite{{erion2021eg}} & {} & {} & 200"}
bst = {h: max(ex[a, h][0] for a in A) for h in ["hit100", "hit150"]}
cell = lambda a, h: ((r"\textbf{%.2f}" if ex[a, h][0] == bst[h] else "%.2f") % ex[a, h][0]) + r" $\pm$ %.2f" % ex[a, h][1]
rows("tab_hitrate_rows.tex", [AN[a].format(cell(a, "hit100"), cell(a, "hit150")) + r" \\" for a in A])
for a in A[1:]:
    d = E[f"{a}_hit100"] - E.Random_hit100; say(f"   {a} vs Random: better {int((d>0).sum())}/28 p={wilcoxon(d).pvalue:.2g}")
pr = [("GradxInput", "SHAP"), ("IG", "SHAP"), ("RecError", "SHAP"), ("GradxInput", "IG"), ("GradxInput", "RecError"), ("IG", "RecError")]
ps = [wilcoxon(E[f"{a}_hit100"], E[f"{b}_hit100"]).pvalue for a, b in pr]
for (a, b), p, h in zip(pr, ps, holm(ps)):
    d = E[f"{a}_hit100"] - E[f"{b}_hit100"]; say(f"   {a} vs {b}: better {int((d>0).sum())}/28 diff {d.mean()*100:+.2f} p={p:.2g} holm6={h:.2g}")
say(f"   time share SHAP {E.SHAP_time_share.mean()*100:.1f} RecError {E.RecError_time_share.mean()*100:.1f} anomalous steps {E.time_share_points.mean()*100:.1f}")
au = D[D.method == "X-TimeAD"].set_index("machine").auc.loc[MACH].values
for a in ["SHAP", "GradxInput", "IG", "RecError"]:
    r = spearmanr(au, E[f"{a}_hit100"]); say(f"   spearman AUC vs {a} HR100 rho={r.statistic:.2f} p={r.pvalue:.3f}")
E.to_csv(OUT / "explain_per_machine.csv", index=False)

# ---------------------------------------------------------------- design variants (seed 42)
V = {"base-raw": "X-TimeAD (base)", "base-norm": "Metric-normalised score", "masked-raw": "Masked reconstruction", "masked-norm": "Masked + normalised"}
JV = {m: json.load(open(RES / "mask_seed42" / "machines" / f"{m}.json")) for m in MACH}
assert all(abs(JV[m]["detection"]["base-raw"]["f1"] - J1[m]["detection"]["X-TimeAD"]["f1"]) < 1e-6 for m in MACH) or say("NOTE base-raw differs from main seed 42")
v = pd.DataFrame([dict(machine=m, variant=k, **{c: JV[m]["detection"][k][c] for c in ["precision", "f1", "auc", "ap"]}) for m in MACH for k in V])
vm = (v.groupby("variant")[["precision", "f1", "auc", "ap"]].mean() * 100).loc[list(V)]; pv = v.pivot(index="machine", columns="variant", values="f1")
say("\n== variants, seed 42"); say(vm.round(2).to_string()); ps = [wilcoxon(pv[k], pv["base-raw"]).pvalue for k in list(V)[1:]]; hh = dict(zip(list(V)[1:], holm(ps)))
for k, p in zip(list(V)[1:], ps):
    d = pv[k] - pv["base-raw"]; say(f"   {k}: better {int((d>0).sum())}/28 diff {d.mean()*100:+.2f} p={p:.2g} holm3={hh[k]:.2g}")
rows("tab_variants_rows.tex", [V[k] + " & " + " & ".join((r"\textbf{%.2f}" if vm.loc[k, c] == vm[c].max() else "%.2f") % vm.loc[k, c] for c in vm.columns) + " & " + ("--" if k == "base-raw" else ptex(hh[k])) + r" \\" for k in V])
vx = pd.DataFrame([dict(variant=k, **JV[m]["explain"][k]) for m in MACH for k in ["base-norm", "masked-norm"] if JV[m]["explain"].get(k)])
say((vx.groupby("variant")[[c for c in vx if c.endswith("hit100")]].mean() * 100).round(2).to_string())

# ---------------------------------------------------------------- sensitivity (seed 42)
S = {f.stem[5:]: json.load(open(f)) for f in sorted((RES / "sens_seed42").glob("sens_*.json"))}; SM = list(S)
wd = {m: pd.DataFrame(S[m]["window"]).set_index("W") for m in SM}; sd_ = {m: pd.DataFrame(S[m]["stride"]).set_index("stride") for m in SM}
b = lambda x, best, f="%.2f": (r"\textbf{" + f + "}" if x == best else f) % x
L = [f"$T={w}$ & " + " & ".join(b(wd[m].pt_f1[w] * 100, wd[m].pt_f1.max() * 100) + " / " + b(wd[m].pt_auc[w] * 100, wd[m].pt_auc.max() * 100) for m in SM) + r" \\" for w in [50, 100, 200]]
L += [r"\midrule"] + [f"Stride {q} & " + " & ".join(b(sd_[m].auc[q] * 100, sd_[m].auc.max() * 100) for m in SM) + r" \\" for q in [1, 5, 10]]
rows("tab_sens_rows.tex", L)
for m in SM:
    say(f"\n== sensitivity {m}"); say(wd[m][["f1", "auc", "pt_f1", "pt_auc", "train_time_s"]].round(4).to_string()); say(sd_[m][["f1", "auc", "ap", "train_time_s"]].round(4).to_string())
    bg = pd.DataFrame(S[m]["background"]); say(bg[["rule", "size", "draw", "hit100", "hit150", "kendall_vs_ref", "top5_overlap_vs_ref"]].round(3).to_string())
    alt = bg.iloc[1:]; say(f"   alternatives: mean tau {alt.kendall_vs_ref.mean():.2f}, mean top5 {alt.top5_overlap_vs_ref.mean():.2f} (min {alt.top5_overlap_vs_ref.min():.2f}), HR100 {bg.hit100.min()*100:.1f}-{bg.hit100.max()*100:.1f}")
    sgm = [x["length"] for x in J1[m]["segments"]]; say(f"   median segment length {np.median(sgm)}")
log.close()

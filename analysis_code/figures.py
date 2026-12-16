"""Result figures for the X-TimeAD paper. Reads saved outputs only.
Machine-level values are means over seeds 42, 43 and 44 (written by analysis.py).
Drawn at the printed width (no rescaling) with Arial lettering of at least 8 pt, panel letters only,
and a marker shape or hatch beside every colour.

usage: python figures.py <results_dir> <analysis_out_dir> <figures_dir>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

RES, AN, FIG = map(Path, sys.argv[1:4]); FIG.mkdir(parents=True, exist_ok=True)
TW = 372 / 72.27  # text width in inches
M = ["X-TimeAD", "PCA", "LSTM-AE", "IF", "USAD", "AnomalyTransformer"]
LBL = {"IF": "Isolation Forest", "PCA": "PCA", "LSTM-AE": "LSTM-AE", "USAD": "USAD", "X-TimeAD": "X-TimeAD", "AnomalyTransformer": "Anomaly Transf."}
COL = {"X-TimeAD": "#257de0", "PCA": "#f47230", "LSTM-AE": "#00b894", "IF": "#f2a600", "USAD": "#ee7fac", "AnomalyTransformer": "#6a4ce2"}
MK = {"X-TimeAD": "o", "PCA": "s", "LSTM-AE": "^", "IF": "D", "USAD": "v", "AnomalyTransformer": "P"}
HT = {"X-TimeAD": "", "PCA": "////", "LSTM-AE": "....", "IF": "\\\\\\\\", "USAD": "xxxx", "AnomalyTransformer": "----"}
A = ["SHAP", "GradxInput", "IG", "RecError", "Random"]
ACOL = {"SHAP": "#257de0", "GradxInput": "#f47230", "IG": "#00b894", "RecError": "#f2a600", "Random": "#9c9c9c"}
AMK = {"SHAP": "o", "GradxInput": "s", "IG": "^", "RecError": "D", "Random": "X"}
INK, INK2 = "#222222", "#555555"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.5})
def panel(ax, s): ax.set_title(s, loc="left", fontweight="bold", pad=4)
def save(fig, name):
    for e in ["pdf", "png", "eps"]: fig.savefig(FIG / f"{name}.{e}", dpi=600 if e == "png" else 300)
    plt.close(fig)
key = lambda p: [int(x) for x in p.stem.split("-")[1:]]
D = pd.read_csv(AN / "detection_machine_mean.csv"); E = pd.read_csv(AN / "explain_per_machine.csv")

# ---------------------------------------------------------------- Fig2: mean ranks with Nemenyi CD
CD = 2.850 * np.sqrt(6 * 7 / (6 * 28))
fig, axs = plt.subplots(2, 2, figsize=(TW, 3.9), sharey=True, layout="constrained")
for ax, (met, lab), p in zip(axs.flat, [("f1", "Mean rank, F1 (best-F1 threshold)"), ("auc", "Mean rank, AUC"),
                                        ("lf_f1", "Mean rank, F1 (label-free)"), ("lf_r", "Mean rank, recall (label-free)")], "abcd"):
    rk = pd.read_csv(AN / f"ranks_{met}.csv", index_col=0).iloc[:, 0]; best = rk.min()
    ax.axvspan(best, best + CD, color="#e4effc", lw=0, zorder=0)
    for i, k in enumerate(M):
        ax.plot([1, rk[k]], [i, i], color="#d9d9d9", lw=1.6, zorder=1)
        ax.scatter(rk[k], i, s=34, marker=MK[k], color=COL[k], edgecolor="white", linewidth=0.8, zorder=3)
        ax.text(rk[k] + 0.2, i, f"{rk[k]:.2f}", va="center", color=INK2)
    ax.set_xlim(1, 6.2); ax.set_xlabel(lab); ax.grid(axis="y", visible=False); panel(ax, p)
axs[0, 0].set_yticks(range(6)); axs[0, 0].set_yticklabels([LBL[k] for k in M]); axs[0, 0].set_ylim(5.5, -0.5)
save(fig, "Fig2")

# ---------------------------------------------------------------- Fig3: gain vs magnitude, detection by segment length
MG = pd.read_csv(AN / "magnitude.csv", index_col=0); st = pd.read_csv(AN / "segment_length.csv", index_col=0); n = st.pop("n")
fig, axs = plt.subplots(1, 2, figsize=(TW, 2.9), gridspec_kw={"width_ratios": [1, 1.6]}, layout="constrained")
ax = axs[0]; ax.axhline(0, color=INK2, lw=0.8)
ax.scatter(MG["mag"], MG["gain_PCA"], s=24, color=COL["X-TimeAD"], edgecolor="white", linewidth=0.8, zorder=3)
ax.set_xscale("log"); ax.set_xlabel("Anomaly magnitude (|z|, log)"); ax.set_ylabel("F1 gain over PCA (points)"); panel(ax, "a")
ax = axs[1]; w = 0.135; x = np.arange(len(st))
for i, k in enumerate(M):
    ax.bar(x + (i - 2.5) * w, st[k], width=w * 0.9, color=COL[k], hatch=HT[k], edgecolor="white", linewidth=0, label=LBL[k])
ax.set_xticks(x); ax.set_xticklabels([f"{b}\n(n={int(n[b])})" for b in st.index]); ax.set_ylim(0, 100)
ax.set_xlabel("Segment length (time steps)"); ax.set_ylabel("Windows flagged (%)"); ax.grid(axis="x", visible=False); panel(ax, "b")
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False, handlelength=1.6, columnspacing=1.2)
save(fig, "Fig3")

# ---------------------------------------------------------------- Fig4: HitRate per attribution, and against AUC
fig, axs = plt.subplots(1, 2, figsize=(TW, 2.7), gridspec_kw={"width_ratios": [1.35, 1]}, layout="constrained")
ax = axs[0]; rng = np.random.default_rng(0)
for i, a in enumerate(A):
    v = E[f"{a}_hit100"] * 100
    ax.boxplot(v, positions=[i], widths=0.55, showfliers=False, patch_artist=True, boxprops=dict(facecolor="white", edgecolor=INK2, lw=0.8),
               medianprops=dict(color=INK, lw=1.3), whiskerprops=dict(color=INK2, lw=0.8), capprops=dict(color=INK2, lw=0.8))
    ax.scatter(i + rng.uniform(-0.16, 0.16, len(v)), v, s=12, marker=AMK[a], color=ACOL[a], edgecolor="white", linewidth=0.4, zorder=3)
ax.set_xticks(range(5)); ax.set_xticklabels(["SHAP", "Grad\n×input", "IG", "Recon.\nerror", "Rand."])
ax.set_ylabel("HitRate@100% (%)"); ax.set_ylim(0, 103); ax.grid(axis="x", visible=False); panel(ax, "a")
ax = axs[1]; auc = D[D.method == "X-TimeAD"].set_index("machine").auc.loc[E.machine].values * 100; sh = E.SHAP_hit100.values * 100
ax.scatter(auc, E.Random_hit100 * 100, s=16, marker="x", color="#8a8a8a", lw=1, label="Random")
ax.scatter(auc, sh, s=22, color=ACOL["SHAP"], edgecolor="white", linewidth=0.6, zorder=3, label="SHAP")
xs = np.linspace(auc.min(), auc.max(), 10); ax.plot(xs, np.polyval(np.polyfit(auc, sh, 1), xs), color=ACOL["SHAP"], lw=1, ls="--")
ax.set_xlabel("X-TimeAD AUC (%)"); ax.set_ylabel("HitRate@100% (%)"); ax.set_ylim(0, 103); panel(ax, "b")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=2, handletextpad=0.2, columnspacing=0.8, borderpad=0)
save(fig, "Fig4")

# ---------------------------------------------------------------- Fig5: one explained window (median case by HitRate)
d = np.load(RES / "main_seed42" / "shap_machine-1-1.npz", allow_pickle=True)
phi, idx, seg, y = d["phi"], d["idx"], d["seg"], d["y"]; interp = [[int(v) for v in s.split(":")[1].split(",")] for s in d["interp"]]
W = phi.shape[1]; C = np.abs(phi).sum(1)
per = [len(set(np.argsort(-c)[:len(interp[k])]) & set(interp[k])) / len(interp[k]) for c, k in zip(C, seg)]
j = int(np.argsort(per)[len(per) // 2]); wi, gt = idx[j], set(interp[seg[j]]); top = np.argsort(-C[j])[:8]
names = [f"Metric {t+1}" + ("*" if t in gt else "") for t in top]
fig, axs = plt.subplots(1, 2, figsize=(TW, 2.5), gridspec_kw={"width_ratios": [1.5, 1]}, sharey=True, layout="constrained")
hm = np.abs(phi[j][:, top]).T; hm = hm / hm.max()
im = axs[0].imshow(np.maximum(hm, 1e-4), aspect="auto", cmap="Blues", interpolation="nearest", norm=LogNorm(1e-4, 1))
axs[0].set_yticks(range(8)); axs[0].set_yticklabels(names); axs[0].grid(False); axs[0].set_xlabel("Time step in window"); panel(axs[0], "a")
lab = y[wi:wi + W]
if lab.any() and not lab.all(): axs[0].axvline(int(np.argmax(lab)) - 0.5, color="#f47230", ls="--", lw=1.2)
cb = fig.colorbar(im, ax=axs[0], fraction=0.05, pad=0.02); cb.set_label("Normalised |SHAP|")
share = C[j][top] / C[j].sum() * 100
for i, t in enumerate(top):
    axs[1].barh(i, share[i], color="#257de0" if t in gt else "#c4c4c4", height=0.7, hatch="" if t in gt else "////", edgecolor="white", linewidth=0)
axs[1].grid(axis="y", visible=False); axs[1].set_xscale("log"); axs[1].set_xlabel("Share of attribution (%, log)"); panel(axs[1], "b")
save(fig, "Fig5")
print("explained window", int(wi), "root causes", sorted(v + 1 for v in gt), "top8", [int(t) + 1 for t in top], "hit", round(per[j], 3))

# ---------------------------------------------------------------- Fig6: SHAP background stability
SC = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^")]
fig, axs = plt.subplots(1, 2, figsize=(TW, 2.8), sharey=True, layout="constrained")
for (c, mk), f in zip(SC, sorted((RES / "sens_seed42").glob("sens_*.json"))):
    d = json.load(open(f)); bg = pd.DataFrame(d["background"]).iloc[1:]
    lab = [f"random {s}" + (f" ({dr})" if s == 100 else "") if r == "random" else "even" if r.startswith("even") else "k-means" for r, s, dr in zip(bg["rule"], bg["size"], bg["draw"])]
    au = [r["auc"] for r in d["window"] if r["W"] == 100][0] * 100
    for ax, col in zip(axs, ["kendall_vs_ref", "top5_overlap_vs_ref"]):
        ax.plot(range(len(bg)), bg[col], marker=mk, ms=4, lw=1.3, color=c, label=f"{d['machine']} (AUC {au:.1f})")
for ax, yl, p in zip(axs, ["Kendall τ with default set", "Top-5 metric overlap"], "ab"):
    ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, rotation=90); ax.set_ylim(0.3, 1.02); ax.set_ylabel(yl); ax.grid(axis="x", visible=False); panel(ax, p)
h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False, columnspacing=1, handletextpad=0.4)
save(fig, "Fig6")

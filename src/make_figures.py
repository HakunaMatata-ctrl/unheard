"""All paper figures/tables from the result CSVs: Fig 3 comparison, Fig 4 per-class recall, Fig 5 confusion,
Table II (results + cost), fold-level win counts. Usage: python src/make_figures.py configs/main.yaml"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
sys.path.insert(0, str(Path(__file__).parent))
from common import load_cfg, Data, splits

cfg = load_cfg(); D = Data(cfg); C = D.classes; Path("figures").mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6, "pdf.fonttype": 42})
R = pd.concat([pd.read_csv("results/runs_svm.csv"), pd.read_csv("results/runs_cnn.csv")])
SYS = {"A": ("MFCC+SVM, clean", "#7f7f7f", "--", "s"), "A+": ("MFCC+SVM, noise-aware", "#2b2b2b", "-", "s"),
       "B": ("CNN, clean", "#6baed6", "--", "o"), "C": ("CNN, noise-aware", "#08519c", "-", "o")}
NOISE = {"demand_babble": "Real babble (DEMAND)", "demand_nonspeech": "Real traffic/station (DEMAND)",
         "speech_test": "Matched type: unseen speakers"}
snrs = sorted(cfg["snrs_db"]); xt = snrs + [snrs[-1] + 8]; xl = [str(s) for s in snrs] + ["clean"]

# ---- Fig 3: macro-F1 vs SNR, one panel per test noise ----
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.1), sharey=True, constrained_layout=True)
for ax, (noise, title) in zip(axes, NOISE.items()):
    for s, (lab, col, ls, mk) in SYS.items():
        g = R[(R.system == s) & ((R.noise == noise) | (R.noise == "clean"))].copy()
        g["x"] = g.snr.replace(np.inf, xt[-1])
        a = g.groupby("x").macro_f1.agg(["mean", "std"]).reindex(xt)
        ax.errorbar(xt[:-1], a["mean"].iloc[:-1], yerr=a["std"].iloc[:-1].fillna(0), label=lab, color=col, ls=ls, marker=mk, ms=3, lw=1, capsize=1.5)
        ax.errorbar([xt[-1]], [a["mean"].iloc[-1]], yerr=[a["std"].fillna(0).iloc[-1]], color=col, ls="none", marker=mk, ms=3.5, capsize=1.5)   # clean: separate reference
    ax.set_title(title); ax.set_xticks(xt); ax.set_xticklabels(xl); ax.set_xlabel("SNR (dB)"); ax.grid(alpha=0.3, lw=0.4)
    ax.axvspan(-7, -2.5, color="0.92", zorder=0)                                   # outside 0-20 dB training range
    ax.axvline((xt[-2] + xt[-1]) / 2, color="0.6", lw=0.6, ls=":")                 # clean is not a point on the SNR axis
axes[0].set_ylabel("Macro-F1 (mean ± std)"); axes[0].set_ylim(0, 1)
axes[0].text(-4.75, 0.95, "outside\ntraining\nrange", ha="center", va="top", fontsize=5.5, color="0.4")
axes[-1].legend(loc="lower right", fontsize=6, frameon=False)
fig.savefig("figures/fig_comparison.pdf"); fig.savefig("figures/fig_comparison.png", dpi=200); plt.close(fig)

# ---- Fig 4: per-class recall vs SNR on real babble, B vs C and the difference ----
rc = [f"recall_{i}" for i in range(len(C))]
def recall_grid(s, noise):
    g = R[(R.system == s) & ((R.noise == noise) | (R.noise == "clean"))].copy(); g["x"] = g.snr.replace(np.inf, xt[-1])
    return g.groupby("x")[rc].mean().reindex(xt).to_numpy().T
Bm, Cm = recall_grid("B", "demand_babble"), recall_grid("C", "demand_babble")
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3), constrained_layout=True)
for ax, M, t, cmap, v in [(axes[0], Bm, "CNN, clean training", "viridis", (0, 1)),
                          (axes[1], Cm, "CNN, noise-aware training", "viridis", (0, 1)),
                          (axes[2], Cm - Bm, "Difference (noise-aware − clean)", "RdBu", (-0.5, 0.5))]:
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=v[0], vmax=v[1])
    ax.set_xticks(range(len(xl))); ax.set_xticklabels(xl); ax.set_xlabel("SNR (dB), real babble"); ax.set_title(t)
    ax.set_yticks(range(len(C))); ax.set_yticklabels([c.replace("_", " ") for c in C] if ax is axes[0] else [])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=4.5,
                                            color="w" if (cmap == "viridis" and M[i, j] < 0.5) else "k")
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("Recall" if cmap == "viridis" else "Δ recall")
fig.savefig("figures/fig_class_recall.pdf"); fig.savefig("figures/fig_class_recall.png", dpi=200); plt.close(fig)

# ---- Fig 5: confusion matrices at 0 dB real babble, summed over folds and seeds ----
P = np.load("results/preds_cnn.npz"); te_of = {k: te for k, tr, va, te in splits(D.fold)}
def conf(s, noise="demand_babble", snr=0):
    yt, yp = [], []
    for key in P.files:
        sy, seed, k, nz, sn = key.split("|")
        if sy == s and nz == noise and float(sn) == snr: yt.append(D.y[te_of[int(k)]]); yp.append(P[key])
    return confusion_matrix(np.concatenate(yt), np.concatenate(yp), labels=range(len(C)), normalize="true")
fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0), constrained_layout=True)
for ax, s in zip(axes, ["B", "C"]):
    M = conf(s); im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
    ax.set_title(f"{SYS[s][0]}, real babble 0 dB"); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_xticks(range(len(C))); ax.set_xticklabels([c.replace("_", " ") for c in C], rotation=60, ha="right")
    ax.set_yticks(range(len(C))); ax.set_yticklabels([c.replace("_", " ") for c in C])
    for i in range(len(C)):
        for j in range(len(C)):
            if M[i, j] >= 0.05: ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5, color="w" if M[i, j] > 0.5 else "k")
fig.colorbar(im, ax=axes, shrink=0.7).set_label("Fraction of true class")
fig.savefig("figures/fig_confusion.pdf"); fig.savefig("figures/fig_confusion.png", dpi=200); plt.close(fig)

# ---- Fold-level wins (seeds averaged within each fold -> 5 independent test folds) ----
# Formal C vs B statistics (cluster bootstrap over source recordings) are in src/stats_bootstrap.py.
st = []
for a, b in [("C", "B"), ("A+", "A")]:
    for noise in NOISE:
        for snr in snrs:
            q = lambda s: R[(R.system == s) & (R.noise == noise) & (R.snr == snr)].groupby("fold").macro_f1.mean()
            d = (q(a) - q(b)).to_numpy()
            st.append({"comparison": f"{a} vs {b}", "noise": noise, "snr": snr, "mean_diff": d.mean(), "fold_wins": f"{int((d > 0).sum())}/{len(d)}"})
ST = pd.DataFrame(st); ST.to_csv("results/fold_wins.csv", index=False)

# ---- Table II: results + cost (LaTeX); best value per column in bold ----
def mean_(s, noise, snr): return R[(R.system == s) & (R.noise == noise) & (R.snr == snr)].macro_f1.mean()
def cell(s, noise, snr):
    g = R[(R.system == s) & (R.noise == noise) & (R.snr == snr)].macro_f1; return f"{g.mean():.2f}$\\pm${g.std():.2f}"
def auc(s, noise):   # mean macro-F1 over the test SNRs: one robustness number per condition
    return R[(R.system == s) & (R.noise == noise)].groupby("snr").macro_f1.mean().mean()
cost = pd.read_csv("results/cost.csv").set_index("system") if Path("results/cost.csv").exists() else None
cols = [("clean", np.inf, "cell"), ("demand_babble", 0, "cell"), ("demand_babble", None, "auc"),
        ("demand_nonspeech", 0, "cell"), ("demand_nonspeech", None, "auc"), ("speech_test", 0, "cell"), ("speech_test", None, "auc")]
score = lambda s, c: round(mean_(s, c[0], c[1]), 2) if c[2] == "cell" else round(auc(s, c[0]), 2)
best = [max(score(s, c) for s in SYS) for c in cols]                  # higher macro-F1 is better
bold = lambda txt, on: f"\\textbf{{{txt}}}" if on else txt
lines = [r"\begin{table*}[t]", r"\caption{Macro-F1 (mean$\pm$std over folds and seeds) and per-clip CPU cost. Best value per column in bold.}", r"\label{tab:results}",
         r"\centering", r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{Real babble} & \multicolumn{2}{c}{Real traffic/station} & \multicolumn{2}{c}{Matched type} & \multicolumn{2}{c}{Cost} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
         r"System & Clean & 0 dB & Mean$^\dagger$ & 0 dB & Mean$^\dagger$ & 0 dB & Mean$^\dagger$ & ms/clip & KB \\", r"\midrule"]
if cost is not None: tmin, kmin = round(cost.total_ms.min(), 1), round(cost.model_kb.min())
for s, (lab, *_ ) in SYS.items():
    f1 = [bold(cell(s, c[0], c[1]) if c[2] == "cell" else f"{auc(s, c[0]):.2f}", score(s, c) == b) for c, b in zip(cols, best)]
    if cost is not None and s in cost.index:
        t, kb = cost.loc[s, "total_ms"], cost.loc[s, "model_kb"]
        cs = f"{bold(f'{t:.1f}', round(t, 1) == tmin)} & {bold(f'{kb:.0f}', round(kb) == kmin)}"
    else:
        cs = "-- & --"
    lines.append(f"{lab} & " + " & ".join(f1) + f" & {cs} \\\\")
lines += [r"\bottomrule", r"\multicolumn{10}{l}{\footnotesize $^\dagger$Mean macro-F1 over test SNRs (" + ", ".join(map(str, snrs)) +
          r" dB). Cost: single-thread CPU time per 5-s clip incl.\ feature extraction, excl.\ audio loading; median of 5 runs (lower is better).}", r"\end{tabular}", r"\end{table*}"]
Path("figures/table_results.tex").write_text("\n".join(lines) + "\n")

print("Saved figures/fig_comparison, fig_class_recall, fig_confusion (.pdf/.png), figures/table_results.tex, results/fold_wins.csv\n")
print("Mean macro-F1 over test SNRs:")
print(pd.DataFrame({s: {NOISE[n]: round(auc(s, n), 3) for n in NOISE} for s in SYS}).to_string())
print("\nFold-level wins (seeds averaged within fold; n = 5 folds):")
print(ST.round(4).to_string(index=False))

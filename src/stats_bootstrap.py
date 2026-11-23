"""Statistics for C vs B that respect the dependence structure.
(1) Fold level: seeds averaged within each fold -> 5 independent test folds; wins out of 5 and the exact one-sided
    sign test (5/5 -> p = 1/32 = 0.031).
(2) Clip level: paired cluster bootstrap over ESC-10 *source recordings* (clips cut from the same recording are resampled
    together). Each resample recomputes macro-F1 of B and C on the same clips (averaged over the 3 seeds) -> 95% CI of the gain,
    plus Bonferroni-simultaneous intervals over the 15 noisy conditions (percentile level 1 - 0.05/15).
    No bootstrap p-values are reported: the bootstrap keeps the trained models fixed and estimates test-sample
    (recording) variability only; training variability is covered by the fold-level analysis.
Usage: python src/stats_bootstrap.py configs/main.yaml"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import load_cfg, Data, splits

N_BOOT, SEED = 5000, 2026
cfg = load_cfg(); D = Data(cfg); nC = len(D.classes)
esc = pd.read_csv(Path(cfg["paths"]["manifests"]) / "esc10.csv")
P = np.load("results/preds_cnn.npz"); te_of = {k: te for k, tr, va, te in splits(D.fold)}
seeds = cfg["seeds"]

def full_preds(system, seed, noise, snr):
    """Stitch the 5 test folds into one prediction per clip (every clip is predicted by the model that never saw it)."""
    out = np.full(len(D.y), -1)
    for key in P.files:
        sy, se, k, nz, sn = key.split("|")
        if sy == system and int(se) == seed and nz == noise and float(sn) == float(snr): out[te_of[int(k)]] = P[key]
    assert (out >= 0).all(), (system, seed, noise, snr)
    return out

def macro_f1(y, p):
    cm = np.bincount(y * nC + p, minlength=nC * nC).reshape(nC, nC)
    tp = np.diag(cm); denom = cm.sum(0) + cm.sum(1)
    return np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0))

# clusters = source recordings
groups = [np.where(esc.src_file.to_numpy() == s)[0] for s in esc.src_file.unique()]
rng = np.random.default_rng(SEED)
boot_idx = [np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))]) for _ in range(N_BOOT)]

rows = []; M_COND = len(cfg["test_pools"]) * len(cfg["snrs_db"])
for noise in cfg["test_pools"]:
    for snr in cfg["snrs_db"]:
        PB = [full_preds("B", s, noise, snr) for s in seeds]; PC = [full_preds("C", s, noise, snr) for s in seeds]
        gain = lambda idx: np.mean([macro_f1(D.y[idx], c[idx]) for c in PC]) - np.mean([macro_f1(D.y[idx], b[idx]) for b in PB])
        obs = gain(np.arange(len(D.y)))
        g = np.array([gain(ix) for ix in boot_idx])
        lo, hi = np.percentile(g, [2.5, 97.5]); a = 0.05 / M_COND
        slo, shi = np.percentile(g, [100 * a / 2, 100 * (1 - a / 2)])
        fold_d = [np.mean([macro_f1(D.y[te], c[te]) - macro_f1(D.y[te], b[te]) for b, c in zip(PB, PC)]) for k, te in te_of.items()]
        wins = int(sum(d > 0 for d in fold_d))
        rows.append({"noise": noise, "snr": snr, "gain_C_minus_B": obs, "ci95_lo": lo, "ci95_hi": hi, "ci_simul_lo": slo, "ci_simul_hi": shi,
                     "fold_wins": f"{wins}/5", "sign_test_p_one_sided": 0.5 ** wins if wins == 5 else np.nan})
df = pd.DataFrame(rows)
m = len(df)
df.to_csv("results/stats_bootstrap.csv", index=False)
print(f"Clusters (source recordings): {len(groups)} | bootstrap resamples: {N_BOOT}")
print(df.round(4).to_string(index=False))
print(f"\n95% CI excludes 0 in {int((df.ci95_lo > 0).sum())}/{m}; simultaneous {100 * (1 - 0.05 / m):.2f}% CI excludes 0 in {int((df.ci_simul_lo > 0).sum())}/{m}; "
      f"C > B in all 5 folds in {int((df.fold_wins == '5/5').sum())}/{m}.")

"""Baselines A (clean training) and A+ (noise-aware training): MFCC statistics + RBF SVM."""
import itertools, sys, time
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
sys.path.insert(0, str(Path(__file__).parent))
from common import load_cfg, Data, splits, metrics, save_runs, summary

cfg = load_cfg(); D = Data(cfg); nC = len(D.classes)
GRID = list(itertools.product([0.1, 1, 10, 100], ["scale", 0.01, 0.001]))   # (C, gamma)
X = lambda name: D.get(name)["mfcc"]

def train_set(tr, aug_seed):
    Xs, ys = [X("clean")[tr]], [D.y[tr]]
    if aug_seed is not None:                                   # noisy copies of the SAME training clips only
        A = D.get(f"aug_seed{aug_seed}"); m = np.isin(A["clip_idx"], tr)
        Xs.append(A["mfcc"][m]); ys.append(D.y[A["clip_idx"][m]])
    return np.vstack(Xs), np.concatenate(ys)

def fit(Xtr, ytr, C, g):
    return make_pipeline(StandardScaler(), SVC(C=C, gamma=g, kernel="rbf")).fit(Xtr, ytr)

rows, chosen = [], []
for system, seeds in [("A", [None]), ("A+", cfg["seeds"])]:
    for seed in seeds:
        for k, tr, va, te in splits(D.fold):
            Xtr, ytr = train_set(tr, seed)
            # model selection: mean macro-F1 on the validation fold (clean + validation-noise), never the test fold
            score = {(C, g): np.mean([metrics(D.y[va], fit(Xtr, ytr, C, g).predict(X(v)[va]), nC)["macro_f1"]
                                      for v in D.val_sets()]) for C, g in GRID}
            C, g = max(score, key=score.get); chosen.append((system, seed, k, C, g))
            clf = fit(Xtr, ytr, C, g)
            for noise, snr, name in D.test_conditions():
                p = clf.predict(X(name)[te])
                rows.append({"system": system, "seed": -1 if seed is None else seed, "fold": k,
                             "noise": noise, "snr": snr, **metrics(D.y[te], p, nC)})
        print(f"{system} seed={seed} done")

df = save_runs(rows, "results/runs_svm.csv")
print("\nChosen (system, seed, fold, C, gamma):", *chosen, sep="\n  ")
print("\nMacro-F1 on test folds (mean±std over folds; A+ also over seeds)")
print(summary(df, D.classes).to_string())

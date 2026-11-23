"""Shared: config, cached features, fold splits, metrics, result logging."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
from sklearn.metrics import f1_score, recall_score, accuracy_score

def load_cfg():
    return yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "configs/main.yaml"))

class Data:
    def __init__(self, cfg):
        self.cfg, self.cache = cfg, Path(cfg["cache"]).expanduser()
        esc = pd.read_csv(Path(cfg["paths"]["manifests"]) / "esc10.csv")
        self.classes = sorted(esc.category.unique())
        self.y = esc.category.map({c: i for i, c in enumerate(self.classes)}).to_numpy()
        self.fold = esc.fold.to_numpy(); self._m = {}
    def get(self, name):
        if name not in self._m: self._m[name] = dict(np.load(self.cache / f"{name}.npz"))
        return self._m[name]
    def test_conditions(self):
        """(noise, snr, cache name): clean first, then every test pool x SNR."""
        yield "clean", np.inf, "clean"
        for pool in self.cfg["test_pools"]:
            for snr in self.cfg["snrs_db"]:
                yield pool, snr, f"test_{pool}_{snr}"
    def val_sets(self):
        return ["clean"] + [f"val_{s}" for s in self.cfg["val_snrs_db"]]

def splits(fold_ids):
    """Run k: test = fold k, validation = next fold, train = remaining three."""
    for k in range(1, 6):
        va = k % 5 + 1
        yield k, np.where(~np.isin(fold_ids, [k, va]))[0], np.where(fold_ids == va)[0], np.where(fold_ids == k)[0]

def metrics(y, p, n_classes):
    rec = recall_score(y, p, labels=range(n_classes), average=None, zero_division=0)
    return {"macro_f1": f1_score(y, p, labels=range(n_classes), average="macro", zero_division=0),
            "accuracy": accuracy_score(y, p), **{f"recall_{i}": r for i, r in enumerate(rec)}}

def save_runs(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv(path, index=False); return df

def summary(df, classes):
    t = df.groupby(["system", "noise", "snr"]).macro_f1.agg(["mean", "std"]).reset_index()
    t["F1"] = t.apply(lambda r: f"{r['mean']:.3f}±{0 if np.isnan(r['std']) else r['std']:.3f}", axis=1)
    return t.pivot_table(index=["noise", "snr"], columns="system", values="F1", aggfunc="first")

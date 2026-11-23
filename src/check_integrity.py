"""Automated integrity checks for the whole pipeline. Exits non-zero if any check fails.
Checks: fold splits, recording leakage, noise/speaker disjointness, SNR accuracy, deterministic mixing,
feature shapes, augmentation bounds, prediction coverage and result-file completeness.
Usage: python src/check_integrity.py configs/main.yaml"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, librosa
sys.path.insert(0, str(Path(__file__).parent))
from common import load_cfg, Data, splits
from mixing import SR, load, rng_for, noise_segment, mix, measured_snr

cfg = load_cfg(); D = Data(cfg); man = Path(cfg["paths"]["manifests"]); F = cfg["features"]
esc = pd.read_csv(man / "esc10.csv"); NP = json.load(open(man / "noise_pools.json"))
pools, spk = NP["pools"], NP["librispeech_speakers"]
fails = []
def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok: fails.append(name)

# 1. data splits
check("ESC-10: 400 clips, 10 classes x 40", len(esc) == 400 and (esc.category.value_counts() == 40).all())
check("5 folds x 80 clips, 8 per class per fold", (esc.groupby(["fold", "category"]).size() == 8).all())
check("no source recording spans two folds", (esc.groupby("src_file").fold.nunique() == 1).all(),
      f"{esc.src_file.nunique()} source recordings")
tested = np.zeros(len(esc), int)
for k, tr, va, te in splits(D.fold):
    s = [set(tr), set(va), set(te)]
    assert not (s[0] & s[1] or s[0] & s[2] or s[1] & s[2]) and len(tr) + len(va) + len(te) == 400, f"run {k}"
    tested[te] += 1
check("each run: train/val/test disjoint and complete (240/80/80)", True)
check("every clip tested exactly once across the 5 runs", (tested == 1).all())

# 2. noise / speaker disjointness
names = list(pools)
overlap = [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if set(pools[a]) & set(pools[b])]
check("noise pools share no file", not overlap, str(overlap) if overlap else f"{len(names)} pools")
sp = list(spk.values()); check("LibriSpeech speakers disjoint (train/val/test)",
      all(set(sp[i]).isdisjoint(sp[j]) for i in range(3) for j in range(i + 1, 3)), "/".join(str(len(x)) for x in sp))
spk_of = lambda pool: {Path(f).parent.parent.name for f in pools[pool]}     # LibriSpeech: speaker/chapter/file.flac
check("speech pools contain only their own speakers",
      all(spk_of(f"speech_{s}") <= set(spk[s]) for s in ("train", "val", "test")))
esc_files = {Path(p).name for p in esc.path}
check("no ESC-10 target clip used as noise", not any(Path(f).name in esc_files for v in pools.values() for f in v))
train_pools, test_pools = set(cfg["aug"]["pools"]), set(cfg["test_pools"])
check("training noise pools are not validation/test pools",
      not (train_pools & test_pools) and not (train_pools & {"esc50_val", "speech_val"}), ", ".join(sorted(train_pools)))

# 3. SNR accuracy + deterministic regeneration of cached test features
rng = np.random.default_rng(0); errs = []; feat_err = []
T = {(p, s): D.get(f"test_{p}_{s}") for p in cfg["test_pools"] for s in cfg["snrs_db"]}
for i in rng.choice(len(esc), 10, replace=False):
    for pool in cfg["test_pools"]:
        for snr in cfg["snrs_db"]:
            p = esc.path[i]; s = load(p); r = rng_for(p, "test", pool, snr)
            m, n_scaled, g = mix(s, noise_segment(pools[pool], len(s), r), snr)
            errs.append(abs(measured_snr(g * s, n_scaled) - snr))
            if snr == 0:
                M = librosa.feature.melspectrogram(y=m, sr=SR, n_fft=F["n_fft"], hop_length=F["hop"], n_mels=F["n_mels"])
                L = librosa.power_to_db(M, ref=1.0, amin=1e-10, top_db=80.0)
                feat_err.append(float(np.abs(L - T[(pool, snr)]["logmel"][i].astype(np.float32)).max()))
check("measured SNR = target (150 test mixtures)", max(errs) < 0.05, f"max |error| {max(errs):.3f} dB")
check("cached test features regenerate identically", max(feat_err) < 0.1, f"max |diff| {max(feat_err):.3f} dB (float16 cache)")

# 4. feature cache
bad = []
for f in sorted(D.cache.glob("*.npz")):
    z = np.load(f); n = len(z["logmel"])
    if z["logmel"].shape[1:] != (F["n_mels"], 251) or z["mfcc"].shape != (n, 4 * F["n_mfcc"]) \
       or not np.isfinite(z["logmel"].astype(np.float32)).all() or not np.isfinite(z["mfcc"]).all(): bad.append(f.name)
    if not f.name.startswith("aug") and n != 400: bad.append(f.name)
check("feature files: shapes (N,64,251)/(N,160), finite values", not bad, ", ".join(bad) or f"{len(list(D.cache.glob('*.npz')))} files")
lo, hi = cfg["aug"]["snr_range_db"]; ok = True
for s in cfg["seeds"]:
    A = D.get(f"aug_seed{s}")
    ok &= len(A["clip_idx"]) == 400 * cfg["aug"]["copies"] and (np.bincount(A["clip_idx"], minlength=400) == cfg["aug"]["copies"]).all()
    ok &= A["snr"].min() >= lo and A["snr"].max() <= hi and set(A["pool"]) <= train_pools
check(f"augmentation: {cfg['aug']['copies']} copies/clip, SNR in [{lo}, {hi}] dB, training pools only", bool(ok))

# 5. predictions and result files
P = np.load("results/preds_cnn.npz"); te_of = {k: te for k, tr, va, te in splits(D.fold)}
n_cond = 1 + len(cfg["test_pools"]) * len(cfg["snrs_db"])
want = 2 * len(cfg["seeds"]) * 5 * n_cond
check("CNN predictions: every system/seed/fold/condition present, one per test clip",
      len(P.files) == want and all(len(P[k]) == len(te_of[int(k.split("|")[2])]) for k in P.files), f"{len(P.files)}/{want} keys")
rs, rc = pd.read_csv("results/runs_svm.csv"), pd.read_csv("results/runs_cnn.csv")
check("result rows complete (SVM: A 5 folds + A+ 15 runs; CNN: 30 runs) x conditions",
      len(rs) == (5 + 15) * n_cond and len(rc) == 30 * n_cond, f"svm {len(rs)}, cnn {len(rc)}")

print(f"\n{'ALL CHECKS PASSED' if not fails else f'{len(fails)} CHECK(S) FAILED: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)

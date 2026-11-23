"""Precompute features for every condition: clean, validation-noise, test-noise, training augmentation."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, librosa, yaml
from tqdm import tqdm
sys.path.insert(0, str(Path(__file__).parent))
from mixing import SR, load, rng_for, noise_segment, mix

cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "configs/main.yaml"))
F = cfg["features"]
man = Path(cfg["paths"]["manifests"]); cache = Path(cfg["cache"]).expanduser(); cache.mkdir(parents=True, exist_ok=True)
esc = pd.read_csv(man / "esc10.csv"); paths = esc.path.tolist()
pools = json.load(open(man / "noise_pools.json"))["pools"]

def feats(x):
    """Log-mel (CNN input) and MFCC+delta mean/std statistics (SVM input) from one front-end."""
    M = librosa.feature.melspectrogram(y=x, sr=SR, n_fft=F["n_fft"], hop_length=F["hop"], n_mels=F["n_mels"])
    L = librosa.power_to_db(M, ref=1.0, amin=1e-10, top_db=80.0)
    m = librosa.feature.mfcc(S=L, n_mfcc=F["n_mfcc"]); d = librosa.feature.delta(m)
    return L.astype(np.float16), np.concatenate([m.mean(1), m.std(1), d.mean(1), d.std(1)]).astype(np.float32)

def save(name, items, **extra):
    L, S = zip(*items)
    np.savez(cache / f"{name}.npz", logmel=np.stack(L), mfcc=np.stack(S), **extra)

def noisy(p, pool, snr, *key):
    s = load(p); rng = rng_for(p, *key)
    return mix(s, noise_segment(pools[pool], len(s), rng), snr)[0]

save("clean", [feats(load(p)) for p in tqdm(paths, desc="clean")])

for snr in cfg["val_snrs_db"]:                       # validation: unseen-by-training noise classes/speakers
    items, used = [], []
    for p in tqdm(paths, desc=f"val {snr:+d} dB"):
        pool = ["esc50_val", "speech_val"][int(rng_for(p, "valpool", snr).integers(2))]
        items.append(feats(noisy(p, pool, snr, "val", pool, snr))); used.append(pool)
    save(f"val_{snr}", items, pool=np.array(used))

for pool in cfg["test_pools"]:                       # test: identical mixtures for every system
    for snr in cfg["snrs_db"]:
        save(f"test_{pool}_{snr}", [feats(noisy(p, pool, snr, "test", pool, snr))
                                    for p in tqdm(paths, desc=f"test {pool} {snr:+d} dB")])

a = cfg["aug"]                                       # training augmentation, per seed
for seed in cfg["seeds"]:
    items, idx, snrs, used = [], [], [], []
    for i, p in enumerate(tqdm(paths, desc=f"aug seed {seed}")):
        for k in range(a["copies"]):
            r = rng_for(p, "augpick", seed, k)
            pool = a["pools"][int(r.integers(len(a["pools"])))]; snr = float(r.uniform(*a["snr_range_db"]))
            items.append(feats(noisy(p, pool, snr, "aug", seed, k))); idx.append(i); snrs.append(snr); used.append(pool)
    save(f"aug_seed{seed}", items, clip_idx=np.array(idx), snr=np.array(snrs), pool=np.array(used))

files = sorted(cache.glob("*.npz"))
print(f"{len(files)} feature files, {sum(f.stat().st_size for f in files)/1e6:.0f} MB in {cache}")
z = np.load(cache / "clean.npz"); print("logmel", z["logmel"].shape, "mfcc-stats", z["mfcc"].shape)

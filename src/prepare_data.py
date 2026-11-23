"""Build manifests: ESC-10 clips with folds, and disjoint noise pools."""
import json, random, sys
from pathlib import Path
import pandas as pd, soundfile as sf, yaml

cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "configs/main.yaml"))
P = {k: Path(v).expanduser() for k, v in cfg["paths"].items()}
out = P["manifests"]; out.mkdir(parents=True, exist_ok=True)
rng = random.Random(cfg["seed"])

# --- ESC-10 targets ---
meta = pd.read_csv(P["esc50"] / "meta/esc50.csv")
esc10 = meta[meta.esc10].copy()
esc10["path"] = esc10.filename.map(lambda f: str(P["esc50"] / "audio" / f))
esc10[["path", "fold", "category", "src_file"]].to_csv(out / "esc10.csv", index=False)
assert len(esc10) == 400 and esc10.category.nunique() == 10

# --- ESC-50 noise classes (check names, no overlap with targets or each other) ---
all_cls, tgt = set(meta.category), set(esc10.category)
n = cfg["esc50_noise"]
used = set(n["train"]) | set(n["val"]) | set(n["excluded_close_to_targets"])
assert set(n["train"]).isdisjoint(n["val"]), "train/val noise overlap"
assert not (used & tgt), f"target class used as noise: {used & tgt}"
assert used <= all_cls, f"unknown classes: {used - all_cls}"
unassigned = all_cls - tgt - used
pool = {f"esc50_{s}": [str(P['esc50']/'audio'/f) for f in meta[meta.category.isin(n[s])].filename]
        for s in ("train", "val")}

# --- LibriSpeech speakers, disjoint split ---
spk = sorted(d.name for d in P["librispeech"].iterdir() if d.is_dir()); rng.shuffle(spk)
k = cfg["librispeech_split"]
parts = {"train": spk[:k["train"]], "val": spk[k["train"]:k["train"]+k["val"]],
         "test": spk[k["train"]+k["val"]:k["train"]+k["val"]+k["test"]]}
for s, ids in parts.items():
    pool[f"speech_{s}"] = sorted(str(f) for i in ids for f in (P["librispeech"]/i).rglob("*.flac"))

# --- DEMAND (test only) ---
for g, envs in cfg["demand_test"].items():
    pool[f"demand_{g}"] = [str(P["demand"]/e/"ch01.wav") for e in envs]

json.dump({"pools": pool, "librispeech_speakers": parts}, open(out/"noise_pools.json", "w"), indent=1)

# --- Report ---
def sr(p): return sf.info(p).samplerate
print(f"ESC-10: {len(esc10)} clips, {esc10.category.nunique()} classes, folds "
      f"{sorted(int(x) for x in esc10.fold.unique())}, per fold {esc10.fold.value_counts().sort_index().tolist()}, sr={sr(esc10.path.iloc[0])}")
for name, files in pool.items():
    dur = sum(sf.info(f).duration for f in files) / 60
    print(f"{name:18s} {len(files):5d} files  {dur:7.1f} min  sr={sr(files[0])}")
print("ESC-50 classes not assigned anywhere (fine, just unused):", sorted(unassigned) or "none")
print("Speaker overlap check:", all(set(parts[a]).isdisjoint(parts[b]) for a in parts for b in parts if a < b))
print(f"Manifests written to {out.resolve()}")

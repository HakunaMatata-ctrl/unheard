"""Fig. 2 (data sample) + listening files + SNR self-check."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, librosa, librosa.display, soundfile as sf, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from mixing import SR, load, rng_for, noise_segment, mix, measured_snr

cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "configs/main.yaml"))
man = Path(cfg["paths"]["manifests"]); pools = json.load(open(man / "noise_pools.json"))["pools"]
esc = pd.read_csv(man / "esc10.csv")
clip = esc[esc.category == "dog"].iloc[0]
s = load(clip.path)

conds = [("Clean", None, None),
         ("+ cafeteria babble, 0 dB", "demand_babble", 0),
         ("+ street traffic, 0 dB", "demand_nonspeech", 0)]
Path("figures").mkdir(exist_ok=True); lst = Path("outputs/listen"); lst.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(len(conds), 1, figsize=(3.5, 4.6), sharex=True, constrained_layout=True)
for ax, (title, pool, snr) in zip(axes, conds):
    if pool is None:
        x = s
    else:
        files = pools[pool][:1]                      # first env of the group: PCAFETER / STRAFFIC
        nz = noise_segment(files, len(s), rng_for(clip.path, pool, snr, "fig"))
        x, n_scaled, g = mix(s, nz, snr)
        print(f"{title:28s} target {snr:+d} dB  measured {measured_snr(g*s, n_scaled):+.2f} dB  gain {g:.3f}")
    sf.write(lst / f"{title.split(',')[0].strip('+ ').replace(' ', '_')}.wav", x, SR)
    M = librosa.power_to_db(librosa.feature.melspectrogram(y=x, sr=SR, n_fft=1024, hop_length=320, n_mels=64), ref=np.max)
    im = librosa.display.specshow(M, sr=SR, hop_length=320, x_axis="time", y_axis="mel", ax=ax, cmap="magma", vmin=-80, vmax=0)
    ax.set_title(f"'{clip.category}' {title}", fontsize=8); ax.set_ylabel("Frequency (Hz)", fontsize=7)
    ax.tick_params(labelsize=6); ax.set_xlabel("")
axes[-1].set_xlabel("Time (s)", fontsize=7)
cb = fig.colorbar(im, ax=axes, format="%+.0f", shrink=0.8); cb.set_label("Level (dB)", fontsize=7); cb.ax.tick_params(labelsize=6)
fig.savefig("figures/fig_samples.pdf"); fig.savefig("figures/fig_samples.png", dpi=200)
print(f"Clip: {Path(clip.path).name} (fold {clip.fold}). Saved figures/fig_samples.pdf and outputs/listen/*.wav")

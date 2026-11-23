"""Build a self-contained HTML demo: one held-out ESC-10 clip per class (fold 1), clean / real babble / real traffic,
with the prediction of every system. Usage: python src/demo_build.py configs/main.yaml  ->  outputs/demo.html"""
import base64, io, json, sys
from pathlib import Path
import numpy as np, pandas as pd, librosa, soundfile as sf, torch, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.svm import SVC
sys.path.insert(0, str(Path(__file__).parent))
from mixing import SR, load, rng_for, noise_segment, mix
from common import Data, splits
from train_cnn_model import SmallCNN

cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "configs/main.yaml")); F = cfg["features"]; D = Data(cfg)
pools = json.load(open(Path(cfg["paths"]["manifests"]) / "noise_pools.json"))["pools"]
esc = pd.read_csv(Path(cfg["paths"]["manifests"]) / "esc10.csv")
k, tr, va, te = next(splits(D.fold))                     # fold 1 is the test fold of the saved CNN models
NOISES = [("demand_babble", "Real babble"), ("demand_nonspeech", "Real traffic/station")]
SNRS = sorted(cfg["snrs_db"], reverse=True)               # 20, 10, 5, 0, -5
CONDS = [("clean", "Clean", None, None)] + [(f"{p}|{s}", f"{lab}, {s} dB", p, s) for p, lab in NOISES for s in SNRS]
SYSTEMS = [("A", "MFCC+SVM, clean"), ("A+", "MFCC+SVM, noise-aware"), ("B", "CNN, clean"), ("C", "CNN, noise-aware")]

def feats(x):
    M = librosa.feature.melspectrogram(y=x, sr=SR, n_fft=F["n_fft"], hop_length=F["hop"], n_mels=F["n_mels"])
    L = librosa.power_to_db(M, ref=1.0, amin=1e-10, top_db=80.0)
    m = librosa.feature.mfcc(S=L, n_mfcc=F["n_mfcc"]); d = librosa.feature.delta(m)
    return L, np.concatenate([m.mean(1), m.std(1), d.mean(1), d.std(1)])

# ---- models (all trained without fold 1, so every demo clip is unseen) ----
def svm(aug):
    X, y = D.get("clean")["mfcc"][tr], D.y[tr]
    if aug:
        A = D.get("aug_seed0"); m = np.isin(A["clip_idx"], tr)
        X, y = np.vstack([X, A["mfcc"][m]]), np.concatenate([y, D.y[A["clip_idx"][m]]])
    return make_pipeline(StandardScaler(), SVC(C=10, gamma=0.001)).fit(X, y)
def cnn(name):
    ck = torch.load(f"models/{name}.pt", weights_only=False)
    net = SmallCNN(len(D.classes), ck["cfg"]["channels"], ck["cfg"]["dropout"]); net.load_state_dict(ck["state"]); net.eval()
    return net, ck["mu"], ck["sd"]
softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
M = {"A": svm(False), "A+": svm(True), "B": cnn("B"), "C": cnn("C")}
def predict(sysid, L, S):
    if sysid in ("A", "A+"):
        sc = M[sysid].decision_function(S[None])[0]; return int(M[sysid].predict(S[None])[0]), softmax(sc * 3)
    net, mu, sd = M[sysid]
    with torch.no_grad(): p = torch.softmax(net(torch.from_numpy(((L - mu) / sd).astype(np.float32))[None, None]), 1)[0].numpy()
    return int(p.argmax()), p

def b64_wav(x):
    buf = io.BytesIO(); sf.write(buf, x, SR, format="WAV", subtype="PCM_16"); return base64.b64encode(buf.getvalue()).decode()
def b64_spec(L):
    fig, ax = plt.subplots(figsize=(2.6, 0.9), dpi=110); ax.imshow(L, origin="lower", aspect="auto", cmap="magma", vmin=L.max() - 80, vmax=L.max())
    ax.axis("off"); fig.subplots_adjust(0, 0, 1, 1); buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()

clips = []
test_rows = esc.iloc[te]
for cls in D.classes:                                     # first fold-1 clip of each class
    row = test_rows[test_rows.category == cls].iloc[0]; s = load(row.path); item = {"cls": cls, "file": Path(row.path).name, "conds": {}}
    for cid, _, pool, snr in CONDS:
        x = s if pool is None else mix(s, noise_segment(pools[pool], len(s), rng_for(row.path, "test", pool, snr)), snr)[0]
        L, S = feats(x); preds = {}
        for sysid, _ in SYSTEMS:
            yhat, p = predict(sysid, L, S); top = np.argsort(p)[::-1][:3]
            preds[sysid] = {"pred": D.classes[yhat], "ok": D.classes[yhat] == cls, "top": [[D.classes[i], round(float(p[i]), 3)] for i in top]}
        item["conds"][cid] = {"wav": b64_wav(x), "spec": b64_spec(L), "preds": preds}
    clips.append(item); print(f"{cls:15s} done", flush=True)

# ---- the whole test fold (80 clips) from cached features, and the paper-level means (all folds, all seeds) ----
fold1 = {}
for cid, _, pool, snr in CONDS:
    Z = D.get("clean" if pool is None else f"test_{pool}_{snr}"); yt = D.y[te]; fold1[cid] = {}
    for sysid, _ in SYSTEMS:
        if sysid in ("A", "A+"): yp = M[sysid].predict(Z["mfcc"][te])
        else:
            net, mu, sd = M[sysid]
            with torch.no_grad(): yp = net(torch.from_numpy((Z["logmel"][te].astype(np.float32) - mu) / sd)[:, None]).argmax(1).numpy()
        fold1[cid][sysid] = int((yp == yt).sum())
R = pd.concat([pd.read_csv("results/runs_svm.csv"), pd.read_csv("results/runs_cnn.csv")])
paper = {}
for noise in ["clean"] + [p for p, _ in NOISES]:
    g = R[R.noise == noise].groupby(["system", "snr"]).macro_f1.mean()
    paper[noise] = {sysid: {("clean" if np.isinf(sn) else str(int(sn))): round(float(v), 3) for (sy, sn), v in g.items() if sy == sysid}
                    for sysid, _ in SYSTEMS}
rc = [f"recall_{i}" for i in range(len(D.classes))]
perclass = {}
for noise in [p for p, _ in NOISES]:
    perclass[noise] = {}
    for sysid, _ in SYSTEMS:
        g = R[(R.system == sysid) & ((R.noise == noise) | (R.noise == "clean"))].groupby("snr")[rc].mean()
        perclass[noise][sysid] = {("clean" if np.isinf(sn) else str(int(sn))): [round(float(v), 3) for v in row] for sn, row in g.iterrows()}
cost = pd.read_csv("results/cost.csv")[["system", "total_ms", "model_kb", "parameters"]].to_dict("records") if Path("results/cost.csv").exists() else []
data = {"classes": D.classes, "conds": [[c[0], c[1]] for c in CONDS], "noises": NOISES, "snrs": SNRS,
        "systems": SYSTEMS, "clips": clips, "fold1": fold1, "fold_n": int(len(te)), "paper": paper, "perclass": perclass, "cost": cost}
html = Path(__file__).with_name("demo_template.html").read_text().replace("/*__DATA__*/null", json.dumps(data))
Path("outputs").mkdir(exist_ok=True); Path("outputs/demo.html").write_text(html)
print(f"Saved outputs/demo.html ({Path('outputs/demo.html').stat().st_size/1e6:.1f} MB)")

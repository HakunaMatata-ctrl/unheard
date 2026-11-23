"""Per-clip cost on CPU, single thread: feature extraction + inference, model size, peak RAM.
Each system runs in its own process so peak RAM is not shared; 5 passes, median and range reported.
Timing excludes audio file loading/resampling (clips are decoded once before timing). Usage: python src/measure_cost.py configs/main.yaml"""
import json, pickle, resource, subprocess, sys, time
from pathlib import Path
import numpy as np

N_WARM, N_TIME, N_REP = 10, 200, 5

def child(cfg_path, system):
    import torch, librosa, yaml
    torch.set_num_threads(1)
    sys.path.insert(0, str(Path(__file__).parent))
    from mixing import load, SR
    from common import Data, splits
    cfg = yaml.safe_load(open(cfg_path)); F = cfg["features"]; D = Data(cfg)
    k, tr, va, te = next(splits(D.fold))                      # fold-1 split, same as the saved CNN models
    clips = [load(p) for p in __import__("pandas").read_csv(Path(cfg["paths"]["manifests"]) / "esc10.csv").path.iloc[te]]
    def logmel(x):
        M = librosa.feature.melspectrogram(y=x, sr=SR, n_fft=F["n_fft"], hop_length=F["hop"], n_mels=F["n_mels"])
        return librosa.power_to_db(M, ref=1.0, amin=1e-10, top_db=80.0)
    if system in ("A", "A+"):
        from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.svm import SVC
        X, y = D.get("clean")["mfcc"][tr], D.y[tr]
        if system == "A+":
            A = D.get("aug_seed0"); m = np.isin(A["clip_idx"], tr)
            X, y = np.vstack([X, A["mfcc"][m]]), np.concatenate([y, D.y[A["clip_idx"][m]]])
        clf = make_pipeline(StandardScaler(), SVC(C=10, gamma=0.001)).fit(X, y)   # modal hyper-parameters chosen on validation
        size = len(pickle.dumps(clf)); n_par = int(clf[-1].support_vectors_.size); extra = f"{clf[-1].n_support_.sum()} support vectors"
        def feat(x):
            L = logmel(x); m = librosa.feature.mfcc(S=L, n_mfcc=F["n_mfcc"]); d = librosa.feature.delta(m)
            return np.concatenate([m.mean(1), m.std(1), d.mean(1), d.std(1)])[None]
        infer = lambda f: clf.predict(f)
    else:
        from train_cnn_model import SmallCNN
        ck = torch.load(f"models/{system}.pt", weights_only=False)
        net = SmallCNN(len(D.classes), ck["cfg"]["channels"], ck["cfg"]["dropout"]); net.load_state_dict(ck["state"]); net.eval()
        size = sum(t.numel() * t.element_size() for t in ck["state"].values()); n_par = sum(p.numel() for p in net.parameters()); extra = ""
        feat = lambda x: torch.from_numpy(((logmel(x) - ck["mu"]) / ck["sd"]).astype(np.float32))[None, None]
        def infer(f):
            with torch.no_grad(): return net(f).argmax(1)
    tf, ti = [], []
    for i in range(N_WARM + N_TIME):
        x = clips[i % len(clips)]
        t0 = time.perf_counter(); f = feat(x); t1 = time.perf_counter(); infer(f); t2 = time.perf_counter()
        if i >= N_WARM: tf.append(t1 - t0); ti.append(t2 - t1)
    tf, ti, tt = np.array(tf) * 1e3, np.array(ti) * 1e3, (np.array(tf) + np.array(ti)) * 1e3
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 if sys.platform == "darwin" else 1 / 1024)
    print(json.dumps({"system": system, "feat_ms": float(np.median(tf)), "infer_ms": float(np.median(ti)),
                      "total_ms": float(np.median(tt)), "total_p95_ms": float(np.percentile(tt, 95)),
                      "model_kb": size / 1024, "parameters": n_par, "peak_rss_mb": peak / 2**20, "note": extra}))

if __name__ == "__main__":
    if len(sys.argv) > 2: child(sys.argv[1], sys.argv[2]); sys.exit()
    import pandas as pd, platform
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "configs/main.yaml"; rows = []
    SYSTEMS = ["A", "A+", "B", "C"]
    for rep in range(N_REP):                                 # fresh process per system and pass; order rotates each pass
        for s in SYSTEMS[rep % 4:] + SYSTEMS[:rep % 4]:
            out = subprocess.run([sys.executable, __file__, cfg_path, s], capture_output=True, text=True)
            if out.returncode: print(out.stderr); sys.exit(1)
            rows.append({"pass": rep + 1, **json.loads(out.stdout.strip().splitlines()[-1])})
        print(f"pass {rep + 1}/{N_REP} done", flush=True)
    raw = pd.DataFrame(rows); Path("results").mkdir(exist_ok=True); raw.to_csv("results/cost_runs.csv", index=False)
    g = raw.groupby("system", sort=False)
    df = g[["feat_ms", "infer_ms", "total_ms", "total_p95_ms", "peak_rss_mb"]].median()
    df["total_ms_min"], df["total_ms_max"] = g.total_ms.min(), g.total_ms.max()
    df[["model_kb", "parameters", "note"]] = g[["model_kb", "parameters", "note"]].first()
    df = df.reindex(SYSTEMS).reset_index(); df.to_csv("results/cost.csv", index=False)
    print(f"CPU single thread | {platform.processor() or platform.machine()} | {platform.platform()}")
    print(f"Per pass: median of {N_TIME} clips (5 s, 16 kHz) after {N_WARM} warm-up; table: median over {N_REP} passes, range of total in total_ms_min/max")
    print(df.round(2).to_string(index=False))

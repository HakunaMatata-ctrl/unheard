"""B (clean training) and C (noise-aware training): the same small CNN on log-mel."""
import copy, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
from common import load_cfg, Data, splits, metrics, save_runs, summary
from train_cnn_model import SmallCNN

cfg = load_cfg(); D = Data(cfg); nC = len(D.classes); T = cfg["cnn"]
dev = torch.device("cpu")   # MPS backend unsupported on this macOS version

def predict(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + 256].to(dev)).argmax(1).cpu() for i in range(0, len(x), 256)]).numpy()

def train_one(system, seed, tr, va):
    torch.manual_seed(seed); np.random.seed(seed)
    Xc = D.get("clean")["logmel"]; Xs, ys = [Xc[tr]], [D.y[tr]]
    if system == "C":                                        # noisy copies of the SAME training clips only
        A = D.get(f"aug_seed{seed}"); m = np.isin(A["clip_idx"], tr)
        Xs.append(A["logmel"][m]); ys.append(D.y[A["clip_idx"][m]])
    mu = float(Xc[tr].astype(np.float32).mean()); sd = float(Xc[tr].astype(np.float32).std())   # clean train stats
    norm = lambda a: torch.from_numpy((a.astype(np.float32) - mu) / sd)[:, None]
    Xt, yt = norm(np.concatenate(Xs)), torch.from_numpy(np.concatenate(ys))
    vsets = [(norm(D.get(v)["logmel"][va]), D.y[va]) for v in D.val_sets()]
    model = SmallCNN(nC, T["channels"], T["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    g = torch.Generator().manual_seed(seed); best, best_ep, bad, state = -1.0, -1, 0, None
    for ep in range(T["epochs"]):
        model.train(); perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), T["batch"]):
            b = perm[i:i + T["batch"]]
            loss = nn.functional.cross_entropy(model(Xt[b].to(dev)), yt[b].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        # early stopping on the validation fold: mean macro-F1 over clean + validation-noise (same rule as the SVM)
        score = float(np.mean([metrics(y, predict(model, x), nC)["macro_f1"] for x, y in vsets]))
        if score > best: best, best_ep, bad, state = score, ep, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= T["patience"]: break
    model.load_state_dict(state)
    return model, mu, sd, best, best_ep, ep + 1

rows, sel, preds = [], [], {}
Path("models").mkdir(exist_ok=True)
n_params = sum(p.numel() for p in SmallCNN(nC, T["channels"], T["dropout"]).parameters())
print(f"Device: {dev}  |  SmallCNN parameters: {n_params:,}")
for system in ["B", "C"]:
    for seed in cfg["seeds"]:
        for k, tr, va, te in splits(D.fold):
            t0 = time.time()
            model, mu, sd, vbest, ep_best, ep_run = train_one(system, seed, tr, va)
            sel.append({"system": system, "seed": seed, "fold": k, "best_epoch": ep_best + 1,
                        "epochs_run": ep_run, "val_score": vbest, "train_s": time.time() - t0})
            for noise, snr, name in D.test_conditions():
                x = torch.from_numpy((D.get(name)["logmel"][te].astype(np.float32) - mu) / sd)[:, None]
                p = predict(model, x); preds[f"{system}|{seed}|{k}|{noise}|{snr}"] = p
                rows.append({"system": system, "seed": seed, "fold": k, "noise": noise, "snr": snr,
                             **metrics(D.y[te], p, nC)})
            if seed == cfg["seeds"][0] and k == 1:        # keep one trained model per system for cost measurement
                torch.save({"state": model.cpu().state_dict(), "mu": mu, "sd": sd, "cfg": T}, f"models/{system}.pt")
            print(f"{system} seed={seed} fold={k}  best_epoch={ep_best+1:3d}/{ep_run:3d}  val={vbest:.3f}  "
                  f"{time.time()-t0:5.1f}s", flush=True)

df = save_runs(rows, "results/runs_cnn.csv"); save_runs(sel, "results/cnn_selection.csv")
np.savez("results/preds_cnn.npz", **preds)
allr = pd.concat([pd.read_csv("results/runs_svm.csv"), df]) if Path("results/runs_svm.csv").exists() else df
print("\nMacro-F1 on test folds (mean±std over folds and seeds)")
print(summary(allr, D.classes)[["A", "A+", "B", "C"]].to_string() if "A" in set(allr.system) else summary(allr, D.classes).to_string())

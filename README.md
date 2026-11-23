# Environmental sound recognition under unseen background noise (ESC-10)

Course project, DEN733 Advanced Edge AI. Compares a classical MFCC+SVM pipeline with a small CNN on
log-mel spectrograms, each trained on clean audio and with noise-aware training, and tests them on
**real noise never seen in training** (DEMAND café/restaurant/meeting babble, traffic and station noise)
and on speech from **unseen speakers**, at 20 to −5 dB SNR. Accuracy and per-clip CPU cost are reported together.

| ID | System | Training data |
|----|--------|---------------|
| A  | 40 MFCC + Δ (mean/std, 160-d) → RBF SVM | clean |
| A+ | same | clean + 4 noisy copies per clip (0–20 dB) |
| B  | SmallCNN (4 conv blocks, 98,682 params, 387 KB) on 64-band log-mel | clean |
| C  | same | clean + 4 noisy copies per clip (0–20 dB) |

## Quick start
```zsh
python3 -m venv ~/.venvs/den733 && source ~/.venvs/den733/bin/activate
pip install -r requirements.txt
./run_all.sh --skip-cnn     # ~15 min: rebuilds everything except CNN training, reuses results/ and models/
./run_all.sh                # full run incl. CNN training (~2.5 h on an Apple M2 CPU)
```
`run_all.sh` ends with `src/check_integrity.py` (16 automated checks); it must print `ALL CHECKS PASSED`.

## Data (download separately; not redistributed here)
| Dataset | Use | Source | License |
|---------|-----|--------|---------|
| ESC-50 (ESC-10 subset) | target sounds; 21 other classes as train/val noise | github.com/karolpiczak/ESC-50 | CC BY-NC 3.0 |
| LibriSpeech dev-clean | speech noise, 40 speakers split 24/6/10 (train/val/test) | openslr.org/12 | CC BY 4.0 |
| DEMAND (16 kHz, ch01) | real test noise only: PCAFETER, PRESTO, OMEETING, STRAFFIC, PSTATION | zenodo.org/records/1227121 | CC BY-SA 3.0 |

Expected layout (paths set in `configs/main.yaml`):
```
~/datasets/den733/ESC-50-master/{audio,meta}
~/datasets/den733/LibriSpeech/dev-clean/<speaker>/<chapter>/*.flac
~/datasets/den733/demand/<ENV>/ch01.wav
~/datasets/den733/cache/          # feature cache, written by build_features.py (~400 MB)
```

## Protocol
- ESC-10 predefined 5 folds. Run *k*: test fold *k*, validation fold *k*+1, train on the other three. Every clip is tested once.
- Noise roles are disjoint: training noise (16 ESC-50 classes + 24 speakers), validation noise (5 other classes + 6 speakers),
  test noise (DEMAND + 10 unseen speakers). Sound classes acoustically close to the targets are excluded from all noise pools.
- Mixing (`src/mixing.py`): noise is scaled so that active-event signal power / noise power equals the target SNR;
  a uniform anti-clipping gain keeps the SNR exact. Mixtures are seeded by file/condition keys, so every system sees identical inputs.
- Hyper-parameters are chosen on the validation fold only (SVM grid C ∈ {0.1, 1, 10, 100}, γ ∈ {scale, 0.01, 0.001};
  CNN early stopping on mean validation macro-F1 over clean, 10 dB and 0 dB).
- A+, B, C: 3 seeds × 5 folds. A is deterministic (5 folds).
- Metrics: macro-F1 and per-class recall. Statistics: fold-level win counts (seeds averaged within fold), and a paired cluster
  bootstrap over the 304 ESC-10 source recordings (5,000 resamples; 95% and Bonferroni-simultaneous intervals over 15 conditions, no bootstrap p-values) for C vs B. The bootstrap keeps trained models fixed (test-sample variability only); fold wins cover training variability.
- Cost (`src/measure_cost.py`): single CPU thread, feature extraction + inference per 5-s clip, audio loading excluded;
  median of 200 clips per pass, median of 5 passes in fresh processes; also model size and peak RAM.
  The SVMs here use C=10, γ=0.001, the hyper-parameter pair selected on validation for fold 1 (the timing split).

## Scripts (`src/`, run in this order by `run_all.sh`)
| Script | Output |
|--------|--------|
| `prepare_data.py` | `manifests/esc10.csv`, `manifests/noise_pools.json` |
| `fig_samples.py` | Fig. 2 (`figures/fig_samples.pdf`), example WAVs in `outputs/listen/` |
| `build_features.py` | log-mel + MFCC cache for clean, validation, test and augmented sets |
| `train_svm.py` | `results/runs_svm.csv` |
| `train_cnn.py` (+ `train_cnn_model.py`) | `results/runs_cnn.csv`, `results/preds_cnn.npz`, `results/cnn_selection.csv`, `models/{B,C}.pt` |
| `measure_cost.py` | `results/cost.csv`, `results/cost_runs.csv` |
| `make_figures.py` | Figs. 3–5, Table II (`figures/table_results.tex`), `results/fold_wins.csv` |
| `stats_bootstrap.py` | `results/stats_bootstrap.csv` |
| `demo_build.py` + `demo_template.html` | `outputs/demo.html` (self-contained, open in any browser) |
| `check_integrity.py` | 16 pass/fail checks (splits, leakage, SNR accuracy, determinism, completeness) |

Shared code: `common.py` (config, cache, splits, metrics), `mixing.py` (deterministic SNR mixing).

## Environment
Tested on macOS 14.3 (Apple M2, 8 GB RAM), Python 3.14, CPU only (`requirements.txt`).
PyTorch's MPS backend is disabled because it crashed on this macOS version; all results are CPU results.
Re-running `./run_all.sh --skip-cnn` reproduces `runs_svm.csv`, `stats_bootstrap.csv` and `fold_wins.csv` exactly;
CPU timings vary by machine and load.
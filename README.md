# UNHEARD

### Environmental Sound Classification Under Unseen Background Noise

UNHEARD studies how environmental sound classifiers behave when the background noise at test time was never heard during training. Noise-aware training (adding noisy copies of the training clips) is a common way to make such classifiers robust. It is often evaluated with test noise of the same type as the training noise, which may not show how well the robustness carries over to real recordings of a different kind.

We train a classical MFCC+SVM pipeline and a small CNN on ESC-10, each on clean audio and with noise-aware training. We then test all four systems on identical mixtures of three kinds:

- real babble that was never used in training;
- real traffic and station noise that was never used in training;
- a matched-type control: speech from held-out speakers.

The SNRs range from 20 to −5 dB. Macro-F1 is reported together with the per-clip CPU cost of the full pipeline, because the target setting is on-device (edge) inference.

## Contributions

- **An evaluation protocol with disjoint noise roles.** Training, validation and test noise come from separate sources, separate speakers and separate files. The test conditions include real noise recordings (DEMAND) that no system sees during training, alongside a matched-type control.
- **A controlled comparison that separates the model from the training data.** All four systems use the same folds and identical test mixtures. A and A+ use MFCC statistics with an RBF SVM; B and C use log-mel spectrograms with the same small CNN. Within each pair, the only difference is the training data (clean or noise-aware).
- **Macro-F1 and cost reported together.** Each system's single-thread CPU time per 5-s clip includes feature extraction, and is reported alongside model size and peak memory.
- **Uncertainty reported at two levels.** Fold-level win counts show whether a difference is consistent across the five test folds. A paired cluster bootstrap over source recordings estimates test-sample (recording-level) variability. Automated integrity checks cover the data splits and the mixing.

This is an empirical study on a small benchmark (see [Limitations](#limitations)). It does not propose a new model architecture.

## Systems

| ID | Features | Classifier | Training data |
|----|----------|------------|---------------|
| A  | 40 MFCC + Δ, mean and std over time (160-d) | RBF SVM (C, γ tuned on validation) | clean |
| A+ | same as A | same as A | clean + 4 noisy copies per clip, SNR ~ U(0, 20) dB |
| B  | 64-band log-mel (n_fft 1024, hop 320, 16 kHz) | SmallCNN: 4 × (conv 3×3–BN–ReLU–max-pool), 16/32/64/128 channels, global average pooling, dropout 0.3, linear; 98,682 parameters | clean |
| C  | same as B | same as B | clean + 4 noisy copies per clip, SNR ~ U(0, 20) dB |

The CNNs use AdamW (lr 1e-3, weight decay 1e-4) with batch size 32 for at most 80 epochs. Early stopping (patience 15) tracks the mean validation macro-F1 over clean, 10 dB and 0 dB. For A+ and C, noisy copies come only from the training clips of each fold, and noise only from the training pools. All settings are in `configs/main.yaml`.

## Main results

Macro-F1 is the mean ± std over the 5 test folds (and over 3 seeds for A+, B and C). "Mean" is the average over the five test SNRs (−5, 0, 5, 10, 20 dB). Values come from `results/runs_svm.csv`, `results/runs_cnn.csv` and `results/cost.csv`, and match `figures/table_results.tex`.

| System | Clean | Real babble, 0 dB | Real babble, mean | Real traffic/station, 0 dB | Real traffic/station, mean | Matched-type speech, 0 dB | Matched-type speech, mean | CPU ms/clip | Size (KB) |
|---|---|---|---|---|---|---|---|---|---|
| A  | 0.74 ± 0.05 | 0.34 ± 0.06 | 0.43 | 0.20 ± 0.04 | 0.36 | 0.24 ± 0.05 | 0.36 | 3.4 | 298 |
| A+ | 0.75 ± 0.05 | 0.39 ± 0.04 | 0.48 | 0.27 ± 0.05 | 0.42 | 0.58 ± 0.06 | 0.63 | 3.6 | 1,152 |
| B  | 0.83 ± 0.04 | 0.35 ± 0.07 | 0.47 | 0.30 ± 0.08 | 0.45 | 0.56 ± 0.07 | 0.59 | 6.4 | 387 |
| C  | 0.84 ± 0.03 | 0.48 ± 0.07 | 0.60 | 0.42 ± 0.10 | 0.56 | 0.74 ± 0.06 | 0.76 | 6.1 | 387 |

![Macro-F1 versus SNR for the four systems on the three test conditions](figures/fig_comparison.png)

*Macro-F1 (mean ± std) versus SNR for each test condition. Clean audio is shown as a separate reference point to the right of the dotted line. The shaded region (−5 dB) lies outside the 0–20 dB training range.*

**Observations** (all values from the result files):

- **The gain from noise-aware training differed between the two model families.** At 0 dB, A+ improves on A by +0.35 macro-F1 on matched-type speech but only by +0.05 (babble) and +0.07 (traffic/station) on real noise. C improves on B by +0.18, +0.14 and +0.12 respectively (`results/fold_wins.csv`).
- **Matched-type and real-noise results differ.** At 0 dB, C reaches 0.74 on held-out speakers but 0.48 on real babble and 0.42 on real traffic/station noise. In this setup, a matched-type test alone would therefore have given a more optimistic estimate than the real recordings did. The comparison does not isolate the cause; noise type, recording conditions and spectral overlap with the target classes all differ between the test sets.
- **Noise-aware training did not reduce clean performance** in this setting: clean macro-F1 changed by +0.01 for both the SVM and the CNN.
- **C outperformed B consistently.** C exceeded B in all 5 test folds in each of the 15 noisy conditions. In the cluster bootstrap, the macro-F1 gain ranges from +0.05 to +0.18. Its 95% confidence interval and its Bonferroni-simultaneous 99.67% interval both exclude zero in all 15 conditions (`results/stats_bootstrap.csv`). The narrowest margin is for traffic/station noise at −5 dB, below the training SNR range.
- **A+ vs A is less consistent.** A+ beat A in all 5 folds in every matched-speech condition, but only in 5 of the 10 real-noise conditions.
- **Cost:** B and C share the same network, so their timing difference (6.4 vs 6.1 ms; per-pass ranges 6.2–6.5 and 6.1–6.3 ms) reflects run-to-run variation rather than a real difference. C processes a 5-s clip in about 6 ms on one CPU thread, roughly 820× faster than real time.

## Data

The datasets are not redistributed here; download them from their original sources.

| Dataset | Use in this study | Source | License |
|---------|-------------------|--------|---------|
| ESC-50 (ESC-10 subset) | Target sounds (400 clips, 10 classes). 21 other ESC-50 classes are used as training (16) and validation (5) noise. | https://github.com/karolpiczak/ESC-50 | CC BY-NC 3.0 |
| LibriSpeech dev-clean | Speech noise. 40 speakers split 24 / 6 / 10 (train / validation / test). | https://www.openslr.org/12 | CC BY 4.0 |
| DEMAND (16 kHz, channel 1) | Real test noise only. Babble: PCAFETER, PRESTO, OMEETING. Traffic/station: STRAFFIC, PSTATION. | https://zenodo.org/records/1227121 | CC BY-SA 3.0 |

Expected layout (paths set in `configs/main.yaml`):

```
~/datasets/den733/ESC-50-master/{audio,meta}
~/datasets/den733/LibriSpeech/dev-clean/<speaker>/<chapter>/*.flac
~/datasets/den733/demand/<ENV>/ch01.wav
~/datasets/den733/cache/          # feature cache, written by build_features.py (~400 MB)
```

## Evaluation protocol

- **Folds:** the predefined ESC-10 folds. In run *k*, fold *k* is the test fold, fold *k*+1 is the validation fold, and the remaining three folds are used for training. Every clip is tested exactly once, and no source recording spans two folds.
- **Disjoint noise roles:**
  - Training noise: 16 ESC-50 classes and 24 LibriSpeech speakers.
  - Validation noise: 5 other ESC-50 classes and 6 speakers, mixed at 10 and 0 dB.
  - Test noise: DEMAND recordings and 10 held-out speakers.
  - ESC-50 classes acoustically close to the targets are excluded from all noise pools (list in `configs/main.yaml`).
- **Mixing** (`src/mixing.py`): noise is scaled so that the ratio of active-event signal power to noise power equals the target SNR. The active regions are found with an energy threshold (`librosa.effects.split`, `top_db=40`), because ESC clips contain silent padding. A uniform anti-clipping gain is applied afterwards and does not change the SNR. Noise files and offsets are seeded from file and condition keys, so all systems see identical test mixtures.
- **Test SNRs:** clean, 20, 10, 5, 0 and −5 dB. The −5 dB condition lies outside the training range.
- **Model selection:** on the validation fold only.
  - SVM: grid over C ∈ {0.1, 1, 10, 100} and γ ∈ {scale, 0.01, 0.001}.
  - CNN: early stopping, as described under [Systems](#systems).
- **Runs:** A+, B and C use 3 seeds × 5 folds. A is deterministic and uses 5 folds.
- **Metrics:** macro-F1 and per-class recall. Accuracy is also stored in the result files.

### Statistical methodology

The three seeds share the same test folds, so seed–fold pairs are not independent. We therefore report two complementary analyses for C vs B:

1. **Fold level** (`src/make_figures.py` → `results/fold_wins.csv`; `src/stats_bootstrap.py`): seeds are averaged within each fold, giving five independent comparisons per condition. The number of folds in which C beats B is reported, with an exact one-sided sign test (5/5 gives p = 0.031 per condition, uncorrected).
2. **Recording level** (`src/stats_bootstrap.py` → `results/stats_bootstrap.csv`): a paired cluster bootstrap over the 304 ESC-10 source recordings, with 5,000 resamples. Clips cut from the same recording are resampled together. Each resample recomputes the seed-averaged macro-F1 of B and C on the same clips. The script reports 95% intervals and Bonferroni-simultaneous intervals over the 15 noisy conditions. No bootstrap p-values are reported.

The bootstrap keeps the trained models fixed, so it captures test-sample variability only. The fold-level analysis shows whether the gain is consistent across folds, each of which has its own trained models and test clips; with five folds and three seeds, it is not a complete measure of training variability. A+ vs A is reported with fold-level win counts only.

### Cost measurement

Cost is measured by `src/measure_cost.py` on a single CPU thread:

- **Timing:** feature extraction plus inference per 5-s, 16 kHz clip. Audio loading is excluded.
- **Repetitions:** the median of 200 clips (after 10 warm-up clips) per pass, then the median of 5 passes, each in a fresh process. The per-pass range is stored in `results/cost.csv`, and the raw passes in `results/cost_runs.csv`.
- **Also reported:** model size and peak RAM.
- **SVM hyperparameters:** C = 10, γ = 0.001, the pair selected on validation for fold 1, which is the split used for timing.

## Reproducing the results

Requirements: macOS with `zsh` (the pipeline script uses `zsh` and `caffeinate`), Python 3.14, and the three datasets above.

```zsh
git clone https://github.com/HakunaMatata-ctrl/unheard.git && cd unheard
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh --skip-cnn     # rebuild everything except CNN training; reuses results/runs_cnn.csv, results/preds_cnn.npz, models/
./run_all.sh                # full run including CNN training (about 2.4 h of training on an Apple M2 CPU)
```

`run_all.sh` runs ten steps in order:

1. manifests and noise pools
2. mixing example figure
3. feature cache
4. systems A and A+
5. systems B and C
6. CPU cost
7. figures and results table
8. C vs B statistics
9. interactive demo
10. integrity checks

The last step (`src/check_integrity.py`, 16 checks) must print `ALL CHECKS PASSED`. It covers:

- splits, recording leakage, and noise-file and speaker disjointness;
- SNR accuracy and deterministic regeneration of the cached test features;
- feature shapes, augmentation bounds, and completeness of predictions and result rows.

Re-running `./run_all.sh --skip-cnn` rebuilt the manifests, features and SVM systems from the raw audio, and reproduced `runs_svm.csv`, `stats_bootstrap.csv` and `fold_wins.csv` exactly. With this option, `runs_cnn.csv` is reused, not regenerated. CPU timings vary with machine and load.

On other operating systems, run the scripts in `src/` in the order listed in `run_all.sh`, each with `configs/main.yaml` as its argument.

**Environment used:** macOS 14.3.1, Apple M2 (8 GB RAM), Python 3.14, CPU only, pinned packages in `requirements.txt`. PyTorch's MPS backend is disabled (`src/train_cnn.py` uses the CPU) because it failed on this macOS version, so all results are CPU results.

## Interactive demo

`src/demo_build.py` combines `src/demo_template.html` with the results into a single self-contained page, `outputs/demo.html`, which opens in any browser without a server. The page offers:

- clean, real babble and real traffic/station conditions at each test SNR, with a short explanation of SNR;
- the macro-F1 curves and the paper-level scores of all four systems;
- per-class recall of B vs C;
- the cost panel;
- ten example clips (one per class, from test fold 1), each with audio, a log-mel spectrogram, and each system's prediction. A "Hear clean" toggle switches both the audio and the predictions to the clean version.
- a five-step guided tour.

The demo embeds audio derived from ESC-50 and DEMAND, so it is **not included in this repository**. Build it locally after downloading the datasets:

```zsh
python src/demo_build.py configs/main.yaml && open outputs/demo.html
```

## Repository structure

```
configs/main.yaml          all paths, splits, noise roles, features and training settings
src/
  prepare_data.py          manifests and disjoint noise pools
  mixing.py                deterministic active-event SNR mixing
  build_features.py        log-mel and MFCC-statistics cache
  common.py                config, cached data, fold splits, metrics
  train_svm.py             systems A and A+
  train_cnn.py             systems B and C (model in train_cnn_model.py)
  measure_cost.py          CPU timing, model size, peak RAM
  make_figures.py          figures, results table, fold-level wins
  stats_bootstrap.py       C vs B fold wins and cluster bootstrap
  fig_samples.py           clean/noisy spectrogram example
  demo_build.py            interactive demo (with demo_template.html)
  check_integrity.py       16 pass/fail integrity checks
results/                   per-run metrics, CNN predictions and selection log, cost, statistics
models/                    trained CNNs B and C (seed 0, fold 1), used by the cost measurement and the demo
figures/                   generated figures (PDF and PNG) and figures/table_results.tex
run_all.sh                 full pipeline
make_zip.sh                packages the project for course submission
```

`manifests/`, `outputs/` and the feature cache are generated locally and are not tracked.

## Limitations

- **Small benchmark.** ESC-10 has 400 clips in 10 classes. Results may not transfer to larger label sets or to longer, unsegmented recordings.
- **Synthetic mixtures.** The noise is added at controlled SNRs. Reverberation, microphone and channel effects, and overlapping target events are not modelled.
- **Limited real test noise.** DEMAND provides five environments, using channel 1 only. The real-noise results describe these recordings, not real-world noise in general.
- **Out-of-range SNR.** The −5 dB condition lies outside the 0–20 dB training range, and the variance there is large.
- **One architecture per family.** Only one small CNN and one SVM configuration were tested, with no front-end denoising.
- **Cost on a laptop, not an edge device.** Cost was measured on a laptop CPU (single thread), not on an embedded device. The timings are indicative and machine-dependent.
- **Fixed models in the bootstrap.** The cluster bootstrap holds the trained models fixed, so it does not capture the full uncertainty of retraining on new recordings.

## Citation

No associated paper has been published yet. If you use this code, please cite the repository:

```bibtex
@misc{unheard2026,
  title        = {{UNHEARD}: Environmental Sound Classification Under Unseen Background Noise},
  author       = {{HakunaMatata-ctrl}},
  year         = {2026},
  howpublished = {\url{https://github.com/HakunaMatata-ctrl/unheard}}
}
```

Please also cite the datasets:

- ESC-50: K. J. Piczak, "ESC: Dataset for Environmental Sound Classification," *Proc. ACM Multimedia*, 2015.
- LibriSpeech: V. Panayotov, G. Chen, D. Povey, S. Khudanpur, "LibriSpeech: An ASR corpus based on public domain audio books," *Proc. ICASSP*, 2015.
- DEMAND: J. Thiemann, N. Ito, E. Vincent, "The Diverse Environments Multi-channel Acoustic Noise Database (DEMAND)," *Proc. Meetings on Acoustics*, 2013.

## License

No license has been chosen for the code yet. Until a `LICENSE` file is added, all rights are reserved.

The datasets keep their own licenses (CC BY-NC 3.0, CC BY 4.0 and CC BY-SA 3.0, as listed above). Derived audio, such as the demo page and the example mixtures, is subject to those terms.

## Project origin

This work began as the course project for DEN733 Advanced Edge AI (Fall 2026). `make_zip.sh` builds the course submission package.

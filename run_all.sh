#!/usr/bin/env zsh
# Full pipeline, in order. Run from the project root with the venv active:
#   source ~/.venvs/den733/bin/activate && ./run_all.sh            # everything (CNN training ~2-4 h on an M2 CPU)
#   ./run_all.sh --skip-cnn                                         # reuse results/runs_cnn.csv + preds_cnn.npz + models/
set -euo pipefail
cd "${0:A:h}"
CFG=configs/main.yaml
SKIP_CNN=0; [[ "${1:-}" == "--skip-cnn" ]] && SKIP_CNN=1
step() { print -P "\n%B==> $1%b"; shift; "$@"; }

step "1/10 manifests + noise pools"        python src/prepare_data.py $CFG
step "2/10 Fig. 2 mixing example"          python src/fig_samples.py $CFG
step "3/10 feature cache"                  python src/build_features.py $CFG
step "4/10 systems A, A+ (MFCC+SVM)"       python src/train_svm.py $CFG
if (( SKIP_CNN )); then
  for f in results/runs_cnn.csv results/preds_cnn.npz models/B.pt models/C.pt; do [[ -f $f ]] || { echo "missing $f; run without --skip-cnn"; exit 1; }; done
  print "\n==> 5/10 systems B, C (CNN): skipped, reusing saved results"
else
  step "5/10 systems B, C (CNN)"           caffeinate -i python -u src/train_cnn.py $CFG
fi
step "6/10 cost on CPU"                    python src/measure_cost.py $CFG
step "7/10 figures + Table II"             python src/make_figures.py $CFG
step "8/10 C vs B statistics"              python src/stats_bootstrap.py $CFG
step "9/10 interactive demo"              python src/demo_build.py $CFG
step "10/10 integrity checks"             python src/check_integrity.py $CFG
print "\nDone. Paper assets in figures/, numbers in results/, demo in outputs/demo.html"

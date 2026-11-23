#!/usr/bin/env zsh
# Build the submission package. Usage: ./make_zip.sh
set -euo pipefail
cd "${0:A:h}"
NAME=Fall26_DEN733_Project_1106329_Final
rm -f "$NAME.zip"
zip -rq -X "$NAME.zip" README.md requirements.txt run_all.sh make_zip.sh configs src manifests results models figures outputs \
  -x "*/__pycache__/*" "*.DS_Store" "*.pyc"
[[ -f paper.pdf ]] && zip -q "$NAME.zip" paper.pdf
ls -lh "$NAME.zip" | awk '{print $5, $9}'

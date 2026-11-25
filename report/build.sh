#!/usr/bin/env bash
# Build report/report.pdf from report/report.md (needs pandoc + a LaTeX install).
# Usage: bash report/build.sh
set -euo pipefail
cd "$(dirname "$0")"
pandoc report.md \
  --citeproc --bibliography=references.bib \
  --pdf-engine=xelatex \
  --number-sections \
  -V geometry:margin=1in -V fontsize=11pt -V linkcolor=blue -V urlcolor=blue \
  -o report.pdf
echo "built report/report.pdf"

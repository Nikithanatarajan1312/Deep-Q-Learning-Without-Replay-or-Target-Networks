#!/usr/bin/env bash
# Build report/report.pdf from report/report.md (needs pandoc + a LaTeX install).
# Usage: bash report/build.sh
set -euo pipefail
cd "$(dirname "$0")"
awk '
  /^<!-- TABLE: (agent_comparison|ablation|env_sweep) -->$/ {
    path = "../analysis/tables/" $3 ".md"
    while ((getline row < path) > 0) print row
    close(path)
    next
  }
  { print }
' report.md | pandoc --from=markdown \
  --citeproc --bibliography=references.bib --csl=ieee.csl \
  --pdf-engine=xelatex \
  --number-sections \
  -V geometry:margin=1in -V fontsize=11pt -V linkcolor=black -V citecolor=black -V urlcolor=blue \
  -o report.pdf
echo "built report/report.pdf"

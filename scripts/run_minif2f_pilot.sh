#!/bin/sh
# v18 miniF2F pilot: 18 theorems, round-robin across problem families.
# Log: results/v18_pilot.log — checkpoint: results/v18_minif2f_pilot.json
cd "$(dirname "$0")/.."
PYTHONIOENCODING=utf-8 \
  .venv/Scripts/python.exe -u -m experiments.minif2f_protocol \
    --limit 18 --stratify \
    --output results/v18_minif2f_pilot.json \
    --library results/v18_lemma_library_pilot.json \
    > results/v18_pilot.log 2>&1

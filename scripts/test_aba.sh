#!/usr/bin/env bash

set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

mkdir -p logs

cmake -S . -B build
cmake --build build --target nanophysics_test_aba
./build/nanophysics_test_aba
./build/nanophysics_test_aba --write-side-by-side-csv logs/sim_output_rbdl_vs_nano.csv
python3 scripts/visualize_aba_vs_rbdl.py logs/sim_output_rbdl_vs_nano.csv

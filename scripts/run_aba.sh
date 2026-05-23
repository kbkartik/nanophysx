#!/usr/bin/env bash

set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

mkdir -p logs

cmake -S . -B build
cmake --build build --target nanophysics_aba
./build/nanophysics_aba
python3 scripts/visualize_aba.py logs/sim_output_aba.csv

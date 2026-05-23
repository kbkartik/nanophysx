#!/usr/bin/env bash

set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

mkdir -p logs

cmake -S . -B build
cmake --build build --target nanophysics_maximal_articulation
./build/nanophysics_maximal_articulation
python3 scripts/visualize_maximal_articulation.py logs/sim_output_maximal_articulation.csv

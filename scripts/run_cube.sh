#!/usr/bin/env bash

set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

mkdir -p logs

cmake -S . -B build
cmake --build build --target nanophysics_cube
./build/nanophysics_cube
python3 scripts/visualize_cube.py logs/sim_output.csv

#!/usr/bin/env bash

set -euo pipefail

mkdir -p logs

cmake -S . -B build
cmake --build build --target nanophysics_aba
(cd logs && ../build/nanophysics_aba)
python3 visualize_aba.py logs/sim_output_aba.csv

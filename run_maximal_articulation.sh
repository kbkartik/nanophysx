#!/usr/bin/env bash

set -euo pipefail

mkdir -p logs

cmake -S . -B build
cmake --build build --target nanophysics_maximal_articulation
(cd logs && ../build/nanophysics_maximal_articulation)
python3 visualize_maximal_articulation.py logs/sim_output_maximal_articulation.csv

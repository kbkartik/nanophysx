#!/usr/bin/env bash

set -euo pipefail

mkdir -p logs

cmake -S . -B build
cmake --build build --target nanophysics_test_aba
./build/nanophysics_test_aba
./build/nanophysics_test_aba --write-side-by-side-csv logs/sim_output_rbdl_vs_nano.csv
python3 test_visualize_aba_vs_rbdl.py logs/sim_output_rbdl_vs_nano.csv

#!/usr/bin/env bash

set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

mkdir -p logs

cmake -S . -B build
cmake --build build --target nanophysics_mixed_contact
./build/nanophysics_mixed_contact
python3 scripts/visualize_mixed_contact.py logs/sim_output_mixed_contact.csv
